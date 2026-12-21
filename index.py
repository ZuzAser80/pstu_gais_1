#!/usr/bin/env python3
"""Vector index construction and hybrid (BM25 + dense) retrieval."""
from __future__ import annotations

import os
import shutil
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from pydantic import PrivateAttr

from config import Settings
from corpus import load_documents, load_manifest, sectionize_documents, split_documents
from embeddings import E5Embeddings


def _auto_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _embeddings(settings: Settings) -> E5Embeddings:
    return E5Embeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": _auto_device()},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )


def build_index(
    directory: str,
    persist_dir: str,
    settings: Settings,
    manifest_file: str | None = None,
) -> tuple[Chroma | None, list[Document]]:
    """Build and persist the Chroma index; return (vectordb, chunks)."""
    print(f"Загружаем статьи из {directory}...")
    docs = load_documents(directory, load_manifest(manifest_file if manifest_file is not None else settings.manifest_file))
    if not docs:
        print("Статьи не найдены. Положите PDF/TXT в папку corpus/ или задайте CORPUS_DIR.")
        return None, []
    print(f"Загружено документов: {len(docs)}. Разбиваем на секции и чанки...")
    sections = sectionize_documents(docs, settings.section_keywords)
    chunks = split_documents(sections, settings)
    print(f"Чанков: {len(chunks)}")
    print("Загружаем модель эмбеддингов (первый запуск может скачать модель)...")
    print(f"Устройство: {_auto_device()}")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings(settings),
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"Индекс сохранён в {persist_dir}")
    return vectordb, chunks


def load_existing_index(persist_dir: str, settings: Settings) -> tuple[Chroma | None, list[Document]]:
    """Load an existing index and recover its stored chunks for BM25."""
    if not os.path.exists(persist_dir):
        return None, []
    print(f"Загружаем индекс из {persist_dir}...")
    try:
        vectordb = Chroma(
            persist_directory=persist_dir,
            embedding_function=_embeddings(settings),
            collection_metadata={"hnsw:space": "cosine"},
        )
        count = vectordb._collection.count()
        stored = vectordb.get(limit=count)
        chunks = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(stored["documents"], stored["metadatas"])
        ]
        print(f"Индекс загружен, чанков: {count}")
        return vectordb, chunks
    except Exception as exc:
        print(f"Индекс повреждён ({exc}), будет перестроен.")
        return None, []


def ensure_index(settings: Settings) -> tuple[Chroma, list[Document]]:
    """Load the index, rebuilding it when missing or corrupt."""
    vectordb, chunks = load_existing_index(settings.index_dir, settings)
    if vectordb and chunks:
        return vectordb, chunks
    if os.path.exists(settings.index_dir):
        shutil.rmtree(settings.index_dir)
    vectordb, chunks = build_index(settings.corpus_dir, settings.index_dir, settings)
    if not vectordb or not chunks:
        raise RuntimeError(
            f"cannot build index: no documents in {settings.corpus_dir}. "
            "Add sociological articles (PDF/TXT) or set CORPUS_DIR."
        )
    return vectordb, chunks


def chroma_where(metadata_filter: dict[str, Any] | None) -> dict | None:
    """Translate a simple filter into a Chroma ``where`` clause."""
    if not metadata_filter:
        return None
    clause = {}
    for key, value in metadata_filter.items():
        if isinstance(value, (list, tuple, set)):
            clause[key] = {"$in": list(value)}
        else:
            clause[key] = value
    return clause or None


def _matches(doc: Document, metadata_filter: dict[str, Any]) -> bool:
    for key, value in metadata_filter.items():
        actual = doc.metadata.get(key)
        if isinstance(value, (list, tuple, set)):
            if actual not in value:
                return False
        elif actual != value:
            return False
    return True


class HybridRetriever(BaseRetriever):
    """Reciprocal-rank fusion of BM25 keyword and Chroma dense retrieval."""

    bm25_retriever: BM25Retriever
    chroma_retriever: BaseRetriever
    documents: list[Document]
    k_const: int = 60
    top_k: int = 4
    metadata_filter: dict[str, Any] | None = None
    _bm25_cache: dict = PrivateAttr(default_factory=dict)

    def __init__(
        self,
        bm25: BM25Retriever,
        vectordb: Chroma,
        documents: list[Document],
        *,
        k_const: int = 60,
        top_k: int = 4,
        metadata_filter: dict[str, Any] | None = None,
    ):
        super().__init__(
            bm25_retriever=bm25,
            chroma_retriever=vectordb.as_retriever(
                search_kwargs={"k": max(top_k * 2, 20), "where": chroma_where(metadata_filter)}
            ),
            documents=documents,
            k_const=k_const,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

    def _bm25_for_filter(self) -> BM25Retriever | None:
        key = repr(sorted((self.metadata_filter or {}).items()))
        if key not in self._bm25_cache:
            docs = self.documents
            if self.metadata_filter:
                docs = [doc for doc in docs if _matches(doc, self.metadata_filter)]
            if not docs:
                self._bm25_cache[key] = None
            else:
                retriever = BM25Retriever.from_documents(docs)
                retriever.k = self.bm25_retriever.k
                self._bm25_cache[key] = retriever
        return self._bm25_cache[key]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None,
        config: RunnableConfig | None = None,
    ) -> list[Document]:
        bm25 = self._bm25_for_filter()
        bm25_docs = bm25.invoke(query) if bm25 else []
        chroma_docs = self.chroma_retriever.invoke(query)

        rrf: dict[str, list] = {}
        for rank, doc in enumerate(bm25_docs):
            rrf[doc.page_content[:200]] = [1.0 / (self.k_const + rank), doc]
        for rank, doc in enumerate(chroma_docs):
            key = doc.page_content[:200]
            if key in rrf:
                rrf[key][0] += 1.0 / (self.k_const + rank)
            elif key not in rrf:
                rrf[key] = [1.0 / (self.k_const + rank), doc]
        return [doc for _, doc in sorted(rrf.values(), key=lambda item: -item[0])[: self.top_k]]


def get_retriever(
    vectordb: Chroma,
    chunks: list[Document],
    settings: Settings,
    *,
    top_k: int | None = None,
    metadata_filter: dict[str, Any] | None = None,
) -> HybridRetriever:
    """Create a hybrid retriever with the desired top_k and metadata filter."""
    k = top_k if top_k is not None else settings.top_k
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = settings.retriever_k
    return HybridRetriever(
        bm25, vectordb, chunks,
        k_const=settings.rrf_k,
        top_k=k,
        metadata_filter=metadata_filter if metadata_filter is not None else settings.metadata_filter,
    )
