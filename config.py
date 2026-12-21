#!/usr/bin/env python3
"""Configuration for the sociological RAG pipeline.

All paths and runtime knobs can be overridden with environment variables so the
repository can be reused for a different corpus/formula without code edits.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


DEFAULT_SECTION_KEYWORDS = (
    "введение", "методология", "методы", "метод", "результаты", "обсуждение",
    "заключение", "литература", "источники", "индикаторы", "показатели",
    "регион", "регионы", "социальный", "социальная", "теорети", "таблица",
    "приложение", "список", "термины", "критерии",
    "methodology", "methods", "results", "discussion", "conclusion",
    "references", "indicators", "region", "social", "appendix", "table",
)


def _parse_json_env(name: str, default=None):
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON: {exc}") from exc


@dataclass
class Settings:
    # Data
    corpus_dir: str = "./corpus"
    index_dir: str = "./chroma_db"
    manifest_file: str = "./data/articles.csv"
    regions_file: str = "./data/regions.csv"
    formula_file: str = "./config/formula.json"

    # Models
    embedding_model: str = "intfloat/multilingual-e5-small"
    llm_model: str = "mistral"
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout: int = 300
    temperature: float = 0.0
    num_gpu: int = 12
    num_thread: int = 8

    # Chunking / retrieval
    tokens_per_chunk: int = 460
    chunk_overlap_tokens: int = 40
    top_k: int = 4
    retriever_k: int = 20
    rrf_k: int = 60
    evidence_k: int = 8

    # Corpus parsing
    section_keywords: tuple[str, ...] = field(default=DEFAULT_SECTION_KEYWORDS)
    metadata_filter: dict | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        keywords = os.environ.get("SECTION_KEYWORDS")
        return cls(
            corpus_dir=os.environ.get("CORPUS_DIR", os.environ.get("DOCUMENTS_DIR", "./corpus")),
            index_dir=os.environ.get("CHROMA_PERSIST_DIR", "./chroma_db"),
            manifest_file=os.environ.get("ARTICLE_MANIFEST", "./data/articles.csv"),
            regions_file=os.environ.get("REGIONS_FILE", "./data/regions.csv"),
            formula_file=os.environ.get("FORMULA_SPEC_FILE", "./config/formula.json"),
            embedding_model=os.environ.get("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small"),
            llm_model=os.environ.get("LLM_MODEL_NAME", "mistral"),
            ollama_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_timeout=int(os.environ.get("OLLAMA_TIMEOUT", "300")),
            temperature=float(os.environ.get("LLM_TEMPERATURE", "0")),
            num_gpu=int(os.environ.get("OLLAMA_NUM_GPU", "12")),
            num_thread=int(os.environ.get("OLLAMA_NUM_THREAD", "8")),
            tokens_per_chunk=int(os.environ.get("TOKENS_PER_CHUNK", "460")),
            chunk_overlap_tokens=int(os.environ.get("CHUNK_OVERLAP_TOKENS", "40")),
            top_k=int(os.environ.get("TOP_K", "4")),
            retriever_k=int(os.environ.get("RETRIEVER_K", "20")),
            rrf_k=int(os.environ.get("RRF_K", "60")),
            evidence_k=int(os.environ.get("EVIDENCE_K", "8")),
            section_keywords=tuple(k.strip().lower() for k in keywords.split(",")) if keywords else DEFAULT_SECTION_KEYWORDS,
            metadata_filter=_parse_json_env("METADATA_FILTER"),
        )


settings = Settings.from_env()
