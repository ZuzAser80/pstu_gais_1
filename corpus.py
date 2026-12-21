#!/usr/bin/env python3
"""Article ingestion: metadata manifests, section splitting and chunking.

Heavy imports (LangChain loaders/splitters) are intentionally local to the
functions that need them, so the parsing helpers can be unit-tested without
installing the full RAG stack.
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from config import DEFAULT_SECTION_KEYWORDS, Settings

_PAGE_MARKER = re.compile(r"^\[\[PAGE:(\d+)\]\]$")
_NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+\S")
_CAPS = re.compile(r"[A-ZА-ЯЁ]")
_LETTERS = re.compile(r"[A-ZА-ЯЁa-zа-яё]")
_TOC_MARKERS = ("оглавление", "содержание", "table of contents", "contents")


def _scalar(value: Any) -> Any:
    """Chroma metadata only accepts scalar values."""
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(x) for x in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _relative_key(source: str, directory: str | Path) -> str:
    try:
        relative = os.path.relpath(source, directory)
    except (ValueError, TypeError):
        relative = source
    return relative.replace("\\", "/").lstrip("./")


def load_manifest(path: str | Path | None) -> dict[str, dict]:
    """Load an optional CSV manifest with article metadata.

    Expected columns: file, article_id, title, journal, year, doi, authors,
    sample_size, regions, indicators.  The ``file`` column must match a path
    relative to the corpus directory.
    """
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    manifest: dict[str, dict] = {}
    for row in rows:
        key = str(row.get("file") or row.get("path") or "").strip().replace("\\", "/").lstrip("./")
        if not key:
            continue
        manifest[key] = {k: _scalar(v) for k, v in row.items() if k}
    return manifest


def load_documents(directory: str | Path, manifest: dict[str, dict] | None = None) -> list:
    """Recursively load PDF (pdfplumber) and TXT files, attaching metadata."""
    from langchain_community.document_loaders import DirectoryLoader, PDFPlumberLoader, TextLoader

    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"corpus directory not found: {directory}")

    manifest = manifest or {}
    loaders = {"**/*.pdf": PDFPlumberLoader, "**/*.txt": TextLoader}
    docs = []
    for pattern, loader_cls in loaders.items():
        loader = DirectoryLoader(
            str(directory), glob=pattern, loader_cls=loader_cls,
            recursive=True, show_progress=True,
        )
        docs.extend(loader.load())

    for doc in docs:
        source = doc.metadata.get("source", "")
        key = _relative_key(source, directory)
        meta = dict(doc.metadata)
        extra = manifest.get(key) or manifest.get(Path(key).name) or {}
        for name, value in extra.items():
            if name not in {"file", "path"}:
                meta[name] = _scalar(value)
        if not meta.get("article_id"):
            meta["article_id"] = Path(key).stem
        if not meta.get("journal"):
            meta["journal"] = ""
        if not meta.get("year"):
            meta["year"] = 0
        if not meta.get("doi"):
            meta["doi"] = ""
        if not meta.get("regions"):
            meta["regions"] = ""
        if not meta.get("indicators"):
            meta["indicators"] = ""
        meta["source"] = source
        doc.metadata = meta
    return docs


def _is_heading_line(line: str, keywords: Iterable[str] = DEFAULT_SECTION_KEYWORDS) -> bool:
    text = line.strip()
    if len(text) < 4:
        return False
    if _NUMBERED_HEADING.match(text):
        return True
    lowered = text.lower()
    if any(re.match(rf"^{re.escape(word)}\b", lowered) for word in keywords):
        return True
    caps = _CAPS.findall(text)
    if caps:
        ratio = len(caps) / max(1, len(_LETTERS.findall(text)))
        if ratio > 0.8 and 4 <= len(text) <= 120:
            return True
    return False


def _looks_like_toc(lines: list[str]) -> bool:
    if not lines:
        return False
    joined = "\n".join(lines).lower()
    if not any(marker in joined for marker in _TOC_MARKERS):
        return False
    heading_like = sum(1 for line in lines if _is_heading_line(line))
    short_lines = sum(1 for line in lines if len(line.strip()) <= 60)
    return heading_like >= max(3, len(lines) * 0.3) and short_lines >= len(lines) * 0.5


def _strip_toc(lines: list[str], keywords: tuple[str, ...]) -> list[str]:
    """Remove a table-of-contents block following a 'Оглавление'/etc. marker."""
    cleaned: list[str] = []
    skipping = False
    for line in lines:
        if _PAGE_MARKER.match(line.strip()):
            skipping = False
            cleaned.append(line)
            continue
        if any(marker in line.lower() for marker in _TOC_MARKERS):
            skipping = True
            continue
        if skipping:
            text = line.strip()
            if len(text) <= 80 and ("..." in text or _is_heading_line(line, keywords)):
                continue
            skipping = False
        cleaned.append(line)
    return cleaned


def split_sections_with_pages(text: str, keywords: Iterable[str] = DEFAULT_SECTION_KEYWORDS):
    """Split a document into (title, text, page_start, page_end) sections.

    Page markers are consumed but their numbers are preserved in metadata.
    Tables of contents are discarded to avoid polluting retrieval.
    """
    keywords = tuple(keywords)
    cleaned_lines = _strip_toc(text.splitlines(), keywords)
    sections: list[tuple[str, str, int | None, int | None]] = []
    title = "Без заголовка"
    lines: list[str] = []
    current_page: int | None = None
    page_start: int | None = None
    page_end: int | None = None

    def flush() -> None:
        nonlocal lines, page_start, page_end
        if not lines:
            return
        if not _looks_like_toc(lines):
            body = "\n".join(lines).strip()
            if body:
                sections.append((title, body, page_start, page_end))
        lines = []
        page_start = None
        page_end = None

    for raw_line in cleaned_lines:
        marker = _PAGE_MARKER.match(raw_line.strip())
        if marker:
            current_page = int(marker.group(1))
            if page_start is None:
                page_start = current_page
            page_end = current_page
            continue

        line = raw_line.rstrip()
        if _is_heading_line(line, keywords):
            flush()
            title = line.strip()
            lines = [title]
            if page_start is None:
                page_start = current_page
            if current_page is not None:
                page_end = current_page
            continue

        if not line.strip() and not lines:
            continue
        if page_start is None:
            page_start = current_page
        if current_page is not None:
            page_end = current_page
        lines.append(line)

    flush()
    return sections


def sectionize_documents(docs: list, keywords: Iterable[str] = DEFAULT_SECTION_KEYWORDS) -> list:
    """Group pages by source document, split into sections, keep page metadata."""
    from langchain_core.documents import Document

    by_source: dict[str, list[tuple[int | None, str]]] = {}
    source_meta: dict[str, dict] = {}
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        source_meta.setdefault(source, dict(doc.metadata))
        by_source.setdefault(source, []).append((doc.metadata.get("page"), doc.page_content))

    section_docs = []
    for source, pages in by_source.items():
        ordered = sorted(pages, key=lambda p: (p[0] is None, p[0] if p[0] is not None else 0))
        combined: list[str] = []
        for page, text in ordered:
            if page is not None:
                combined.append(f"[[PAGE:{page}]]")
            combined.append(text)
        for title, body, start, end in split_sections_with_pages("\n".join(combined), keywords):
            metadata = dict(source_meta.get(source, {}))
            metadata["source"] = source
            metadata["section"] = title
            if start is not None:
                metadata["page_start"] = start
            if end is not None:
                metadata["page_end"] = end
            section_docs.append(Document(page_content=body, metadata=metadata))
    return section_docs


def split_documents(docs: list, settings: Settings) -> list:
    """Token-aware splitting matched to the embedding model's tokenizer."""
    from langchain_text_splitters import SentenceTransformersTokenTextSplitter

    splitter = SentenceTransformersTokenTextSplitter(
        model_name=settings.embedding_model,
        tokens_per_chunk=settings.tokens_per_chunk,
        chunk_overlap=settings.chunk_overlap_tokens,
    )
    return splitter.split_documents(docs)
