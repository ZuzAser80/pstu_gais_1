#!/usr/bin/env python3
"""E5 embedding wrapper (mandatory query:/passage: prefixes)."""
from __future__ import annotations

from langchain_community.embeddings import HuggingFaceEmbeddings


class E5Embeddings(HuggingFaceEmbeddings):
    """Add the prefixes required by intfloat/multilingual-e5-* models.

    Documents are embedded as ``passage: <text>`` and questions as
    ``query: <text>``; omitting these prefixes noticeably degrades retrieval.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents(["passage: " + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query("query: " + text)
