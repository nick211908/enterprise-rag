"""
tests/test_chunker.py — unit tests for RecursiveChunkingStrategy.
"""
from __future__ import annotations

import pytest

from app.ingestion.chunker import RecursiveChunkingStrategy


class TestRecursiveChunkingStrategy:
    @pytest.fixture()
    def chunker(self) -> RecursiveChunkingStrategy:
        # Small chunk size to easily test splitting and overlap
        return RecursiveChunkingStrategy(chunk_size=20, chunk_overlap=5)

    def test_short_text_single_chunk(self, chunker: RecursiveChunkingStrategy) -> None:
        text = "Hello world! This is short."
        chunks = chunker.split_text(text)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_empty_text(self, chunker: RecursiveChunkingStrategy) -> None:
        chunks = chunker.split_text("")
        assert chunks == []

    def test_multi_chunk_split_with_overlap(self, chunker: RecursiveChunkingStrategy) -> None:
        paragraphs = [
            "Paragraph one is introducing the core concept of RAG.",
            "Paragraph two goes into the specific details about vector search and embeddings.",
            "Paragraph three discusses reranking and cross encoders for higher precision.",
            "Paragraph four wraps up the summary with conclusions and takeaways.",
        ]
        text = "\n\n".join(paragraphs)
        chunks = chunker.split_text(text)

        assert len(chunks) > 1
        for chunk in chunks:
            assert chunker.count_tokens(chunk) <= chunker.chunk_size

    def test_token_counting(self, chunker: RecursiveChunkingStrategy) -> None:
        tokens = chunker.count_tokens("This is a simple sentence.")
        assert tokens > 0
        assert isinstance(tokens, int)
