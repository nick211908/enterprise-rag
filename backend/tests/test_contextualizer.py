"""
tests/test_contextualizer.py — unit tests for DocumentContextualizer.
"""
from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from app.ingestion.contextualizer import DocumentContextualizer
from app.providers.base import GenerationResult, LLMProvider, Message


class MockLLM(LLMProvider):
    def __init__(
        self,
        response_text: str = "This chunk is from an annual report discussing Q3 revenue.",
        fail_times: int = 0,
    ) -> None:
        self.response_text = response_text
        self.fail_times = fail_times
        self.call_count = 0

    @property
    def model_name(self) -> str:
        return "mock-model"

    async def health_check(self) -> bool:
        return True

    async def generate(
        self,
        messages: list[Message],
        *,
        stream: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> GenerationResult | AsyncIterator[str]:
        self.call_count += 1
        if self.call_count <= self.fail_times:
            raise RuntimeError("Simulated Ollama memory pressure / timeout")
        return GenerationResult(answer=self.response_text, model="mock-model")


class TestDocumentContextualizer:
    @pytest.mark.asyncio
    async def test_contextualize_single_chunk_success(self) -> None:
        mock_llm = MockLLM()
        contextualizer = DocumentContextualizer(llm=mock_llm, max_concurrency=1)

        doc_text = "Acme Corp Financial Report 2024. Revenue grew 10%."
        chunk = "Revenue grew 10%."

        result = await contextualizer.contextualize_chunk(doc_text, chunk)

        assert mock_llm.call_count == 1
        assert "Context: This chunk is from an annual report" in result
        assert "Chunk: Revenue grew 10%." in result

    @pytest.mark.asyncio
    async def test_exponential_backoff_retry_success(self) -> None:
        # Fails 2 times, then succeeds on attempt 3
        mock_llm = MockLLM(fail_times=2)
        contextualizer = DocumentContextualizer(
            llm=mock_llm,
            max_retries=3,
            initial_delay=0.01,  # Fast delay for unit tests
            backoff_factor=2.0,
        )

        result = await contextualizer.contextualize_chunk("Doc text", "Chunk text")

        assert mock_llm.call_count == 3
        assert "Context:" in result
        assert "Chunk: Chunk text" in result

    @pytest.mark.asyncio
    async def test_fail_fast_when_retries_exhausted(self) -> None:
        # Fails 3 times with max_retries=3 -> must raise exception
        mock_llm = MockLLM(fail_times=3)
        contextualizer = DocumentContextualizer(
            llm=mock_llm,
            max_retries=3,
            initial_delay=0.01,
        )

        with pytest.raises(RuntimeError, match="Simulated Ollama memory pressure"):
            await contextualizer.contextualize_chunk("Doc text", "Chunk text")

        assert mock_llm.call_count == 3

    @pytest.mark.asyncio
    async def test_contextualize_all_preserves_order(self) -> None:
        mock_llm = MockLLM()
        contextualizer = DocumentContextualizer(
            llm=mock_llm,
            max_concurrency=2,
            initial_delay=0.01,
        )

        chunks = ["Chunk 1", "Chunk 2", "Chunk 3"]
        results = await contextualizer.contextualize_all("Full doc text", chunks)

        assert len(results) == 3
        assert "Chunk: Chunk 1" in results[0]
        assert "Chunk: Chunk 2" in results[1]
        assert "Chunk: Chunk 3" in results[2]

    @pytest.mark.asyncio
    async def test_empty_chunks_returns_empty_list(self) -> None:
        mock_llm = MockLLM()
        contextualizer = DocumentContextualizer(llm=mock_llm)

        results = await contextualizer.contextualize_all("Doc text", [])
        assert results == []
        assert mock_llm.call_count == 0
