"""
backend/scripts/demo_contextualizer.py

Standalone demonstration script to test chunking + contextualization.
Detects if Ollama is running locally:
  - If Ollama is running: performs real local inference with OllamaLLMProvider.
  - If Ollama is offline: displays a warning and simulates the situating context
    so you can inspect the exact input/output chunks and DB schema format.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Add backend directory to sys.path so the script can run from anywhere
backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.ingestion.chunker import RecursiveChunkingStrategy
from app.ingestion.contextualizer import DocumentContextualizer
from app.providers.base import GenerationResult, LLMProvider, Message
from app.providers.factory import get_embedding_provider, get_llm_provider


SAMPLE_DOCUMENT = """ACME CORP — QUARTERLY EARNINGS REPORT (Q3 2024)
Published: October 15, 2024 | Author: Investor Relations Team

Executive Summary:
Acme Corp reported consolidated revenue of $450 million for the third quarter of 2024, representing a 12% increase compared to Q3 2023. Gross profit margin reached 58%, primarily driven by enterprise software subscriptions and reduced infrastructure costs.

Cloud & Enterprise Division:
The Cloud Infrastructure Services segment delivered $185 million, growing 24% year-over-year. Customer net retention rate remained strong at 118%. Operating margins in the division improved by 350 basis points following the migration to energy-efficient datacenter hardware.

Hardware & Devices Division:
Hardware revenue was $140 million, declining 4% year-over-year due to supply chain adjustments in European retail channels. Management anticipates inventory normalization by Q1 2025.

Guidance & Outlook:
For the full fiscal year 2024, Acme Corp raised its full-year guidance to $1.78 billion - $1.82 billion. Operating cash flow is projected to exceed $320 million.
"""


class SimulatedLLM(LLMProvider):
    """Fallback simulated LLM used when Ollama is not currently active."""

    @property
    def model_name(self) -> str:
        return "simulated-llama3.1:8b"

    async def health_check(self) -> bool:
        return True

    async def generate(
        self,
        messages: list[Message],
        *,
        stream: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> GenerationResult:
        # Generate a realistic context summary based on the prompt
        content = messages[0].content
        chunk_part = content.split("<chunk>")[1].split("</chunk>")[0] if "<chunk>" in content else content
        if "Cloud" in chunk_part:
            context = "This chunk discusses Acme Corp's Cloud & Enterprise Division performance in Q3 2024, detailing segment revenue and margin growth."
        elif "Hardware" in chunk_part:
            context = "This chunk details Acme Corp's Hardware & Devices division performance and supply chain adjustments in Q3 2024."
        elif "Guidance" in chunk_part:
            context = "This chunk covers Acme Corp's updated fiscal year 2024 revenue guidance and cash flow projections."
        elif "Executive Summary" in chunk_part:
            context = "This chunk is from the Executive Summary of Acme Corp's Q3 2024 financial report, highlighting overall 12% revenue growth."
        else:
            context = "This chunk contains the title and metadata for Acme Corp's Q3 2024 financial earnings report."

        return GenerationResult(answer=context, model=self.model_name)


async def main() -> None:
    print("=" * 80)
    print("🧠 CONTEXTUAL CHUNKING TEST")
    print("=" * 80)

    # 1. Chunking
    chunker = RecursiveChunkingStrategy(chunk_size=60, chunk_overlap=15)
    raw_chunks = chunker.split_text(SAMPLE_DOCUMENT)
    print(f"\n[1] Chunking complete: Generated {len(raw_chunks)} chunks.\n")

    # 2. Check if provider is online
    llm = get_llm_provider()
    is_online = await llm.health_check()

    if is_online:
        print(f"✅ LLM Provider is ONLINE ({llm.model_name}). Using live inference!")
    else:
        print(f"⚠️  LLM Provider ({llm.model_name}) is OFFLINE.")
        print("   Using simulated LLM to demonstrate chunk contextualization format.\n")
        llm = SimulatedLLM()

    # 3. Contextualize
    print("[2] Contextualizing chunks with LLM...", flush=True)
    contextualizer = DocumentContextualizer(llm=llm, max_concurrency=4)
    contextualized_chunks = await contextualizer.contextualize_all(SAMPLE_DOCUMENT, raw_chunks)
    print("    Contextualization complete!\n", flush=True)

    # 4. Embed Contextualized Chunks (Phase 4)
    embed_provider = get_embedding_provider()
    print(f"[3] Generating embeddings via {embed_provider.model_name}...", flush=True)
    embed_result = await embed_provider.embed(contextualized_chunks)
    print(f"    Embedded {len(embed_result.embeddings)} chunks successfully! (Vector Dim: {len(embed_result.embeddings[0])})\n", flush=True)

    # 5. Display Results
    print("=" * 80)
    print("📄 CHUNK COMPARISON: BEFORE vs AFTER")
    print("=" * 80)

    for i, (raw, enriched) in enumerate(zip(raw_chunks, contextualized_chunks), start=1):
        vec_sample = embed_result.embeddings[i - 1][:4] if i - 1 < len(embed_result.embeddings) else []
        print(f"\n--- [CHUNK {i}] ---")
        print(f"Original content (shown to user / citations):\n\"{raw.strip()}\"\n")
        print(f"Contextualized text (embedded in pgvector & BM25):\n{enriched}\n")
        print(f"Vector preview (first 4 dims): {vec_sample} ... [total {len(embed_result.embeddings[i - 1])} dims]")
        print("-" * 80)

    print("\n✅ Full Ingestion Pipeline (Chunking -> Contextualization -> Embedding) succeeded!")


if __name__ == "__main__":
    asyncio.run(main())
