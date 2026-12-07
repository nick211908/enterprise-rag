"""
backend/scripts/test_nvidia_connection.py

Direct verification of the models configured in .env against NVIDIA NIM.
"""
from __future__ import annotations

import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from openai import OpenAI
from app.core.config import get_settings


def main() -> None:
    settings = get_settings()
    api_key = settings.nvidia_api_key.get_secret_value().strip() if settings.nvidia_api_key else ""

    print("=" * 60)
    print("NVIDIA NIM DIRECT MODEL TEST")
    print("=" * 60)
    print(f"Base URL:     {settings.nvidia_base_url}")
    print(f"LLM Model:    {settings.nvidia_llm_model}")
    print(f"Embed Model:  {settings.nvidia_embed_model}")
    print(f"API Key set:  {'Yes (nvapi-...)' if api_key.startswith('nvapi-') else 'No'}")
    print("=" * 60)

    client = OpenAI(base_url=settings.nvidia_base_url, api_key=api_key)

    # 1. Test LLM Chat Completion
    print(f"\n[1/2] Testing LLM Chat Completion ({settings.nvidia_llm_model})...", flush=True)
    try:
        resp = client.chat.completions.create(
            model=settings.nvidia_llm_model,
            messages=[{"role": "user", "content": "Respond with 3 words: RAG is ready."}],
            max_tokens=30,
            temperature=0.0,
        )
        answer = resp.choices[0].message.content or ""
        print(f"✅ Success! Response:\n   \"{answer.strip()}\"")
    except Exception as exc:
        print(f"❌ Failed: {exc}")

    # 2. Test Embedding batch vs single
    print(f"\n[2/2] Testing Embedding ({settings.nvidia_embed_model})...", flush=True)
    sample_texts = [f"This is test chunk number {i}" for i in range(5)]
    try:
        print("Testing batch of 5 texts at once...", flush=True)
        resp = client.embeddings.create(
            input=sample_texts,
            model=settings.nvidia_embed_model,
            extra_body={"input_type": "passage", "truncate": "END"},
        )
        print(f"Batch success! Got {len(resp.data)} embeddings.")
    except Exception as e:
        print(f"Batch failed: {e}")
        print("Testing single text at a time...", flush=True)
        for i, text in enumerate(sample_texts):
            r = client.embeddings.create(
                input=[text],
                model=settings.nvidia_embed_model,
                extra_body={"input_type": "passage", "truncate": "END"},
            )
            print(f"  Chunk {i} -> dim {len(r.data[0].embedding)}")



    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
