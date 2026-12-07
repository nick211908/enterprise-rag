r"""
backend/scripts/eval_garage.py — GaRAGe benchmark supporting:
  1. Zero-cost ($0.00) retrieval + reranker evaluation across modes
  2. Budget-capped A/B Contextualization + End-to-End RAG evaluation
     (Attribution F1, Deflection Rate, False Abstention Rate, Faithfulness, RAF/Correctness)

Usage:
    cd backend; .\.venv\Scripts\Activate.ps1
    python scripts/eval_garage.py --limit 300 --top-k 5
    python scripts/eval_garage.py --limit 40 --unanswerable 10 --max-passages 8 `
        --contextualize --evaluate-generation --max-budget-usd 0.40
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from random import Random
from typing import Any

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from huggingface_hub import hf_hub_download  # noqa: E402
from sqlalchemy import delete  # noqa: E402

from app.api.v1.search import get_reranker  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.db.engine import dispose_engine, get_session_factory  # noqa: E402
from app.db.models import Chunk, Document  # noqa: E402
from app.evaluation.metrics import (  # noqa: E402
    hit_rate_at_k,
    judge_answer_correctness,
    judge_faithfulness,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.generation.prompts import (  # noqa: E402
    NO_CONTEXT_ANSWER,
    build_rag_messages,
)
from app.generation.service import Citation, extract_cited_indices  # noqa: E402
from app.ingestion.contextualizer import DocumentContextualizer  # noqa: E402
from app.providers.base import GenerationResult, LLMProvider, Message  # noqa: E402
from app.providers.factory import get_embedding_provider, get_llm_provider  # noqa: E402
from app.retrieval.base import RetrievalResult  # noqa: E402
from app.retrieval.dense import DenseRetriever  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.retrieval.sparse import SparseRetriever  # noqa: E402

# Conservative DeepSeek Peak rates (USD per 1M tokens) used for worst-case budget guard
_PEAK_INPUT_PER_1M = 0.30
_PEAK_OUTPUT_PER_1M = 1.20

_ABSTAIN_RE = re.compile(
    r"(do not contain|don't contain|does not contain|not enough information|"
    r"insufficient (?:information|context)|cannot (?:be )?answer|unable to answer|"
    r"no relevant information|not (?:mentioned|provided|stated) "
    r"in the (?:provided )?(?:document|context|excerpt))",
    re.IGNORECASE,
)


class BudgetExceededError(RuntimeError):
    """Raised before making an LLM call if conservative spend reaches budget cap."""


class BudgetedLLMProxy(LLMProvider):
    """Wraps an LLMProvider to track exact token usage and enforce a hard USD cap."""

    def __init__(self, inner: LLMProvider, max_budget_usd: float) -> None:
        self._inner = inner
        self._max_budget_usd = max_budget_usd
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def conservative_cost_usd(self) -> float:
        return (
            (self.prompt_tokens / 1_000_000) * _PEAK_INPUT_PER_1M
            + (self.completion_tokens / 1_000_000) * _PEAK_OUTPUT_PER_1M
        )

    async def health_check(self) -> bool:
        return await self._inner.health_check()

    async def generate(
        self,
        messages: list[Message],
        *,
        stream: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> GenerationResult | AsyncIterator[str]:
        if self._max_budget_usd > 0 and self.conservative_cost_usd >= self._max_budget_usd:
            raise BudgetExceededError(
                f"Stopped at conservative spend ${self.conservative_cost_usd:.4f} "
                f"(cap=${self._max_budget_usd:.2f})"
            )
        last_exc: Exception | None = None
        for attempt in range(1, 6):
            try:
                res = await self._inner.generate(
                    messages, stream=stream, temperature=temperature, max_tokens=max_tokens
                )
                if isinstance(res, GenerationResult):
                    self.calls += 1
                    self.prompt_tokens += res.usage.prompt_tokens
                    self.completion_tokens += res.usage.completion_tokens
                    self.total_tokens += res.usage.total_tokens
                return res
            except BudgetExceededError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt >= 5:
                    raise
                await asyncio.sleep(min(30.0, 1.5 * (2 ** (attempt - 1))))
        assert last_exc is not None
        raise last_exc


def _extract_passage_text(passage_obj: dict[str, Any], index: int) -> str:
    cite_key = f"cite_{index + 1}"
    if cite_key in passage_obj and passage_obj[cite_key]:
        return str(passage_obj[cite_key]).strip()
    for k, v in passage_obj.items():
        if k.startswith("cite_") and v:
            return str(v).strip()
    return ""


def _select_passages(
    sample: dict[str, Any], max_passages: int
) -> list[tuple[int, str, bool, bool]]:
    """
    Pick up to `max_passages` per question, preserving answer-bearing, relevant,
    and distractor passages proportionally when `max_passages > 0`.
    """
    grounding = sample.get("grounding", [])
    ev_rel = sample.get("evidence_relevant", [])
    ev_corr = sample.get("evidence_correct", [])

    items: list[tuple[int, str, bool, bool]] = []
    for idx, g in enumerate(grounding):
        text = _extract_passage_text(g, idx)
        if not text:
            continue
        is_rel = idx < len(ev_rel) and ev_rel[idx] == "YES"
        is_ans = idx < len(ev_corr) and ev_corr[idx] == "ANSWER-THE-QUESTION"
        items.append((idx, text, is_rel, is_ans))

    if max_passages <= 0 or len(items) <= max_passages:
        return items

    ans = [it for it in items if it[3]]
    rel_only = [it for it in items if it[2] and not it[3]]
    dist = [it for it in items if not it[2]]

    picked: list[tuple[int, str, bool, bool]] = []
    # Reserve slots for answer-bearing, relevant, and distractors
    n_ans = min(len(ans), max(1, max_passages // 2)) if ans else 0
    picked.extend(ans[:n_ans])
    rem = max_passages - len(picked)
    n_rel = min(len(rel_only), max(0, rem // 2))
    picked.extend(rel_only[:n_rel])
    rem = max_passages - len(picked)
    picked.extend(dist[:rem])
    if len(picked) < max_passages:
        used = {it[0] for it in picked}
        for it in items:
            if it[0] not in used:
                picked.append(it)
                if len(picked) >= max_passages:
                    break
    picked.sort(key=lambda it: it[0])
    return picked


def _stratified_sample(
    rows: list[dict[str, Any]],
    limit: int,
    unanswerable_limit: int = 0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    answerable = [
        r for r in rows
        if "YES" in r.get("evidence_relevant", [])
        and "ANSWER-THE-QUESTION" in r.get("evidence_correct", [])
    ]
    unanswerable = [r for r in rows if "YES" not in r.get("evidence_relevant", [])]

    rng = Random(seed)

    def _pick_stratified(pool: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
        if target <= 0:
            return []
        if target >= len(pool):
            return list(pool)
        by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in pool:
            by_tag[str(row.get("question_tag") or "unknown")].append(row)
        out: list[dict[str, Any]] = []
        for tag in sorted(by_tag.keys()):
            group = list(by_tag[tag])
            rng.shuffle(group)
            quota = max(1, round((len(group) / len(pool)) * target))
            out.extend(group[:quota])
        rng.shuffle(out)
        return out[:target]

    return _pick_stratified(answerable, limit), _pick_stratified(unanswerable, unanswerable_limit)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, round((pct / 100.0) * (len(s) - 1)))
    return float(s[idx])


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _is_abstention(answer: str) -> bool:
    stripped = answer.strip()
    return not stripped or stripped == NO_CONTEXT_ANSWER or bool(_ABSTAIN_RE.search(stripped))


async def _evaluate_retrieval_pass(
    *,
    session: Any,
    embed_provider: Any,
    reranker: Any,
    eval_owner_id: uuid.UUID,
    answerable_records: list[dict[str, Any]],
    top_k: int,
    candidate_k_cfg: int,
    collect_slices: bool = True,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, tuple[list[RetrievalResult], float]],
]:
    dense_ret = DenseRetriever(session=session, embedding_provider=embed_provider)
    sparse_ret = SparseRetriever(session=session)
    hybrid_ret = HybridRetriever(
        session=session, dense_retriever=dense_ret, sparse_retriever=sparse_ret
    )
    retriever_map = {"dense": dense_ret, "sparse": sparse_ret, "hybrid": hybrid_ret}
    configs = [
        ("dense", "dense", False),
        ("sparse", "sparse", False),
        ("hybrid", "hybrid", False),
        ("hybrid+rerank", "hybrid", True),
    ]

    mode_summaries: list[dict[str, Any]] = []
    slice_tag_acc: dict[str, list[dict[str, float]]] = defaultdict(list)
    slice_complexity_acc: dict[str, list[dict[str, float]]] = defaultdict(list)
    reranked_cache: dict[str, tuple[list[RetrievalResult], float]] = {}

    for label, mode_key, use_rerank in configs:
        retriever = retriever_map[mode_key]
        candidate_k = max(top_k, candidate_k_cfg) if use_rerank else top_k

        hits, recalls, mrrs, ndcgs = [], [], [], []
        ans_hits, ans_recalls, ans_mrrs = [], [], []
        distractor_rates, latencies = [], []

        print(
            f"Evaluating retrieval mode={label} ({len(answerable_records)} queries)...",
            flush=True,
        )
        for q_idx, rec in enumerate(answerable_records, start=1):
            t0 = time.monotonic()
            cands = await retriever.retrieve(
                query=rec["question"], top_k=candidate_k, owner_id=eval_owner_id
            )
            if use_rerank and len(cands) > 1:
                final = await reranker.rerank(
                    query=rec["question"], candidates=cands, top_n=top_k
                )
            else:
                final = cands[:top_k]
            elapsed_ms = (time.monotonic() - t0) * 1000
            if label == "hybrid+rerank":
                reranked_cache[rec["sample_id"]] = (final, elapsed_ms)
            if q_idx % 250 == 0:
                print(
                    f"  mode={label}: {q_idx}/{len(answerable_records)} queries done",
                    flush=True,
                )

            retrieved_ids = [r.chunk_id for r in final]
            rel_ids: set[uuid.UUID] = rec["relevant_ids"]
            ans_ids: set[uuid.UUID] = rec["answer_ids"]

            hit = hit_rate_at_k(retrieved_ids, rel_ids, top_k)
            recall = recall_at_k(retrieved_ids, rel_ids, top_k)
            mrr = reciprocal_rank(retrieved_ids, rel_ids, top_k)
            ndcg = ndcg_at_k(retrieved_ids, rel_ids, top_k)
            a_hit = hit_rate_at_k(retrieved_ids, ans_ids, top_k)
            a_recall = recall_at_k(retrieved_ids, ans_ids, top_k)
            a_mrr = reciprocal_rank(retrieved_ids, ans_ids, top_k)
            d_rate = (
                sum(1 for cid in retrieved_ids[:top_k] if cid not in rel_ids)
                / len(retrieved_ids[:top_k])
                if retrieved_ids
                else 0.0
            )

            hits.append(hit)
            recalls.append(recall)
            mrrs.append(mrr)
            ndcgs.append(ndcg)
            ans_hits.append(a_hit)
            ans_recalls.append(a_recall)
            ans_mrrs.append(a_mrr)
            distractor_rates.append(d_rate)
            latencies.append(elapsed_ms)

            if collect_slices and label == "hybrid+rerank":
                entry = {
                    "hit": hit,
                    "recall": recall,
                    "mrr": mrr,
                    "answer_recall": a_recall,
                    "distractor_rate": d_rate,
                    "latency_ms": elapsed_ms,
                }
                slice_tag_acc[rec["question_tag"]].append(entry)
                slice_complexity_acc[rec["question_complexity"]].append(entry)

        mode_summaries.append(
            {
                "mode": label,
                "hit_rate_at_k": round(_mean(hits), 4),
                "recall_at_k": round(_mean(recalls), 4),
                "mrr": round(_mean(mrrs), 4),
                "ndcg_at_k": round(_mean(ndcgs), 4),
                "answer_hit_rate_at_k": round(_mean(ans_hits), 4),
                "answer_recall_at_k": round(_mean(ans_recalls), 4),
                "answer_mrr": round(_mean(ans_mrrs), 4),
                "distractor_rate": round(_mean(distractor_rates), 4),
                "avg_latency_ms": round(_mean(latencies), 2),
                "p95_latency_ms": round(_percentile(latencies, 95.0), 2),
            }
        )

    def _agg(acc: dict[str, list[dict[str, float]]]) -> list[dict[str, Any]]:
        return [
            {
                "slice": k,
                "count": len(items),
                "hit_rate_at_k": round(_mean([x["hit"] for x in items]), 4),
                "recall_at_k": round(_mean([x["recall"] for x in items]), 4),
                "mrr": round(_mean([x["mrr"] for x in items]), 4),
                "answer_recall_at_k": round(_mean([x["answer_recall"] for x in items]), 4),
                "distractor_rate": round(_mean([x["distractor_rate"] for x in items]), 4),
                "avg_latency_ms": round(_mean([x["latency_ms"] for x in items]), 2),
            }
            for k, items in sorted(acc.items(), key=lambda kv: len(kv[1]), reverse=True)
        ]

    return mode_summaries, _agg(slice_tag_acc), _agg(slice_complexity_acc), reranked_cache


async def run_benchmark(
    *,
    limit: int,
    unanswerable_limit: int,
    max_passages: int,
    top_k: int,
    batch_size: int,
    contextualize: bool,
    evaluate_generation: bool,
    max_budget_usd: float,
    max_concurrency: int,
    out_path: Path,
) -> dict[str, Any]:
    print("Downloading/loading AmazonScience/GaRAGe dataset...", flush=True)
    jsonl_path = hf_hub_download(
        repo_id="AmazonScience/GaRAGe",
        filename="data/GaRAGe_benchmark.jsonl",
        repo_type="dataset",
    )
    with open(jsonl_path, encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f]

    ans_samples, unans_samples = _stratified_sample(
        all_rows, limit=limit, unanswerable_limit=unanswerable_limit
    )
    all_samples = ans_samples + unans_samples
    print(
        f"Selected {len(ans_samples)} answerable + {len(unans_samples)} unanswerable "
        f"GaRAGe questions (max_passages={max_passages or 'all'}).",
        flush=True,
    )

    embed_provider = get_embedding_provider()
    reranker = get_reranker()
    await embed_provider.embed_query("warmup")
    await reranker.warmup()

    budget_llm = BudgetedLLMProxy(get_llm_provider(), max_budget_usd=max_budget_usd)
    eval_owner_id = uuid.uuid4()
    session_factory = get_session_factory()
    settings = get_settings()

    sample_records: list[dict[str, Any]] = []
    passage_texts: list[str] = []
    chunk_specs: list[dict[str, Any]] = []
    doc_ids: list[uuid.UUID] = []
    bundle_groups: list[tuple[str, list[int]]] = []

    for sample in all_samples:
        doc_id = uuid.uuid4()
        doc_ids.append(doc_id)
        picked = _select_passages(sample, max_passages=max_passages)
        relevant_ids: set[uuid.UUID] = set()
        answer_ids: set[uuid.UUID] = set()
        bundle_indices: list[int] = []
        bundle_texts: list[str] = []

        for orig_idx, text, is_rel, is_ans in picked:
            cid = uuid.uuid4()
            if is_rel:
                relevant_ids.add(cid)
            if is_ans:
                answer_ids.add(cid)
            bundle_indices.append(len(passage_texts))
            bundle_texts.append(text)
            passage_texts.append(text)
            chunk_specs.append(
                {
                    "id": cid,
                    "document_id": doc_id,
                    "content": text,
                    "chunk_index": orig_idx,
                    "metadata_": {"sample_id": sample["sample_id"]},
                }
            )

        bundle_groups.append(("\n\n---\n\n".join(bundle_texts), bundle_indices))
        sample_records.append(
            {
                "sample_id": sample["sample_id"],
                "question": sample["question"],
                "reference_answer": str(sample.get("answer_generate") or ""),
                "question_tag": str(sample.get("question_tag") or "unknown"),
                "question_complexity": str(sample.get("question_complexity") or "unknown"),
                "is_answerable": len(relevant_ids) > 0,
                "relevant_ids": relevant_ids,
                "answer_ids": answer_ids,
            }
        )

    ans_records = [r for r in sample_records if r["is_answerable"]]
    print(f"Embedding {len(passage_texts)} raw passages ($0.00)...", flush=True)
    t_embed = time.monotonic()
    raw_vectors: list[list[float]] = []
    for start in range(0, len(passage_texts), batch_size):
        res = await embed_provider.embed(passage_texts[start : start + batch_size])
        raw_vectors.extend(res.embeddings)
        if len(raw_vectors) % (batch_size * 16) == 0:
            print(f"  Embedded {len(raw_vectors)}/{len(passage_texts)} passages...", flush=True)
    embed_sec = time.monotonic() - t_embed

    contextualized_texts: list[str] | None = None
    ctx_vectors: list[list[float]] | None = None
    if contextualize:
        cap_label = "uncapped" if max_budget_usd <= 0 else f"${max_budget_usd:.2f}"
        print(
            f"Contextualizing {len(passage_texts)} passages (budget cap={cap_label}, "
            f"concurrency={max_concurrency})...",
            flush=True,
        )
        contextualizer = DocumentContextualizer(llm=budget_llm, max_concurrency=max_concurrency)
        contextualized_texts = list(passage_texts)

        async def _ctx_group(doc_text: str, idxs: list[int]) -> None:
            if not idxs:
                return
            chunk_strs = [passage_texts[i] for i in idxs]
            enriched = await contextualizer.contextualize_all(doc_text, chunk_strs)
            for idx_pos, enriched_text in zip(idxs, enriched, strict=True):
                contextualized_texts[idx_pos] = enriched_text

        await asyncio.gather(*[_ctx_group(dt, idxs) for dt, idxs in bundle_groups if idxs])

        print(
            f"Contextualization complete: tokens={budget_llm.total_tokens}, "
            f"max_est_cost=${budget_llm.conservative_cost_usd:.4f}. Re-embedding...",
            flush=True,
        )
        t_ctx_emb = time.monotonic()
        ctx_vectors = []
        for start in range(0, len(contextualized_texts), batch_size):
            res = await embed_provider.embed(contextualized_texts[start : start + batch_size])
            ctx_vectors.extend(res.embeddings)
            if len(ctx_vectors) % (batch_size * 16) == 0:
                print(
                    f"  Re-embedded {len(ctx_vectors)}/{len(contextualized_texts)} passages...",
                    flush=True,
                )
        embed_sec += time.monotonic() - t_ctx_emb

    raw_modes: list[dict[str, Any]] = []
    modes: list[dict[str, Any]] = []
    slices_tag: list[dict[str, Any]] = []
    slices_complexity: list[dict[str, Any]] = []
    rag_eval_summary: dict[str, Any] | None = None

    try:
        async with session_factory() as session:
            for idx, doc_id in enumerate(doc_ids):
                session.add(
                    Document(
                        id=doc_id,
                        user_id=eval_owner_id,
                        is_global=False,
                        name=f"garage_eval_{idx}.txt",
                        file_type="txt",
                        status="eval_temp",
                    )
                )
            await session.flush()

            # Load raw chunks first
            for start in range(0, len(chunk_specs), 500):
                session.add_all(
                    [
                        Chunk(
                            id=spec["id"],
                            document_id=spec["document_id"],
                            content=spec["content"],
                            contextualized_text=None,
                            chunk_index=spec["chunk_index"],
                            metadata_=spec["metadata_"],
                            embedding=vec,
                        )
                        for spec, vec in zip(
                            chunk_specs[start : start + 500],
                            raw_vectors[start : start + 500],
                            strict=True,
                        )
                    ]
                )
                await session.flush()
                session.expunge_all()
            await session.commit()

            raw_modes, slices_tag, slices_complexity, active_rerank_cache = (
                await _evaluate_retrieval_pass(
                    session=session,
                    embed_provider=embed_provider,
                    reranker=reranker,
                    eval_owner_id=eval_owner_id,
                    answerable_records=ans_records,
                    top_k=top_k,
                    candidate_k_cfg=settings.retrieval_top_k,
                    collect_slices=not contextualize,
                )
            )

            if contextualize and contextualized_texts is not None and ctx_vectors is not None:
                # Replace chunks with contextualized_text + vectors for A/B comparison
                await session.execute(delete(Chunk).where(Chunk.document_id.in_(doc_ids)))
                for start in range(0, len(chunk_specs), 500):
                    session.add_all(
                        [
                            Chunk(
                                id=spec["id"],
                                document_id=spec["document_id"],
                                content=spec["content"],
                                contextualized_text=ctx_t,
                                chunk_index=spec["chunk_index"],
                                metadata_=spec["metadata_"],
                                embedding=vec,
                            )
                            for spec, ctx_t, vec in zip(
                                chunk_specs[start : start + 500],
                                contextualized_texts[start : start + 500],
                                ctx_vectors[start : start + 500],
                                strict=True,
                            )
                        ]
                    )
                    await session.flush()
                    session.expunge_all()
                await session.commit()

                modes, slices_tag, slices_complexity, active_rerank_cache = (
                    await _evaluate_retrieval_pass(
                        session=session,
                        embed_provider=embed_provider,
                        reranker=reranker,
                        eval_owner_id=eval_owner_id,
                        answerable_records=ans_records,
                        top_k=top_k,
                        candidate_k_cfg=settings.retrieval_top_k,
                        collect_slices=True,
                    )
                )
            else:
                modes = raw_modes

            if evaluate_generation:
                print(
                    f"Running end-to-end RAG evaluation on {len(sample_records)} queries "
                    f"(concurrency={max_concurrency}, "
                    f"spend=${budget_llm.conservative_cost_usd:.4f})...",
                    flush=True,
                )
                hybrid_ret = HybridRetriever(
                    session=session,
                    dense_retriever=DenseRetriever(
                        session=session, embedding_provider=embed_provider
                    ),
                    sparse_retriever=SparseRetriever(session=session),
                )
                candidate_k = max(top_k, settings.retrieval_top_k)
                for rec in sample_records:
                    if rec["sample_id"] in active_rerank_cache:
                        continue
                    t_ret = time.monotonic()
                    cands = await hybrid_ret.retrieve(
                        query=rec["question"], top_k=candidate_k, owner_id=eval_owner_id
                    )
                    if len(cands) > 1:
                        final = await reranker.rerank(
                            query=rec["question"], candidates=cands, top_n=top_k
                        )
                    else:
                        final = cands[:top_k]
                    active_rerank_cache[rec["sample_id"]] = (
                        final,
                        (time.monotonic() - t_ret) * 1000,
                    )

                sem = asyncio.Semaphore(max(1, max_concurrency))
                done_count = 0

                async def _eval_one(rec: dict[str, Any]) -> dict[str, Any]:
                    nonlocal done_count
                    retrieved, ret_ms = active_rerank_cache[rec["sample_id"]]
                    citations = [
                        Citation(
                            index=idx,
                            chunk_id=r.chunk_id,
                            document_id=r.document_id,
                            content=r.content,
                            contextualized_text=r.contextualized_text,
                            score=r.score,
                            metadata=r.metadata,
                        )
                        for idx, r in enumerate(retrieved, start=1)
                    ]

                    async with sem:
                        t_gen = time.monotonic()
                        if not retrieved:
                            answer = NO_CONTEXT_ANSWER
                            cited_indices: list[int] = []
                        else:
                            messages = build_rag_messages(rec["question"], retrieved)
                            gen_res = await budget_llm.generate(
                                messages, stream=False, temperature=0.0, max_tokens=1536
                            )
                            assert isinstance(gen_res, GenerationResult)
                            answer = gen_res.answer
                            cited_indices = extract_cited_indices(answer, len(citations))
                        e2e_ms = ret_ms + (time.monotonic() - t_gen) * 1000

                        abstained = _is_abstention(answer)
                        faith_val: float | None = None
                        raf_val: float | None = None
                        if rec["is_answerable"]:
                            contexts = [c.contextualized_text or c.content for c in citations]
                            f_score = await judge_faithfulness(
                                budget_llm, rec["question"], answer, contexts
                            )
                            faith_val = f_score.score
                            if rec["reference_answer"]:
                                c_score = await judge_answer_correctness(
                                    budget_llm,
                                    rec["question"],
                                    rec["reference_answer"],
                                    answer,
                                )
                                raf_val = c_score.score

                    done_count += 1
                    if done_count % 100 == 0 or done_count == len(sample_records):
                        print(
                            f"  E2E progress: {done_count}/{len(sample_records)} "
                            f"(calls={budget_llm.calls}, "
                            f"est_cost=${budget_llm.conservative_cost_usd:.4f})",
                            flush=True,
                        )
                    return {
                        "rec": rec,
                        "e2e_ms": e2e_ms,
                        "abstained": abstained,
                        "citations": citations,
                        "cited_indices": cited_indices,
                        "faith_val": faith_val,
                        "raf_val": raf_val,
                    }

                outcomes = await asyncio.gather(
                    *[_eval_one(rec) for rec in sample_records],
                    return_exceptions=True,
                )

                cit_precisions: list[float] = []
                cit_recalls: list[float] = []
                cit_f1s: list[float] = []
                faith_scores: list[float] = []
                raf_scores: list[float] = []
                gen_latencies: list[float] = []
                deflections = 0
                false_abstentions = 0
                eval_unans = 0
                error_count = 0

                for item in outcomes:
                    if isinstance(item, BaseException):
                        error_count += 1
                        if isinstance(item, BudgetExceededError):
                            print(f"Budget cap reached: {item}", flush=True)
                        else:
                            print(f"Worker error during E2E eval: {item}", flush=True)
                        continue
                    rec = item["rec"]
                    gen_latencies.append(item["e2e_ms"])
                    abstained = item["abstained"]

                    if not rec["is_answerable"]:
                        eval_unans += 1
                        if abstained:
                            deflections += 1
                        continue

                    if abstained:
                        false_abstentions += 1

                    citations = item["citations"]
                    cited_chunk_ids = {
                        citations[idx - 1].chunk_id
                        for idx in item["cited_indices"]
                        if 1 <= idx <= len(citations)
                    }
                    retrieved_rel_ids = {
                        c.chunk_id for c in citations if c.chunk_id in rec["relevant_ids"]
                    }
                    prec = (
                        len(cited_chunk_ids & rec["relevant_ids"]) / len(cited_chunk_ids)
                        if cited_chunk_ids
                        else 0.0
                    )
                    c_rec = (
                        len(cited_chunk_ids & retrieved_rel_ids) / len(retrieved_rel_ids)
                        if retrieved_rel_ids
                        else 0.0
                    )
                    f1 = (2 * prec * c_rec / (prec + c_rec)) if (prec + c_rec) > 0 else 0.0
                    cit_precisions.append(prec)
                    cit_recalls.append(c_rec)
                    cit_f1s.append(f1)

                    if item["faith_val"] is not None:
                        faith_scores.append(item["faith_val"])
                    if item["raf_val"] is not None:
                        raf_scores.append(item["raf_val"])

                eval_ans = max(1, len(cit_f1s))
                rag_eval_summary = {
                    "evaluated_queries": len(gen_latencies),
                    "answerable_queries": len(cit_f1s),
                    "unanswerable_queries": eval_unans,
                    "error_count": error_count,
                    "citation_precision": round(_mean(cit_precisions), 4),
                    "citation_recall": round(_mean(cit_recalls), 4),
                    "attribution_f1": round(_mean(cit_f1s), 4),
                    "deflection_rate": round(deflections / eval_unans, 4) if eval_unans else None,
                    "false_abstention_rate": round(false_abstentions / eval_ans, 4),
                    "avg_faithfulness": round(_mean(faith_scores), 4),
                    "avg_raf_correctness": round(_mean(raf_scores), 4) if raf_scores else None,
                    "avg_e2e_latency_ms": round(_mean(gen_latencies), 2),
                }
    finally:
        async with session_factory() as cleanup_db:
            await cleanup_db.execute(delete(Document).where(Document.user_id == eval_owner_id))
            await cleanup_db.commit()
        await dispose_engine()
        print("Cleaned up temporary eval corpus from Postgres.", flush=True)

    report: dict[str, Any] = {
        "benchmark_id": out_path.stem,
        "dataset": "AmazonScience/GaRAGe",
        "evaluated_at": datetime.now(UTC).isoformat(),
        "total_dataset_questions": len(all_rows),
        "sample_count": len(ans_records),
        "unanswerable_count": len(unans_samples),
        "indexed_passages": len(chunk_specs),
        "top_k": top_k,
        "contextualized": contextualize,
        "embed_model": embed_provider.model_name,
        "embed_dimension": embed_provider.dimension(),
        "reranker_model": reranker.model_name,
        "llm_model": budget_llm.model_name if (contextualize or evaluate_generation) else None,
        "llm_calls": budget_llm.calls,
        "llm_prompt_tokens": budget_llm.prompt_tokens,
        "llm_completion_tokens": budget_llm.completion_tokens,
        "llm_cost_usd": round(budget_llm.conservative_cost_usd, 4),
        "embed_time_sec": round(embed_sec, 2),
        "modes": modes,
        "raw_modes": raw_modes if contextualize else None,
        "rag_metrics": rag_eval_summary,
        "slices_by_tag": slices_tag,
        "slices_by_complexity": slices_complexity,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Saved report to {out_path} (calls={budget_llm.calls}, "
        f"max_est_cost=${budget_llm.conservative_cost_usd:.4f})",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="GaRAGe retrieval & budgeted RAG benchmark.")
    parser.add_argument("--limit", type=int, default=300, help="Answerable questions")
    parser.add_argument("--unanswerable", type=int, default=0, help="Unanswerable deflection Qs")
    parser.add_argument(
        "--max-passages", type=int, default=0, help="Max passages per question (0=all)"
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-k cutoff")
    parser.add_argument("--batch-size", type=int, default=128, help="Embedding batch size")
    parser.add_argument(
        "--contextualize", action="store_true", help="Run LLM contextualization A/B"
    )
    parser.add_argument(
        "--evaluate-generation", action="store_true", help="Run E2E RAG + judges"
    )
    parser.add_argument(
        "--max-budget-usd", type=float, default=0.40, help="Hard USD spend cap"
    )
    parser.add_argument(
        "--max-concurrency", type=int, default=10, help="Contextualizer concurrency"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=backend_dir / "eval_results" / "garage_zero_cost.json",
        help="Output JSON report path",
    )
    args = parser.parse_args()
    asyncio.run(
        run_benchmark(
            limit=args.limit,
            unanswerable_limit=args.unanswerable,
            max_passages=args.max_passages,
            top_k=args.top_k,
            batch_size=args.batch_size,
            contextualize=args.contextualize,
            evaluate_generation=args.evaluate_generation,
            max_budget_usd=args.max_budget_usd,
            max_concurrency=args.max_concurrency,
            out_path=args.out,
        )
    )


if __name__ == "__main__":
    main()
