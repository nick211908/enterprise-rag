# AmazonScience/GaRAGe Zero-Cost Retrieval & Reranker Benchmark

- **Dataset:** `AmazonScience/GaRAGe` (`2,366` total questions, `35,351` total passages)
- **Evaluated Split:** `300` stratified answerable questions across `4,493` passages in live Docker PostgreSQL (`pgvector` + FTS)
- **Models:** `all-MiniLM-L6-v2` (`384d`, local CPU) + `cross-encoder/ms-marco-MiniLM-L-6-v2` (local CPU)
- **LLM Cost:** **`$0.00`** (under `$0.50` max budget)
- **Embedding Time (4,493 passages):** `152.3s`
- **Timestamp (UTC):** `2026-12-07T08:01:32.736889+00:00`
- **Raw Report:** [`garage_zero_cost.json`](./garage_zero_cost.json) (loaded live by Admin Dashboard `Eval Lab` via `GET /api/v1/admin/benchmarks`)

---

## Mode Comparison (`top_k = 5`)

| Mode | Hit@5 | Recall@5 | Answer Hit@5 | Answer Recall@5 | MRR | Answer MRR | NDCG@5 | Distractor Rate | Avg Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dense** | `99.0%` | `41.26%` | `91.33%` | `49.64%` | `0.9417` | `0.7067` | `0.8532` | `19.13%` | `98.87 ms` | `140.34 ms` |
| **sparse** | `4.67%` | `0.65%` | `3.00%` | `0.52%` | `0.0467` | `0.0300` | `0.0211` | `0.00%` | `4.69 ms` | `5.73 ms` |
| **hybrid** | `99.0%` | `41.28%` | `91.33%` | `49.74%` | `0.9417` | `0.7065` | `0.8537` | `19.07%` | `92.98 ms` | `124.18 ms` |
| **hybrid+rerank** | `99.0%` | **`42.29%`** | **`92.33%`** | **`51.30%`** | `0.9336` | **`0.7310`** | **`0.8610`** | **`17.80%`** | `967.06 ms` | `1474.49 ms` |

> **Key Findings:**
> - `hybrid+rerank` improved **Answer Recall@5** (`49.64% → 51.30%`), **Answer MRR** (`0.7067 → 0.7310`), **NDCG@5** (`0.8532 → 0.8610`), and lowered **Distractor Rate** (`19.13% → 17.80%`) at `$0.00` API cost, adding `~874 ms` CPU rerank latency over `hybrid`.
> - **Sparse (`websearch_to_tsquery`) Bottleneck Identified:** `sparse` hit only `4.67%` because Postgres `websearch_to_tsquery` connects all words in long natural-language questions with implicit `AND`, returning 0 chunks whenever even one question word is absent.

---

## Slice Breakdown (`hybrid+rerank`)

### By Domain Tag (`question_tag`)

| Domain | Samples | Hit@5 | Recall@5 | Answer Recall@5 | MRR | Distractor Rate | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `web` | 205 | 99.02% | 38.65% | 47.75% | 0.9508 | 14.44% | 890.56 ms |
| `sec` | 37 | 97.30% | 47.86% | 57.95% | 0.8964 | 27.03% | 1053.75 ms |
| `arxiv` | 23 | 100.0% | 49.02% | 65.07% | 0.9565 | 16.52% | 1085.54 ms |
| `enron` | 20 | 100.0% | 56.97% | 60.59% | 0.9167 | 26.00% | 1357.30 ms |
| `devops` | 15 | 100.0% | 48.44% | 49.91% | 0.7778 | 32.00% | 1096.66 ms |

### By Complexity (`question_complexity`)

| Complexity | Samples | Hit@5 | Recall@5 | Answer Recall@5 | MRR | Distractor Rate | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Multi-hop` | 104 | 99.04% | 46.13% | 52.18% | 0.9255 | 23.46% | 966.30 ms |
| `Post-processing heavy` | 79 | 97.47% | 43.43% | 49.64% | 0.9198 | 16.71% | 987.77 ms |
| `Set` | 40 | 100.0% | 35.72% | 51.22% | 0.9000 | 17.00% | 1009.94 ms |
| `Comparison` | 40 | 100.0% | 35.47% | 49.60% | 1.0000 | 10.50% | 1009.73 ms |
| `Simple w. condition` | 25 | 100.0% | 41.28% | 51.44% | 0.9800 | 11.20% | 795.47 ms |
| `Simple` | 7 | 100.0% | 50.00% | 62.62% | 1.0000 | 5.71% | 934.12 ms |
| `Aggregation` | 5 | 100.0% | 45.83% | 56.83% | 0.7333 | 32.00% | 875.14 ms |
