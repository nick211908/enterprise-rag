# Contextual RAG

End-to-end **Contextual Retrieval-Augmented Generation (RAG)** system built with **FastAPI**, **PostgreSQL** (`pgvector` + weighted GIN FTS + Okapi BM25 rescoring), **Clerk Authentication + RBAC**, **NVIDIA NIM / OpenAI-compatible inference**, and two standalone React/Vite frontends (**User Workspace** on `:5173` and **Admin Console & Eval Lab** on `:5174`).

See [decision.md](decision.md) for detailed Architecture Decision Records (`ADR-01` through `ADR-14`).

---

## Repository Structure

```text
rag-project/
├── backend/
│   ├── app/
│   │   ├── api/v1/          # Auth, ingest, documents, search, query, evaluate, admin routes
│   │   ├── core/            # Config (pydantic-settings), Clerk RS256 JWKS + RBAC, lifespan warmup
│   │   ├── db/              # SQLAlchemy async engine, ORM models, Alembic migrations (001-009)
│   │   ├── evaluation/      # Deterministic retrieval metrics + LLM-as-a-Judge evaluator
│   │   ├── generation/      # Grounded prompts, citation extraction, RAGGenerator + SSE streaming
│   │   ├── ingestion/       # Text extraction, RecursiveChunkingStrategy, DocumentContextualizer
│   │   ├── providers/       # Cached singleton factories (NVIDIA/OpenAI, Gemini, Ollama, MiniLM)
│   │   └── retrieval/       # DenseRetriever, SparseRetriever (BM25), HybridRetriever, Reranker
│   ├── eval_results/        # Saved GaRAGe benchmark reports served to the Admin Eval Lab
│   ├── scripts/             # eval_garage.py benchmark runner, set_admin.py
│   └── tests/               # 89 pytest unit & integration tests
├── frontend/                # User Workspace (Vite + React + Tailwind + Motion) on port 5173
├── admin-frontend/          # Admin Console (TTFT metrics, Eval Lab, corpus & global docs) on port 5174
├── infra/                   # Docker Compose (pgvector/pgvector:pg16, Redis, Ollama, services)
└── decision.md              # Architecture Decision Records (ADR-01 to ADR-13)
```

---

## System Architecture

```mermaid
flowchart TB
    subgraph Clients["Vite Frontends (Localhost)"]
        UF["User Workspace (:5173)"]
        AF["Admin Console & Eval Lab (:5174)"]
    end

    subgraph API["FastAPI Backend (:8000)"]
        AUTH["Clerk RS256 JWKS + RBAC (core/auth.py)"]
        ROUTES["API v1 (/auth, /ingest, /documents, /search, /query, /evaluate, /admin)"]
        LIFESPAN["Startup Warmup (DB, Embedder, LLM, Reranker)"]
    end

    subgraph Pipeline["RAG & Ingestion Services"]
        ING["IngestionService + RecursiveChunkingStrategy + DocumentContextualizer"]
        RET["HybridRetriever (Dense + Sparse BM25 + Weighted RRF)"]
        RERANK["CrossEncoderReranker (ms-marco-MiniLM-L-6-v2)"]
        GEN["RAGGenerator (Evidence Gate + Inline Citations + SSE)"]
        EVAL["RAGEvaluator & GaRAGe Harness"]
    end

    subgraph Providers["Singleton Provider Layer (factory.py)"]
        EMB["SentenceTransformerEmbeddingProvider (all-MiniLM-L6-v2, 384d)"]
        LLM["OpenAICompatibleLLMProvider (nvidia/nemotron-3.5-bolt-e4b)"]
    end

    subgraph Storage["Data Layer"]
        PG["PostgreSQL 16 + pgvector (:5433)"]
        RES["Saved Benchmarks (backend/eval_results/*.json)"]
    end

    UF -->|"/api proxy"| ROUTES
    AF -->|"/api proxy"| ROUTES
    ROUTES --> AUTH
    LIFESPAN --> EMB
    LIFESPAN --> LLM
    LIFESPAN --> RERANK
    LIFESPAN --> PG

    ROUTES --> ING
    ROUTES --> RET
    ROUTES --> GEN
    ROUTES --> EVAL

    ING --> LLM
    ING --> EMB
    ING --> PG

    RET --> EMB
    RET --> PG
    RET --> RERANK
    RERANK --> GEN
    GEN --> LLM
    GEN --> PG
    EVAL --> RET
    EVAL --> GEN
    EVAL --> LLM
    EVAL --> RES
```

---

## Data Flow Diagrams

### 1. Document Ingestion & Indexing Flow

```mermaid
flowchart LR
    UP["Uploaded File (PDF / DOCX / MD / TXT / HTML)"] --> EXT["Extract Raw Text"]
    EXT --> CHUNK["RecursiveChunkingStrategy (512 tok / 64 overlap)"]
    CHUNK --> CTX["DocumentContextualizer (optional LLM context prefix)"]
    CTX --> EMB["all-MiniLM-L6-v2 (384d vector)"]
    EMB --> INS["Postgres Batch Insert (documents, chunks, ingestion_jobs)"]
    INS --> FTS["GENERATED ALWAYS ts_content ('A' metadata + 'B' body, GIN index)"]
```

### 2. Query, Hybrid Retrieval & Grounded Streaming Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Frontend (:5173)
    participant API as FastAPI /api/v1/query
    participant Hybrid as HybridRetriever
    participant Dense as DenseRetriever (pgvector)
    participant Sparse as SparseRetriever (FTS + BM25)
    participant Rerank as CrossEncoderReranker
    participant Gen as RAGGenerator
    participant LLM as NVIDIA NIM (nemotron-3.5-bolt-e4b)
    participant DB as Postgres QueryLog

    User->>UI: Submit question
    UI->>API: POST /api/v1/query (Bearer JWT)
    API->>Hybrid: retrieve(query, top_k=20, owner_id)
    Hybrid->>Dense: embed_query + cosine distance (vector_dims guard)
    Dense-->>Hybrid: top_k dense candidates
    Hybrid->>Sparse: extract_query_terms + OR to_tsquery + strict AND bonus + BM25 rescore
    Sparse-->>Hybrid: top_k sparse candidates
    Hybrid-->>API: reciprocal_rank_fusion (weights: dense=1.0, sparse=0.6, k=60)

    alt No candidates retrieved
        API-->>UI: Short-circuit NO_CONTEXT_ANSWER (0 LLM calls)
    else Candidates found
        API->>Rerank: rerank(query, candidates, top_n=5)
        Rerank-->>Gen: top-5 Reranked RetrievalResults
        Gen->>LLM: stream_with_usage(GROUNDED_SYSTEM_PROMPT + numbered excerpts)
        LLM-->>Gen: Token stream + final TokenUsage
        Gen-->>UI: SSE events (citations, tokens, done + cited_indices)
    end
    API->>DB: Log latency_ms, ttft_ms, token usage, cited_count
```

---

## Class & Database Schemas

### Backend Class Architecture

```mermaid
classDiagram
    class LLMProvider {
        <<abstract>>
        +model_name: str
        +generate(messages, stream, temperature, max_tokens)
        +health_check() bool
    }
    class OpenAICompatibleLLMProvider {
        +stream_with_usage(messages, temperature, max_tokens)
    }
    class OllamaLLMProvider

    class EmbeddingProvider {
        <<abstract>>
        +embed(texts) EmbeddingResult
        +dimension() int
    }
    class SentenceTransformerEmbeddingProvider {
        +embed_query(query) list~float~
    }
    class OpenAICompatibleEmbeddingProvider
    class GeminiEmbeddingProvider
    class OllamaEmbeddingProvider

    class BaseRetriever {
        <<abstract>>
        +retrieve(query, top_k, document_id, owner_id) list~RetrievalResult~
    }
    class DenseRetriever
    class SparseRetriever {
        +rescore_bm25: bool
    }
    class HybridRetriever {
        +rrf_k: int
        +dense_weight: float
        +sparse_weight: float
    }
    class CrossEncoderReranker {
        +warmup()
        +rerank(query, candidates, top_n) list~RetrievalResult~
    }

    class ChunkingStrategy {
        <<abstract>>
        +split_text(text) list~str~
    }
    class RecursiveChunkingStrategy {
        +count_tokens(text) int
    }
    class DocumentContextualizer {
        +contextualize_chunk(doc_text, chunk) str
        +contextualize_all(doc_text, chunks) list~str~
    }
    class RAGGenerator {
        +retrieve_context(...)
        +generate_answer(...) QueryResult
        +stream_from_context(...)
    }
    class RAGEvaluator {
        +evaluate(samples, mode, rerank, evaluate_generation) EvalReport
        +compare_modes(...)
    }

    LLMProvider <|-- OpenAICompatibleLLMProvider
    LLMProvider <|-- OllamaLLMProvider
    EmbeddingProvider <|-- SentenceTransformerEmbeddingProvider
    EmbeddingProvider <|-- OpenAICompatibleEmbeddingProvider
    EmbeddingProvider <|-- GeminiEmbeddingProvider
    EmbeddingProvider <|-- OllamaEmbeddingProvider

    BaseRetriever <|-- DenseRetriever
    BaseRetriever <|-- SparseRetriever
    BaseRetriever <|-- HybridRetriever
    HybridRetriever o-- DenseRetriever
    HybridRetriever o-- SparseRetriever
    DenseRetriever --> EmbeddingProvider
    RAGGenerator --> BaseRetriever
    RAGGenerator --> CrossEncoderReranker
    RAGGenerator --> LLMProvider
    DocumentContextualizer --> LLMProvider
    ChunkingStrategy <|-- RecursiveChunkingStrategy
    RAGEvaluator --> RAGGenerator
```

### PostgreSQL Schema (`rag_postgres`)

```mermaid
erDiagram
    USERS ||--o{ DOCUMENTS : owns
    DOCUMENTS ||--o{ CHUNKS : contains
    DOCUMENTS ||--o{ INGESTION_JOBS : tracks
    USERS ||--o{ QUERY_LOGS : issues

    USERS {
        uuid id PK
        text clerk_id UK
        text email
        text password_hash
        text role
        boolean banned
    }
    DOCUMENTS {
        uuid id PK
        uuid user_id FK
        boolean is_global
        text name
        text file_type
        text status
    }
    CHUNKS {
        uuid id PK
        uuid document_id FK
        text content
        text contextualized_text
        int chunk_index
        jsonb metadata
        tsvector ts_content "GENERATED ('A' header + 'B' body)"
        vector embedding "unconstrained pgvector"
    }
    INGESTION_JOBS {
        uuid id PK
        uuid document_id FK
        text status
        text error
    }
    QUERY_LOGS {
        uuid id PK
        uuid user_id FK
        text endpoint
        text mode
        boolean reranked
        boolean streamed
        int retrieved_count
        int cited_count
        boolean no_context
        int total_tokens
        float ttft_ms
        float latency_ms
    }
```

---

## Latest Benchmarks (`AmazonScience/GaRAGe`)

All benchmark runs live in [backend/eval_results/](backend/eval_results) and are automatically rendered in the Admin Console Eval Lab (`GET /api/v1/admin/benchmarks`).

### 1. Full Dataset Benchmark (`2,006` Queries / `29,972` Passages)

Run with [garage_nvidia_full_eval.json](backend/eval_results/garage_nvidia_full_eval.json) (`1,901` answerable + `105` unanswerable GaRAGe questions, all `29,972` passages, `nvidia/nemotron-3.5-bolt-e4b`, `all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`, `top_k=5`, `0` errors across `5,808` LLM calls):

| Retrieval Mode (Baseline Pre-Sparse-V2) | Hit@5 | Recall@5 | MRR | NDCG@5 | Answer Hit@5 | Answer Recall@5 | Answer MRR | Avg / P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | `94.48%` | `32.21%` | `0.8347` | `0.7067` | `83.38%` | `39.93%` | `0.6247` | `296.2 / 258.0 ms` |
| `sparse` *(old strict AND)* | `5.73%` | `0.81%` | `0.0547` | `0.0240` | `4.05%` | `1.10%` | `0.0377` | `3.6 / 4.4 ms` |
| `hybrid` | `94.58%` | `32.20%` | `0.8348` | `0.7063` | `83.43%` | `39.94%` | `0.6245` | `224.5 / 249.7 ms` |
| `hybrid+rerank` | **`96.32%`** | **`33.81%`** | **`0.8511`** | **`0.7261`** | **`86.27%`** | **`44.26%`** | **`0.6721`** | `887.1 / 1292.8 ms` |

**Domain & Complexity Slices (`hybrid+rerank`, Full Dataset):**
- **Domains (`Hit@5 / Answer Recall@5`):** `web` (`n=1,296`: `97.69% / 41.94%`), `sec` (`n=235`: `90.21% / 41.92%`), `arxiv` (`n=145`: `94.48% / 59.00%`), `enron` (`n=127`: `95.28% / 60.39%`), `devops` (`n=98`: `96.94% / 37.76%`).
- **Complexity (`Hit@5 / MRR`):** `Multi-hop` (`n=575`: `97.22% / 0.8559`), `Post-processing heavy` (`n=569`: `95.08% / 0.8363`), `Comparison` (`n=270`: `97.78% / 0.8901`), `Set` (`n=231`: `96.97% / 0.8404`), `Simple w. condition` (`n=166`: `95.18% / 0.8475`), `Simple` (`n=46`: `97.83% / 0.8714`), `Aggregation` (`n=44`: `90.91% / 0.7879`).

---

### 2. Sparse Retrieval Upgrade (`$0.00` A/B on `300` Queries / `4,493` Passages)

Upgraded Postgres FTS + BM25 in `ADR-11` (`008_weighted_fts_ts_content.py`, `sparse.py`, `hybrid.py`) and measured on the exact same `300`-query sample:

| `sparse` Mode Metric | Before ([garage_zero_cost.json](backend/eval_results/garage_zero_cost.json)) | After ([garage_sparse_v2_benchmark.json](backend/eval_results/garage_sparse_v2_benchmark.json)) | Delta |
| :--- | :---: | :---: | :---: |
| **Hit@5** | `4.67%` | **`97.67%`** | **`+93.00%`** |
| **Recall@5** | `0.65%` | **`38.22%`** | **`+37.57%`** |
| **MRR** | `0.0467` | **`0.9049`** | **`+0.8582`** |
| **NDCG@5** | `0.0211` | **`0.7924`** | **`+0.7713`** |
| **Answer Hit@5 / Recall@5** | `3.00% / 0.52%` | **`85.00% / 44.32%`** | `+82.00% / +43.80%` |
| **Avg / P95 Latency** | `4.69 / 5.73 ms` | `56.21 / 118.62 ms` | `+51.52 ms` |

- `hybrid+rerank` on the same 300 queries improved MRR (`0.9336 -> 0.9353`) and Answer MRR (`0.7310 -> 0.7327`) while dropping avg latency from `967.06 ms` to `828.10 ms`.

---

### 3. End-to-End Generation & Deflection Progression (`nvidia/nemotron-3.5-bolt-e4b`)

| Benchmark Report | Scope | Attribution F1 | Deflection Rate | False Abstain | Avg Faithfulness | Avg RAF Correctness | Avg E2E Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [garage_nvidia_full_eval.json](backend/eval_results/garage_nvidia_full_eval.json) | `1,901` ans + `105` unans (`29,972` passages, prompt v2) | `74.16%` | `67.62%` | `13.36%` | `96.12%` | `77.47%` | `3,193.98 ms` |
| [garage_deflection_v3_eval.json](backend/eval_results/garage_deflection_v3_eval.json) | `100` ans + `105` unans (`3,055` passages, sparse v2 + prompt v3) | **`75.22%`** | **`77.14%`** | **`9.00%`** | **`96.70%`** | **`79.85%`** | **`2,236.59 ms`** |
| [garage_nvidia_ctx_smoke.json](backend/eval_results/garage_nvidia_ctx_smoke.json) | `20` ans + `5` unans (`150` contextualized passages) | `82.62%` | `100.00%` | `20.00%` | `92.50%` | `83.75%` | `4,103.22 ms` |

---

## Key Architecture & Latency Highlights

- **Local Postgres + Conditional TLS (`ADR-01`)**: `pgvector/pgvector:pg16` in Docker on `localhost:5433` reduces SQL roundtrips from `250–950 ms` WAN latency down to `~1–3 ms`, while `requires_ssl()` preserves TLS for remote RDS/Neon.
- **Warm Singletons & Startup Preloading (`ADR-02`, `ADR-08`)**: Config-keyed `@lru_cache` factories (`factory.py`), thread-safe `_MODEL_CACHE` / `_RERANKER_CACHE`, and FastAPI `lifespan.py` pre-warming drop per-query embedding from `~1,745 ms` (or `5.5 s` remote 4096d API) down to `~20 ms`.
- **Weighted FTS + BM25 (`ADR-11`)**: `008_weighted_fts_ts_content.py` indexes metadata headers (`'A'`) + body (`'B'`), `extract_query_terms()` removes question framing words, `SparseRetriever` runs GIN-indexed `OR` expansion with strict `AND` bonus + Okapi BM25 rescoring, and `HybridRetriever` blends via `hybrid_dense_weight=1.0` / `hybrid_sparse_weight=0.6`.
- **Evidence-Gated Prompting & Judge Safety (`ADR-10`, `ADR-12`)**: Rejects topic-overlap distractors cleanly without padding refusals (`77.14%` deflection, `9.00%` false abstain) and recovers valid numeric judge scores if `max_tokens` truncates JSON.
- **TTFT & Token Telemetry**: `OpenAICompatibleLLMProvider.stream_with_usage()` captures streaming token usage and `ttft_ms` (`007_add_ttft_to_query_logs.py`) for the Admin Dashboard.

---

## Quick Start

### 1. Infrastructure (Docker Postgres + Redis)
```powershell
cd infra
docker compose up -d postgres redis
```

### 2. Clerk Setup
1. Create a Clerk application at https://dashboard.clerk.com.
2. Add your Publishable Key to both `frontend/.env.local` and `admin-frontend/.env.local`:
   ```env
   VITE_CLERK_PUBLISHABLE_KEY=pk_test_...
   ```
3. Add your Clerk keys to `backend/.env` (optional `ADMIN_EMAILS` for automatic admin access):
   ```env
   CLERK_PUBLISHABLE_KEY=pk_test_...
   CLERK_SECRET_KEY=sk_test_...
   ADMIN_EMAILS=["you@example.com"]
   ```

### 3. Backend (`:8000`)
Always activate the backend virtual environment first:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

Run linter & test suite (`89` tests):
```powershell
cd backend
.\.venv\Scripts\Activate.ps1
ruff check app tests scripts/eval_garage.py scripts/set_admin.py
pytest -q
```

Run GaRAGe benchmarks:
```powershell
cd backend
.\.venv\Scripts\Activate.ps1
# $0.00 retrieval benchmark (300 queries)
python scripts/eval_garage.py --limit 300 --top-k 5 --batch-size 256 --out eval_results/garage_sparse_v2_benchmark.json

# Full E2E + Judge benchmark (uncapped free-tier / NVIDIA NIM)
python scripts/eval_garage.py --limit 100 --unanswerable 105 --max-passages 0 --batch-size 256 --evaluate-generation --max-concurrency 25 --max-budget-usd 0
```

### 4. Frontends (`:5173` & `:5174`)
```powershell
cd frontend
npm install
npm run dev
```
```powershell
cd admin-frontend
npm install
npm run dev
```
*(Both Vite dev servers proxy `/api` to `http://127.0.0.1:8000`.)*

### 5. Promote an Admin User
```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python scripts/set_admin.py <user-email>
```
