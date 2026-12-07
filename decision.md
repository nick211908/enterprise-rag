# Architecture Decision Records (`decision.md`)

This file records the core architectural and engineering decisions for the **Contextual RAG** project, the evidence behind them, and the trade-offs / implementation impacts.

---

## ADR-01: Switch Primary Vector & Metadata Database from Remote Neon Postgres (`us-east-2`) to Local PostgreSQL

- **Status:** Implemented (Docker `pgvector/pgvector:pg16` on `localhost:5433`)
- **Context & Observed Evidence:**
  - Initially, the RAG corpus (`documents`, `chunks`, `ingestion_jobs`, `query_logs`) ran on serverless Neon Postgres in `us-east-2`.
  - Direct SQL timing logs against the live Neon instance showed **248–958 ms per SQL roundtrip** (`SELECT count(*)`, dense pgvector query, sparse FTS query, and `QueryLog` insert).
  - Because each RAG request performs multiple sequential DB operations, remote WAN roundtrips alone added **~1.5–3+ seconds** to every request.
- **Decision:**
  - Run PostgreSQL 16 + `pgvector` locally via Docker Compose (`infra/docker-compose.yml`, image `pgvector/pgvector:pg16`, host port `5433:5432` to avoid conflicting with any native PG install on `5432`, backed by named WSL2 volume `postgres_data` instead of a Windows NTFS bind mount).
  - Use conditional TLS (`requires_ssl()` in `backend/app/db/engine.py` and `backend/app/db/migrations/env.py`) so local/Docker connections run without SSL while remote RDS/Neon URLs retain `ssl=require`.
- **Why:**
  - Reduces SQL roundtrip time from **250–950 ms** down to **~1–3 ms** locally, avoids Windows `pgvector` C++/DLL compilation, and preserves 1-to-1 deployment parity for AWS EC2 / AWS RDS.

---

## ADR-02: Local CPU Embeddings (`all-MiniLM-L6-v2`, 384d) Over Remote API Embeddings (`nvidia/nemotron-3.5-embed-8b`, 4096d)

- **Status:** Adopted & Active (`EMBED_PROVIDER=sentence-transformer`)
- **Context & Observed Evidence:**
  - Calling `nvidia/nemotron-3.5-embed-8b` (4096 dimensions) over HTTP added ~5.5s per query and produced large 4096-float vector payloads per chunk.
  - Uncached instantiation of `SentenceTransformer('all-MiniLM-L6-v2')` per request previously still cost **1,744.6 ms** per query (and **~17–27 s** on cold import/load).
- **Decision:**
  - Use `SentenceTransformerEmbeddingProvider` (`all-MiniLM-L6-v2`, **384d**) as the active embedding provider, kept warm in memory via the singleton + warmup architecture detailed in **ADR-08**.
- **Measured Result:**
  - Warm singleton embedding drops to **16.6–22.4 ms** per query (down from **1,744.6 ms** uncached CPU / **~5,500 ms** remote NIM).

---

## ADR-03: Unconstrained `vector` Column in Postgres + Dimension Alignment

- **Status:** Implemented (`003_update_fts_and_vector_dim.py`, `backend/app/db/models.py`)
- **Decision:**
  - Define `chunks.embedding` as unconstrained `vector` (`Vector()`) rather than fixed `vector(4096)` or `vector(384)`.
- **Why:**
  - Supports swapping embedding models across 384d, 768d, and 4096d without rewriting table DDL.
- **Constraint / Safeguard:**
  - `pgvector` fails if a 384d query compares against a stored 4096d row (`different vector dimensions 4096 and 384`). Existing mismatched chunks must be truncated/re-embedded on model switches, and `DenseRetriever` should filter by `vector_dims(Chunk.embedding) == len(query_vec)` as a runtime guard.

---

## ADR-04: Postgres Generated `tsvector` (`Computed(..., persisted=True)`)

- **Status:** Implemented & Upgraded in **ADR-11** (`backend/app/db/models.py`, `008_weighted_fts_ts_content.py`)
- **Decision:**
  - Initially mapped `Chunk.ts_content` using SQLAlchemy `Computed("to_tsvector('english', coalesce(contextualized_text, content, ''))", persisted=True)`, later upgraded in `008_weighted_fts_ts_content.py` to weight metadata headers (`'A'`) higher than chunk body (`'B'`).
- **Why:**
  - Keeps Postgres's `GENERATED ALWAYS` FTS index automatically in sync on inserts/updates while preventing SQLAlchemy bulk `INSERT` statements from sending `NULL` into a generated column.

---

## ADR-05: Hybrid Retrieval (pgvector + Postgres FTS + RRF) & Cross-Encoder Reranking

- **Status:** Implemented & Tuned (`backend/app/retrieval/`, **ADR-11**)
- **Decision:**
  - Combine semantic similarity (`DenseRetriever`) and weighted keyword + BM25 search (`SparseRetriever`) via weighted Reciprocal Rank Fusion (`rrf_k=60`, `hybrid_dense_weight=1.0`, `hybrid_sparse_weight=0.6`), followed by `CrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Latency Tuning Applied:**
  - Column projection via `load_only(...)` in both `DenseRetriever` and `SparseRetriever` skips downloading `Chunk.embedding` and `Chunk.ts_content` payloads; `CrossEncoderReranker` skips cross-encoder inference when `len(candidates) <= final_k`.

---

## ADR-06: OpenAI-Compatible Streaming LLM (`nvidia/nemotron-3.5-bolt-e4b`)

- **Status:** Implemented (`backend/app/providers/openai_compatible.py`)
- **Decision:**
  - Use an OpenAI-compatible client cached as a singleton in `factory.py` (preserving HTTP keep-alive connections across requests), with explicit guards for trailing SSE chunks that have empty `choices` (`if not chunk.choices: continue`).
- **Why:**
  - Allows zero-code switching between NVIDIA NIM, Groq, OpenAI, DeepSeek, or local Ollama via `.env`.

---

## ADR-07: Offline Local JWT RBAC (Superseded by Clerk in **ADR-14**) & Split Vite Frontends

- **Status:** Superseded by **ADR-14** (local `scrypt` + HS256 JWT retained only as fallback / unit-test boundary)
- **Context:**
  - Moving from remote Neon to local PostgreSQL while planning a future migration to **Clerk** made keeping `@neon/auth` / `NEON_AUTH_JWKS_URL` / `neon_auth."user"` undesirable.
  - At the same time, user document isolation (`user_id`, `is_global`) and `require_admin` RBAC needed to keep working completely offline.
- **Decision:**
  - Removed `@neon/auth` from `frontend/` and `admin-frontend/`, deleted `frontend/.env.local` and `admin-frontend/.env.local`, and removed `NEON_AUTH_*` / `PyJWKClient` JWKS verification from `backend/`.
  - Added a local `users` table (`006_add_local_users.py`) using stdlib `hashlib.scrypt` password hashing, `POST /api/v1/auth/signup` + `POST /api/v1/auth/login`, locally signed HS256 JWTs (`PyJWT` with `AUTH_SECRET_KEY`), TTL-cached `lookup_user_role` (60s), and `scripts/set_admin.py` targeting `users`.
  - Kept the `AuthenticatedUser` / `get_current_user` / `require_admin` boundary intact in `deps.py` so swapping to Clerk later only requires replacing token verification and user claim mapping.
- **Why:**
  - Zero external auth network latency or Neon dependency during local development, while preserving multi-user isolation and admin RBAC end-to-end.

---

## ADR-08: Cold Loading vs. Warm Loading (Singleton Factories, Model Weight Caching & Startup Warmup)

- **Status:** Implemented (`backend/app/providers/factory.py`, `backend/app/providers/sentence_transformer.py`, `backend/app/retrieval/reranker.py`, `backend/app/core/lifespan.py`)
- **Context & Problem:**
  - Before caching, `get_embedding_provider()` and `get_llm_provider()` instantiated brand-new provider objects on every HTTP request (`Singletons: False False True`).
  - As a result, every `/api/v1/query` paid two avoidable cold-loading costs:
    1. **Embedding model reload:** Re-instantiating `SentenceTransformerEmbeddingProvider` (`_model_instance = None`) forced PyTorch/HuggingFace to reload `all-MiniLM-L6-v2` weights from disk on **every query** (**1,744.6 ms** even after initial import; **16,956–27,598.6 ms** on first cold import+load).
    2. **LLM client teardown:** Re-creating `OpenAICompatibleLLMProvider` created a fresh `AsyncOpenAI` client per request, losing HTTP keep-alive connections and forcing a new TCP/TLS handshake to `integrate.api.nvidia.com`.
  - Additionally, `CrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) was lazy-loaded only when the first retrieval query ran, penalizing the first user request.
- **How Cold Loading vs. Warm Loading Is Implemented:**
  1. **Config-Keyed Singleton Factories (`backend/app/providers/factory.py`):**
     - `get_llm_provider()` and `get_embedding_provider()` delegate to `@lru_cache(maxsize=8)` builders (`_cached_openai_llm`, `_cached_ollama_llm`, `_cached_openai_embed`, `_cached_gemini_embed`, `_cached_sentence_transformer`, `_cached_ollama_embed`) keyed by resolved config values (`base_url`, `api_key`, `model`, `dimension`, `timeout`).
     - Under normal runtime, repeated calls return the exact same cached singleton (`Singletons: True True True`), keeping both local ML weights and `AsyncOpenAI`'s connection pool warm.
     - Keying by resolved config (rather than caching `get_*_provider()` with zero args) ensures unit tests that patch `get_settings()` dynamically still get the right provider class without manual `.cache_clear()`.
  2. **Thread-Safe Module-Level Model Caches (`sentence_transformer.py` & `reranker.py`):**
     - `SentenceTransformerEmbeddingProvider._load_model()` checks `self._model_instance` first (preserving mock injection in unit tests) and otherwise acquires `_MODEL_LOCK = threading.Lock()` to populate/reuse `_MODEL_CACHE[model_name]`.
     - `CrossEncoderReranker._load_model()` follows the same pattern with `_RERANKER_LOCK = threading.Lock()` and `_RERANKER_CACHE[model_name]`, and exposes `async def warmup()` (`await asyncio.to_thread(self._load_model)`).
     - `get_reranker()` in `backend/app/api/v1/search.py` caches the `CrossEncoderReranker` instance as a singleton.
     - Model loading and CPU inference always run inside `asyncio.to_thread(...)` so FastAPI's async event loop stays unblocked.
  3. **FastAPI Startup Pre-Warming (`backend/app/core/lifespan.py`):**
     - On application boot, `lifespan()` executes in order before serving requests:
       1. Pings Postgres (`SELECT 1`) to establish and warm the async DB connection pool.
       2. Runs `await embed_provider.health_check()`, which invokes `embed(["health check"])` and eagerly populates `_MODEL_CACHE` during startup (paying the cold load once at boot instead of on User Query #1).
       3. Runs `await llm_provider.health_check()` to validate credentials and warm the `AsyncOpenAI` client.
       4. Runs `await CrossEncoderReranker().warmup()` to eagerly populate `_RERANKER_CACHE` off the event loop (`reranker_ready`).
- **Why This Design & Measured Impact:**
  - **Moves cold cost to startup:** The one-time **~17–27 s** PyTorch/Transformers cold load happens during `uvicorn` boot instead of stalling the first user request.
  - **Turns per-request embedding into ~20 ms:** Measured in `.venv` after caching: `Request 2` = **22.4 ms**, `Request 3` = **20.1 ms** (down from **1,744.6 ms** per uncached request).
  - **Safe concurrency:** Double-checked `_MODEL_LOCK` / `_RERANKER_LOCK` prevents duplicate memory loads if concurrent requests arrive during an uncached init.
- **Trade-offs & Operational Notes:**
  - **Higher baseline RAM & slower server restart:** Preloading both `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` keeps both models resident in process memory and adds startup time on each `uvicorn --reload` restart.
  - **Per-process scope:** Each OS worker process (`--workers N`) maintains its own warm `_MODEL_CACHE` and `_RERANKER_CACHE` in memory.

---

## ADR-09: `AmazonScience/GaRAGe` Evaluation Harness & Admin Benchmark Telemetry

- **Status:** Implemented (`backend/scripts/eval_garage.py`, `backend/eval_results/`, `admin-frontend/src/components/AdminWorkspace.tsx`)
- **Context:**
  - Evaluating retrieval quality (`Hit@5`, `Recall@5`, `MRR`, `NDCG@5`, `Answer Recall@5`, `Distractor Rate`) alongside end-to-end generation (`Attribution F1`, `Deflection Rate`, `False Abstention Rate`, `Faithfulness`, `RAF Correctness`) required a reproducible multi-domain (`web`, `sec`, `arxiv`, `enron`, `devops`) and multi-complexity benchmark without risking runaway LLM API spend or multi-hour sequential runs.
- **Decision:**
  - Built `backend/scripts/eval_garage.py` supporting `$0.00` retrieval-only benchmarks, contextualization A/B runs (`--contextualize`), and concurrent E2E RAG + LLM-judge runs (`--evaluate-generation`).
  - Added `BudgetedLLMProxy` (`--max-budget-usd`, with `0` disabling the hard cap for free-tier NVIDIA NIM while still logging prompt/completion token counts and worst-case cost estimates, plus 5-attempt exponential backoff retries).
  - Eliminated redundant full-dataset CPU reranking by caching `hybrid+rerank` retrieval outputs from the retrieval pass for answerable queries, parallelized contextualization and E2E generation/judge calls with `asyncio.Semaphore`, and surfaced saved JSON reports via `GET /api/v1/admin/benchmarks`.
- **Measured Full-Dataset Baseline (`garage_nvidia_full_eval.json`, `1,901` answerable + `105` unanswerable queries / `29,972` passages, `nvidia/nemotron-3.5-bolt-e4b`, `0` errors across `5,808` LLM calls):**
  - `hybrid+rerank` achieved **Hit@5 `96.32%`**, **MRR `0.8511`**, **Answer Hit@5 `86.27%`**, and **Answer Recall@5 `44.26%`**.
  - E2E RAG achieved **Faithfulness `96.12%`**, **RAF Correctness `77.47%`**, **Attribution F1 `74.16%`**, **Deflection Rate `67.62%`**, and **False Abstention Rate `13.36%`**.

---

## ADR-10: Reasoning-Model Token Headroom & Truncated Judge JSON Recovery

- **Status:** Implemented (`backend/app/evaluation/metrics.py`, `backend/scripts/eval_garage.py`, `backend/tests/test_evaluation.py`)
- **Context & Observed Evidence:**
  - On `deepseek-flash`, internal `reasoning_tokens` count toward `max_tokens`. In `eval_garage.py`, an earlier `max_tokens=384` cap caused 15 of 20 answerable queries to hit `finish_reason="length"` inside reasoning and emit empty strings (`""`), spiking `false_abstention_rate` to `75%` and skipping judge calls.
  - Separately, `_run_judge(..., max_tokens=256)` occasionally truncated valid JSON mid-`"reason"` before the closing `}`, causing `_parse_judge_json` to return `0.0`.
- **Decision:**
  - Raised `eval_garage.py` generation `max_tokens` to `1536` and `_run_judge` `max_tokens` to `1024`, shortened judge prompt `"reason"` constraints (`<= 25 words`), and added regex fallback parsing (`_SCORE_FALLBACK_RE`, `_REASON_FALLBACK_RE`) in `_parse_judge_json` (covered by `test_judges_recover_score_from_truncated_json`).
- **Measured Impact (`garage_contextual_eval.json` -> `garage_prompt_v2_eval.json` on 25 GaRAGe Qs):**
  - `Avg Faithfulness`: **`50.0%` -> `94.75%`**; `Avg RAF Correctness`: **`29.50%` -> `59.15%`**; `Attribution F1`: **`73.04%` -> `84.47%`**; `False Abstention Rate`: **`25.0%` -> `15.0%`**.

---

## ADR-11: Weighted Postgres FTS (`setweight`), `OR` Query Expansion, Okapi BM25 Rescoring & Tuned Hybrid RRF

- **Status:** Implemented (`008_weighted_fts_ts_content.py`, `backend/app/db/models.py`, `backend/app/retrieval/sparse.py`, `backend/app/retrieval/hybrid.py`, `backend/app/core/config.py`)
- **Context & Observed Evidence:**
  - In both the 300-Q baseline (`garage_zero_cost.json`: **`4.67%` Hit@5**) and the 2,006-Q full benchmark (`garage_nvidia_full_eval.json`: **`5.73%` Hit@5**), `SparseRetriever` returned `0` hits on most natural-language queries because `websearch_to_tsquery` `AND`-joins every non-stopword, and Postgres FTS lacks corpus-wide IDF and length normalization.
- **Decision:**
  - **Weighted Generated FTS (`008_weighted_fts_ts_content.py`):** Updated `Chunk.ts_content` to store `setweight(to_tsvector('english', filename/section/title/source), 'A') || setweight(to_tsvector('english', coalesce(contextualized_text, content, '')), 'B')` with GIN index `chunks_fts_idx`, keeping 100% compatibility with standard `pgvector/pgvector:pg16` (and Neon) without requiring external extensions.
  - **Query Framing Cleanup (`extract_query_terms`):** Strips English stopwords and generic question-framing words (`impact`, `implications`, `differences`, etc.) while retaining alphanumeric keywords/entities (with safe fallback).
  - **Two-Tier GIN SQL + Okapi BM25 Rescoring (`SparseRetriever`):** Queries Postgres using GIN-indexed `' | '` `OR` `to_tsquery` ranked by length-normalized `ts_rank_cd(..., 32)` plus a `+0.5` `strict_bonus` when `websearch_to_tsquery` matches strictly, then rescores up to `min(400, max(top_k * 4, 80))` candidates with Okapi BM25 (`k1=1.5`, `b=0.75`, candidate-pool IDF, 2x header weighting, term-coverage factor) blended `0.70 / 0.30` with normalized SQL rank.
  - **Tuned Hybrid RRF Weights:** Added `hybrid_dense_weight=1.0` and `hybrid_sparse_weight=0.6` defaults in `Settings` and `HybridRetriever`.
- **Measured Result (`$0.00` GaRAGe 300-Q A/B: `garage_zero_cost.json` -> `garage_sparse_v2_benchmark.json`):**
  - `sparse` **Hit@5:** **`4.67%` -> `97.67%`** (`+93.00%`)
  - `sparse` **Recall@5:** **`0.65%` -> `38.22%`** (`+37.57%`)
  - `sparse` **MRR / NDCG@5:** **`0.0467 / 0.0211` -> `0.9049 / 0.7924`**
  - `sparse` **Answer Hit@5 / Answer Recall@5:** **`3.00% / 0.52%` -> `85.00% / 44.32%`**
  - `hybrid+rerank` **MRR:** **`0.9336` -> `0.9353`**; avg latency **`967.06 ms` -> `828.10 ms`**

---

## ADR-12: Grounded Evidence Gate & Deflection Prompting Against Topic-Overlap Distractors

- **Status:** Implemented (`backend/app/generation/prompts.py`)
- **Context & Observed Evidence:**
  - On the full GaRAGe benchmark (`garage_nvidia_full_eval.json`), `Deflection Rate` over `105` unanswerable queries was `67.62%` (~34 failures): inspecting failed outputs showed `nvidia/nemotron-3.5-bolt-e4b` either assembled tangential entity-overlap sentences into pseudo-answers or wrote non-standard refusals (`"do not specify"`) padded with unrelated background.
  - A/B prompt testing across `105` unanswerable + `50` answerable queries revealed a recency-bias pitfall: placing an aggressive deflection instruction at the end of `user_content` raised `False Abstention Rate` to `26%–28%`.
- **Decision:**
  - Updated `GROUNDED_SYSTEM_PROMPT` with an explicit entity/topic-overlap gate (`Rule 1`) and strict refusal-only output (`"The provided documents do not contain enough information to answer this question."`) without tangential padding when the core question is unanswered (`Rule 3`), while preserving cited partial answers when part of the question is concretely supported and keeping `build_rag_messages`'s user tail concise.
- **Measured Result (Real E2E Pipeline — `garage_nvidia_full_eval.json` -> `garage_deflection_v3_eval.json`, `100` answerable + `105` unanswerable Qs, `0` errors):**
  - **Deflection Rate:** **`67.62%` -> `77.14%`** (`+9.52%`; `83.8%` on isolated unanswerable oracle test)
  - **False Abstention Rate:** **`13.36%` -> `9.00%`** (`-4.36%`)
  - **Citation Precision:** **`71.93%` -> `81.68%`** (`Attribution F1` `74.16% -> 75.22%`)
  - **Avg Faithfulness / RAF Correctness:** **`96.12% / 77.47%` -> `96.70% / 79.85%`**

---

## ADR-13: Selective Contextualization Policy (`DocumentContextualizer`)

- **Status:** Active for Document Ingestion; Disabled on Self-Contained GaRAGe Full Eval
- **Context & Observed Evidence:**
  - `DocumentContextualizer` prepends LLM-situating document context before embedding split PDF/DOCX/MD chunks during ingestion.
  - However, on a 25-Q / 150-passage NVIDIA A/B smoke benchmark (`garage_nvidia_ctx_smoke.json`), GaRAGe passages are already standalone extracted web/SEC/arXiv snippets: contextualizing added `20+ s` per 150 chunks while slightly lowering `hybrid+rerank` MRR (`1.000 -> 0.900`) and Recall@5 (`88.58% -> 86.08%`), even as E2E correctness reached `83.75%`.
- **Decision:**
  - Keep contextualization enabled in the document ingestion pipeline (where sub-chunks lose document/section context) while running the full `29,972`-passage GaRAGe benchmark (`garage_nvidia_full_eval.json`) raw (`--contextualize` optional flag reserved for targeted A/B checks).

---

## ADR-14: Clerk Authentication (`@clerk/clerk-react`, RS256 JWKS & Postgres User Sync)

- **Status:** Implemented (`backend/app/core/auth.py`, `backend/app/api/deps.py`, `009_add_clerk_id_to_users.py`, `frontend/`, `admin-frontend/`)
- **Context:**
  - **ADR-07** explicitly left local HS256 JWT auth as a temporary offline layer until migrating to Clerk (`@clerk/clerk-react`), while preserving PostgreSQL UUID ownership columns (`documents.user_id`, `query_logs.user_id`) and admin RBAC (`require_admin`).
- **Decision:**
  - **Frontends (`frontend/` & `admin-frontend/`):** Installed `@clerk/clerk-react`, wrapped root trees in `<ClerkProvider>` (with a safe configuration prompt screen if `VITE_CLERK_PUBLISHABLE_KEY` is unset), replaced custom email/password forms with `<SignIn />`, `<SignUp />`, `<UserButton />`, and `<SignOutButton />`, and wired `useAuth().getToken()` into `lib/auth.ts` so every `/api/v1/*` request and SSE stream sends a fresh Clerk JWT.
  - **Backend RS256 JWKS Verification (`auth.py`, `config.py`):** Configured `CLERK_PUBLISHABLE_KEY` (automatically decoding issuer/JWKS URL), `CLERK_JWKS_URL`, `CLERK_ISSUER`, and `CLERK_SECRET_KEY`. `decode_access_token()` verifies Clerk `RS256` tokens via cached `PyJWKClient` (while retaining HS256 local verification for tests/legacy local tokens).
  - **UUID Stability & Lazy User Sync (`009_add_clerk_id_to_users.py`, `deps.py`):** Deterministically maps Clerk string IDs (`user_2...`) via `resolve_user_uuid()` (`uuid.uuid5(NAMESPACE_URL, f"clerk:{sub}")`), stores `users.clerk_id`, optionally enriches missing JWT email/name/metadata via Clerk Backend API (`CLERK_SECRET_KEY`, cached 5 min), and lazily auto-upserts `users` rows so `ADMIN_EMAILS`, Clerk `public_metadata.role`, and `scripts/set_admin.py <email>` control RBAC identically.

