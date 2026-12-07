export type RetrievalMode = 'hybrid' | 'dense' | 'sparse'

export interface AuthMeResponse {
  id: string
  email: string
  name: string | null
  role: string
  is_admin: boolean
}

export interface DependencyStatus {
  ok: boolean
  provider: string | null
  model: string | null
  detail: string | null
}

export interface ReadinessResponse {
  status: 'ready' | 'degraded' | 'not_ready' | string
  database: DependencyStatus
  embed_provider: DependencyStatus
  llm_provider: DependencyStatus
}

export interface AdminMetricsResponse {
  total_documents: number
  total_chunks: number
  embedded_chunks: number
  jobs: {
    pending: number
    processing: number
    done: number
    failed: number
  }
  total_queries: number
  no_context_count: number
  no_context_rate: number
  avg_latency_ms: number
  p95_latency_ms: number
  avg_ttft_ms: number
  p95_ttft_ms: number
  total_prompt_tokens: number
  total_completion_tokens: number
  total_tokens: number
  mode_counts: {
    hybrid: number
    dense: number
    sparse: number
  }
  providers: {
    llm_provider: string
    llm_model: string
    embed_provider: string
    embed_model: string
    embed_dimension: number
    reranker_model: string
  }
}

export interface QueryLogItem {
  id: string
  endpoint: string
  query_text: string
  mode: string
  reranked: boolean
  streamed: boolean
  document_id: string | null
  retrieved_count: number
  cited_count: number
  no_context: boolean
  model: string | null
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  ttft_ms: number | null
  latency_ms: number
  created_at: string
}

export interface QueryLogsResponse {
  total: number
  logs: QueryLogItem[]
}

export interface AdminDocumentItem {
  id: string
  user_id: string | null
  is_global: boolean
  name: string
  file_type: string
  status: string
  chunk_count: number
  created_at: string
}

export interface AdminDocumentsResponse {
  total: number
  documents: AdminDocumentItem[]
}

export interface ChunkInspectItem {
  id: string
  chunk_index: number | null
  content: string
  contextualized_text: string | null
  token_count: number | null
  has_embedding: boolean
  metadata: Record<string, unknown>
}

export interface DocumentChunksResponse {
  document_id: string
  document_name: string
  total: number
  chunks: ChunkInspectItem[]
}

export interface EvalSampleInput {
  query: string
  expected_chunk_ids?: string[]
  expected_substrings?: string[]
  reference_answer?: string | null
  document_id?: string | null
}

export interface SampleEvalResult {
  query: string
  retrieved_count: number
  hit_at_k: number
  recall_at_k: number
  mrr: number
  ndcg_at_k: number
  retrieval_ms: number
  answer: string | null
  faithfulness: number | null
  answer_relevance: number | null
  answer_correctness: number | null
  generation_ms: number | null
}

export interface EvaluateResponse {
  mode: string
  reranked: boolean
  top_k: number
  total_samples: number
  avg_hit_rate: number
  avg_recall_at_k: number
  mrr: number
  avg_ndcg_at_k: number
  avg_retrieval_ms: number
  avg_faithfulness: number | null
  avg_answer_relevance: number | null
  avg_answer_correctness: number | null
  avg_generation_ms: number | null
  results: SampleEvalResult[]
}

export interface CompareResponse {
  reports: Record<string, EvaluateResponse>
}

export interface BenchmarkModeItem {
  mode: string
  hit_rate_at_k: number
  recall_at_k: number
  mrr: number
  ndcg_at_k: number
  answer_hit_rate_at_k: number
  answer_recall_at_k: number
  answer_mrr: number
  distractor_rate: number
  avg_latency_ms: number
  p95_latency_ms: number
}

export interface BenchmarkSliceItem {
  slice: string
  count: number
  hit_rate_at_k: number
  recall_at_k: number
  mrr: number
  answer_recall_at_k: number
  distractor_rate: number
  avg_latency_ms: number
}

export interface RagEvalSummaryItem {
  evaluated_queries: number
  answerable_queries: number
  unanswerable_queries: number
  citation_precision: number
  citation_recall: number
  attribution_f1: number
  deflection_rate: number | null
  false_abstention_rate: number
  avg_faithfulness: number
  avg_raf_correctness: number | null
  avg_e2e_latency_ms: number
}

export interface BenchmarkReportItem {
  benchmark_id: string
  dataset: string
  evaluated_at: string
  total_dataset_questions: number
  sample_count: number
  unanswerable_count?: number
  indexed_passages: number
  top_k: number
  contextualized?: boolean
  embed_model: string
  embed_dimension: number
  reranker_model: string
  llm_model?: string | null
  llm_calls?: number
  llm_prompt_tokens?: number
  llm_completion_tokens?: number
  llm_cost_usd: number
  embed_time_sec: number
  modes: BenchmarkModeItem[]
  raw_modes?: BenchmarkModeItem[] | null
  rag_metrics?: RagEvalSummaryItem | null
  slices_by_tag: BenchmarkSliceItem[]
  slices_by_complexity: BenchmarkSliceItem[]
}

export interface BenchmarkListResponse {
  reports: BenchmarkReportItem[]
}
