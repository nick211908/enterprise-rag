export type RetrievalMode = 'hybrid' | 'dense' | 'sparse'

export interface DocumentItem {
  id: string
  user_id: string | null
  is_global: boolean
  name: string
  file_type: string
  status: string
  chunk_count: number
  created_at: string
  metadata: Record<string, unknown>
}

export interface DocumentListResponse {
  total: number
  documents: DocumentItem[]
}

export interface IngestJobOut {
  job_id: string
  document_id: string
  filename: string
  status: string
}

export interface IngestStatusOut {
  job_id: string
  document_id: string
  status: 'pending' | 'processing' | 'done' | 'failed' | string
  error: string | null
  created_at: string
  updated_at: string
}

export interface CitationItem {
  index: number
  chunk_id: string
  document_id: string
  content: string
  contextualized_text: string | null
  score: number
  metadata: Record<string, unknown>
}

export interface TokenUsage {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
}

export interface QueryResponse {
  query: string
  answer: string
  citations: CitationItem[]
  cited_indices: number[]
  model: string
  usage: TokenUsage
  latency_ms: number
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
  latency_ms: number
  created_at: string
}

export interface QueryLogsResponse {
  total: number
  logs: QueryLogItem[]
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
