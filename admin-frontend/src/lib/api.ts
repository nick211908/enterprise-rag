import type {
  AdminDocumentItem,
  AdminDocumentsResponse,
  AdminMetricsResponse,
  AuthMeResponse,
  BenchmarkListResponse,
  CompareResponse,
  DocumentChunksResponse,
  EvalSampleInput,
  EvaluateResponse,
  QueryLogsResponse,
  ReadinessResponse,
  RetrievalMode,
} from '../types/api'
import { getAuthToken } from './auth'

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || '/api/v1'

async function getAuthHeaders(): Promise<Record<string, string>> {
  const headers: Record<string, string> = {}
  try {
    const token = await getAuthToken()
    if (token) {
      headers.Authorization = `Bearer ${token}`
    }
  } catch {
    // caller handles 401/403
  }
  return headers
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const auth = await getAuthHeaders()
  const resp = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...auth,
      ...(init?.headers ?? {}),
    },
  })
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`
    try {
      const errJson = (await resp.json()) as { detail?: string }
      if (errJson.detail) detail = errJson.detail
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  return (await resp.json()) as T
}

export async function fetchReadiness(): Promise<ReadinessResponse> {
  return request<ReadinessResponse>('/health/ready')
}

export async function fetchAuthMe(): Promise<AuthMeResponse> {
  return request<AuthMeResponse>('/auth/me')
}

export async function fetchAdminMetrics(): Promise<AdminMetricsResponse> {
  return request<AdminMetricsResponse>('/admin/metrics')
}

export async function fetchAdminLogs(limit = 30): Promise<QueryLogsResponse> {
  return request<QueryLogsResponse>(`/admin/logs?limit=${limit}`)
}

export async function fetchAdminDocuments(): Promise<AdminDocumentsResponse> {
  return request<AdminDocumentsResponse>('/admin/documents?limit=100')
}

export async function toggleDocumentVisibility(
  documentId: string,
  isGlobal: boolean,
): Promise<AdminDocumentItem> {
  return request<AdminDocumentItem>(`/admin/documents/${documentId}/visibility`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ is_global: isGlobal }),
  })
}

export async function fetchDocumentChunks(documentId: string): Promise<DocumentChunksResponse> {
  return request<DocumentChunksResponse>(`/admin/documents/${documentId}/chunks?limit=100`)
}

export async function runEvaluation(params: {
  samples: EvalSampleInput[]
  mode: RetrievalMode
  top_k: number
  rerank: boolean
  evaluate_generation: boolean
}): Promise<EvaluateResponse> {
  return request<EvaluateResponse>('/evaluate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
}

export async function runModeComparison(params: {
  samples: EvalSampleInput[]
  modes: RetrievalMode[]
  top_k: number
  rerank: boolean
}): Promise<CompareResponse> {
  return request<CompareResponse>('/evaluate/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })
}

export async function fetchSavedBenchmarks(): Promise<BenchmarkListResponse> {
  return request<BenchmarkListResponse>('/admin/benchmarks')
}
