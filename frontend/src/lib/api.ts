import type {
  CitationItem,
  DocumentListResponse,
  IngestJobOut,
  IngestStatusOut,
  QueryResponse,
  ReadinessResponse,
  RetrievalMode,
} from '../types/api'
import { getAuthToken } from './auth'

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || '/api/v1'

export interface AuthMeResponse {
  id: string
  email: string
  name: string | null
  role: string
  is_admin: boolean
}

async function getAuthHeaders(): Promise<Record<string, string>> {
  const headers: Record<string, string> = {}
  try {
    const token = await getAuthToken()
    if (token) {
      headers.Authorization = `Bearer ${token}`
    }
  } catch {
    // caller handles 401 if unauthenticated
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

export async function fetchDocuments(): Promise<DocumentListResponse> {
  return request<DocumentListResponse>('/documents?limit=100')
}

export async function deleteDocument(documentId: string): Promise<void> {
  const auth = await getAuthHeaders()
  const resp = await fetch(`${API_BASE}/documents/${documentId}`, {
    method: 'DELETE',
    headers: auth,
  })
  if (!resp.ok) {
    throw new Error(`Delete failed (${resp.status})`)
  }
}

export async function uploadFiles(files: File[]): Promise<IngestJobOut[]> {
  const form = new FormData()
  for (const file of files) {
    form.append('files', file)
  }
  return request<IngestJobOut[]>('/ingest', {
    method: 'POST',
    body: form,
  })
}

export async function fetchJobStatus(jobId: string): Promise<IngestStatusOut> {
  return request<IngestStatusOut>(`/ingest/${jobId}`)
}

export async function queryOnce(params: {
  query: string
  mode: RetrievalMode
  rerank: boolean
  top_k: number
  document_id: string | null
}): Promise<QueryResponse> {
  return request<QueryResponse>('/query', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...params, stream: false }),
  })
}

export interface StreamCallbacks {
  onCitations: (citations: CitationItem[]) => void
  onToken: (token: string) => void
  onDone: (meta: { model: string; cited_indices: number[]; latency_ms: number }) => void
}

export async function streamQuery(
  params: {
    query: string
    mode: RetrievalMode
    rerank: boolean
    top_k: number
    document_id: string | null
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const auth = await getAuthHeaders()
  const resp = await fetch(`${API_BASE}/query`, {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      ...auth,
    },
    body: JSON.stringify({ ...params, stream: true }),
  })

  if (!resp.ok || !resp.body) {
    throw new Error(`Query failed (HTTP ${resp.status})`)
  }

  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { value, done } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })
    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() ?? ''

    for (const block of blocks) {
      if (!block.trim()) continue
      let eventName = 'message'
      let dataLine = ''

      for (const line of block.split('\n')) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim()
        } else if (line.startsWith('data:')) {
          dataLine += line.slice(5).trim()
        }
      }

      if (!dataLine) continue
      const parsed = JSON.parse(dataLine) as unknown
      if (eventName === 'citations') {
        callbacks.onCitations(parsed as CitationItem[])
      } else if (eventName === 'token') {
        callbacks.onToken((parsed as { token: string }).token)
      } else if (eventName === 'done') {
        callbacks.onDone(
          parsed as { model: string; cited_indices: number[]; latency_ms: number },
        )
      }
    }
  }
}
