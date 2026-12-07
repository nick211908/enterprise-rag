import {
  ChevronDown,
  ChevronRight,
  FileText,
  Layers,
  PanelRightClose,
  PanelRightOpen,
  Send,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { type DragEvent, useCallback, useEffect, useRef, useState } from 'react'
import {
  deleteDocument,
  fetchDocuments,
  fetchJobStatus,
  streamQuery,
  uploadFiles,
} from '../lib/api'
import type { CitationItem, DocumentItem, RetrievalMode } from '../types/api'
import { EASE_OUT_SMOOTH, SPRING_SNAPPY, StatusPulse } from './MotionPrimitives'

interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations?: CitationItem[]
  citedIndices?: number[]
  model?: string
  latencyMs?: number
  streaming?: boolean
  error?: string
}

interface ActiveJob {
  jobId: string
  filename: string
  status: string
}

export function UserWorkspace() {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null)
  const [activeJobs, setActiveJobs] = useState<ActiveJob[]>([])
  const [dragging, setDragging] = useState(false)
  const [uploadError, setUploadError] = useState<string | null>(null)

  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [mode, setMode] = useState<RetrievalMode>('hybrid')
  const [rerank, setRerank] = useState(true)
  const [isStreaming, setIsStreaming] = useState(false)

  const [inspectorOpen, setInspectorOpen] = useState(false)
  const [inspectorCitations, setInspectorCitations] = useState<CitationItem[]>([])
  const [selectedCitationIndex, setSelectedCitationIndex] = useState<number | null>(null)
  const [expandedContextId, setExpandedContextId] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const chatEndRef = useRef<HTMLDivElement>(null)

  const loadDocuments = useCallback(async () => {
    try {
      const res = await fetchDocuments()
      setDocuments(res.documents)
    } catch {
      // ignore initial offline error
    }
  }, [])

  useEffect(() => {
    void loadDocuments()
  }, [loadDocuments])

  // Poll active ingestion jobs until done/failed
  useEffect(() => {
    const pending = activeJobs.filter(
      (j) => j.status === 'pending' || j.status === 'processing',
    )
    if (pending.length === 0) return

    const timer = window.setInterval(async () => {
      let finishedAny = false
      const updated = await Promise.all(
        activeJobs.map(async (job) => {
          if (job.status === 'done' || job.status === 'failed') return job
          try {
            const st = await fetchJobStatus(job.jobId)
            if (st.status === 'done' || st.status === 'failed') {
              finishedAny = true
            }
            return { ...job, status: st.status }
          } catch {
            return job
          }
        }),
      )
      setActiveJobs(updated)
      if (finishedAny) {
        void loadDocuments()
      }
    }, 1800)

    return () => window.clearInterval(timer)
  }, [activeJobs, loadDocuments])

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const handleFiles = async (files: FileList | File[]) => {
    const list = Array.from(files)
    if (list.length === 0) return
    setUploadError(null)
    try {
      const jobs = await uploadFiles(list)
      setActiveJobs((prev) => [
        ...jobs.map((j) => ({
          jobId: j.job_id,
          filename: j.filename,
          status: j.status,
        })),
        ...prev,
      ])
      void loadDocuments()
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed')
    }
  }

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragging(false)
    if (e.dataTransfer.files.length > 0) {
      void handleFiles(e.dataTransfer.files)
    }
  }

  const handleDeleteDoc = async (docId: string) => {
    try {
      await deleteDocument(docId)
      if (selectedDocId === docId) setSelectedDocId(null)
      void loadDocuments()
    } catch {
      // ignore
    }
  }

  const openCitation = (citations: CitationItem[], idx: number) => {
    setInspectorCitations(citations)
    setSelectedCitationIndex(idx)
    setInspectorOpen(true)
  }

  const handleSend = async () => {
    const trimmed = input.trim()
    if (!trimmed || isStreaming) return

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: trimmed,
    }
    const assistantId = `a-${Date.now() + 1}`
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      citations: [],
      streaming: true,
    }

    setMessages((prev) => [...prev, userMsg, assistantMsg])
    setInput('')
    setIsStreaming(true)

    const controller = new AbortController()
    abortRef.current = controller

    try {
      await streamQuery(
        {
          query: trimmed,
          mode,
          rerank,
          top_k: 5,
          document_id: selectedDocId,
        },
        {
          onCitations: (citations) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, citations } : m)),
            )
            if (citations.length > 0) {
              setInspectorCitations(citations)
            }
          },
          onToken: (token) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + token } : m,
              ),
            )
          },
          onDone: (meta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      streaming: false,
                      citedIndices: meta.cited_indices,
                      model: meta.model,
                      latencyMs: meta.latency_ms,
                    }
                  : m,
              ),
            )
          },
        },
        controller.signal,
      )
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  streaming: false,
                  error: err instanceof Error ? err.message : 'Request failed',
                }
              : m,
          ),
        )
      }
    } finally {
      setIsStreaming(false)
      abortRef.current = null
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m)),
      )
    }
  }

  const renderCitedText = (text: string, citations: CitationItem[]) => {
    const parts = text.split(/(\[\d+\])/g)
    return parts.map((part, idx) => {
      const match = /^\[(\d+)\]$/.exec(part)
      if (!match) return <span key={idx}>{part}</span>

      const num = Number(match[1])
      const found = citations.find((c) => c.index === num)
      if (!found) return <span key={idx}>{part}</span>

      return (
        <motion.button
          key={idx}
          type="button"
          initial={{ scale: 0.9, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ duration: 0.16 }}
          onClick={() => openCitation(citations, num)}
          className="font-mono-tabular mx-0.5 inline-flex cursor-pointer items-center rounded px-1.5 py-0.5 text-[11px] font-medium transition-opacity hover:opacity-80"
          style={{
            backgroundColor: 'var(--accent-soft)',
            color: 'var(--accent)',
          }}
        >
          [{num}]
        </motion.button>
      )
    })
  }

  return (
    <div className="flex min-h-0 flex-1 overflow-hidden">
      {/* Left Rail — Knowledge Base */}
      <aside
        className="hidden w-[272px] shrink-0 flex-col border-r p-3.5 md:flex"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-hairline)',
        }}
      >
        <div className="mb-3 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Knowledge Base
          </span>
          <span className="font-mono-tabular text-xs text-[var(--text-muted)]">
            {documents.length}
          </span>
        </div>

        {/* Upload Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className="mb-3 flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-3 py-4 text-center transition-colors"
          style={{
            borderColor: dragging ? 'var(--accent)' : 'var(--border-hairline)',
            backgroundColor: dragging ? 'var(--accent-soft)' : 'var(--bg-canvas)',
          }}
        >
          <Upload className="mb-1.5 h-4 w-4" style={{ color: 'var(--accent)' }} />
          <p className="text-xs font-medium">Upload documents</p>
          <p className="mt-0.5 text-[11px] text-[var(--text-muted)]">
            PDF, DOCX, TXT, MD, HTML
          </p>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.md,.html,.htm"
            className="hidden"
            onChange={(e) => {
              if (e.target.files) void handleFiles(e.target.files)
              e.target.value = ''
            }}
          />
        </div>

        {uploadError && (
          <p
            className="mb-2 rounded-lg px-2.5 py-1.5 text-xs"
            style={{
              backgroundColor: 'var(--status-rose-soft)',
              color: 'var(--status-rose)',
            }}
          >
            {uploadError}
          </p>
        )}

        {/* Active background jobs */}
        <AnimatePresence>
          {activeJobs
            .filter((j) => j.status === 'pending' || j.status === 'processing')
            .map((job) => (
              <motion.div
                key={job.jobId}
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: 'auto' }}
                exit={{ opacity: 0, height: 0 }}
                className="mb-2 flex items-center justify-between rounded-lg border px-2.5 py-2 text-xs"
                style={{
                  borderColor: 'var(--border-hairline)',
                  backgroundColor: 'var(--bg-subtle)',
                }}
              >
                <div className="flex min-w-0 items-center gap-2">
                  <StatusPulse status="pending" />
                  <span className="truncate">{job.filename}</span>
                </div>
                <span className="ml-2 shrink-0 text-[11px] text-[var(--status-amber)]">
                  {job.status}
                </span>
              </motion.div>
            ))}
        </AnimatePresence>

        {/* Scope Selector */}
        <button
          type="button"
          onClick={() => setSelectedDocId(null)}
          className="mb-1.5 flex w-full cursor-pointer items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-xs font-medium transition-colors"
          style={{
            backgroundColor: selectedDocId === null ? 'var(--accent-soft)' : 'transparent',
            color: selectedDocId === null ? 'var(--accent)' : 'var(--text-muted)',
          }}
        >
          <span className="flex items-center gap-2">
            <Layers className="h-3.5 w-3.5" />
            All Documents
          </span>
          <span className="font-mono-tabular text-[11px]">{documents.length}</span>
        </button>

        {/* Document list */}
        <div className="min-h-0 flex-1 space-y-1 overflow-y-auto pr-0.5">
          {documents.map((doc) => {
            const active = selectedDocId === doc.id
            const dotState: 'ok' | 'pending' | 'error' =
              doc.status === 'done'
                ? 'ok'
                : doc.status === 'failed'
                  ? 'error'
                  : 'pending'
            return (
              <div
                key={doc.id}
                className="group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs transition-colors"
                style={{
                  backgroundColor: active ? 'var(--accent-soft)' : 'transparent',
                }}
              >
                <button
                  type="button"
                  onClick={() => setSelectedDocId(active ? null : doc.id)}
                  className="flex min-w-0 flex-1 cursor-pointer items-center gap-2 text-left"
                >
                  <StatusPulse status={dotState} />
                  <FileText className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
                  <div className="min-w-0 flex-1">
                    <p
                      className="truncate font-medium"
                      style={{ color: active ? 'var(--accent)' : 'var(--text-primary)' }}
                    >
                      {doc.name}
                    </p>
                    <p className="font-mono-tabular flex items-center gap-1.5 text-[11px] text-[var(--text-muted)]">
                      <span>{doc.chunk_count} chunks</span>
                      {doc.is_global && (
                        <span
                          className="rounded px-1 py-0.2 text-[10px]"
                          style={{
                            backgroundColor: 'var(--accent-soft)',
                            color: 'var(--accent)',
                          }}
                        >
                          shared
                        </span>
                      )}
                    </p>
                  </div>
                </button>
                {!doc.is_global && (
                  <button
                    type="button"
                    onClick={() => void handleDeleteDoc(doc.id)}
                    className="ml-1 cursor-pointer rounded p-1 text-[var(--text-muted)] opacity-0 transition-opacity hover:text-[var(--status-rose)] group-hover:opacity-100"
                    title="Delete document"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            )
          })}
          {documents.length === 0 && (
            <p className="px-2 py-4 text-center text-xs text-[var(--text-muted)]">
              No documents indexed yet.
            </p>
          )}
        </div>
      </aside>

      {/* Center Chat Area */}
      <main className="relative flex min-w-0 flex-1 flex-col">
        {/* Subtle toolbar */}
        <div
          className="flex items-center justify-between border-b px-4 py-2 text-xs"
          style={{ borderColor: 'var(--border-hairline)' }}
        >
          <div className="flex items-center gap-2 text-[var(--text-muted)]">
            <span>Scope:</span>
            <span className="font-medium text-[var(--text-primary)]">
              {selectedDocId
                ? documents.find((d) => d.id === selectedDocId)?.name ?? 'Document'
                : 'All Indexed Documents'}
            </span>
          </div>

          <button
            type="button"
            onClick={() => setInspectorOpen((v) => !v)}
            className="flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition-colors hover:opacity-80"
            style={{
              borderColor: 'var(--border-hairline)',
              color: inspectorOpen ? 'var(--accent)' : 'var(--text-muted)',
            }}
          >
            {inspectorOpen ? (
              <PanelRightClose className="h-3.5 w-3.5" />
            ) : (
              <PanelRightOpen className="h-3.5 w-3.5" />
            )}
            <span>Sources ({inspectorCitations.length})</span>
          </button>
        </div>

        {/* Messages */}
        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-8">
          <div className="mx-auto max-w-[68ch] space-y-6">
            {messages.length === 0 && (
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.3, ease: EASE_OUT_SMOOTH }}
                className="flex flex-col items-center py-16 text-center"
              >
                <div
                  className="mb-4 flex h-11 w-11 items-center justify-center rounded-2xl border"
                  style={{
                    backgroundColor: 'var(--accent-soft)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--accent)',
                  }}
                >
                  <Sparkles className="h-5 w-5" />
                </div>
                <h1 className="text-lg font-semibold tracking-tight">
                  Ask your knowledge base
                </h1>
                <p className="mt-1.5 max-w-md text-sm text-[var(--text-muted)]">
                  Hybrid vector + contextual keyword retrieval with cross-encoder reranking
                  and verifiable inline citations.
                </p>
              </motion.div>
            )}

            {messages.map((msg) => (
              <motion.div
                key={msg.id}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.2, ease: EASE_OUT_SMOOTH }}
                className={msg.role === 'user' ? 'flex justify-end' : 'space-y-2.5'}
              >
                {msg.role === 'user' ? (
                  <div
                    className="max-w-[85%] rounded-2xl border px-4 py-2.5 text-sm leading-relaxed"
                    style={{
                      backgroundColor: 'var(--bg-subtle)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  >
                    {msg.content}
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {msg.error ? (
                      <div
                        className="rounded-xl border px-4 py-3 text-sm"
                        style={{
                          backgroundColor: 'var(--status-rose-soft)',
                          borderColor: 'var(--status-rose)',
                          color: 'var(--status-rose)',
                        }}
                      >
                        {msg.error}
                      </div>
                    ) : (
                      <div className="whitespace-pre-wrap text-[15px] leading-[1.68]">
                        {renderCitedText(msg.content, msg.citations ?? [])}
                        {msg.streaming && (
                          <motion.span
                            animate={{ opacity: [1, 0, 1] }}
                            transition={{ duration: 0.9, repeat: Infinity }}
                            className="ml-1 inline-block h-4 w-1.5 translate-y-0.5 rounded-sm"
                            style={{ backgroundColor: 'var(--accent)' }}
                          />
                        )}
                      </div>
                    )}

                    {/* Citations & Latency Footer */}
                    {!msg.streaming && (msg.citations?.length || msg.latencyMs) && (
                      <div className="flex flex-wrap items-center gap-2 pt-1">
                        {msg.citations && msg.citations.length > 0 && (
                          <button
                            type="button"
                            onClick={() =>
                              openCitation(
                                msg.citations ?? [],
                                msg.citedIndices?.[0] ?? msg.citations?.[0]?.index ?? 1,
                              )
                            }
                            className="cursor-pointer rounded-md border px-2 py-0.5 text-xs font-medium transition-colors hover:opacity-80"
                            style={{
                              borderColor: 'var(--border-hairline)',
                              color: 'var(--accent)',
                              backgroundColor: 'var(--accent-soft)',
                            }}
                          >
                            {msg.citations.length} sources
                          </button>
                        )}
                        {msg.model && (
                          <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
                            {msg.model}
                          </span>
                        )}
                        {msg.latencyMs !== undefined && (
                          <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
                            {Math.round(msg.latencyMs)}ms
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </motion.div>
            ))}
            <div ref={chatEndRef} />
          </div>
        </div>

        {/* Composer */}
        <div className="px-4 pb-5 pt-2 sm:px-8">
          <div
            className="mx-auto max-w-[68ch] rounded-2xl border p-2.5"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
            }}
          >
            <textarea
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  void handleSend()
                }
              }}
              placeholder="Ask a question about your documents..."
              className="w-full resize-none bg-transparent px-2 py-1 text-sm outline-none placeholder:text-[var(--text-muted)]"
            />

            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 px-1">
              {/* Retrieval Strategy Pills */}
              <div className="flex items-center gap-2">
                <div
                  className="relative flex rounded-lg border p-0.5"
                  style={{
                    backgroundColor: 'var(--bg-canvas)',
                    borderColor: 'var(--border-hairline)',
                  }}
                >
                  {(['hybrid', 'dense', 'sparse'] as const).map((m) => {
                    const active = mode === m
                    return (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setMode(m)}
                        className="relative z-10 cursor-pointer rounded-md px-2.5 py-1 text-[11px] font-medium capitalize transition-colors"
                        style={{
                          color: active ? 'var(--text-primary)' : 'var(--text-muted)',
                        }}
                      >
                        {active && (
                          <motion.span
                            layoutId="mode-pill"
                            transition={SPRING_SNAPPY}
                            className="absolute inset-0 -z-10 rounded-md"
                            style={{ backgroundColor: 'var(--bg-subtle)' }}
                          />
                        )}
                        {m}
                      </button>
                    )
                  })}
                </div>

                <button
                  type="button"
                  onClick={() => setRerank((v) => !v)}
                  className="cursor-pointer rounded-lg border px-2.5 py-1 text-[11px] font-medium transition-colors"
                  style={{
                    borderColor: rerank ? 'var(--accent)' : 'var(--border-hairline)',
                    backgroundColor: rerank ? 'var(--accent-soft)' : 'transparent',
                    color: rerank ? 'var(--accent)' : 'var(--text-muted)',
                  }}
                >
                  Rerank
                </button>
              </div>

              {isStreaming ? (
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  className="flex cursor-pointer items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium text-white"
                  style={{ backgroundColor: 'var(--status-rose)' }}
                >
                  <Square className="h-3 w-3 fill-current" />
                  Stop
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!input.trim()}
                  onClick={() => void handleSend()}
                  className="flex cursor-pointer items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-medium text-white transition-opacity disabled:cursor-not-allowed disabled:opacity-40"
                  style={{ backgroundColor: 'var(--accent)' }}
                >
                  <Send className="h-3.5 w-3.5" />
                  Ask
                </button>
              )}
            </div>
          </div>
        </div>
      </main>

      {/* Right Drawer — Citation Inspector */}
      <AnimatePresence>
        {inspectorOpen && (
          <motion.aside
            initial={{ opacity: 0, x: 28 }}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: 28 }}
            transition={{ duration: 0.22, ease: EASE_OUT_SMOOTH }}
            className="flex w-[340px] shrink-0 flex-col border-l"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
            }}
          >
            <div
              className="flex items-center justify-between border-b px-4 py-3"
              style={{ borderColor: 'var(--border-hairline)' }}
            >
              <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Citation Inspector
              </span>
              <button
                type="button"
                onClick={() => setInspectorOpen(false)}
                className="cursor-pointer text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              >
                Close
              </button>
            </div>

            <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3.5">
              {inspectorCitations.length === 0 && (
                <p className="py-8 text-center text-xs text-[var(--text-muted)]">
                  Ask a question or click a [1] citation badge to inspect sources.
                </p>
              )}

              {inspectorCitations.map((cit) => {
                const isSelected = selectedCitationIndex === cit.index
                const isExpanded = expandedContextId === cit.chunk_id
                return (
                  <div
                    key={cit.chunk_id}
                    onClick={() => setSelectedCitationIndex(cit.index)}
                    className="relative cursor-pointer rounded-xl border p-3 transition-colors"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: isSelected
                        ? 'var(--accent)'
                        : 'var(--border-hairline)',
                    }}
                  >
                    <div className="mb-2 flex items-center justify-between">
                      <span
                        className="font-mono-tabular rounded px-1.5 py-0.5 text-xs font-semibold"
                        style={{
                          backgroundColor: 'var(--accent-soft)',
                          color: 'var(--accent)',
                        }}
                      >
                        [{cit.index}]
                      </span>
                      <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
                        score {cit.score.toFixed(3)}
                      </span>
                    </div>

                    <p className="text-xs leading-relaxed text-[var(--text-primary)]">
                      {cit.content}
                    </p>

                    {Object.keys(cit.metadata).length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-1">
                        {Object.entries(cit.metadata).map(([k, v]) => (
                          <span
                            key={k}
                            className="font-mono-tabular rounded px-1.5 py-0.5 text-[10px] text-[var(--text-muted)]"
                            style={{ backgroundColor: 'var(--bg-subtle)' }}
                          >
                            {k}: {String(v)}
                          </span>
                        ))}
                      </div>
                    )}

                    {cit.contextualized_text && (
                      <div className="mt-2.5 border-t pt-2" style={{ borderColor: 'var(--border-hairline)' }}>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            setExpandedContextId(isExpanded ? null : cit.chunk_id)
                          }}
                          className="flex cursor-pointer items-center gap-1 text-[11px] font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                        >
                          {isExpanded ? (
                            <ChevronDown className="h-3 w-3" />
                          ) : (
                            <ChevronRight className="h-3 w-3" />
                          )}
                          AI Situating Context
                        </button>
                        {isExpanded && (
                          <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-muted)]">
                            {cit.contextualized_text}
                          </p>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </motion.aside>
        )}
      </AnimatePresence>
    </div>
  )
}
