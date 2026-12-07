import {
  BarChart3,
  CheckCircle2,
  Database,
  FileSearch,
  FlaskConical,
  Globe,
  Lock,
  Play,
  RefreshCw,
} from 'lucide-react'
import { motion } from 'motion/react'
import { useCallback, useEffect, useState } from 'react'
import {
  fetchAdminDocuments,
  fetchAdminLogs,
  fetchAdminMetrics,
  fetchDocumentChunks,
  fetchSavedBenchmarks,
  runEvaluation,
  runModeComparison,
  toggleDocumentVisibility,
} from '../lib/api'
import type {
  AdminDocumentItem,
  AdminMetricsResponse,
  BenchmarkReportItem,
  CompareResponse,
  DocumentChunksResponse,
  EvalSampleInput,
  EvaluateResponse,
  QueryLogItem,
  ReadinessResponse,
  RetrievalMode,
} from '../types/api'
import { AnimatedBar, FadeUp, SPRING_SNAPPY, StatusPulse } from './MotionPrimitives'

type AdminTab = 'overview' | 'eval' | 'chunks'

const DEFAULT_EVAL_JSON = JSON.stringify(
  [
    {
      query: 'What was Acme Corp consolidated revenue in Q3 2024?',
      expected_substrings: ['$450 million'],
      reference_answer: 'Acme Corp reported consolidated revenue of $450 million in Q3 2024.',
    },
    {
      query: 'How much did the Cloud & Enterprise division grow year-over-year?',
      expected_substrings: ['24%'],
      reference_answer: 'The Cloud Infrastructure Services segment grew 24% year-over-year.',
    },
  ],
  null,
  2,
)

export function AdminWorkspace({ readiness }: { readiness: ReadinessResponse | null }) {
  const [subTab, setSubTab] = useState<AdminTab>('overview')

  const [metrics, setMetrics] = useState<AdminMetricsResponse | null>(null)
  const [logs, setLogs] = useState<QueryLogItem[]>([])
  const [loadingOverview, setLoadingOverview] = useState(false)
  const [overviewError, setOverviewError] = useState<string | null>(null)

  // Eval Lab state
  const [evalJson, setEvalJson] = useState(DEFAULT_EVAL_JSON)
  const [evalMode, setEvalMode] = useState<RetrievalMode>('hybrid')
  const [evalTopK, setEvalTopK] = useState(5)
  const [evalRerank, setEvalRerank] = useState(true)
  const [evalGen, setEvalGen] = useState(false)
  const [evalRunning, setEvalRunning] = useState(false)
  const [evalError, setEvalError] = useState<string | null>(null)
  const [singleReport, setSingleReport] = useState<EvaluateResponse | null>(null)
  const [compareReport, setCompareReport] = useState<CompareResponse | null>(null)
  const [savedBenchmarks, setSavedBenchmarks] = useState<BenchmarkReportItem[]>([])
  const [sliceView, setSliceView] = useState<'tag' | 'complexity'>('tag')

  // Chunk & Corpus Inspector state
  const [docs, setDocs] = useState<AdminDocumentItem[]>([])
  const [inspectDocId, setInspectDocId] = useState<string>('')
  const [chunksData, setChunksData] = useState<DocumentChunksResponse | null>(null)
  const [chunksLoading, setChunksLoading] = useState(false)

  const loadOverview = useCallback(async () => {
    setLoadingOverview(true)
    setOverviewError(null)
    try {
      const [m, l, b] = await Promise.all([
        fetchAdminMetrics(),
        fetchAdminLogs(25),
        fetchSavedBenchmarks().catch(() => ({ reports: [] })),
      ])
      setMetrics(m)
      setLogs(l.logs)
      setSavedBenchmarks(b.reports)
    } catch (err) {
      setOverviewError(err instanceof Error ? err.message : 'Failed to load metrics')
    } finally {
      setLoadingOverview(false)
    }
  }, [])

  const loadDocsList = useCallback(async () => {
    try {
      const d = await fetchAdminDocuments()
      setDocs(d.documents)
      if (!inspectDocId && d.documents.length > 0) {
        setInspectDocId(d.documents[0].id)
      }
    } catch {
      // ignore
    }
  }, [inspectDocId])

  useEffect(() => {
    void loadOverview()
    void loadDocsList()
  }, [loadOverview, loadDocsList])

  useEffect(() => {
    if (subTab !== 'chunks' || !inspectDocId) return
    let active = true
    fetchDocumentChunks(inspectDocId)
      .then((res) => {
        if (active) setChunksData(res)
      })
      .catch(() => {
        if (active) setChunksData(null)
      })
      .finally(() => {
        if (active) setChunksLoading(false)
      })
    return () => {
      active = false
    }
  }, [subTab, inspectDocId])

  const parseSamples = (): EvalSampleInput[] => {
    const parsed = JSON.parse(evalJson) as unknown
    if (!Array.isArray(parsed) || parsed.length === 0) {
      throw new Error('Dataset must be a non-empty JSON array of samples.')
    }
    return parsed as EvalSampleInput[]
  }

  const handleRunEval = async () => {
    setEvalRunning(true)
    setEvalError(null)
    setCompareReport(null)
    try {
      const samples = parseSamples()
      const res = await runEvaluation({
        samples,
        mode: evalMode,
        top_k: evalTopK,
        rerank: evalRerank,
        evaluate_generation: evalGen,
      })
      setSingleReport(res)
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : 'Evaluation failed')
    } finally {
      setEvalRunning(false)
    }
  }

  const handleCompareModes = async () => {
    setEvalRunning(true)
    setEvalError(null)
    setSingleReport(null)
    try {
      const samples = parseSamples()
      const res = await runModeComparison({
        samples,
        modes: ['dense', 'sparse', 'hybrid'],
        top_k: evalTopK,
        rerank: evalRerank,
      })
      setCompareReport(res)
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : 'Comparison failed')
    } finally {
      setEvalRunning(false)
    }
  }

  const handleToggleVisibility = async (doc: AdminDocumentItem) => {
    try {
      const updated = await toggleDocumentVisibility(doc.id, !doc.is_global)
      setDocs((prev) => prev.map((d) => (d.id === updated.id ? updated : d)))
    } catch {
      // ignore
    }
  }

  const selectedDoc = docs.find((d) => d.id === inspectDocId)

  return (
    <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-8">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Sub-nav header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div
            className="relative flex rounded-xl border p-1"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
            }}
          >
            {(
              [
                { id: 'overview', label: 'Metrics & Performance', Icon: BarChart3 },
                { id: 'eval', label: 'Eval Lab', Icon: FlaskConical },
                { id: 'chunks', label: 'Corpus & Chunks', Icon: FileSearch },
              ] as const
            ).map(({ id, label, Icon }) => {
              const active = subTab === id
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => {
                    if (id === 'chunks' && inspectDocId) setChunksLoading(true)
                    setSubTab(id)
                  }}
                  className="relative z-10 flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors"
                  style={{
                    color: active ? 'var(--text-primary)' : 'var(--text-muted)',
                  }}
                >
                  {active && (
                    <motion.span
                      layoutId="admin-subtab"
                      transition={SPRING_SNAPPY}
                      className="absolute inset-0 -z-10 rounded-lg"
                      style={{ backgroundColor: 'var(--bg-subtle)' }}
                    />
                  )}
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                </button>
              )
            })}
          </div>

          <button
            type="button"
            onClick={() => {
              void loadOverview()
              void loadDocsList()
            }}
            className="flex cursor-pointer items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-opacity hover:opacity-80"
            style={{
              borderColor: 'var(--border-hairline)',
              backgroundColor: 'var(--bg-surface)',
              color: 'var(--text-muted)',
            }}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loadingOverview ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>

        {/* OVERVIEW TAB */}
        {subTab === 'overview' && (
          <div className="space-y-6">
            {overviewError && (
              <div
                className="rounded-xl border px-4 py-3 text-xs"
                style={{
                  backgroundColor: 'var(--status-rose-soft)',
                  borderColor: 'var(--status-rose)',
                  color: 'var(--status-rose)',
                }}
              >
                {overviewError}
              </div>
            )}

            <FadeUp>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {[
                  {
                    label: 'Neon DB',
                    ok: readiness?.database.ok ?? false,
                    sub: readiness?.database.provider ?? 'postgresql',
                  },
                  {
                    label: 'LLM Provider',
                    ok: readiness?.llm_provider.ok ?? false,
                    sub:
                      metrics?.providers.llm_model ??
                      readiness?.llm_provider.model ??
                      'configured',
                  },
                  {
                    label: 'Embedding Provider',
                    ok: readiness?.embed_provider.ok ?? false,
                    sub: metrics
                      ? `${metrics.providers.embed_model} (${metrics.providers.embed_dimension}d)`
                      : readiness?.embed_provider.model ?? 'configured',
                  },
                  {
                    label: 'Reranker',
                    ok: true,
                    sub: metrics?.providers.reranker_model ?? 'cross-encoder',
                  },
                ].map((item) => (
                  <div
                    key={item.label}
                    className="flex items-center justify-between rounded-xl border px-4 py-3"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  >
                    <div className="min-w-0">
                      <p className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                        {item.label}
                      </p>
                      <p className="font-mono-tabular mt-0.5 truncate text-xs font-medium">
                        {item.sub}
                      </p>
                    </div>
                    <StatusPulse status={item.ok ? 'ok' : 'error'} />
                  </div>
                ))}
              </div>
            </FadeUp>

            {metrics && (
              <>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
                  <FadeUp delay={0.03}>
                    <KpiCard
                      title="Indexed Corpus"
                      value={`${metrics.total_documents} docs`}
                      subtitle={`${metrics.embedded_chunks} / ${metrics.total_chunks} chunks embedded`}
                    />
                  </FadeUp>
                  <FadeUp delay={0.06}>
                    <KpiCard
                      title="Latency till TTFT"
                      value={
                        metrics.avg_ttft_ms > 0
                          ? `${Math.round(metrics.avg_ttft_ms)} ms`
                          : '—'
                      }
                      subtitle={
                        metrics.p95_ttft_ms > 0
                          ? `p95: ${Math.round(metrics.p95_ttft_ms)} ms`
                          : 'no TTFT samples yet'
                      }
                    />
                  </FadeUp>
                  <FadeUp delay={0.09}>
                    <KpiCard
                      title="Latency (Avg / p95)"
                      value={`${Math.round(metrics.avg_latency_ms)} ms`}
                      subtitle={`p95: ${Math.round(metrics.p95_latency_ms)} ms`}
                    />
                  </FadeUp>
                  <FadeUp delay={0.12}>
                    <KpiCard
                      title="Tokens Consumed"
                      value={metrics.total_tokens.toLocaleString()}
                      subtitle={`${metrics.total_prompt_tokens.toLocaleString()} in / ${metrics.total_completion_tokens.toLocaleString()} out`}
                    />
                  </FadeUp>
                  <FadeUp delay={0.15}>
                    <KpiCard
                      title="Queries & No-Context"
                      value={`${metrics.total_queries} runs`}
                      subtitle={`${(metrics.no_context_rate * 100).toFixed(1)}% no-context (${metrics.jobs.failed} failed jobs)`}
                    />
                  </FadeUp>
                </div>

                <FadeUp delay={0.15}>
                  <div
                    className="rounded-xl border p-4"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  >
                    <div className="mb-3 flex items-center justify-between">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                        Retrieval Mode Usage
                      </h3>
                      <span className="font-mono-tabular text-xs text-[var(--text-muted)]">
                        {metrics.total_queries} total
                      </span>
                    </div>
                    <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                      {(
                        [
                          {
                            label: 'Hybrid (RRF)',
                            count: metrics.mode_counts.hybrid,
                            color: 'var(--accent)',
                          },
                          {
                            label: 'Dense (pgvector)',
                            count: metrics.mode_counts.dense,
                            color: 'var(--chart-blue)',
                          },
                          {
                            label: 'Sparse (FTS)',
                            count: metrics.mode_counts.sparse,
                            color: 'var(--status-amber)',
                          },
                        ] as const
                      ).map((m) => (
                        <div key={m.label} className="space-y-1.5">
                          <div className="flex justify-between text-xs">
                            <span className="text-[var(--text-muted)]">{m.label}</span>
                            <span className="font-mono-tabular font-medium">{m.count}</span>
                          </div>
                          <AnimatedBar
                            value={m.count}
                            max={Math.max(1, metrics.total_queries)}
                            color={m.color}
                          />
                        </div>
                      ))}
                    </div>
                  </div>
                </FadeUp>
              </>
            )}

            <FadeUp delay={0.18}>
              <div
                className="overflow-hidden rounded-xl border"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                }}
              >
                <div
                  className="flex items-center justify-between border-b px-4 py-3"
                  style={{ borderColor: 'var(--border-hairline)' }}
                >
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Recent Query Audit Log
                  </h3>
                  <span className="font-mono-tabular text-xs text-[var(--text-muted)]">
                    Last {logs.length} requests
                  </span>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr
                        className="border-b text-[11px] uppercase tracking-wider text-[var(--text-muted)]"
                        style={{ borderColor: 'var(--border-hairline)' }}
                      >
                        <th className="px-4 py-2.5 font-medium">Query</th>
                        <th className="px-3 py-2.5 font-medium">Mode</th>
                        <th className="px-3 py-2.5 font-medium">Hits / Cited</th>
                        <th className="px-3 py-2.5 font-medium">Tokens</th>
                        <th className="px-3 py-2.5 font-medium">TTFT</th>
                        <th className="px-3 py-2.5 font-medium">Latency</th>
                        <th className="px-3 py-2.5 font-medium">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {logs.map((log) => (
                        <tr
                          key={log.id}
                          className="border-b last:border-b-0 hover:bg-[var(--bg-subtle)]"
                          style={{ borderColor: 'var(--border-hairline)' }}
                        >
                          <td className="max-w-xs truncate px-4 py-2.5 font-medium">
                            {log.query_text}
                          </td>
                          <td className="px-3 py-2.5">
                            <span
                              className="font-mono-tabular rounded px-1.5 py-0.5 text-[11px]"
                              style={{ backgroundColor: 'var(--bg-subtle)' }}
                            >
                              {log.mode}
                              {log.reranked ? '+rerank' : ''}
                            </span>
                          </td>
                          <td className="font-mono-tabular px-3 py-2.5 text-[var(--text-muted)]">
                            {log.retrieved_count} / {log.cited_count}
                          </td>
                          <td className="font-mono-tabular px-3 py-2.5 text-[var(--text-muted)]">
                            {log.total_tokens}
                          </td>
                          <td className="font-mono-tabular px-3 py-2.5 text-[var(--text-muted)]">
                            {log.ttft_ms != null ? `${Math.round(log.ttft_ms)} ms` : '—'}
                          </td>
                          <td className="font-mono-tabular px-3 py-2.5">
                            {Math.round(log.latency_ms)} ms
                          </td>
                          <td className="px-3 py-2.5">
                            <span
                              className="rounded-full px-2 py-0.5 text-[10px] font-medium"
                              style={{
                                backgroundColor: log.no_context
                                  ? 'var(--status-amber-soft)'
                                  : 'var(--accent-soft)',
                                color: log.no_context
                                  ? 'var(--status-amber)'
                                  : 'var(--accent)',
                              }}
                            >
                              {log.no_context ? 'no-context' : 'grounded'}
                            </span>
                          </td>
                        </tr>
                      ))}
                      {logs.length === 0 && (
                        <tr>
                          <td
                            colSpan={7}
                            className="px-4 py-8 text-center text-xs text-[var(--text-muted)]"
                          >
                            No queries logged yet.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </FadeUp>
          </div>
        )}

        {/* EVAL LAB TAB */}
        {subTab === 'eval' && (
          <div className="space-y-6">
            {savedBenchmarks.length > 0 && (
              <FadeUp>
                <div className="space-y-4">
                  {savedBenchmarks.map((bench) => {
                    const slices =
                      sliceView === 'tag' ? bench.slices_by_tag : bench.slices_by_complexity
                    return (
                      <div
                        key={`${bench.benchmark_id}-${bench.evaluated_at}`}
                        className="space-y-4 rounded-xl border p-5"
                        style={{
                          backgroundColor: 'var(--bg-surface)',
                          borderColor: 'var(--border-hairline)',
                        }}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <div>
                            <div className="flex flex-wrap items-center gap-2">
                              <span
                                className="rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider"
                                style={{
                                  backgroundColor: 'var(--accent-soft)',
                                  color: 'var(--accent)',
                                }}
                              >
                                {bench.contextualized ? 'Contextualized + E2E' : 'Zero-Cost Retrieval'}{' '}
                                · ${bench.llm_cost_usd.toFixed(4)} Cost
                              </span>
                              <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
                                {new Date(bench.evaluated_at).toLocaleString()}
                              </span>
                            </div>
                            <h3 className="mt-1.5 text-sm font-semibold">
                              {bench.dataset} ({bench.sample_count}
                              {bench.unanswerable_count ? ` + ${bench.unanswerable_count} undeflect` : ''}{' '}
                              queries / {bench.indexed_passages.toLocaleString()} passages, top-{bench.top_k})
                            </h3>
                            <p className="font-mono-tabular mt-0.5 text-[11px] text-[var(--text-muted)]">
                              {bench.embed_model} ({bench.embed_dimension}d) · {bench.reranker_model}
                              {bench.llm_model ? ` · ${bench.llm_model}` : ''}
                            </p>
                          </div>

                        <div
                          className="flex rounded-lg border p-0.5 text-[11px]"
                          style={{
                            backgroundColor: 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                          }}
                        >
                          <button
                            type="button"
                            onClick={() => setSliceView('tag')}
                            className="cursor-pointer rounded-md px-2.5 py-1 font-medium"
                            style={{
                              backgroundColor:
                                sliceView === 'tag' ? 'var(--bg-surface)' : 'transparent',
                              color:
                                sliceView === 'tag'
                                  ? 'var(--text-primary)'
                                  : 'var(--text-muted)',
                            }}
                          >
                            By Domain Tag
                          </button>
                          <button
                            type="button"
                            onClick={() => setSliceView('complexity')}
                            className="cursor-pointer rounded-md px-2.5 py-1 font-medium"
                            style={{
                              backgroundColor:
                                sliceView === 'complexity' ? 'var(--bg-surface)' : 'transparent',
                              color:
                                sliceView === 'complexity'
                                  ? 'var(--text-primary)'
                                  : 'var(--text-muted)',
                            }}
                          >
                            By Complexity
                          </button>
                        </div>
                      </div>

                      {/* End-to-End RAG Metrics (Attribution F1, Deflection, Faithfulness, RAF) */}
                      {bench.rag_metrics && (
                        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                          <KpiCard
                            title="Attribution F1"
                            value={`${(bench.rag_metrics.attribution_f1 * 100).toFixed(1)}%`}
                            subtitle={`P ${(bench.rag_metrics.citation_precision * 100).toFixed(0)}% / R ${(bench.rag_metrics.citation_recall * 100).toFixed(0)}%`}
                          />
                          <KpiCard
                            title="Deflection Rate"
                            value={
                              bench.rag_metrics.deflection_rate !== null
                                ? `${(bench.rag_metrics.deflection_rate * 100).toFixed(1)}%`
                                : 'n/a'
                            }
                            subtitle={`False abstain: ${(bench.rag_metrics.false_abstention_rate * 100).toFixed(1)}%`}
                          />
                          <KpiCard
                            title="Faithfulness"
                            value={`${(bench.rag_metrics.avg_faithfulness * 100).toFixed(1)}%`}
                            subtitle="Groundedness judge"
                          />
                          <KpiCard
                            title="RAF Correctness"
                            value={
                              bench.rag_metrics.avg_raf_correctness !== null
                                ? `${(bench.rag_metrics.avg_raf_correctness * 100).toFixed(1)}%`
                                : 'n/a'
                            }
                            subtitle="vs Gold Answer"
                          />
                          <KpiCard
                            title="E2E Latency"
                            value={`${Math.round(bench.rag_metrics.avg_e2e_latency_ms)} ms`}
                            subtitle={`${bench.rag_metrics.evaluated_queries} queries`}
                          />
                          <KpiCard
                            title="Raw → Contextualized"
                            value={(() => {
                              const rawR = bench.raw_modes?.find((m) => m.mode === 'hybrid+rerank')?.answer_recall_at_k
                              const ctxR = bench.modes.find((m) => m.mode === 'hybrid+rerank')?.answer_recall_at_k
                              if (rawR == null || ctxR == null) return 'n/a'
                              const diff = (ctxR - rawR) * 100
                              return `${diff >= 0 ? '+' : ''}${diff.toFixed(1)}%`
                            })()}
                            subtitle="Ans Recall@5 delta"
                          />
                        </div>
                      )}

                      {/* Mode Comparison Table */}
                      <div className="overflow-x-auto rounded-lg border" style={{ borderColor: 'var(--border-hairline)' }}>
                        <table className="w-full text-left text-xs">
                          <thead>
                            <tr
                              className="border-b text-[11px] uppercase tracking-wider text-[var(--text-muted)]"
                              style={{
                                backgroundColor: 'var(--bg-canvas)',
                                borderColor: 'var(--border-hairline)',
                              }}
                            >
                              <th className="px-3 py-2 font-medium">Mode</th>
                              <th className="px-3 py-2 font-medium">Hit@{bench.top_k}</th>
                              <th className="px-3 py-2 font-medium">Recall@{bench.top_k}</th>
                              <th className="px-3 py-2 font-medium">Answer Recall</th>
                              <th className="px-3 py-2 font-medium">MRR</th>
                              <th className="px-3 py-2 font-medium">NDCG@{bench.top_k}</th>
                              <th className="px-3 py-2 font-medium">Distractor Rate</th>
                              <th className="px-3 py-2 font-medium">Avg / p95</th>
                            </tr>
                          </thead>
                          <tbody>
                            {bench.modes.map((m) => (
                              <tr
                                key={m.mode}
                                className="border-b last:border-b-0"
                                style={{ borderColor: 'var(--border-hairline)' }}
                              >
                                <td className="px-3 py-2 font-medium">
                                  <span
                                    className="font-mono-tabular rounded px-1.5 py-0.5 text-[11px]"
                                    style={{
                                      backgroundColor:
                                        m.mode === 'hybrid+rerank'
                                          ? 'var(--accent-soft)'
                                          : 'var(--bg-subtle)',
                                      color:
                                        m.mode === 'hybrid+rerank'
                                          ? 'var(--accent)'
                                          : 'var(--text-primary)',
                                    }}
                                  >
                                    {m.mode}
                                  </span>
                                </td>
                                <td className="font-mono-tabular px-3 py-2">
                                  {(m.hit_rate_at_k * 100).toFixed(1)}%
                                </td>
                                <td className="font-mono-tabular px-3 py-2 font-semibold" style={{ color: 'var(--accent)' }}>
                                  {(m.recall_at_k * 100).toFixed(1)}%
                                </td>
                                <td className="font-mono-tabular px-3 py-2">
                                  {(m.answer_recall_at_k * 100).toFixed(1)}%
                                </td>
                                <td className="font-mono-tabular px-3 py-2">{m.mrr.toFixed(3)}</td>
                                <td className="font-mono-tabular px-3 py-2">
                                  {m.ndcg_at_k.toFixed(3)}
                                </td>
                                <td className="font-mono-tabular px-3 py-2 text-[var(--text-muted)]">
                                  {(m.distractor_rate * 100).toFixed(1)}%
                                </td>
                                <td className="font-mono-tabular px-3 py-2 text-[var(--text-muted)]">
                                  {Math.round(m.avg_latency_ms)} / {Math.round(m.p95_latency_ms)} ms
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      {/* Slice Breakdown */}
                      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
                        {slices.map((s) => (
                          <div
                            key={s.slice}
                            className="rounded-lg border p-3 text-xs"
                            style={{
                              backgroundColor: 'var(--bg-canvas)',
                              borderColor: 'var(--border-hairline)',
                            }}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="truncate font-semibold">{s.slice}</span>
                              <span className="font-mono-tabular text-[10px] text-[var(--text-muted)]">
                                n={s.count}
                              </span>
                            </div>
                            <div className="font-mono-tabular mt-2 flex items-center justify-between text-[11px]">
                              <span className="text-[var(--text-muted)]">Recall@{bench.top_k}</span>
                              <span style={{ color: 'var(--accent)' }}>
                                {(s.recall_at_k * 100).toFixed(1)}%
                              </span>
                            </div>
                            <div className="mt-1">
                              <AnimatedBar
                                value={s.recall_at_k}
                                max={1}
                                color="var(--accent)"
                              />
                            </div>
                            <div className="font-mono-tabular mt-1.5 flex justify-between text-[10px] text-[var(--text-muted)]">
                              <span>MRR {s.mrr.toFixed(2)}</span>
                              <span>Ans {(s.answer_recall_at_k * 100).toFixed(0)}%</span>
                              <span>{Math.round(s.avg_latency_ms)} ms</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )
                })}
                </div>
              </FadeUp>
            )}

            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div
              className="space-y-4 rounded-xl border p-4 lg:col-span-5"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
              }}
            >
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Evaluation Dataset (JSON)
                </h3>
                <span className="text-[11px] text-[var(--text-muted)]">
                  expected_substrings or chunk_ids
                </span>
              </div>

              <textarea
                rows={12}
                value={evalJson}
                onChange={(e) => setEvalJson(e.target.value)}
                className="font-mono-tabular w-full rounded-xl border p-3 text-xs leading-relaxed outline-none"
                style={{
                  backgroundColor: 'var(--bg-canvas)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--text-primary)',
                }}
              />

              <div className="grid grid-cols-3 gap-2 text-xs">
                <div>
                  <label className="mb-1 block text-[11px] text-[var(--text-muted)]">
                    Mode
                  </label>
                  <select
                    value={evalMode}
                    onChange={(e) => setEvalMode(e.target.value as RetrievalMode)}
                    className="w-full rounded-lg border px-2 py-1.5 outline-none"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  >
                    <option value="hybrid">hybrid</option>
                    <option value="dense">dense</option>
                    <option value="sparse">sparse</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-[var(--text-muted)]">
                    Top K
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={50}
                    value={evalTopK}
                    onChange={(e) => setEvalTopK(Number(e.target.value) || 5)}
                    className="font-mono-tabular w-full rounded-lg border px-2 py-1.5 outline-none"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  />
                </div>
                <div className="flex flex-col justify-end gap-1.5">
                  <label className="flex cursor-pointer items-center gap-1.5 text-[11px]">
                    <input
                      type="checkbox"
                      checked={evalRerank}
                      onChange={(e) => setEvalRerank(e.target.checked)}
                    />
                    Rerank
                  </label>
                  <label className="flex cursor-pointer items-center gap-1.5 text-[11px]">
                    <input
                      type="checkbox"
                      checked={evalGen}
                      onChange={(e) => setEvalGen(e.target.checked)}
                    />
                    LLM Judge
                  </label>
                </div>
              </div>

              {evalError && (
                <p
                  className="rounded-lg px-3 py-2 text-xs"
                  style={{
                    backgroundColor: 'var(--status-rose-soft)',
                    color: 'var(--status-rose)',
                  }}
                >
                  {evalError}
                </p>
              )}

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={evalRunning}
                  onClick={() => void handleRunEval()}
                  className="flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium text-white disabled:opacity-50"
                  style={{ backgroundColor: 'var(--accent)' }}
                >
                  <Play className="h-3.5 w-3.5" />
                  {evalRunning ? 'Running...' : 'Run Eval'}
                </button>
                <button
                  type="button"
                  disabled={evalRunning}
                  onClick={() => void handleCompareModes()}
                  className="flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium disabled:opacity-50"
                  style={{
                    borderColor: 'var(--border-hairline)',
                    backgroundColor: 'var(--bg-subtle)',
                  }}
                >
                  Compare All Modes
                </button>
              </div>
            </div>

            <div className="space-y-4 lg:col-span-7">
              {!singleReport && !compareReport && (
                <div
                  className="flex h-full min-h-[260px] flex-col items-center justify-center rounded-xl border p-8 text-center"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                  }}
                >
                  <FlaskConical className="mb-2 h-6 w-6 text-[var(--text-muted)]" />
                  <p className="text-sm font-medium">Run a benchmark</p>
                  <p className="mt-1 max-w-sm text-xs text-[var(--text-muted)]">
                    Test retrieval metrics or compare Dense, Sparse, and Hybrid pipelines
                    side-by-side.
                  </p>
                </div>
              )}

              {compareReport && (
                <FadeUp>
                  <div
                    className="space-y-4 rounded-xl border p-4"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  >
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      Mode Comparison (Dense vs Sparse vs Hybrid)
                    </h3>

                    {(
                      [
                        { label: 'Hit Rate @ K', key: 'avg_hit_rate' },
                        { label: 'Recall @ K', key: 'avg_recall_at_k' },
                        { label: 'MRR', key: 'mrr' },
                        { label: 'NDCG @ K', key: 'avg_ndcg_at_k' },
                      ] as const
                    ).map((metric) => (
                      <div key={metric.key} className="space-y-1.5">
                        <p className="text-xs font-medium">{metric.label}</p>
                        <div className="space-y-1.5">
                          {Object.entries(compareReport.reports).map(([mName, rep]) => {
                            const val = rep[metric.key]
                            const barColor =
                              mName === 'hybrid'
                                ? 'var(--accent)'
                                : mName === 'dense'
                                  ? 'var(--chart-blue)'
                                  : 'var(--status-amber)'
                            return (
                              <div key={mName} className="flex items-center gap-3 text-xs">
                                <span className="w-14 capitalize text-[var(--text-muted)]">
                                  {mName}
                                </span>
                                <div className="flex-1">
                                  <AnimatedBar value={val} max={1} color={barColor} />
                                </div>
                                <span className="font-mono-tabular w-12 text-right font-medium">
                                  {(val * 100).toFixed(0)}%
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    ))}
                  </div>
                </FadeUp>
              )}

              {singleReport && (
                <FadeUp>
                  <div className="space-y-4">
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                      <KpiCard
                        title="Hit Rate"
                        value={`${(singleReport.avg_hit_rate * 100).toFixed(0)}%`}
                        subtitle={`top-${singleReport.top_k}`}
                      />
                      <KpiCard
                        title="MRR"
                        value={singleReport.mrr.toFixed(3)}
                        subtitle="first-hit rank"
                      />
                      <KpiCard
                        title="NDCG"
                        value={singleReport.avg_ndcg_at_k.toFixed(3)}
                        subtitle="rank quality"
                      />
                      <KpiCard
                        title="Retrieval"
                        value={`${Math.round(singleReport.avg_retrieval_ms)} ms`}
                        subtitle={singleReport.mode}
                      />
                    </div>

                    {singleReport.avg_faithfulness !== null && (
                      <div
                        className="grid grid-cols-1 gap-3 rounded-xl border p-4 sm:grid-cols-3"
                        style={{
                          backgroundColor: 'var(--bg-surface)',
                          borderColor: 'var(--border-hairline)',
                        }}
                      >
                        <div>
                          <p className="text-[11px] uppercase text-[var(--text-muted)]">
                            Faithfulness
                          </p>
                          <p
                            className="font-mono-tabular mt-1 text-lg font-semibold"
                            style={{ color: 'var(--accent)' }}
                          >
                            {(singleReport.avg_faithfulness * 100).toFixed(0)}%
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] uppercase text-[var(--text-muted)]">
                            Relevance
                          </p>
                          <p className="font-mono-tabular mt-1 text-lg font-semibold">
                            {((singleReport.avg_answer_relevance ?? 0) * 100).toFixed(0)}%
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] uppercase text-[var(--text-muted)]">
                            Correctness
                          </p>
                          <p className="font-mono-tabular mt-1 text-lg font-semibold">
                            {singleReport.avg_answer_correctness !== null
                              ? `${(singleReport.avg_answer_correctness * 100).toFixed(0)}%`
                              : 'n/a'}
                          </p>
                        </div>
                      </div>
                    )}

                    <div
                      className="space-y-2 rounded-xl border p-4"
                      style={{
                        backgroundColor: 'var(--bg-surface)',
                        borderColor: 'var(--border-hairline)',
                      }}
                    >
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                        Per-Query Breakdown
                      </h4>
                      {singleReport.results.map((item, i) => (
                        <div
                          key={i}
                          className="rounded-lg border p-3 text-xs"
                          style={{
                            backgroundColor: 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                          }}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-medium">{item.query}</span>
                            <span
                              className="font-mono-tabular shrink-0 rounded px-1.5 py-0.5 text-[11px]"
                              style={{
                                backgroundColor:
                                  item.hit_at_k > 0
                                    ? 'var(--accent-soft)'
                                    : 'var(--status-rose-soft)',
                                color:
                                  item.hit_at_k > 0
                                    ? 'var(--accent)'
                                    : 'var(--status-rose)',
                              }}
                            >
                              MRR {item.mrr.toFixed(2)}
                            </span>
                          </div>
                          {item.answer && (
                            <p className="mt-1.5 text-[var(--text-muted)]">{item.answer}</p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                </FadeUp>
              )}
            </div>
          </div>
          </div>
        )}

        {/* CORPUS & CHUNK INSPECTOR TAB */}
        {subTab === 'chunks' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-3">
                <Database className="h-4 w-4 text-[var(--text-muted)]" />
                <select
                  value={inspectDocId}
                  onChange={(e) => {
                    setChunksLoading(true)
                    setInspectDocId(e.target.value)
                  }}
                  className="rounded-lg border px-3 py-1.5 text-xs outline-none"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                  }}
                >
                  {docs.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.chunk_count} chunks) {d.is_global ? '[global]' : '[private]'}
                    </option>
                  ))}
                </select>
                {chunksData && (
                  <span className="font-mono-tabular text-xs text-[var(--text-muted)]">
                    Showing {chunksData.chunks.length} of {chunksData.total} chunks
                  </span>
                )}
              </div>

              {selectedDoc && (
                <button
                  type="button"
                  onClick={() => void handleToggleVisibility(selectedDoc)}
                  className="flex cursor-pointer items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors"
                  style={{
                    borderColor: selectedDoc.is_global
                      ? 'var(--accent)'
                      : 'var(--border-hairline)',
                    backgroundColor: selectedDoc.is_global
                      ? 'var(--accent-soft)'
                      : 'var(--bg-surface)',
                    color: selectedDoc.is_global ? 'var(--accent)' : 'var(--text-primary)',
                  }}
                >
                  {selectedDoc.is_global ? (
                    <>
                      <Globe className="h-3.5 w-3.5" />
                      Shared Globally (Click to Make Private)
                    </>
                  ) : (
                    <>
                      <Lock className="h-3.5 w-3.5" />
                      Private to Owner (Click to Share Globally)
                    </>
                  )}
                </button>
              )}
            </div>

            {chunksLoading && (
              <p className="text-xs text-[var(--text-muted)]">Loading chunks...</p>
            )}

            {!chunksLoading && chunksData && (
              <div className="space-y-3">
                {chunksData.chunks.map((c) => (
                  <div
                    key={c.id}
                    className="rounded-xl border p-4"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  >
                    <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                      <div className="flex items-center gap-2">
                        <span
                          className="font-mono-tabular rounded px-1.5 py-0.5 text-[11px] font-semibold"
                          style={{
                            backgroundColor: 'var(--accent-soft)',
                            color: 'var(--accent)',
                          }}
                        >
                          Chunk #{c.chunk_index ?? 0}
                        </span>
                        <span className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
                          {c.token_count ?? 0} tokens
                        </span>
                      </div>
                      <span
                        className="flex items-center gap-1 text-[11px]"
                        style={{
                          color: c.has_embedding ? 'var(--accent)' : 'var(--status-amber)',
                        }}
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        {c.has_embedding ? 'Embedded' : 'Missing embedding'}
                      </span>
                    </div>

                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                      <div
                        className="rounded-lg border p-3"
                        style={{
                          backgroundColor: 'var(--bg-canvas)',
                          borderColor: 'var(--border-hairline)',
                        }}
                      >
                        <p className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                          Raw Content (Cited to User)
                        </p>
                        <p className="text-xs leading-relaxed">{c.content}</p>
                      </div>
                      <div
                        className="rounded-lg border p-3"
                        style={{
                          backgroundColor: 'var(--bg-canvas)',
                          borderColor: 'var(--border-hairline)',
                        }}
                      >
                        <p className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--accent)]">
                          Contextualized Text (Embedded + FTS)
                        </p>
                        <p className="text-xs leading-relaxed text-[var(--text-muted)]">
                          {c.contextualized_text ?? '(not contextualized)'}
                        </p>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

function KpiCard({
  title,
  value,
  subtitle,
}: {
  title: string
  value: string
  subtitle: string
}) {
  return (
    <div
      className="rounded-xl border p-4"
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderColor: 'var(--border-hairline)',
      }}
    >
      <p className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
        {title}
      </p>
      <p className="font-mono-tabular mt-1.5 text-2xl font-semibold tracking-tight">
        {value}
      </p>
      <p className="font-mono-tabular mt-1 text-xs text-[var(--text-muted)]">{subtitle}</p>
    </div>
  )
}
