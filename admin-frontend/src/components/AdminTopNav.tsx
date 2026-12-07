import { SignedIn, UserButton } from '@clerk/clerk-react'
import { Moon, Shield, Sun } from 'lucide-react'
import type { ReadinessResponse } from '../types/api'
import { StatusPulse } from './MotionPrimitives'

interface AdminTopNavProps {
  theme: 'dark' | 'light'
  onToggleTheme: () => void
  readiness: ReadinessResponse | null
  clerkConfigured?: boolean
  userEmail?: string | null
  isAdmin?: boolean
}

export function AdminTopNav({
  theme,
  onToggleTheme,
  readiness,
  clerkConfigured = true,
  userEmail,
  isAdmin,
}: AdminTopNavProps) {
  const healthState: 'ok' | 'pending' | 'error' = !readiness
    ? 'pending'
    : readiness.status === 'ready'
      ? 'ok'
      : readiness.status === 'degraded'
        ? 'pending'
        : 'error'

  return (
    <header
      className="flex h-[52px] shrink-0 items-center justify-between border-b px-4 sm:px-6"
      style={{
        backgroundColor: 'var(--bg-surface)',
        borderColor: 'var(--border-hairline)',
      }}
    >
      <div className="flex items-center gap-2.5">
        <Shield className="h-4 w-4" style={{ color: 'var(--accent)' }} />
        <span className="text-sm font-semibold tracking-tight">Contextual RAG</span>
        <span
          className="font-mono-tabular rounded-md px-1.5 py-0.5 text-[10px] font-semibold uppercase"
          style={{
            backgroundColor: 'var(--accent-soft)',
            color: 'var(--accent)',
          }}
        >
          Admin
        </span>
      </div>

      <div className="flex items-center gap-2.5">
        {clerkConfigured && (
          <SignedIn>
            <div className="flex items-center gap-2">
              {userEmail && (
                <div
                  className="hidden items-center gap-2 rounded-full border px-2.5 py-1 text-xs sm:flex"
                  style={{
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-primary)',
                  }}
                >
                  <span className="max-w-[160px] truncate">{userEmail}</span>
                  {isAdmin && (
                    <span
                      className="font-mono-tabular rounded px-1 text-[10px] font-medium"
                      style={{
                        backgroundColor: 'var(--accent-soft)',
                        color: 'var(--accent)',
                      }}
                    >
                      admin
                    </span>
                  )}
                </div>
              )}
              <UserButton afterSignOutUrl="/" />
            </div>
          </SignedIn>
        )}

        <div
          className="hidden items-center gap-2 rounded-full border px-2.5 py-1 text-xs sm:flex"
          style={{
            borderColor: 'var(--border-hairline)',
            color: 'var(--text-muted)',
          }}
          title={
            readiness
              ? `DB: ${readiness.database.ok ? 'ok' : 'down'} | LLM: ${readiness.llm_provider.model ?? 'n/a'}`
              : 'Checking backend...'
          }
        >
          <StatusPulse status={healthState} />
          <span className="capitalize">{readiness?.status ?? 'checking'}</span>
        </div>

        <button
          type="button"
          onClick={onToggleTheme}
          className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg border transition-colors hover:opacity-80"
          style={{
            borderColor: 'var(--border-hairline)',
            color: 'var(--text-muted)',
          }}
          title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
        >
          {theme === 'dark' ? (
            <Sun className="h-3.5 w-3.5" />
          ) : (
            <Moon className="h-3.5 w-3.5" />
          )}
        </button>
      </div>
    </header>
  )
}
