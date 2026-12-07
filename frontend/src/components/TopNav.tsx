import { SignedIn, UserButton } from '@clerk/clerk-react'
import { Moon, Sun } from 'lucide-react'
import type { ReadinessResponse } from '../types/api'
import { StatusPulse } from './MotionPrimitives'

interface TopNavProps {
  theme: 'dark' | 'light'
  onToggleTheme: () => void
  readiness: ReadinessResponse | null
  clerkConfigured?: boolean
  userEmail?: string | null
}

export function TopNav({
  theme,
  onToggleTheme,
  readiness,
  clerkConfigured = true,
  userEmail,
}: TopNavProps) {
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
        <span
          className="inline-flex h-2.5 w-2.5 rounded-full"
          style={{ backgroundColor: 'var(--accent)' }}
        />
        <span className="text-sm font-semibold tracking-tight">Contextual RAG</span>
      </div>

      <div className="flex items-center gap-2.5">
        {clerkConfigured && (
          <SignedIn>
            <div className="flex items-center gap-2">
              {userEmail && (
                <span
                  className="hidden max-w-[180px] truncate rounded-full border px-2.5 py-1 text-xs sm:inline-block"
                  style={{
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-primary)',
                  }}
                >
                  {userEmail}
                </span>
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
