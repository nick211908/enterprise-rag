import { SignOutButton, SignedIn, SignedOut, useAuth, useUser } from '@clerk/clerk-react'
import { KeyRound, ShieldAlert } from 'lucide-react'
import { MotionConfig } from 'motion/react'
import { useCallback, useEffect, useState } from 'react'
import { AdminAuthGate } from './components/AdminAuthGate'
import { AdminTopNav } from './components/AdminTopNav'
import { AdminWorkspace } from './components/AdminWorkspace'
import { fetchAuthMe, fetchReadiness } from './lib/api'
import { registerTokenGetter } from './lib/auth'
import type { AuthMeResponse, ReadinessResponse } from './types/api'

interface AppProps {
  clerkConfigured?: boolean
}

function ClerkAdminShell({
  theme,
  onToggleTheme,
  readiness,
}: {
  theme: 'dark' | 'light'
  onToggleTheme: () => void
  readiness: ReadinessResponse | null
}) {
  const { isLoaded, isSignedIn, getToken } = useAuth()
  const { user } = useUser()
  const [authMe, setAuthMe] = useState<AuthMeResponse | null>(null)
  const [roleLoading, setRoleLoading] = useState(false)
  const [authError, setAuthError] = useState<string | null>(null)

  registerTokenGetter(() => getToken())

  const verifyAdminRole = useCallback(async () => {
    if (!isSignedIn) {
      setAuthMe(null)
      setAuthError(null)
      return
    }
    setRoleLoading(true)
    setAuthError(null)
    try {
      const me = await fetchAuthMe()
      setAuthMe(me)
    } catch (err) {
      setAuthMe(null)
      setAuthError(err instanceof Error ? err.message : 'Unable to verify admin role')
    } finally {
      setRoleLoading(false)
    }
  }, [isSignedIn])

  useEffect(() => {
    registerTokenGetter(() => getToken())
    if (isLoaded) {
      void verifyAdminRole()
    }
    return () => registerTokenGetter(null)
  }, [getToken, isLoaded, verifyAdminRole])

  const clerkEmail = user?.primaryEmailAddress?.emailAddress ?? null
  const displayEmail = authMe?.email && !authMe.email.endsWith('@clerk.local')
    ? authMe.email
    : clerkEmail

  return (
    <div className="flex h-screen flex-col overflow-hidden">
      <AdminTopNav
        theme={theme}
        onToggleTheme={onToggleTheme}
        readiness={readiness}
        clerkConfigured
        userEmail={displayEmail}
        isAdmin={authMe?.is_admin ?? false}
      />

      {!isLoaded ? (
        <div className="flex flex-1 items-center justify-center text-xs text-[var(--text-muted)]">
          Checking Clerk session...
        </div>
      ) : (
        <>
          <SignedOut>
            <AdminAuthGate />
          </SignedOut>
          <SignedIn>
            {roleLoading ? (
              <div className="flex flex-1 items-center justify-center text-xs text-[var(--text-muted)]">
                Verifying admin privileges...
              </div>
            ) : !authMe?.is_admin ? (
              <div className="flex flex-1 items-center justify-center px-4">
                <div
                  className="w-full max-w-md rounded-2xl border p-6 text-center"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                  }}
                >
                  <div
                    className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-xl"
                    style={{
                      backgroundColor: 'var(--status-rose-soft)',
                      color: 'var(--status-rose)',
                    }}
                  >
                    <ShieldAlert className="h-5 w-5" />
                  </div>
                  <h2 className="text-base font-semibold">Admin Privileges Required</h2>
                  <p className="mt-1.5 text-xs text-[var(--text-muted)]">
                    Signed in as{' '}
                    <span className="font-medium text-[var(--text-primary)]">
                      {displayEmail ?? 'Clerk user'}
                    </span>{' '}
                    (role: <code className="font-mono-tabular">{authMe?.role ?? 'unknown'}</code>).
                    {authError ? ` (${authError})` : ''}
                  </p>
                  {displayEmail && (
                    <p
                      className="font-mono-tabular mt-3 rounded-lg border px-3 py-2 text-[11px] text-[var(--text-muted)]"
                      style={{
                        backgroundColor: 'var(--bg-canvas)',
                        borderColor: 'var(--border-hairline)',
                      }}
                    >
                      python scripts/set_admin.py {displayEmail}
                    </p>
                  )}
                  <div className="mt-4 flex justify-center gap-2">
                    <button
                      type="button"
                      onClick={() => void verifyAdminRole()}
                      className="cursor-pointer rounded-xl border px-4 py-2 text-xs font-medium"
                      style={{ borderColor: 'var(--border-hairline)' }}
                    >
                      Retry check
                    </button>
                    <SignOutButton>
                      <button
                        type="button"
                        className="cursor-pointer rounded-xl px-4 py-2 text-xs font-medium text-white"
                        style={{ backgroundColor: 'var(--status-rose)' }}
                      >
                        Sign out
                      </button>
                    </SignOutButton>
                  </div>
                </div>
              </div>
            ) : (
              <AdminWorkspace readiness={readiness} />
            )}
          </SignedIn>
        </>
      )}
    </div>
  )
}

export function App({ clerkConfigured = false }: AppProps) {
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    const saved = window.localStorage.getItem('rag_theme')
    return saved === 'light' ? 'light' : 'dark'
  })
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    window.localStorage.setItem('rag_theme', theme)
  }, [theme])

  useEffect(() => {
    let active = true
    const poll = async () => {
      try {
        const res = await fetchReadiness()
        if (active) setReadiness(res)
      } catch {
        if (active) setReadiness(null)
      }
    }
    void poll()
    const timer = window.setInterval(() => void poll(), 30_000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [])

  const toggleTheme = () => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))

  return (
    <MotionConfig reducedMotion="user">
      {clerkConfigured ? (
        <ClerkAdminShell
          theme={theme}
          onToggleTheme={toggleTheme}
          readiness={readiness}
        />
      ) : (
        <div className="flex h-screen flex-col overflow-hidden">
          <AdminTopNav
            theme={theme}
            onToggleTheme={toggleTheme}
            readiness={readiness}
            clerkConfigured={false}
          />
          <div className="flex flex-1 items-center justify-center px-4">
            <div
              className="w-full max-w-md rounded-2xl border p-6 text-center"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
              }}
            >
              <KeyRound className="mx-auto mb-3 h-6 w-6 text-[var(--accent)]" />
              <h1 className="text-base font-semibold">Configure Clerk Key</h1>
              <p className="mt-1.5 text-xs text-[var(--text-muted)]">
                Add <code className="font-mono-tabular">VITE_CLERK_PUBLISHABLE_KEY</code>{' '}
                to <code className="font-mono-tabular">admin-frontend/.env.local</code> and{' '}
                <code className="font-mono-tabular">CLERK_PUBLISHABLE_KEY</code> /{' '}
                <code className="font-mono-tabular">CLERK_SECRET_KEY</code> to{' '}
                <code className="font-mono-tabular">backend/.env</code> to enable Clerk login.
              </p>
            </div>
          </div>
        </div>
      )}
    </MotionConfig>
  )
}

export default App
