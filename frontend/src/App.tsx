import { SignedIn, SignedOut, useAuth, useUser } from '@clerk/clerk-react'
import { KeyRound } from 'lucide-react'
import { MotionConfig } from 'motion/react'
import { useEffect, useState } from 'react'
import { AuthGate } from './components/AuthGate'
import { TopNav } from './components/TopNav'
import { UserWorkspace } from './components/UserWorkspace'
import { fetchReadiness } from './lib/api'
import { registerTokenGetter } from './lib/auth'
import type { ReadinessResponse } from './types/api'

interface AppProps {
  clerkConfigured?: boolean
}

function ClerkWorkspace({
  theme,
  onToggleTheme,
  readiness,
}: {
  theme: 'dark' | 'light'
  onToggleTheme: () => void
  readiness: ReadinessResponse | null
}) {
  const { isLoaded, getToken } = useAuth()
  const { user } = useUser()

  registerTokenGetter(() => getToken())

  useEffect(() => {
    registerTokenGetter(() => getToken())
    return () => registerTokenGetter(null)
  }, [getToken])

  const userEmail = user?.primaryEmailAddress?.emailAddress ?? null

  return (
    <div className="flex h-screen flex-col overflow-hidden">
      <TopNav
        theme={theme}
        onToggleTheme={onToggleTheme}
        readiness={readiness}
        clerkConfigured
        userEmail={userEmail}
      />
      {!isLoaded ? (
        <div className="flex flex-1 items-center justify-center text-xs text-[var(--text-muted)]">
          Checking Clerk session...
        </div>
      ) : (
        <>
          <SignedOut>
            <AuthGate />
          </SignedOut>
          <SignedIn>
            <UserWorkspace />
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
        <ClerkWorkspace
          theme={theme}
          onToggleTheme={toggleTheme}
          readiness={readiness}
        />
      ) : (
        <div className="flex h-screen flex-col overflow-hidden">
          <TopNav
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
                to <code className="font-mono-tabular">frontend/.env.local</code> and{' '}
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
