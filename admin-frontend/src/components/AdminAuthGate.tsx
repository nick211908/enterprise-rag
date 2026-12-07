import { SignIn } from '@clerk/clerk-react'
import { ShieldCheck } from 'lucide-react'
import { motion } from 'motion/react'
import { EASE_OUT_SMOOTH } from './MotionPrimitives'

export function AdminAuthGate() {
  const clerkAppearance = {
    variables: {
      colorPrimary: '#22c55e',
      colorText: 'var(--text-primary)',
      colorTextSecondary: 'var(--text-muted)',
      colorBackground: 'var(--bg-surface)',
      colorInputBackground: 'var(--bg-canvas)',
      colorInputText: 'var(--text-primary)',
      borderRadius: '0.75rem',
    },
    elements: {
      rootBox: 'w-full flex justify-center',
      card: 'shadow-none border border-[var(--border-hairline)] bg-[var(--bg-surface)]',
      footer: 'hidden',
    },
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col items-center justify-center overflow-y-auto px-4 py-8">
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.25, ease: EASE_OUT_SMOOTH }}
        className="flex w-full max-w-md flex-col items-center"
      >
        <div className="mb-4 text-center">
          <div
            className="mx-auto mb-2.5 flex h-10 w-10 items-center justify-center rounded-xl border"
            style={{
              backgroundColor: 'var(--accent-soft)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--accent)',
            }}
          >
            <ShieldCheck className="h-5 w-5" />
          </div>
          <h1 className="text-lg font-semibold tracking-tight">Admin Console</h1>
          <p className="mt-1 text-xs text-[var(--text-muted)]">
            Sign in via Clerk with an administrator account to access telemetry and Eval Lab.
          </p>
        </div>

        <SignIn routing="hash" appearance={clerkAppearance} />
      </motion.div>
    </div>
  )
}
