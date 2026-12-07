import { SignIn, SignUp } from '@clerk/clerk-react'
import { motion } from 'motion/react'
import { useState } from 'react'
import { EASE_OUT_SMOOTH, SPRING_SNAPPY } from './MotionPrimitives'

export function AuthGate() {
  const [mode, setMode] = useState<'signin' | 'signup'>('signin')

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
        <div
          className="relative mb-4 grid w-64 grid-cols-2 rounded-xl border p-1"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-hairline)',
          }}
        >
          {(
            [
              { id: 'signin', label: 'Sign In' },
              { id: 'signup', label: 'Sign Up' },
            ] as const
          ).map(({ id, label }) => {
            const active = mode === id
            return (
              <button
                key={id}
                type="button"
                onClick={() => setMode(id)}
                className="relative z-10 cursor-pointer rounded-lg py-1.5 text-xs font-medium transition-colors"
                style={{
                  color: active ? 'var(--text-primary)' : 'var(--text-muted)',
                }}
              >
                {active && (
                  <motion.span
                    layoutId="auth-mode-pill"
                    transition={SPRING_SNAPPY}
                    className="absolute inset-0 -z-10 rounded-lg"
                    style={{ backgroundColor: 'var(--bg-canvas)' }}
                  />
                )}
                {label}
              </button>
            )
          })}
        </div>

        {mode === 'signin' ? (
          <SignIn routing="hash" appearance={clerkAppearance} />
        ) : (
          <SignUp routing="hash" appearance={clerkAppearance} />
        )}
      </motion.div>
    </div>
  )
}
