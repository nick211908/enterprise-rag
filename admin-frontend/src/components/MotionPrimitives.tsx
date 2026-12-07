import { motion } from 'motion/react'
import type { ReactNode } from 'react'

export const SPRING_SNAPPY = {
  type: 'spring' as const,
  stiffness: 420,
  damping: 34,
  mass: 0.8,
}

export const EASE_OUT_SMOOTH = [0.22, 1, 0.36, 1] as const

export function FadeUp({
  children,
  delay = 0,
  className = '',
}: {
  children: ReactNode
  delay?: number
  className?: string
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.24, delay, ease: EASE_OUT_SMOOTH }}
      className={className}
    >
      {children}
    </motion.div>
  )
}

export function AnimatedBar({
  value,
  max = 1,
  color = 'var(--accent)',
  delay = 0,
}: {
  value: number
  max?: number
  color?: string
  delay?: number
}) {
  const ratio = max > 0 ? Math.max(0, Math.min(1, value / max)) : 0
  return (
    <div
      className="h-2 w-full overflow-hidden rounded-full"
      style={{ backgroundColor: 'var(--bg-subtle)' }}
    >
      <motion.div
        className="h-full origin-left rounded-full"
        style={{ backgroundColor: color }}
        initial={{ scaleX: 0 }}
        animate={{ scaleX: ratio }}
        transition={{ duration: 0.55, delay, ease: EASE_OUT_SMOOTH }}
      />
    </div>
  )
}

export function StatusPulse({
  status,
}: {
  status: 'ok' | 'pending' | 'error'
}) {
  const color =
    status === 'ok'
      ? 'var(--accent)'
      : status === 'pending'
        ? 'var(--status-amber)'
        : 'var(--status-rose)'

  return (
    <span className="relative inline-flex h-2 w-2 items-center justify-center">
      {status === 'pending' && (
        <motion.span
          className="absolute inline-flex h-full w-full rounded-full"
          style={{ backgroundColor: color }}
          animate={{ scale: [1, 1.9, 1], opacity: [0.75, 0, 0.75] }}
          transition={{ duration: 1.5, repeat: Infinity, ease: 'easeInOut' }}
        />
      )}
      <span
        className="relative inline-flex h-2 w-2 rounded-full"
        style={{ backgroundColor: color }}
      />
    </span>
  )
}
