import type { ReactNode } from 'react'
import { CloudOff, type LucideIcon } from 'lucide-react'
import { Button } from '@/components/ui/button'

interface EmptyStateProps {
  icon: LucideIcon
  title: string
  children: ReactNode
  /** What the user can do next: an empty screen should never be a dead end. */
  action?: ReactNode
}

export function EmptyState({ icon: Icon, title, children, action }: EmptyStateProps) {
  return (
    <div className="flex flex-col items-center rounded-lg border border-dashed px-6 py-16 text-center">
      <Icon aria-hidden className="size-8 text-primary" strokeWidth={1.5} />
      <h2 className="mt-4 text-xl">{title}</h2>
      <div className="mt-2 max-w-md text-sm leading-6 text-muted-foreground">{children}</div>
      {action && <div className="mt-6 flex flex-wrap justify-center gap-2">{action}</div>}
    </div>
  )
}

export function ErrorState({ title, error, onRetry }: { title: string; error?: unknown; onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-col items-center rounded-lg border px-6 py-16 text-center">
      <CloudOff aria-hidden className="size-8 text-destructive" strokeWidth={1.5} />
      <h2 className="mt-4 text-xl">{title}</h2>
      <p className="mt-2 max-w-md text-sm leading-6 text-muted-foreground">
        {error instanceof Error ? error.message : 'Something went wrong.'}
      </p>
      <Button className="mt-6" variant="outline" onClick={onRetry}>Try again</Button>
    </div>
  )
}
