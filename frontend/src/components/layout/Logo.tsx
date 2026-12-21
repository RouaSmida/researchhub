import { cn } from 'cn'

export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2 font-serif text-xl font-medium">
      <img src="/favicon.svg" alt="" className="size-7" />
      <span className={cn(compact && 'sr-only lg:not-sr-only')}>ResearchHub</span>
    </span>
  )
}
