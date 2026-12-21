/** Loading placeholders with the shape of what they replace, so the page does not jump. */
import { Skeleton } from '@/components/ui/skeleton'

const times = (count: number) => Array.from({ length: count }, (_, index) => index)

export function PaperCardSkeleton() {
  return (
    <div className="flex gap-6 rounded-lg border bg-card p-6">
      <Skeleton className="size-8 shrink-0" />
      <div className="flex-1 space-y-4">
        <Skeleton className="h-6 w-3/4" />
        <Skeleton className="h-6 w-48 rounded-full" />
        <Skeleton className="h-4 w-11/12" />
        <Skeleton className="h-4 w-2/3" />
        <Skeleton className="h-2 w-full rounded-full" />
      </div>
    </div>
  )
}

export function FeedSkeleton({ count = 4 }: { count?: number }) {
  return <div role="status" aria-label="Loading papers" className="space-y-4">{times(count).map((i) => <PaperCardSkeleton key={i} />)}</div>
}

export function RowsSkeleton({ count = 6 }: { count?: number }) {
  return (
    <div role="status" aria-label="Loading" className="divide-y rounded-lg border bg-card">
      {times(count).map((i) => (
        <div key={i} className="space-y-3 p-4"><Skeleton className="h-5 w-2/3" /><Skeleton className="h-4 w-1/3" /></div>
      ))}
    </div>
  )
}

export function TopicsSkeleton() {
  return (
    <div role="status" aria-label="Loading topics" className="grid gap-4 md:grid-cols-2">
      {times(4).map((i) => (
        <div key={i} className="space-y-4 rounded-lg border bg-card p-4">
          <Skeleton className="h-5 w-1/2" />
          <div className="flex flex-wrap gap-2">{times(4).map((j) => <Skeleton key={j} className="h-8 w-32 rounded-full" />)}</div>
        </div>
      ))}
    </div>
  )
}

export function TilesSkeleton({ count = 3 }: { count?: number }) {
  return (
    <div role="status" aria-label="Loading" className="grid gap-4 sm:grid-cols-3">
      {times(count).map((i) => <Skeleton key={i} className="h-32 rounded-lg" />)}
    </div>
  )
}
