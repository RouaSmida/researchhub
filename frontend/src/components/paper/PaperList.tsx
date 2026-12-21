import type { ReactNode } from 'react'
import type { Paper } from '@/api/types'
import { CompactPaperCard } from '@/components/CompactPaperCard'
import { SaveButton } from '@/components/SaveButton'
import { RowsSkeleton } from '@/components/Skeletons'
import { ErrorState } from '@/components/States'

interface PaperListProps {
  title: string
  intro: ReactNode
  /** undefined while loading */
  rows?: { paper: Paper; note?: string }[]
  empty: string
  error: Error | null
  onRetry: () => void
}

/** A titled list of related papers, with its own loading, empty and error states. */
export function PaperList({ title, intro, rows, empty, error, onRetry }: PaperListProps) {
  return (
    <section>
      <h2 className="text-2xl">{title}</h2>
      <p className="mt-1 mb-4 text-sm text-muted-foreground">{intro}</p>
      {error ? <ErrorState title="These papers could not be loaded" error={error} onRetry={onRetry} />
        : !rows ? <RowsSkeleton count={3} />
          : rows.length === 0 ? <p className="rounded-lg border border-dashed p-6 text-sm text-muted-foreground">{empty}</p> : (
            <ul className="divide-y rounded-lg border bg-card">
              {rows.map(({ paper, note }) => (
                <li key={paper.id}><CompactPaperCard paper={paper} note={note && <span className="tabular-nums">{note}</span>} action={<SaveButton paper={paper} />} /></li>
              ))}
            </ul>
          )}
    </section>
  )
}
