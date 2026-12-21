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
    <section className="sheet">
      <div className="border-b px-4 pt-5 pb-3 sm:px-6">
        <h2 className="section-label text-xl">{title}</h2>
        <p className="mt-0.5 text-ink-soft italic">{intro}</p>
      </div>
      {error ? <ErrorState title="These papers could not be loaded" error={error} onRetry={onRetry} />
        : !rows ? <RowsSkeleton count={3} />
          : rows.length === 0 ? <p className="p-6 text-muted-foreground">{empty}</p> : (
            <ul className="divide-y">
              {rows.map(({ paper, note }) => (
                <li key={paper.id}><CompactPaperCard paper={paper} note={note && <span className="tabular-nums">{note}</span>} action={<SaveButton paper={paper} />} /></li>
              ))}
            </ul>
          )}
    </section>
  )
}
