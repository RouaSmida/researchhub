import type { Paper } from '@/api/types'
import { VenueBadge } from '@/components/VenueBadge'
import { paperMetaText } from '@/lib/paper-meta'

/** The authors · year · venue line, after the retraction and venue-rank badges. Renders nothing while the metadata is missing. */
export function PaperMeta({ paper }: { paper: Paper }) {
  const text = paperMetaText(paper)
  if (!text && !paper.is_retracted && !paper.venue_rank) return null
  return (
    <p className="text-base text-ink-soft italic">
      {paper.is_retracted && (
        <span className="mr-2 rounded-sm border border-destructive px-1.5 py-0.5 text-xs font-medium text-destructive not-italic">Retracted</span>
      )}
      <VenueBadge rank={paper.venue_rank} source={paper.venue_rank_source} />
      {text}
    </p>
  )
}
