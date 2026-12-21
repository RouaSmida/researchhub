import type { ReactNode } from 'react'
import { Link } from 'react-router'
import type { Paper } from '@/api/types'
import { PaperMeta } from '@/components/PaperMeta'
import { TopicChip } from '@/components/TopicChip'

interface CompactPaperCardProps {
  paper: Paper
  /** Extra facts after the tags: similarity, where it was saved from, ... */
  note?: ReactNode
  /** Buttons on the right. */
  action?: ReactNode
}

/** One paper in a list (search, library, similar papers). The title opens its page. */
export function CompactPaperCard({ paper, note, action }: CompactPaperCardProps) {
  return (
    <article className="flex items-start gap-4 px-4 py-4 sm:px-6">
      <div className="min-w-0 flex-1 space-y-2">
        <h3 className="text-xl leading-snug">
          <Link to={`/papers/${paper.id}`} className="decoration-primary decoration-1 underline-offset-4 hover:underline">{paper.title}</Link>
        </h3>
        <PaperMeta paper={paper} />
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs text-muted-foreground">
          {paper.topic && <TopicChip name={paper.topic.name} parentName={paper.topic.parent_name} />}
          {paper.top_tags.map((tag) => <span key={tag}>#{tag}</span>)}
          {note}
        </div>
      </div>
      {action && <div className="flex shrink-0 items-center gap-1">{action}</div>}
    </article>
  )
}
