import { useState, type ReactNode } from 'react'
import { Bookmark, BookmarkCheck, ThumbsDown, ThumbsUp } from 'lucide-react'
import type { Recommendation } from '@/api/types'
import { ContributionBar } from '@/components/ContributionBar'
import { PaperMeta } from '@/components/PaperMeta'
import { TopicChip } from '@/components/TopicChip'
import { Button } from '@/components/ui/button'
import { WhyChip } from '@/components/WhyChip'

const VISIBLE_RULES = 2
/** Reasons that explain the chosen mode go first, so they are never hidden behind "+N more". */
const MODE_RULES = ['discovery', 'trending']

interface PaperCardProps {
  item: Recommendation
  saved?: boolean
  onOpen?: (paperId: number) => void
  /** Shown at the end of the title block, e.g. how far the paper moved. */
  note?: ReactNode
  /** Without the actions the card is a read-only example (landing page). */
  onSave?: (save: boolean) => void
  onVote?: (vote: 1 | -1 | null) => void
}

/** One recommended paper, set like a page of a preprint: title, reasons as footnotes, the score bar, and the actions. */
export function PaperCard({ item, saved = false, onOpen, note, onSave, onVote }: PaperCardProps) {
  const [showAll, setShowAll] = useState(false)
  const { paper } = item
  const explanations = [
    ...item.explanations.filter((rule) => MODE_RULES.includes(rule.rule_id)),
    ...item.explanations.filter((rule) => !MODE_RULES.includes(rule.rule_id)),
  ]
  const rules = showAll ? explanations : explanations.slice(0, VISIBLE_RULES)
  const hiddenCount = explanations.length - VISIBLE_RULES
  const liked = item.my_vote === 1

  const footnoteMarkers = rules.map((_, index) => index + 1).join(',') || undefined

  return (
    <article className="sheet px-4 py-4 sm:px-7 sm:py-5" aria-labelledby={`paper-${paper.id}`}>
      <div className="space-y-3">
        <header>
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
            <p className="section-label text-lg">recommendation {item.rank}</p>
            {paper.topic && <TopicChip name={paper.topic.name} parentName={paper.topic.parent_name} />}
          </div>
          <h3 id={`paper-${paper.id}`} className="text-[1.35rem] leading-7 sm:text-2xl sm:leading-8">
            {onOpen ? (
              <button type="button" data-notes={footnoteMarkers} onClick={() => onOpen(paper.id)} className="text-left text-pretty decoration-primary decoration-1 underline-offset-4 hover:underline">
                {paper.title}
              </button>
            ) : <span data-notes={footnoteMarkers}>{paper.title}</span>}
          </h3>
          <PaperMeta paper={paper} />
          {note}
          {paper.top_tags.length > 0 && (
            <p className="mt-1 flex flex-wrap gap-x-3 text-xs text-muted-foreground">
              {paper.top_tags.slice(0, 3).map((tag) => <span key={tag}>#{tag}</span>)}
            </p>
          )}
        </header>

        {explanations.length > 0 ? (
          <div>
            <div aria-hidden className="mb-2 w-24 border-t border-foreground/50" />
            <ul className="space-y-0.5 text-ink-soft" aria-label="Why this paper">
              {rules.map((rule, index) => (
                <WhyChip key={`${rule.rule_id}-${index}`} rule={rule} look="footnote" number={index + 1}>
                  {hiddenCount > 0 && index === rules.length - 1 && (
                    <button
                      type="button"
                      aria-expanded={showAll}
                      onClick={() => setShowAll(!showAll)}
                      className="ml-3 text-xs font-medium whitespace-nowrap text-primary underline-offset-4 hover:underline"
                    >
                      {showAll ? 'Show fewer' : `+${hiddenCount} more`}
                    </button>
                  )}
                </WhyChip>
              ))}
            </ul>
          </div>
        ) : (
          <p className="text-ink-soft italic">
            {item.reason === 'popular_in_topics' ? 'One of the most saved papers overall.' : 'Ranked by its score alone: no single reason stands out.'}
          </p>
        )}

        <footer className="flex flex-wrap items-center gap-x-6 gap-y-2">
          <div className="min-w-48 flex-1"><ContributionBar components={item.components} /></div>
          {onSave && onVote && (
            <div className="flex items-center gap-1">
              <Button variant={saved ? 'secondary' : 'outline'} size="sm" aria-pressed={saved} onClick={() => onSave(!saved)}>
                {saved ? <BookmarkCheck aria-hidden /> : <Bookmark aria-hidden />}
                {saved ? 'Saved' : 'Save'}
              </Button>
              <Button
                variant="ghost" size="icon-sm" aria-label="Thumbs up" aria-pressed={liked} title="Good recommendation"
                className={liked ? 'bg-accent text-accent-foreground' : undefined}
                onClick={() => onVote(liked ? null : 1)}
              >
                <ThumbsUp aria-hidden fill={liked ? 'currentColor' : 'none'} />
              </Button>
              <Button variant="ghost" size="icon-sm" aria-label="Thumbs down" title="Not for me: hide this paper" onClick={() => onVote(-1)}>
                <ThumbsDown aria-hidden />
              </Button>
            </div>
          )}
        </footer>
      </div>
    </article>
  )
}
