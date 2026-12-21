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

/** One recommended paper: what it is, why it is here, how its score is built, and what to do with it. */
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

  return (
    <article className="flex gap-4 rounded-lg border bg-card p-4 sm:gap-5 sm:px-6 sm:py-5" aria-labelledby={`paper-${paper.id}`}>
      <span className="w-6 shrink-0 pt-0.5 text-right font-serif text-xl text-muted-foreground tabular-nums sm:w-8 sm:text-2xl">
        <span className="sr-only">Rank </span>{item.rank}
      </span>
      <div className="min-w-0 flex-1 space-y-2.5">
        <header className="space-y-1">
          <h3 id={`paper-${paper.id}`} className="text-lg leading-snug sm:text-xl">
            {onOpen ? (
              <button type="button" onClick={() => onOpen(paper.id)} className="text-left decoration-primary decoration-1 underline-offset-4 hover:underline">
                {paper.title}
              </button>
            ) : paper.title}
          </h3>
          <PaperMeta paper={paper} />
          {note}
        </header>

        {(paper.topic || paper.top_tags.length > 0) && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            {paper.topic && <TopicChip name={paper.topic.name} parentName={paper.topic.parent_name} />}
            {paper.top_tags.slice(0, 3).map((tag) => (
              <span key={tag} className="text-xs text-muted-foreground">#{tag}</span>
            ))}
          </div>
        )}

        {explanations.length > 0 ? (
          <ul className="space-y-1" aria-label="Why this paper">
              {rules.map((rule, index) => (
                <WhyChip key={`${rule.rule_id}-${index}`} rule={rule}>
                  {hiddenCount > 0 && index === rules.length - 1 && (
                    <button
                      type="button"
                      aria-expanded={showAll}
                      onClick={() => setShowAll(!showAll)}
                      className="ml-3 font-medium whitespace-nowrap text-primary underline-offset-4 hover:underline"
                    >
                      {showAll ? 'Show fewer' : `+${hiddenCount} more`}
                    </button>
                  )}
                </WhyChip>
              ))}
          </ul>
        ) : (
          <p className="text-sm text-muted-foreground">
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
