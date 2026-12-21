import { Check, X } from 'lucide-react'
import { useExplanation, useRateExplanation } from '@/api/queries'
import type { Explanation, Mode, Strategy } from '@/api/types'
import { ContributionBar, ContributionBreakdown } from '@/components/ContributionBar'
import { RuleEvidence } from '@/components/paper/RuleEvidence'
import { ErrorState } from '@/components/States'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { WhyChip } from '@/components/WhyChip'
import { useNoteBesideText } from '@/hooks/use-note-beside-text'
import { MODES, STRATEGIES } from '@/lib/engine-labels'

/** Why there is no score bar: each case has a different, honest reason. */
function noScoreText(explanation: Explanation, method: string): string {
  if (explanation.in_library) return 'It is already in your library, so it is not scored or recommended.'
  if (explanation.mode === 'cold_start') return 'Your library is empty, so there is no personal score yet.'
  if (!explanation.in_candidates) return 'It is not among the best candidates for you, or you hid it or its topic, so it has no match score.'
  return `${method} finds no match with your library.`
}

function Rating({ paperId, rating }: { paperId: number; rating: boolean | null | undefined }) {
  const rate = useRateExplanation(paperId)
  return (
    <div className="border-t pt-4">
      <p className="mb-2 text-ink-soft italic">Was this explanation helpful?</p>
      <div className="flex gap-2">
        {[{ helpful: true, label: 'Yes', icon: Check }, { helpful: false, label: 'No', icon: X }].map(({ helpful, label, icon: Icon }) => (
          <Button key={label} size="sm" variant={rating === helpful ? 'default' : 'outline'} aria-pressed={rating === helpful}
            disabled={rate.isPending} onClick={() => rating !== helpful && rate.mutate(helpful)}>
            <Icon aria-hidden /> {label}
          </Button>
        ))}
      </div>
    </div>
  )
}

/** The explanation of one paper as margin notes: every rule with its evidence, the score by method, and a rating. */
export function WhyPanel({ paperId, strategy, mode }: { paperId: number; strategy: Strategy; mode: Mode }) {
  const { data: explanation, isError, error, refetch } = useExplanation(paperId, strategy, mode)
  const notes = useNoteBesideText(explanation)
  if (isError) return <ErrorState title="The explanation could not be loaded" error={error} onRetry={() => void refetch()} />
  if (!explanation) return <Skeleton role="status" aria-label="Loading explanation" className="h-96 rounded-lg" />

  const method = STRATEGIES.find((option) => option.value === explanation.strategy)!
  const usedMode = MODES.find((option) => option.value === explanation.mode)?.label ?? 'New researcher'
  const hasScore = Object.values(explanation.components).some((value) => value > 0)
  return (
    <section aria-labelledby="why" className="space-y-5">
      <div>
        <h2 id="why" className="section-label border-b pb-1.5 text-xl">Why this paper?</h2>
        <p className="mt-2 text-xs text-muted-foreground">Method: {method.label} · Mode: {usedMode}</p>
      </div>
      {explanation.rules.length > 0 ? (
        <ul ref={notes} className="space-y-5" aria-label="Reasons">
          {explanation.rules.map((rule, index) => (
            <WhyChip key={`${rule.rule_id}-${index}`} rule={rule} look="note" evidence={<RuleEvidence rule={rule} />} />
          ))}
        </ul>
      ) : <p className="text-ink-soft italic">No explanation rule links this paper to your library or interests.</p>}
      <div className="space-y-3 border-t pt-4">
        {hasScore
          ? <><ContributionBar components={explanation.components} /><ContributionBreakdown components={explanation.components} /></>
          : <p className="text-ink-soft italic">{noScoreText(explanation, method.label)}</p>}
      </div>
      <Rating paperId={paperId} rating={explanation.my_rating} />
    </section>
  )
}
