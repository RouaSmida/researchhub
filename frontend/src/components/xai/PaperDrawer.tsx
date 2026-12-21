import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router'
import { usePaperComparison } from '@/api/queries'
import type { PaperComparison } from '@/api/types'
import { ContributionBar, ContributionBreakdown } from '@/components/ContributionBar'
import { PaperMeta } from '@/components/PaperMeta'
import { RuleEvidence } from '@/components/paper/RuleEvidence'
import { ErrorState } from '@/components/States'
import { TopicChip } from '@/components/TopicChip'
import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from '@/components/ui/sheet'
import { Skeleton } from '@/components/ui/skeleton'
import { WhyChip } from '@/components/WhyChip'
import { StrategyMark } from '@/components/xai/StrategyMark'
import { LAB_STRATEGIES } from '@/lib/xai'

/** What each method says about one paper: its rank, and the rule on the kind of evidence it uses. */
export function MethodViews({ comparison }: { comparison: PaperComparison }) {
  const views = LAB_STRATEGIES.map((option) => ({ ...option, view: comparison.strategies.find((view) => view.strategy === option.strategy) }))
  const ranked = views.filter(({ view }) => view?.rank)
  const absent = views.filter(({ view }) => !view?.rank)
  return (
    <>
      <ul aria-label="Methods that ranked this paper" className="space-y-3">
        {ranked.map(({ strategy, label, color, view }) => (
          <li key={strategy} className="rounded-lg border bg-card p-4">
            <div className="mb-2 flex items-center gap-2">
              <StrategyMark color={color} />
              <h3 className="text-lg">{label}</h3>
              <span className="ml-auto text-sm tabular-nums">
                <span className="font-medium">Rank {view!.rank}</span>
                {view!.rank! > 10 && <span className="text-muted-foreground">, outside its top 10</span>}
              </span>
            </div>
            {view!.rules.length > 0
              ? <ul className="space-y-3">{view!.rules.map((rule, index) => (
                  <WhyChip key={`${rule.rule_id}-${index}`} rule={rule} evidence={strategy === 'hybrid' && <RuleEvidence rule={rule} />} />
                ))}</ul>
              : <p className="text-sm text-muted-foreground">No single piece of evidence is strong enough for a sentence.</p>}
            {strategy === 'als' && view!.rules.length > 0 && (
              <p className="mt-2 text-xs text-muted-foreground">ALS works with hidden factors. This is the closest evidence that can be put into words.</p>
            )}
            {strategy === 'hybrid' && (
              <div className="mt-4 space-y-3 border-t pt-4">
                <ContributionBar components={comparison.components} />
                <ContributionBreakdown components={comparison.components} />
              </div>
            )}
          </li>
        ))}
      </ul>
      {absent.length > 0 && (
        <p className="text-sm text-muted-foreground">
          {comparison.in_library ? 'This paper is already in the library, so no method ranks it.' : `Not ranked by ${absent.map(({ label }) => label).join(', ')}.`}
        </p>
      )}
    </>
  )
}

interface PaperDrawerProps {
  paperId: number | null
  userId: number | undefined
  onClose: () => void
}

export function PaperDrawer({ paperId, userId, onClose }: PaperDrawerProps) {
  const { data: comparison, isError, error, refetch } = usePaperComparison(paperId, userId)
  const paper = comparison?.paper
  return (
    <Sheet open={paperId !== null} onOpenChange={(open) => !open && onClose()}>
      <SheetContent className="w-full gap-0 overflow-y-auto sm:max-w-xl">
        <SheetHeader className="gap-3 p-6 pr-12">
          <SheetTitle className="text-2xl leading-snug font-medium">{paper?.title ?? 'Paper'}</SheetTitle>
          <SheetDescription className="sr-only">How each method ranks this paper, and why</SheetDescription>
          {paper && <PaperMeta paper={paper} />}
          {paper?.topic && <div><TopicChip name={paper.topic.name} parentName={paper.topic.parent_name} /></div>}
        </SheetHeader>
        <div className="space-y-4 px-6 pb-8">
          {isError && <ErrorState title="This comparison could not be loaded" error={error} onRetry={() => void refetch()} />}
          {!comparison && !isError && (
            <div role="status" aria-label="Loading comparison" className="space-y-3">{[0, 1, 2].map((card) => <Skeleton key={card} className="h-28 rounded-lg" />)}</div>
          )}
          {comparison && (
            <>
              <MethodViews comparison={comparison} />
              <Button asChild variant="outline"><Link to={`/papers/${comparison.paper.id}`}>Abstract and similar papers <ArrowRight aria-hidden /></Link></Button>
            </>
          )}
        </div>
      </SheetContent>
    </Sheet>
  )
}
