import { useState, type ReactNode } from 'react'
import { cn } from 'cn'
import { BookOpen } from 'lucide-react'
import { Link, useSearchParams } from 'react-router'
import { useComparison, useInterests, useMe } from '@/api/queries'
import type { Comparison } from '@/api/types'
import { PageHeader } from '@/components/PageHeader'
import { EmptyState, ErrorState } from '@/components/States'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { MetricsPanel } from '@/components/xai/MetricsPanel'
import { ModePlayground } from '@/components/xai/ModePlayground'
import { OverlapMatrix } from '@/components/xai/OverlapMatrix'
import { PaperDrawer } from '@/components/xai/PaperDrawer'
import { StrategyColumns } from '@/components/xai/StrategyColumns'
import { UserPicker } from '@/components/xai/UserPicker'
import { readFeedParams } from '@/lib/feed-params'
import { labUser } from '@/lib/xai'

function Section({ title, intro, children }: { title: string; intro: string; children: ReactNode }) {
  return (
    <section className="sheet mt-4 p-4 sm:p-6">
      <h2 className="section-label text-xl">{title}</h2>
      <p className="mt-0.5 mb-5 border-b pb-3 text-ink-soft italic">{intro}</p>
      {children}
    </section>
  )
}

/** How much the methods agree, in one sentence. */
function agreement(comparison: Comparison): string {
  const counts = Object.values(comparison.paper_in_n_lists)
  const alone = counts.filter((count) => count === 1).length
  return `The five lists hold ${counts.length} different papers, and ${alone} of them were found by one method only.`
}

/** The five lists and the matrix: pointing at one marks papers in the other. */
function MethodComparison({ comparison, onOpen }: { comparison: Comparison; onOpen: (paperId: number) => void }) {
  const [highlighted, setHighlighted] = useState<number[]>([])
  return (
    <>
      <div className="sheet p-4 sm:p-6">
      <p className="mb-4 max-w-4xl text-lg leading-6">
        {agreement(comparison)} <span className="text-ink-soft">Point at a paper to find it in the other lists, or open it to see why each method chose it. The number beside a title is how many lists contain it.</span>
      </p>
      <StrategyColumns comparison={comparison} highlighted={highlighted} onHighlight={setHighlighted} onOpen={onOpen} />
      </div>
      <Section title="Overlap of the lists" intro="Jaccard similarity: shared papers divided by all the papers of the two lists. 0 means nothing in common, 1 the same ten papers. Point at a cell to mark the shared papers above.">
        <OverlapMatrix comparison={comparison} onHighlight={setHighlighted} />
      </Section>
    </>
  )
}

/** XAI Lab: one researcher, five methods side by side, and why they disagree. */
export function XaiLabPage() {
  const { data: me, isError, error, refetch } = useMe()
  if (isError) return <ErrorState title="Your account could not be loaded" error={error} onRetry={() => void refetch()} />
  if (!me) return <Skeleton role="status" aria-label="Loading" className="h-96 rounded-lg" />
  return <Lab isAdmin={me.role === 'admin'} />
}

function Lab({ isAdmin }: { isAdmin: boolean }) {
  const [search, setSearch] = useSearchParams()
  const userId = labUser(search.get('user'), isAdmin)
  const { mode: urlMode } = readFeedParams(search)
  const mode = urlMode === 'trend' ? 'interest' : urlMode
  const [openPaper, setOpenPaper] = useState<number | null>(null)
  const { data: comparison, isError, error, refetch } = useComparison(userId)
  const { data: interests } = useInterests()
  const hasBoosts = userId === undefined && interests?.some((interest) => interest.weight > 0)

  const setParam = (key: string, value: string) => setSearch((current) => {
    const next = new URLSearchParams(current)
    next.set(key, value)
    return next
  }, { preventScrollReset: true })

  const libraryText = comparison && comparison.library_size > 0
    && `${userId === undefined ? 'Your library has' : `Researcher ${userId} has saved`} ${comparison.library_size} ${comparison.library_size === 1 ? 'paper' : 'papers'}.`

  return (
    <>
      <PageHeader title="XAI Lab" below={(isAdmin || libraryText) && (
        <>
          {isAdmin && <UserPicker userId={userId} onPick={(user) => { setOpenPaper(null); setParam('user', String(user)) }} />}
          {libraryText && (
            <p className={cn('text-ink-soft', isAdmin && 'mt-3')}>
              {libraryText}
              {userId !== undefined && ' In the reasons below, “your library” means theirs.'}
              {hasBoosts && ' Your topic boosts are left out of the five lists, so that only the methods differ. The mode playground uses them.'}
            </p>
          )}
        </>
      )}>One researcher, five methods side by side: where they agree, where they differ, and why.</PageHeader>

      {isError ? <div><ErrorState title="The comparison could not be loaded" error={error} onRetry={() => void refetch()} /></div>
        : !comparison ? <Skeleton role="status" aria-label="Loading the five lists" className="h-[40rem] rounded-lg" />
          : comparison.library_size === 0 ? (
            <div>
              <EmptyState icon={BookOpen} title="There is nothing to compare yet" action={<Button asChild><Link to="/search">Find a paper to save</Link></Button>}>
                Every method starts from a library, and yours is empty. Save one paper{isAdmin && ', or pick a researcher above'}.
              </EmptyState>
            </div>
          ) : (
            <MethodComparison key={comparison.user_id} comparison={comparison} onOpen={setOpenPaper} />
          )}

      {isAdmin && (
        <Section title="Which method is better?" intro="One researcher is an example, not a proof. These are the offline results over all of them.">
          <MetricsPanel />
        </Section>
      )}
      {comparison && comparison.library_size > 0 && (
        <Section title="Mode playground" intro="Same researcher, same Hybrid scores, another goal. Switch the mode and watch the list and its reasons change.">
          <ModePlayground userId={userId} mode={mode} onModeChange={(next) => setParam('mode', next)} onOpen={setOpenPaper} />
        </Section>
      )}

      <PaperDrawer paperId={openPaper} userId={userId} onClose={() => setOpenPaper(null)} />
    </>
  )
}
