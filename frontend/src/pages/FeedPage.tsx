import { AnimatePresence, motion } from 'framer-motion'
import { cn } from 'cn'
import { RefreshCw, SearchX } from 'lucide-react'
import { Link, useSearchParams } from 'react-router'
import { useInterests, useLibrary, useMe, useMetadataStatus, useRecommendations, useRefreshRecommendations, useSavePaper, useVote } from '@/api/queries'
import { ContributionLegend } from '@/components/ContributionBar'
import { FeedControls } from '@/components/feed/FeedControls'
import { whyThese } from '@/components/feed/why-these'
import { FilterPanel } from '@/components/FilterPanel'
import { PageHeader } from '@/components/PageHeader'
import { PaperCard } from '@/components/PaperCard'
import { FeedSkeleton } from '@/components/Skeletons'
import { EmptyState, ErrorState } from '@/components/States'
import { Button } from '@/components/ui/button'
import { useOpenPaper } from '@/hooks/use-open-paper'
import { DEFAULT_FEED, readFeedParams, writeFeedParams, type FeedParams } from '@/lib/feed-params'

/** The main screen: controls, one line on how the list was made, and the ten cards. */
export function FeedPage() {
  const [search, setSearch] = useSearchParams()
  const params = readFeedParams(search)
  const change = (part: Partial<FeedParams>) =>
    setSearch((current) => writeFeedParams(current, { ...readFeedParams(current), ...part }), { preventScrollReset: true })

  const { data: list, isError, error, refetch, isPlaceholderData } = useRecommendations(params)
  const { data: metadata } = useMetadataStatus()
  const { data: library } = useLibrary()
  const { data: me } = useMe()
  const { data: interests } = useInterests()
  const refresh = useRefreshRecommendations()
  const openPaper = useOpenPaper()
  const save = useSavePaper()
  const vote = useVote()

  const coldStart = library ? library.size === 0 : list?.mode === 'cold_start'
  const savedIds = new Set(library?.papers.map((entry) => entry.paper.id))
  // Saving does not pull the list away under the user's hands: they decide when to rebuild it.
  const outdated = list && library && !isPlaceholderData && list.library_size !== library.size

  return (
    <>
      <PageHeader title="Your feed" action={<FilterPanel values={params} metadata={metadata} onChange={change} />} />
      <FeedControls params={params} coldStart={coldStart} metadata={metadata} onChange={change} />

      {list && (!isError || outdated) && (
      <div className="sheet my-4 space-y-2 px-5 py-4 sm:px-6">
        {!isError && (
          <>
            <p className="leading-7" aria-live="polite">
              <span className="section-label text-lg">Why these? </span>
              <span className="text-[1.05rem] text-ink-soft">
                {whyThese(list, params, { topicCount: interests?.filter((i) => i.weight > 0).length ?? 0, hasStatement: Boolean(me?.research_statement) }, metadata)}
              </span>
            </p>
            <ContributionLegend items={list.items.map((item) => item.components)} />
          </>
        )}
        {outdated && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-primary bg-accent px-4 py-3">
            <span>{list.library_size === 0 ? 'Your library is no longer empty: your feed can now follow your reading.' : 'Your library changed since this list was made.'}</span>
            <Button size="sm" onClick={() => void refresh()}><RefreshCw aria-hidden /> Update my feed</Button>
          </div>
        )}
      </div>
      )}

      {isError ? <ErrorState title="Your recommendations could not be loaded" error={error} onRetry={() => void refetch()} />
        : !list ? <div className="mt-4"><FeedSkeleton /></div>
          : list.items.length === 0 ? (
            <EmptyState icon={SearchX} title="No paper fits these settings"
              action={<><Button onClick={() => change(DEFAULT_FEED_WITHOUT_FILTERS)}>Reset the feed</Button><Button asChild variant="outline"><Link to="/onboarding">Choose topics</Link></Button></>}>
              The filters or muted topics leave nothing to show. Reset them, or tell us more about your work.
            </EmptyState>
          ) : (
            <ol className={cn('relative space-y-3 transition-opacity', isPlaceholderData && 'opacity-60')} aria-busy={isPlaceholderData} aria-label="Recommended papers">
              {/* layout="position": when the order changes, every card slides from its old place to its new one. */}
              <AnimatePresence mode="popLayout" initial={false}>
                {list.items.map((item, index) => (
                  <motion.li
                    key={item.paper.id} layout="position"
                    initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, x: 64 }}
                    transition={{ layout: { type: 'spring', stiffness: 260, damping: 32 }, duration: 0.25 }}
                  >
                    <PaperCard
                      item={{ ...item, rank: index + 1 }} saved={savedIds.has(item.paper.id)} onOpen={openPaper}
                      onSave={(next) => save.mutate({ paper: item.paper, save: next })}
                      onVote={(next) => vote.mutate({ paperId: item.paper.id, vote: next, strategy: list.strategy, mode: list.mode })}
                    />
                  </motion.li>
                ))}
              </AnimatePresence>
            </ol>
          )}
    </>
  )
}

const DEFAULT_FEED_WITHOUT_FILTERS: FeedParams = { ...DEFAULT_FEED, yearFrom: undefined, yearTo: undefined, type: undefined }
