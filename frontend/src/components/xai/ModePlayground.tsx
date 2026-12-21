import { cn } from 'cn'
import { AnimatePresence, motion } from 'framer-motion'
import { ArrowDown, ArrowUp, Plus } from 'lucide-react'
import { useModeList } from '@/api/queries'
import { ContributionLegend } from '@/components/ContributionBar'
import { SegmentedControl } from '@/components/ModeSelector'
import { PaperCard } from '@/components/PaperCard'
import { FeedSkeleton } from '@/components/Skeletons'
import { ErrorState } from '@/components/States'
import { MODES, type SelectableMode } from '@/lib/engine-labels'
import { moveOf, type Move } from '@/lib/xai'

const PLAYGROUND_MODES = MODES.filter((mode) => mode.value !== 'trend') // no trend data before the OpenAlex enrichment

/** Where the paper stood in Interest mode. */
function MoveNote({ move }: { move: Move }) {
  if (move.kind === 'same') return <p className="text-xs text-muted-foreground">Same place as in Interest mode</p>
  if (move.kind === 'new') return <p className="flex items-center gap-1 text-xs font-medium text-primary"><Plus aria-hidden className="size-3.5" />New: not in the Interest top 10</p>
  const Icon = move.kind === 'up' ? ArrowUp : ArrowDown
  return <p className="flex items-center gap-1 text-xs text-muted-foreground"><Icon aria-hidden className="size-3.5" />{move.kind === 'up' ? 'Up' : 'Down'} {move.places} from Interest mode</p>
}

interface ModePlaygroundProps {
  userId: number | undefined
  mode: SelectableMode
  onModeChange: (mode: SelectableMode) => void
  onOpen: (paperId: number) => void
}

/** Same user, same hybrid scores, another goal: the list re-orders and the reasons follow. */
export function ModePlayground({ userId, mode, onModeChange, onOpen }: ModePlaygroundProps) {
  const interest = useModeList(userId, 'interest')
  const { data: list, isError, error, refetch, isPlaceholderData } = useModeList(userId, mode)
  const interestIds = interest.data?.items.map((item) => item.paper.id)
  const items = list?.items ?? []
  const showMoves = interestIds && list && list.mode !== 'interest'
  const newCount = showMoves ? items.filter((item) => !interestIds.includes(item.paper.id)).length : 0
  const summary = PLAYGROUND_MODES.find((option) => option.value === list?.mode)?.summary

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <SegmentedControl label="Mode" value={mode} options={PLAYGROUND_MODES} onChange={onModeChange} />
        {list && <p className="text-sm text-muted-foreground" aria-live="polite">{summary} {showMoves && `${newCount} of ${items.length} papers are new compared with Interest mode.`}</p>}
      </div>
      {isError ? <ErrorState title="This list could not be loaded" error={error} onRetry={() => void refetch()} />
        : !list ? <FeedSkeleton />
          : (
            <>
              <ContributionLegend items={items.map((item) => item.components)} />
              <ol className={cn('relative max-w-5xl space-y-3 transition-opacity', isPlaceholderData && 'opacity-60')} aria-busy={isPlaceholderData} aria-label="Hybrid list in this mode">
                <AnimatePresence mode="popLayout" initial={false}>
                  {items.map((item, index) => (
                    <motion.li
                      key={item.paper.id} layout="position"
                      initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, x: 64 }}
                      transition={{ layout: { type: 'spring', stiffness: 260, damping: 32 }, duration: 0.25 }}
                    >
                      <PaperCard item={item} onOpen={onOpen} note={showMoves && <MoveNote move={moveOf(item.paper.id, interestIds, index)} />} />
                    </motion.li>
                  ))}
                </AnimatePresence>
              </ol>
            </>
          )}
    </div>
  )
}
