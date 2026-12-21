import { cn } from 'cn'
import type { Comparison } from '@/api/types'
import { StrategyMark } from '@/components/xai/StrategyMark'
import { LAB_STRATEGIES } from '@/lib/xai'

interface StrategyColumnsProps {
  comparison: Comparison
  /** Papers to mark in every column; empty = nothing is marked. */
  highlighted: number[]
  onHighlight: (paperIds: number[]) => void
  onOpen: (paperId: number) => void
}

/** Five top-10 lists side by side. Pointing at a paper marks it in every list that contains it. */
export function StrategyColumns({ comparison, highlighted, onHighlight, onOpen }: StrategyColumnsProps) {
  const clear = () => onHighlight([])
  return (
    // relative: keeps the hidden "in n lists" labels inside the scrolling area
    <div className="relative overflow-x-auto pb-2">
      <div className="grid min-w-[60rem] grid-cols-5 gap-3" onMouseLeave={clear}>
        {LAB_STRATEGIES.map(({ strategy, label, family, color }) => (
          <section key={strategy} aria-labelledby={`column-${strategy}`} className="rounded-lg border bg-card">
            <header className="border-b px-3 py-3">
              <h3 id={`column-${strategy}`} className="flex items-center gap-2 text-lg"><StrategyMark color={color} />{label}</h3>
              <p className="text-xs text-muted-foreground">{family}</p>
            </header>
            <ol className="p-1.5" aria-label={`Top 10 of ${label}`}>
              {(comparison.lists[label] ?? []).map((paper, index) => {
                const count = comparison.paper_in_n_lists[paper.id] ?? 1
                const marked = highlighted.includes(paper.id)
                return (
                  <li key={paper.id}>
                    <button
                      type="button" data-paper={paper.id} data-marked={marked || undefined} title={paper.title}
                      onMouseEnter={() => onHighlight([paper.id])} onFocus={() => onHighlight([paper.id])} onBlur={clear}
                      onClick={() => onOpen(paper.id)}
                      className={cn(
                        'flex min-h-16 w-full gap-2 rounded-md border border-transparent px-1.5 py-2 text-left text-[13px] leading-[18px] transition-[opacity,background-color]',
                        marked && 'border-primary bg-accent',
                        highlighted.length > 0 && !marked && 'opacity-45',
                      )}
                    >
                      <span className="w-4 shrink-0 text-right text-muted-foreground tabular-nums">{index + 1}</span>
                      <span className="line-clamp-3 min-w-0 flex-1 self-start break-words">{paper.title}</span>
                      {count > 1 && (
                        <span className="grid h-5 min-w-5 shrink-0 place-items-center rounded-full bg-secondary px-1 text-xs font-medium tabular-nums">
                          <span aria-hidden>{count}</span><span className="sr-only">in {count} lists</span>
                        </span>
                      )}
                    </button>
                  </li>
                )
              })}
              {!comparison.lists[label]?.length && <li className="px-2 py-4 text-sm text-muted-foreground">Nothing to recommend.</li>}
            </ol>
          </section>
        ))}
      </div>
    </div>
  )
}
