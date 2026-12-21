import { cn } from 'cn'
import { SCORE_PARTS } from '@/lib/engine-labels'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'

interface ContributionBarProps {
  components: Record<string, number>
}

/** The parts with a share of this score, in the fixed colour order. */
function visibleParts(components: Record<string, number>) {
  return SCORE_PARTS.map((part) => ({ ...part, value: components[part.key] ?? 0 })).filter((part) => part.value > 0)
}

/**
 * Where a paper's score comes from, as one stacked bar. The full track is a score of 1, so the bar
 * shows two things at once: its length is the match score, its colours are the methods behind it.
 */
export function ContributionBar({ components }: ContributionBarProps) {
  const parts = visibleParts(components)
  const total = parts.reduce((sum, part) => sum + part.value, 0)
  if (total === 0) return null // e.g. the popularity fallback of a brand-new user: no model score to explain
  const scale = Math.max(1, total)
  const percent = (value: number) => Math.round((value / total) * 100)
  const summary = parts.map((part) => `${part.label} ${percent(part.value)}%`).join(', ')

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          aria-label={`Match score ${total.toFixed(2)}, made of ${summary}`}
          className="flex w-full cursor-help items-center gap-3 rounded-sm py-1 text-left"
        >
          <span className="text-xs text-muted-foreground">Match</span>
          <span className="flex h-1.5 flex-1 gap-0.5 overflow-hidden rounded-full bg-muted" data-testid="contribution-bar">
            {parts.map((part) => (
              <span
                key={part.key}
                data-part={part.key}
                className={cn('h-full transition-[width] duration-500', part.className)}
                style={{ width: `${(part.value / scale) * 100}%`, background: part.color }}
              />
            ))}
          </span>
          <span className="w-8 text-right text-xs font-medium tabular-nums">{total.toFixed(2)}</span>
        </button>
      </TooltipTrigger>
      <TooltipContent className="w-64 p-3" sideOffset={4}>
        <p className="mb-2 font-medium">What this score is made of</p>
        <ul className="space-y-1">
          {parts.map((part) => (
            <li key={part.key} className="flex items-center gap-2">
              <span className="grid size-3 place-items-center rounded-[3px] bg-background">
                <span className={cn('size-2 rounded-[2px]', part.className)} style={{ background: part.color }} />
              </span>
              <span>{part.label} <span className="opacity-70">({part.meaning})</span></span>
              <span className="ml-auto tabular-nums">{percent(part.value)}%</span>
            </li>
          ))}
        </ul>
      </TooltipContent>
    </Tooltip>
  )
}

/** Legend and numbers in one: each method, what it measures, and its share of the score. */
export function ContributionBreakdown({ components }: ContributionBarProps) {
  const parts = visibleParts(components)
  const total = parts.reduce((sum, part) => sum + part.value, 0)
  return (
    <ul className="space-y-1.5 font-sans text-[13px]" aria-label="Parts of the match score">
      {parts.map((part) => (
        <li key={part.key} className="flex items-center gap-2">
          <span className={cn('size-2.5 shrink-0 rounded-[2px]', part.className)} style={{ background: part.color }} />
          <span>{part.label}</span>
          <span className="text-muted-foreground">{part.meaning}</span>
          <span className="ml-auto font-medium tabular-nums">{Math.round((part.value / total) * 100)}%</span>
        </li>
      ))}
    </ul>
  )
}

/** The colour key, shown once above the list. Only the parts that occur in the list. */
export function ContributionLegend({ items }: { items: Record<string, number>[] }) {
  const present = SCORE_PARTS.filter((part) => items.some((components) => (components[part.key] ?? 0) > 0))
  if (present.length === 0) return null
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground" aria-label="Colours of the match bar">
      {present.map((part) => (
        <li key={part.key} className="flex items-center gap-1.5">
          <span className={cn('size-2.5 rounded-[2px]', part.className)} style={{ background: part.color }} />
          {part.label} <span className="hidden lg:inline">· {part.meaning}</span>
        </li>
      ))}
    </ul>
  )
}
