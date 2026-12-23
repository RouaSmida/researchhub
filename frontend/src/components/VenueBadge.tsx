import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { venueRankText } from '@/lib/venue-rank'

/**
 * The venue's external rank (CORE A*-C for conferences, SCImago Q1-Q4 for journals). A signal about
 * where the paper appeared, not a judgement of the paper; unranked papers show nothing.
 */
export function VenueBadge({ rank, source }: { rank?: string | null; source?: string | null }) {
  if (!rank) return null
  const text = venueRankText(rank, source)
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span tabIndex={0} aria-label={text.label} data-testid="venue-badge"
          className="mr-2 rounded-sm border border-annotation-rule px-1.5 py-0.5 font-sans text-xs font-medium text-annotation not-italic">
          {rank}
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-72">{text.tooltip}</TooltipContent>
    </Tooltip>
  )
}
