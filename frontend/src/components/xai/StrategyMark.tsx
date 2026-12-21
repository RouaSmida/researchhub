import { LAB_STRATEGIES } from '@/lib/xai'

const PARTS = LAB_STRATEGIES.filter((option) => option.color)

/** The colour of a method in the contribution bar. The hybrid shows the four colours it is made of. */
export function StrategyMark({ color }: { color?: string }) {
  return (
    <span aria-hidden className="flex size-3 shrink-0 overflow-hidden rounded-[3px]">
      {color
        ? <span className="flex-1" style={{ background: color }} />
        : PARTS.map((part) => <span key={part.strategy} className="flex-1" style={{ background: part.color }} />)}
    </span>
  )
}
