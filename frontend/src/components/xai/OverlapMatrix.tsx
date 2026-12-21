import type { Comparison } from '@/api/types'
import { LAB_STRATEGIES } from '@/lib/xai'

const LABELS = LAB_STRATEGIES.map((option) => option.label)
/** Colour is full at 8 shared papers of 10 (Jaccard 8 / 12). The scale is fixed, so users can be compared. */
const FULL_COLOUR = 8 / 12

/** Pairwise Jaccard overlap as a small heatmap. Pointing at a cell marks the shared papers in the lists above. */
export function OverlapMatrix({ comparison, onHighlight }: { comparison: Comparison; onHighlight: (paperIds: number[]) => void }) {
  const pair = (a: string, b: string) => comparison.overlap.find((cell) => (cell.a === a && cell.b === b) || (cell.a === b && cell.b === a))
  const clear = () => onHighlight([])
  return (
    <table className="w-full max-w-xl table-fixed border-separate border-spacing-1 text-sm">
      <caption className="sr-only">Jaccard overlap between the top 10 of each pair of methods</caption>
      <thead>
        <tr>
          <th className="w-20" />
          {LABELS.map((label) => <th key={label} scope="col" className="pb-1 text-xs font-medium text-muted-foreground">{label}</th>)}
        </tr>
      </thead>
      <tbody>
        {LABELS.map((row) => (
          <tr key={row}>
            <th scope="row" className="pr-2 text-right text-xs font-medium text-muted-foreground">{row}</th>
            {LABELS.map((column) => {
              const cell = pair(row, column)
              if (!cell) return <td key={column} className="h-11 rounded-sm bg-muted text-center text-muted-foreground"><span aria-label="the same method">–</span></td>
              const strength = Math.min(1, cell.jaccard / FULL_COLOUR)
              const name = `${row} and ${column} share ${cell.shared.length} ${cell.shared.length === 1 ? 'paper' : 'papers'}, Jaccard ${cell.jaccard.toFixed(2)}`
              return (
                <td key={column} className="p-0">
                  <button
                    type="button" aria-label={name} title={name}
                    onMouseEnter={() => onHighlight(cell.shared)} onFocus={() => onHighlight(cell.shared)} onMouseLeave={clear} onBlur={clear}
                    className="h-11 w-full cursor-default rounded-sm border tabular-nums"
                    style={{
                      // At most 45% blue: ink stays readable on every step, in light and dark mode.
                      background: `color-mix(in oklab, var(--primary) ${Math.round(strength * 45)}%, var(--card))`,
                    }}
                  >
                    {cell.jaccard.toFixed(2)}
                  </button>
                </td>
              )
            })}
          </tr>
        ))}
      </tbody>
    </table>
  )
}
