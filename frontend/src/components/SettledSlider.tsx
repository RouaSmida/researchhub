import { useEffect, useRef, useState, type ReactNode } from 'react'
import { DisabledHint } from '@/components/DisabledHint'
import { Slider } from '@/components/ui/slider'

const SETTLE_MS = 300

export interface SettledSliderProps {
  label: string
  value: number
  onChange: (value: number) => void
  lowLabel: ReactNode
  highLabel: ReactNode
  disabledReason?: string
}

/**
 * A 0-1 slider that moves at once but reports a value only after it has rested for 300 ms.
 * Dragging then costs a few API requests instead of one per pixel (the API allows 60 per minute),
 * and the list still re-orders while the user is holding the thumb.
 */
export function SettledSlider({ label, value, onChange, lowLabel, highLabel, disabledReason }: SettledSliderProps) {
  const [draft, setDraft] = useState<number | null>(null)
  const report = useRef(onChange)
  useEffect(() => {
    report.current = onChange
  })
  useEffect(() => {
    if (draft === null) return
    const timer = setTimeout(() => {
      if (draft !== value) report.current(draft)
      setDraft(null)
    }, SETTLE_MS)
    return () => clearTimeout(timer)
  }, [draft, value])

  const shown = draft ?? value
  const percent = `${Math.round(shown * 100)}%`
  return (
    <DisabledHint reason={disabledReason} className="block cursor-not-allowed rounded-md opacity-55">
      <div className="w-full">
        <div className="mb-2 flex items-baseline justify-between text-sm">
          <span className="section-label text-lg">{label}</span>
          <span className="text-xs text-muted-foreground tabular-nums">{disabledReason ? 'off' : percent}</span>
        </div>
        <Slider
          aria-label={label}
          aria-valuetext={percent}
          min={0} max={1} step={0.05}
          value={[shown]}
          disabled={Boolean(disabledReason)}
          onValueChange={([next]) => setDraft(Math.round(next * 100) / 100)}
        />
        <div className="mt-2 flex justify-between text-xs text-muted-foreground"><span>{lowLabel}</span><span>{highLabel}</span></div>
      </div>
    </DisabledHint>
  )
}
