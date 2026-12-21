import type { MetadataStatus } from '@/api/types'
import { AFTER_ENRICHMENT } from '@/components/DisabledHint'
import { ExploreSlider, TrendSlider } from '@/components/ExploreSlider'
import { SegmentedControl } from '@/components/ModeSelector'
import { MODES, STRATEGIES } from '@/lib/engine-labels'
import type { FeedParams } from '@/lib/feed-params'

const NEEDS_LIBRARY = 'Save a paper first: this needs a library'

interface FeedControlsProps {
  params: FeedParams
  coldStart: boolean
  metadata?: MetadataStatus
  onChange: (part: Partial<FeedParams>) => void
}

/** Method, mode and the two sliders. Moving a slider also selects the mode that uses it. */
export function FeedControls({ params, coldStart, metadata, onChange }: FeedControlsProps) {
  const needsLibrary = coldStart ? NEEDS_LIBRARY : undefined
  const needsTrends = needsLibrary ?? (metadata?.trends ? undefined : AFTER_ENRICHMENT)
  return (
    <section aria-label="Feed controls" className="grid gap-6 rounded-lg border p-4 sm:px-6 sm:py-5 xl:grid-cols-[auto_1fr] xl:gap-10">
      <div className="space-y-4">
        <div>
          <p className="mb-2 text-sm font-medium">Method</p>
          <SegmentedControl label="Method" value={coldStart ? null : params.strategy} onChange={(strategy) => onChange({ strategy })}
            options={STRATEGIES.map((option) => ({ ...option, summary: `${option.label} ${option.summary}`, disabledReason: needsLibrary }))} />
        </div>
        <div>
          <p className="mb-2 text-sm font-medium">Mode</p>
          <SegmentedControl label="Mode" value={coldStart ? null : params.mode} onChange={(mode) => onChange({ mode })}
            options={MODES.map((option) => ({ ...option, disabledReason: option.value === 'trend' ? needsTrends : needsLibrary }))} />
        </div>
      </div>
      <div className="grid content-between gap-6 sm:grid-cols-2 xl:grid-cols-1 xl:gap-4">
        <ExploreSlider value={params.explore} disabledReason={needsLibrary} onChange={(explore) => onChange({ explore, mode: 'diversity' })} />
        <TrendSlider value={needsTrends ? 0 : params.trend} disabledReason={needsTrends} onChange={(trend) => onChange({ trend, mode: 'trend' })} />
      </div>
    </section>
  )
}
