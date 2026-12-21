import { useId, useState } from 'react'
import { SlidersHorizontal } from 'lucide-react'
import type { MetadataStatus } from '@/api/types'
import { AFTER_ENRICHMENT, DisabledHint } from '@/components/DisabledHint'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import type { FeedParams } from '@/lib/feed-params'

export type FilterValues = Pick<FeedParams, 'yearFrom' | 'yearTo' | 'type' | 'excludeRetracted'>
const ANY_TYPE = 'any'

interface YearInputProps {
  label: string
  value?: number
  placeholder: string
  disabled: boolean
  onCommit: (year?: number) => void
}

/** Applies the year when the user leaves the field or presses Enter, not while they type "20". */
function YearInput({ label, value, placeholder, disabled, onCommit }: YearInputProps) {
  const [text, setText] = useState(value?.toString() ?? '')
  const commit = () => {
    const year = /^\d{4}$/.test(text) ? Number(text) : undefined
    setText(year?.toString() ?? '')
    if (year !== value) onCommit(year)
  }
  return (
    <Input
      aria-label={label} inputMode="numeric" maxLength={4} placeholder={placeholder} disabled={disabled}
      value={text} onChange={(event) => setText(event.target.value)} onBlur={commit}
      onKeyDown={(event) => event.key === 'Enter' && commit()}
    />
  )
}

interface FilterPanelProps {
  values: FilterValues
  metadata?: MetadataStatus
  onChange: (values: FilterValues) => void
}

/** Year, document type and retraction filters. Each one is off until the API says its data is loaded. */
export function FilterPanel({ values, metadata, onChange }: FilterPanelProps) {
  const retractedId = useId()
  const change = (part: Partial<FilterValues>) => onChange({ ...values, ...part })
  const active = [values.yearFrom ?? values.yearTo, values.type, values.excludeRetracted || undefined].filter((v) => v !== undefined).length
  const hasYears = Boolean(metadata?.years)
  const docTypes = metadata?.doc_types ?? []
  const block = 'block cursor-not-allowed rounded-md'

  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="outline">
          <SlidersHorizontal aria-hidden /> Filters
          {active > 0 && <span className="rounded-full bg-primary px-1.5 text-xs text-primary-foreground tabular-nums">{active}</span>}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 space-y-6 p-4">
        <fieldset className="space-y-2">
          <legend className="mb-2 text-sm font-medium">Publication year</legend>
          <DisabledHint reason={hasYears ? undefined : AFTER_ENRICHMENT} className={block}>
            <div className="flex items-center gap-2">
              <YearInput key={`from-${values.yearFrom}`} label="From year" value={values.yearFrom} disabled={!hasYears}
                placeholder={metadata?.year_min?.toString() ?? 'From'} onCommit={(yearFrom) => change({ yearFrom })} />
              <span className="text-sm text-muted-foreground">to</span>
              <YearInput key={`to-${values.yearTo}`} label="To year" value={values.yearTo} disabled={!hasYears}
                placeholder={metadata?.year_max?.toString() ?? 'To'} onCommit={(yearTo) => change({ yearTo })} />
            </div>
          </DisabledHint>
        </fieldset>
        <div className="space-y-2">
          <p className="text-sm font-medium">Document type</p>
          <DisabledHint reason={docTypes.length ? undefined : AFTER_ENRICHMENT} className={block}>
            <Select value={values.type ?? ANY_TYPE} disabled={docTypes.length === 0}
              onValueChange={(type) => change({ type: type === ANY_TYPE ? undefined : type })}>
              <SelectTrigger className="w-full" aria-label="Document type"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value={ANY_TYPE}>Any type</SelectItem>
                {docTypes.map((type) => <SelectItem key={type} value={type}>{type}</SelectItem>)}
              </SelectContent>
            </Select>
          </DisabledHint>
        </div>
        <DisabledHint reason={metadata?.retractions ? undefined : AFTER_ENRICHMENT} className={block}>
          <div className="flex items-center justify-between">
            <Label htmlFor={retractedId}>Hide retracted papers</Label>
            <Switch id={retractedId} disabled={!metadata?.retractions} checked={values.excludeRetracted}
              onCheckedChange={(excludeRetracted) => change({ excludeRetracted })} />
          </div>
        </DisabledHint>
        {active > 0 && (
          <Button variant="link" className="h-auto p-0" onClick={() => onChange({ excludeRetracted: false })}>Clear filters</Button>
        )}
      </PopoverContent>
    </Popover>
  )
}
