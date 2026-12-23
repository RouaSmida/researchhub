/** The filters that need OpenAlex metadata, shared by the feed and the search page. Each is off, with the reason, until its data exists. */
import { useId, useState } from 'react'
import type { MetadataStatus } from '@/api/types'
import { AFTER_ENRICHMENT, DisabledHint } from '@/components/DisabledHint'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { VENUE_TIERS } from '@/lib/venue-rank'

export interface FilterValues {
  yearFrom?: number
  yearTo?: number
  type?: string
  excludeRetracted: boolean
  venueTier?: number
}

interface MetadataFilterProps {
  values: FilterValues
  metadata?: MetadataStatus
  onChange: (part: Partial<FilterValues>) => void
}

const ANY_TYPE = 'any'
const BLOCK = 'block cursor-not-allowed rounded-md'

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

export function YearFilter({ values, metadata, onChange }: MetadataFilterProps) {
  const available = Boolean(metadata?.years)
  return (
    <fieldset>
      <legend className="mb-2 font-sans text-sm font-medium">Publication year</legend>
      <DisabledHint reason={available ? undefined : AFTER_ENRICHMENT} className={BLOCK}>
        <div className="flex items-center gap-2">
          <YearInput key={`from-${values.yearFrom}`} label="From year" value={values.yearFrom} disabled={!available}
            placeholder={metadata?.year_min?.toString() ?? 'From'} onCommit={(yearFrom) => onChange({ yearFrom })} />
          <span className="text-sm text-muted-foreground">to</span>
          <YearInput key={`to-${values.yearTo}`} label="To year" value={values.yearTo} disabled={!available}
            placeholder={metadata?.year_max?.toString() ?? 'To'} onCommit={(yearTo) => onChange({ yearTo })} />
        </div>
      </DisabledHint>
    </fieldset>
  )
}

export function TypeFilter({ values, metadata, onChange }: MetadataFilterProps) {
  const docTypes = metadata?.doc_types ?? []
  return (
    <div className="space-y-2">
      <p className="font-sans text-sm font-medium">Document type</p>
      <DisabledHint reason={docTypes.length ? undefined : AFTER_ENRICHMENT} className={BLOCK}>
        <Select value={values.type ?? ANY_TYPE} disabled={docTypes.length === 0}
          onValueChange={(type) => onChange({ type: type === ANY_TYPE ? undefined : type })}>
          <SelectTrigger className="w-full" aria-label="Document type"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value={ANY_TYPE}>Any type</SelectItem>
            {docTypes.map((type) => <SelectItem key={type} value={type}>{type}</SelectItem>)}
          </SelectContent>
        </Select>
      </DisabledHint>
    </div>
  )
}

interface VenueTypeFilterProps {
  value?: string
  metadata?: MetadataStatus
  onChange: (venueType?: string) => void
}

/** Journal, conference, repository...: the OpenAlex type of the paper's venue (search only). */
export function VenueTypeFilter({ value, metadata, onChange }: VenueTypeFilterProps) {
  const venueTypes = metadata?.venue_types ?? []
  return (
    <div className="space-y-2">
      <p className="font-sans text-sm font-medium">Venue type</p>
      <DisabledHint reason={venueTypes.length ? undefined : AFTER_ENRICHMENT} className={BLOCK}>
        <Select value={value ?? ANY_TYPE} disabled={venueTypes.length === 0}
          onValueChange={(type) => onChange(type === ANY_TYPE ? undefined : type)}>
          <SelectTrigger className="w-full" aria-label="Venue type"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value={ANY_TYPE}>Any venue</SelectItem>
            {venueTypes.map((type) => <SelectItem key={type} value={type}>{type}</SelectItem>)}
          </SelectContent>
        </Select>
      </DisabledHint>
    </div>
  )
}

/** "Venue rank at least ...": CORE A*-C conferences and SCImago Q1-Q4 journals on one 4-tier scale. */
export function VenueRankFilter({ values, metadata, onChange }: MetadataFilterProps) {
  const available = Boolean(metadata?.venue_ranks)
  return (
    <div className="space-y-2">
      <p className="font-sans text-sm font-medium">Venue rank at least</p>
      <DisabledHint reason={available ? undefined : 'Available once the venue rankings are loaded.'} className={BLOCK}>
        <Select value={values.venueTier?.toString() ?? ANY_TYPE} disabled={!available}
          onValueChange={(tier) => onChange({ venueTier: tier === ANY_TYPE ? undefined : Number(tier) })}>
          <SelectTrigger className="w-full" aria-label="Venue rank at least"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value={ANY_TYPE}>Any venue, ranked or not</SelectItem>
            {VENUE_TIERS.map((option) => <SelectItem key={option.tier} value={option.tier.toString()}>{option.label}</SelectItem>)}
          </SelectContent>
        </Select>
      </DisabledHint>
      <p className="text-xs text-muted-foreground">CORE (conferences) and SCImago (journals) rate the venue, not the paper.</p>
    </div>
  )
}

export function RetractedFilter({ values, metadata, onChange }: MetadataFilterProps) {
  const id = useId()
  return (
    <DisabledHint reason={metadata?.retractions ? undefined : AFTER_ENRICHMENT} className={BLOCK}>
      <div className="flex items-center justify-between gap-3">
        <Label htmlFor={id}>Hide retracted papers</Label>
        <Switch id={id} disabled={!metadata?.retractions} checked={values.excludeRetracted}
          onCheckedChange={(excludeRetracted) => onChange({ excludeRetracted })} />
      </div>
    </DisabledHint>
  )
}
