import { SlidersHorizontal } from 'lucide-react'
import type { MetadataStatus } from '@/api/types'
import { RetractedFilter, TypeFilter, YearFilter, type FilterValues } from '@/components/MetadataFilters'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'

interface FilterPanelProps {
  values: FilterValues
  metadata?: MetadataStatus
  onChange: (values: Partial<FilterValues>) => void
}

/** The feed's filters: year, document type and retractions. */
export function FilterPanel({ values, metadata, onChange }: FilterPanelProps) {
  const active = [values.yearFrom ?? values.yearTo, values.type, values.excludeRetracted || undefined].filter((v) => v !== undefined).length
  const shared = { values, metadata, onChange }
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="outline">
          <SlidersHorizontal aria-hidden /> Filters
          {active > 0 && <span className="rounded-full bg-primary px-1.5 text-xs text-primary-foreground tabular-nums">{active}</span>}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 space-y-6 p-4">
        <YearFilter {...shared} />
        <TypeFilter {...shared} />
        <RetractedFilter {...shared} />
        {active > 0 && (
          <Button variant="link" className="h-auto p-0"
            onClick={() => onChange({ yearFrom: undefined, yearTo: undefined, type: undefined, excludeRetracted: false })}>Clear filters</Button>
        )}
      </PopoverContent>
    </Popover>
  )
}
