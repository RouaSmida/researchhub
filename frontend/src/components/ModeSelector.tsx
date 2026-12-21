import { cn } from 'cn'
import type { LucideIcon } from 'lucide-react'
import { ToggleGroup } from 'radix-ui'
import { DisabledHint } from '@/components/DisabledHint'

export interface SegmentOption<T extends string> {
  value: T
  label: string
  summary: string
  icon?: LucideIcon
  /** Reason why this option is off, shown as a tooltip. */
  disabledReason?: string
}

interface SegmentedControlProps<T extends string> {
  label: string
  value: T | null
  options: SegmentOption<T>[]
  onChange: (value: T) => void
}

/** A segmented control: arrow keys move between options (Radix ToggleGroup). */
export function SegmentedControl<T extends string>({ label, value, options, onChange }: SegmentedControlProps<T>) {
  return (
    <ToggleGroup.Root
      type="single"
      aria-label={label}
      value={value ?? ''}
      onValueChange={(next) => next && onChange(next as T)} // '' = click on the active option: keep it
      className="inline-flex max-w-full flex-wrap gap-1 rounded-lg border bg-card p-1"
    >
      {options.map(({ value: option, label: text, summary, icon: Icon, disabledReason }) => (
        <DisabledHint key={option} reason={disabledReason}>
          <ToggleGroup.Item
            value={option}
            disabled={Boolean(disabledReason)}
            title={disabledReason ? undefined : summary}
            className={cn(
              'inline-flex h-8 items-center gap-1.5 rounded-md px-3 text-sm transition-colors',
              'hover:bg-accent disabled:pointer-events-none disabled:opacity-45',
              'data-[state=on]:bg-primary data-[state=on]:font-medium data-[state=on]:text-primary-foreground',
            )}
          >
            {Icon && <Icon aria-hidden className="size-4" />}
            {text}
          </ToggleGroup.Item>
        </DisabledHint>
      ))}
    </ToggleGroup.Root>
  )
}
