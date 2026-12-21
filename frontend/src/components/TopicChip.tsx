import { Check } from 'lucide-react'
import { cn } from 'cn'

interface TopicChipProps {
  name: string
  /** Broader topic, shown as a tooltip. */
  parentName?: string
  count?: number
  selected?: boolean
  /** Given: the chip is a toggle button (onboarding). Missing: it is a plain label (paper cards). */
  onToggle?: () => void
}

/** A research topic. The name always comes from the API: k-means keywords today, OpenAlex topics later. */
export function TopicChip({ name, parentName, count, selected = false, onToggle }: TopicChipProps) {
  const look = cn(
    'inline-flex max-w-full items-center gap-1.5 rounded-full border px-3 py-1 text-xs',
    selected ? 'border-primary bg-primary text-primary-foreground' : 'border-border bg-accent text-accent-foreground',
  )
  const label = <span className="truncate">{name}</span>
  if (!onToggle) {
    return <span className={look} title={parentName ? `${parentName} › ${name}` : name}>{label}</span>
  }
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onToggle}
      title={parentName ? `${parentName} › ${name}` : name}
      className={cn(look, 'min-h-8 transition-colors', !selected && 'bg-card text-foreground hover:border-primary hover:bg-accent')}
    >
      {selected && <Check aria-hidden className="size-3.5 shrink-0" />}
      {label}
      {count !== undefined && (
        <span className={cn('tabular-nums', selected ? 'opacity-80' : 'text-muted-foreground')}>{count.toLocaleString('en')}</span>
      )}
    </button>
  )
}
