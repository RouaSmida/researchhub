import { useState } from 'react'
import { ArrowUp, Plus, VolumeX } from 'lucide-react'
import { cn } from 'cn'
import { useInterests, useSetInterest, useTaxonomy } from '@/api/queries'
import { RowsSkeleton } from '@/components/Skeletons'
import { ErrorState } from '@/components/States'
import { Button } from '@/components/ui/button'
import { Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from '@/components/ui/command'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'

const BOOST = 2
const MUTE = -1

interface TopicRow {
  nodeId: number
  name: string
  weight: number
}

interface TopicControlProps {
  topic: TopicRow
  disabled: boolean
  /** null = back to normal */
  onChange: (weight: number | null) => void
}

/** One topic as a chip with its state written on it, plus the two switches. */
function TopicControl({ topic, disabled, onChange }: TopicControlProps) {
  const boosted = topic.weight > 0
  const muted = topic.weight < 0
  const toggle = 'grid size-8 place-items-center rounded-full disabled:opacity-50'
  return (
    <li data-state={boosted ? 'boosted' : muted ? 'muted' : 'normal'}
      className={cn('inline-flex items-center gap-0.5 rounded-full border py-0.5 pr-1 pl-4 text-sm',
        boosted && 'border-primary bg-accent text-accent-foreground', muted && 'border-dashed border-input text-muted-foreground', !boosted && !muted && 'bg-card')}>
      <span className={cn(muted && 'line-through')}>{topic.name}</span>
      {(boosted || muted) && <span className="ml-1.5 text-xs font-medium">{boosted ? 'boosted' : 'muted'}</span>}
      <span className="ml-1.5 flex">
        <button type="button" disabled={disabled} aria-pressed={boosted} aria-label={`Boost ${topic.name}`} title={boosted ? 'Stop boosting' : 'Show me more of this'}
          onClick={() => onChange(boosted ? null : BOOST)} className={cn(toggle, boosted ? 'bg-primary text-primary-foreground' : 'hover:bg-muted')}>
          <ArrowUp aria-hidden className="size-4" />
        </button>
        <button type="button" disabled={disabled} aria-pressed={muted} aria-label={`Mute ${topic.name}`} title={muted ? 'Stop muting' : 'Hide this topic from every list'}
          onClick={() => onChange(muted ? null : MUTE)} className={cn(toggle, muted ? 'bg-foreground text-background' : 'hover:bg-muted')}>
          <VolumeX aria-hidden className="size-4" />
        </button>
      </span>
    </li>
  )
}

/** Boost, mute or add topics. Shows the topics of the library and every topic the user already set. */
export function InterestEditor({ libraryTopics }: { libraryTopics: { topic_id: number; name: string }[] }) {
  const taxonomy = useTaxonomy()
  const interests = useInterests()
  const setInterest = useSetInterest()
  const [adding, setAdding] = useState(false)

  const failed = [taxonomy, interests].find((query) => query.isError)
  if (failed) return <ErrorState title="Your topics could not be loaded" error={failed.error} onRetry={() => void failed.refetch()} />
  if (!taxonomy.data || !interests.data) return <RowsSkeleton count={2} />

  const allTopics = taxonomy.data.fields.flatMap((field) => field.children.map((topic) => ({ ...topic, parent: field.name })))
  const weights = new Map(interests.data.map((interest) => [interest.node_id, interest.weight]))
  const rows: TopicRow[] = interests.data.map((interest) => ({ nodeId: interest.node_id, name: interest.name, weight: interest.weight }))
  for (const { topic_id } of libraryTopics) {
    const node = allTopics.find((topic) => topic.topic_id === topic_id)
    if (node && !weights.has(node.node_id)) rows.push({ nodeId: node.node_id, name: node.name, weight: 0 })
  }
  const shown = new Set(rows.map((row) => row.nodeId))
  const change = (nodeId: number, weight: number | null) => setInterest.mutate({ nodeId, weight })

  return (
    <div className="space-y-4">
      {rows.length > 0 && (
        <ul className="flex flex-wrap gap-2" aria-label="Your topics">
          {rows.map((topic) => (
            <TopicControl key={topic.nodeId} topic={topic} disabled={setInterest.isPending} onChange={(weight) => change(topic.nodeId, weight)} />
          ))}
        </ul>
      )}
      <Popover open={adding} onOpenChange={setAdding}>
        <PopoverTrigger asChild><Button variant="outline"><Plus aria-hidden /> Add a topic</Button></PopoverTrigger>
        <PopoverContent align="start" className="w-96 p-0">
          <Command>
            <CommandInput placeholder="Search topics" />
            <CommandList>
              <CommandEmpty>No topic matches.</CommandEmpty>
              <CommandGroup>
                {allTopics.filter((topic) => !shown.has(topic.node_id)).map((topic) => (
                  <CommandItem key={topic.node_id} value={`${topic.name} ${topic.parent} ${topic.node_id}`}
                    onSelect={() => { setAdding(false); change(topic.node_id, BOOST) }}>
                    <span className="min-w-0 flex-1 truncate">{topic.name}</span>
                    <span className="text-xs text-muted-foreground tabular-nums">{topic.n_papers} papers</span>
                  </CommandItem>
                ))}
              </CommandGroup>
            </CommandList>
          </Command>
        </PopoverContent>
      </Popover>
    </div>
  )
}
