import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { X } from 'lucide-react'
import { useMetadataStatus, useTaxonomy } from '@/api/queries'
import { AFTER_ENRICHMENT, DisabledHint } from '@/components/DisabledHint'
import { RetractedFilter, TypeFilter, VenueRankFilter, VenueTypeFilter, YearFilter } from '@/components/MetadataFilters'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectGroup, SelectItem, SelectLabel, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { SearchParams } from '@/lib/search-params'

const ANY_TOPIC = 'any'

interface SettledInputProps extends Omit<React.ComponentProps<'input'>, 'value' | 'onChange'> {
  value: string
  onSettle: (value: string) => void
}

/** A text field that reports its value once typing has paused, and follows the URL when that changes. */
export function SettledInput({ value, onSettle, ...input }: SettledInputProps) {
  const [draft, setDraft] = useState<string | null>(null)
  const settle = useRef(onSettle)
  useEffect(() => {
    settle.current = onSettle
  })
  useEffect(() => {
    if (draft === null) return
    const timer = setTimeout(() => {
      if (draft.trim() !== value) settle.current(draft.trim())
      setDraft(null)
    }, 350)
    return () => clearTimeout(timer)
  }, [draft, value])
  return <Input {...input} maxLength={200} value={draft ?? value} onChange={(event) => setDraft(event.target.value)} />
}

function KeywordInput({ words, onChange }: { words: string[]; onChange: (words: string[]) => void }) {
  const [text, setText] = useState('')
  const add = () => {
    const word = text.trim().replace(/^#/, '')
    if (word && !words.includes(word)) onChange([...words, word])
    setText('')
  }
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === 'Enter' || event.key === ',') {
      event.preventDefault()
      add()
    } else if (event.key === 'Backspace' && !text && words.length) onChange(words.slice(0, -1))
  }
  return (
    <div className="flex min-h-9 flex-wrap items-center gap-1.5 rounded-md border border-input bg-card px-2 py-1 focus-within:border-ring focus-within:ring-[3px] focus-within:ring-ring/50">
      {words.map((word) => (
        <span key={word} className="inline-flex items-center gap-1 rounded-sm bg-accent py-0.5 pr-1 pl-2 text-xs text-accent-foreground">
          {word}
          <button type="button" aria-label={`Remove keyword ${word}`} onClick={() => onChange(words.filter((other) => other !== word))}><X aria-hidden className="size-3.5" /></button>
        </span>
      ))}
      <input id="keywords" maxLength={100} value={text} onChange={(event) => setText(event.target.value)} onKeyDown={onKeyDown} onBlur={add}
        placeholder={words.length ? 'Add another' : 'Type one, press Enter'} className="min-w-28 flex-1 bg-transparent text-sm outline-none placeholder:text-muted-foreground" />
    </div>
  )
}

function TopicSelect({ topic, onChange }: { topic?: number; onChange: (topic?: number) => void }) {
  const { data: taxonomy } = useTaxonomy()
  return (
    <Select value={topic?.toString() ?? ANY_TOPIC} disabled={!taxonomy} onValueChange={(value) => onChange(value === ANY_TOPIC ? undefined : Number(value))}>
      <SelectTrigger id="topic" className="w-full bg-card"><SelectValue placeholder="Any topic" /></SelectTrigger>
      <SelectContent className="max-h-96">
        <SelectItem value={ANY_TOPIC}>Any topic</SelectItem>
        {taxonomy?.fields.map((field) => (
          <SelectGroup key={field.node_id}>
            <SelectLabel>{field.name}</SelectLabel>
            <SelectItem value={String(field.node_id)}>All of: {field.name}</SelectItem>
            {field.children.map((child) => <SelectItem key={child.node_id} value={String(child.node_id)}>{child.name}</SelectItem>)}
          </SelectGroup>
        ))}
      </SelectContent>
    </Select>
  )
}

interface SearchFiltersProps {
  params: SearchParams
  onChange: (part: Partial<SearchParams>, options?: { typing?: boolean }) => void
}

export function SearchFilters({ params, onChange }: SearchFiltersProps) {
  const { data: metadata } = useMetadataStatus()
  const metadataFilter = { values: params, metadata, onChange }
  return (
    <section aria-label="Filters" className="sheet grid gap-x-6 gap-y-5 p-4 sm:grid-cols-2 sm:px-6 sm:py-5 lg:grid-cols-4">
      <div className="space-y-2">
        <Label htmlFor="title">Title contains</Label>
        <SettledInput id="title" value={params.title} onSettle={(title) => onChange({ title }, { typing: true })} className="bg-card" />
      </div>
      <div className="space-y-2">
        <Label htmlFor="author">Author</Label>
        <DisabledHint reason={metadata?.authors ? undefined : AFTER_ENRICHMENT} className="block cursor-not-allowed rounded-md">
          <SettledInput id="author" disabled={!metadata?.authors} value={params.author} onSettle={(author) => onChange({ author }, { typing: true })} className="bg-card" />
        </DisabledHint>
      </div>
      <div className="space-y-2">
        <Label htmlFor="keywords">Tags or keywords</Label>
        <KeywordInput words={params.keywords} onChange={(keywords) => onChange({ keywords })} />
      </div>
      <div className="space-y-2">
        <Label htmlFor="topic">Topic</Label>
        <TopicSelect topic={params.topic} onChange={(topic) => onChange({ topic })} />
      </div>
      <YearFilter {...metadataFilter} />
      <TypeFilter {...metadataFilter} />
      <VenueTypeFilter value={params.venueType} metadata={metadata} onChange={(venueType) => onChange({ venueType })} />
      <VenueRankFilter {...metadataFilter} />
      <div className="self-end pb-2"><RetractedFilter {...metadataFilter} /></div>
    </section>
  )
}
