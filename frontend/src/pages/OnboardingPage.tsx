import { useState } from 'react'
import { ArrowRight, Check, Plus, X } from 'lucide-react'
import { useNavigate } from 'react-router'
import { useCompleteOnboarding, useInterests, useMe, usePaperSearch, useTaxonomy, useTopicSuggestions } from '@/api/queries'
import type { Interest, Paper, Taxonomy, User } from '@/api/types'
import { Logo } from '@/components/layout/Logo'
import { ThemeToggle } from '@/components/layout/ThemeToggle'
import { FeedSkeleton, TopicsSkeleton } from '@/components/Skeletons'
import { ErrorState } from '@/components/States'
import { TopicChip } from '@/components/TopicChip'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Skeleton } from '@/components/ui/skeleton'
import { useDebouncedValue } from '@/hooks/use-debounced-value'
import { skipOnboarding } from '@/lib/onboarding'

const MAX_TOPICS = 50 // API limit
const PAPER_GOAL = 3 // the cold-start study on validation users: 3 saved papers beat topics alone (NDCG@10 0.118 vs 0.010)
const SUGGESTED_TOPICS = 4 // suggestions are shown for the first few chosen topics only
const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`

/** Fields whose name matches keep all their topics; otherwise only the matching topics stay. */
function filterTaxonomy(taxonomy: Taxonomy, text: string): Taxonomy['fields'] {
  const wanted = text.trim().toLowerCase()
  if (!wanted) return taxonomy.fields
  return taxonomy.fields
    .map((field) => field.name.toLowerCase().includes(wanted) ? field
      : { ...field, children: field.children.filter((topic) => topic.name.toLowerCase().includes(wanted)) })
    .filter((field) => field.children.length > 0)
}

function TopicPicker({ selected, onToggle }: { selected: Set<number>; onToggle: (nodeId: number) => void }) {
  const { data, isError, error, refetch } = useTaxonomy()
  const [text, setText] = useState('')
  if (isError) return <ErrorState title="Topics could not be loaded" error={error} onRetry={() => void refetch()} />
  if (!data) return <TopicsSkeleton />
  const fields = filterTaxonomy(data, text)
  return (
    <div className="space-y-4">
      <Input type="search" aria-label="Search topics" placeholder="Search topics, for example: networks" value={text}
        onChange={(event) => setText(event.target.value)} className="h-10 max-w-md bg-card" />
      {fields.length === 0 && (
        <p className="py-8 text-sm text-muted-foreground">
          No topic matches “{text}”. <button type="button" className="font-medium text-primary hover:underline" onClick={() => setText('')}>Show all topics</button>
        </p>
      )}
      <div className="grid gap-4 md:grid-cols-2">
        {fields.map((field) => (
          <section key={field.node_id} className="rounded-lg border p-4" aria-label={field.name}>
            <h3 className="mb-3 text-lg">{field.name}</h3>
            <div className="flex flex-wrap gap-2">
              {field.children.map((topic) => (
                <TopicChip key={topic.node_id} name={topic.name} count={topic.n_papers}
                  selected={selected.has(topic.node_id)} onToggle={() => onToggle(topic.node_id)} />
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  )
}

/** One chosen topic and its most saved papers, each one click away from the library. */
function TopicSuggestions({ nodeId, name, picked, onPick }: { nodeId: number; name: string; picked: Set<number>; onPick: (paper: Paper) => void }) {
  const { data, isPending, isError } = useTopicSuggestions(nodeId, 3)
  if (isError) return null
  return (
    <li className="py-3">
      <h4 className="mb-1 text-sm font-medium">Popular in {name}</h4>
      {isPending ? <Skeleton className="h-16 rounded-md" /> : (
        <ul className="space-y-1" aria-label={`Suggested papers in ${name}`}>
          {(data?.results ?? []).map((paper) => (
            <li key={paper.id} className="flex items-center gap-3">
              <span className="min-w-0 flex-1 text-sm">{paper.title}</span>
              {picked.has(paper.id)
                ? <span className="inline-flex items-center gap-1 text-xs text-muted-foreground"><Check aria-hidden className="size-3.5" /> Picked</span>
                : <Button variant="outline" size="sm" aria-label={`Pick ${paper.title}`} onClick={() => onPick(paper)}><Plus aria-hidden /> Pick</Button>}
            </li>
          ))}
        </ul>
      )}
    </li>
  )
}

interface PaperPickerProps {
  papers: Paper[]
  onChange: (papers: Paper[]) => void
  topics: { nodeId: number; name: string }[]
}

/** Search the papers (optionally only inside the chosen topics) and pick the ones you like. */
function PaperPicker({ papers, onChange, topics }: PaperPickerProps) {
  const [text, setText] = useState('')
  const [onlyMyTopics, setOnlyMyTopics] = useState(false)
  const query = useDebouncedValue(text)
  const filterTopics = onlyMyTopics ? topics.map((topic) => topic.nodeId) : []
  const search = usePaperSearch(query, 6, filterTopics)
  const active = query.trim().length >= 2
  const picked = new Set(papers.map((paper) => paper.id))
  const results = active ? (search.data?.results ?? []).filter((paper) => !picked.has(paper.id)) : []
  const pick = (paper: Paper) => { if (!picked.has(paper.id)) onChange([...papers, paper]) }
  const remaining = Math.max(0, PAPER_GOAL - papers.length)
  return (
    <div className="max-w-3xl space-y-4">
      <p role="status" className="text-sm font-medium">
        {remaining > 0 ? `${papers.length} of ${PAPER_GOAL} picked: ${plural(remaining, 'more paper')} to go` : `${plural(papers.length, 'paper')} picked: enough for personal recommendations`}
      </p>
      {papers.length > 0 && (
        <ul className="divide-y rounded-md border bg-accent" aria-label="Papers you picked">
          {papers.map((paper) => (
            <li key={paper.id} className="flex items-center gap-3 px-4 py-2">
              <span className="min-w-0 flex-1">{paper.title}</span>
              <Button variant="ghost" size="icon-sm" aria-label={`Remove ${paper.title}`} onClick={() => onChange(papers.filter((other) => other.id !== paper.id))}><X aria-hidden /></Button>
            </li>
          ))}
        </ul>
      )}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <Input type="search" aria-label="Search papers" placeholder="Search by title, author or subject" value={text}
          onChange={(event) => setText(event.target.value)} className="h-10 max-w-md bg-card" />
        {topics.length > 0 && (
          <label className="inline-flex items-center gap-2 text-sm">
            <input type="checkbox" checked={onlyMyTopics} onChange={(event) => setOnlyMyTopics(event.target.checked)} className="size-4 accent-primary" />
            Only in my chosen topics
          </label>
        )}
      </div>
      {active && search.isError && <ErrorState title="Search did not work" error={search.error} onRetry={() => void search.refetch()} />}
      {active && search.isPending && <Skeleton className="h-32 rounded-lg" />}
      {active && search.data && results.length === 0 && <p role="status" className="text-sm text-muted-foreground">No other paper matches. Try fewer or more general words{onlyMyTopics ? ', or search all topics' : ''}.</p>}
      {results.length > 0 && (
        <ul className="divide-y sheet" aria-label="Search results">
          {results.map((paper) => (
            <li key={paper.id} className="flex items-center gap-3 px-4 py-2.5">
              <span className="min-w-0 flex-1">{paper.title}</span>
              <Button variant="outline" size="sm" aria-label={`Pick ${paper.title}`} onClick={() => pick(paper)}><Plus aria-hidden /> Pick</Button>
            </li>
          ))}
        </ul>
      )}
      {topics.length > 0 && (
        <div>
          <h3 className="section-label text-base">Suggested from your topics</h3>
          <ul className="divide-y" aria-label="Suggestions from your topics">
            {topics.slice(0, SUGGESTED_TOPICS).map((topic) => (
              <TopicSuggestions key={topic.nodeId} nodeId={topic.nodeId} name={topic.name} picked={picked} onPick={pick} />
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

function OnboardingForm({ me, interests }: { me: User; interests: Interest[] }) {
  const navigate = useNavigate()
  const complete = useCompleteOnboarding()
  const [selected, setSelected] = useState(() => new Set(interests.filter((i) => i.weight > 0).map((i) => i.node_id)))
  const [papers, setPapers] = useState<Paper[]>([])
  const [statement, setStatement] = useState(me.research_statement ?? '')
  const taxonomy = useTaxonomy()
  const topicNames = new Map((taxonomy.data?.fields ?? []).flatMap((field) => field.children.map((topic) => [topic.node_id, topic.name] as const)))
  const chosenTopics = [...selected].filter((nodeId) => topicNames.has(nodeId)).map((nodeId) => ({ nodeId, name: topicNames.get(nodeId)! }))

  const toggleTopic = (nodeId: number) => setSelected((current) => {
    const next = new Set(current)
    if (!next.delete(nodeId) && next.size < MAX_TOPICS) next.add(nodeId)
    return next
  })
  const answers = [
    selected.size && plural(selected.size, 'topic'), papers.length && plural(papers.length, 'paper'), statement.trim() && 'your description',
  ].filter(Boolean)

  const finish = () => complete.mutate({
    // Keep weights and mutes set earlier on the profile page; new topics start at weight 1.
    interests: [
      ...interests.filter((i) => i.weight < 0 && !selected.has(i.node_id)).map(({ node_id, weight }) => ({ node_id, weight })),
      ...[...selected].map((node_id) => ({ node_id, weight: interests.find((i) => i.node_id === node_id && i.weight > 0)?.weight ?? 1 })),
    ],
    papers, statement,
  }, { onSuccess: () => void navigate('/feed') })

  return (
    <>
      <main className="mx-auto max-w-5xl space-y-4 px-4 pt-6 pb-32 sm:px-8">
        <header className="sheet p-5 sm:p-8">
          <h1 className="text-4xl sm:text-5xl">What do you work on?</h1>
          <p className="mt-3 max-w-2xl text-lg text-ink-soft italic">
            Start with three papers you like. Topics and a sentence are optional extras. Your first recommendations use exactly what you give here, and say so.
          </p>
        </header>
        <section aria-labelledby="papers" className="sheet p-5 sm:p-8">
          <h2 id="papers" className="section-label text-xl">Pick 3 papers you like</h2>
          <p className="mb-4 border-b pb-3 text-ink-soft italic">
            3 papers give much better first recommendations than topics alone: in our test on simulated new users, the
            first ten recommendations scored about ten times higher. The papers also start your library.
          </p>
          <PaperPicker papers={papers} onChange={setPapers} topics={chosenTopics} />
        </section>
        <section aria-labelledby="topics" className="sheet p-5 sm:p-8">
          <h2 id="topics" className="section-label text-xl">Choose topics <span className="font-normal text-muted-foreground">(optional)</span></h2>
          <p className="mb-4 border-b pb-3 text-ink-soft italic">
            Topics narrow the paper search above and suggest popular papers to pick. If you know no paper yet, topics alone still give a first feed.
          </p>
          <TopicPicker selected={selected} onToggle={toggleTopic} />
        </section>
        <section aria-labelledby="sentence" className="sheet p-5 sm:p-8">
          <h2 id="sentence" className="section-label text-xl">Describe your research <span className="font-normal text-muted-foreground">(optional)</span></h2>
          <p className="mb-4 border-b pb-3 text-ink-soft italic">One sentence in English, with the words you would use in a title.</p>
          <textarea
            aria-labelledby="sentence" rows={2} maxLength={500} value={statement} onChange={(event) => setStatement(event.target.value)}
            placeholder="I study how communities form in online social networks"
            className="w-full max-w-3xl rounded-md border border-input bg-card px-3 py-2 leading-7 outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/50"
          />
        </section>
      </main>
      <div className="fixed inset-x-0 bottom-0 z-10 border-t bg-card">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-3 px-4 py-4 sm:px-8">
          <p role="status" className="mr-auto text-sm text-muted-foreground">
            {answers.length ? `Using ${answers.join(', ')}` : 'Nothing chosen yet'}
          </p>
          <Button variant="ghost" onClick={() => { skipOnboarding(me.id); void navigate('/feed') }}>Skip, show popular papers</Button>
          <Button size="lg" disabled={answers.length === 0 || complete.isPending} onClick={finish}>
            {complete.isPending ? 'Saving…' : <>Show my recommendations <ArrowRight aria-hidden /></>}
          </Button>
        </div>
      </div>
    </>
  )
}

/**
 * Cold start: a new user picks papers first (the cold-start study showed 3 papers beat topics alone),
 * with topics as an optional filter and source of suggestions, and topics or one sentence as fallbacks.
 */
export function OnboardingPage() {
  const me = useMe()
  const interests = useInterests()
  const failed = me.isError ? me : interests.isError ? interests : null
  return (
    <div className="min-h-dvh">
      <header className="border-b bg-card"><div className="mx-auto flex h-16 max-w-5xl items-center justify-between px-4 sm:px-8"><Logo /><ThemeToggle /></div></header>
      {failed ? <main className="mx-auto max-w-2xl px-4"><ErrorState title="This page could not be loaded" error={failed.error} onRetry={() => void failed.refetch()} /></main>
        : me.data && interests.data ? <OnboardingForm me={me.data} interests={interests.data} />
          : <main className="mx-auto max-w-5xl px-4 pt-6 sm:px-8"><FeedSkeleton count={2} /></main>}
    </div>
  )
}
