import type { FormEvent } from 'react'
import { ArrowUp, VolumeX } from 'lucide-react'
import { cn } from 'cn'
import { Link } from 'react-router'
import { useInterestProfile, useInterests, useMe, useSetInterest, useTaxonomy, useUpdateMe } from '@/api/queries'
import type { User } from '@/api/types'
import { PageHeader } from '@/components/PageHeader'
import { RowsSkeleton, TilesSkeleton } from '@/components/Skeletons'
import { EmptyState, ErrorState } from '@/components/States'
import { StatTile } from '@/components/StatTile'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

const BOOST = 2
const MUTE = -1

function AccountForm({ me }: { me: User }) {
  const update = useUpdateMe()
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const text = (name: string) => String(form.get(name) ?? '').trim() || null
    update.mutate({ name: text('name'), institution: text('institution'), research_statement: text('research_statement') })
  }
  return (
    <form onSubmit={submit} className="grid gap-4 rounded-lg border bg-card p-4 sm:grid-cols-2 sm:p-6">
      <div className="space-y-2"><Label htmlFor="name">Name</Label><Input id="name" name="name" defaultValue={me.name ?? ''} maxLength={200} autoComplete="name" /></div>
      <div className="space-y-2"><Label htmlFor="institution">Institution</Label><Input id="institution" name="institution" defaultValue={me.institution ?? ''} maxLength={200} autoComplete="organization" /></div>
      <div className="space-y-2 sm:col-span-2">
        <Label htmlFor="research_statement">Your research in one sentence</Label>
        <Input id="research_statement" name="research_statement" defaultValue={me.research_statement ?? ''} maxLength={500} aria-describedby="statement-hint" />
        <p id="statement-hint" className="text-xs text-muted-foreground">Used while your library is empty.</p>
      </div>
      <div><Button type="submit" disabled={update.isPending}>{update.isPending ? 'Saving…' : 'Save profile'}</Button></div>
    </form>
  )
}

/** Topics found in the library plus the ones the user boosted or muted, with both switches. */
function TopicPreferences({ topics }: { topics: { topic_id: number; name: string; share: number }[] }) {
  const { data: taxonomy } = useTaxonomy()
  const { data: interests } = useInterests()
  const setInterest = useSetInterest()
  if (!taxonomy || !interests) return <RowsSkeleton count={4} />

  const nodeOfTopic = new Map(taxonomy.fields.flatMap((field) => field.children.map((topic) => [topic.topic_id, topic.node_id])))
  const rows = topics.map((topic) => ({ nodeId: nodeOfTopic.get(topic.topic_id), name: topic.name, share: topic.share }))
  const listed = new Set(rows.map((row) => row.nodeId))
  rows.push(...interests.filter((i) => !listed.has(i.node_id)).map((i) => ({ nodeId: i.node_id, name: i.name, share: 0 })))
  const weightOf = (nodeId: number) => interests.find((i) => i.node_id === nodeId)?.weight ?? 0

  if (rows.length === 0) return <p className="text-sm text-muted-foreground">No topics yet.</p>
  return (
    <ul className="divide-y rounded-lg border bg-card">
      {rows.map(({ nodeId, name, share }) => {
        if (nodeId === undefined) return null
        const weight = weightOf(nodeId)
        return (
          <li key={nodeId} className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3 sm:px-6">
            <span className={cn('min-w-48 flex-1 text-sm', weight < 0 && 'text-muted-foreground line-through')}>{name}</span>
            <span className="flex w-40 items-center gap-2" title="Share of your library">
              <span className="h-1.5 flex-1 rounded-full bg-muted"><span className="block h-full rounded-full bg-primary" style={{ width: `${share * 100}%` }} /></span>
              <span className="w-9 text-right text-xs text-muted-foreground tabular-nums">{Math.round(share * 100)}%</span>
            </span>
            <span className="flex gap-1">
              <Button size="sm" variant={weight > 0 ? 'default' : 'ghost'} aria-pressed={weight > 0} disabled={setInterest.isPending}
                onClick={() => setInterest.mutate({ nodeId, weight: weight > 0 ? null : BOOST })}><ArrowUp aria-hidden /> Boost</Button>
              <Button size="sm" variant={weight < 0 ? 'default' : 'ghost'} aria-pressed={weight < 0} disabled={setInterest.isPending}
                onClick={() => setInterest.mutate({ nodeId, weight: weight < 0 ? null : MUTE })}><VolumeX aria-hidden /> Mute</Button>
            </span>
          </li>
        )
      })}
    </ul>
  )
}

/** What the system believes about the user, and the switches to correct it. */
export function ProfilePage() {
  const me = useMe()
  const profile = useInterestProfile()
  const bubble = profile.data?.bubble
  return (
    <>
      <PageHeader title="Your profile">What ResearchHub believes you work on. Correct it here, and your feed follows.</PageHeader>
      <div className="space-y-12">
        {profile.isError ? <ErrorState title="Your interest profile could not be loaded" error={profile.error} onRetry={() => void profile.refetch()} />
          : !profile.data || !bubble ? <TilesSkeleton />
            : profile.data.library_size === 0 ? (
              <EmptyState icon={ArrowUp} title="Your profile is still empty" action={<Button asChild><Link to="/onboarding">Tell us what you work on</Link></Button>}>
                Topics, keywords and your Bubble Meter appear once you have saved papers.
              </EmptyState>
            ) : (
              <>
                <section aria-label="Summary" className="grid gap-4 sm:grid-cols-3">
                  <StatTile label="Papers in your library" value={profile.data.library_size.toLocaleString('en')} />
                  <StatTile label="Research areas you read" value={`${bubble.groups_covered} of ${bubble.groups_total}`} />
                  <StatTile label="Bubble Meter" value={bubble.bubble_score === null ? '–' : `${Math.round(bubble.bubble_score * 100)}%`}
                    detail="0% = spread evenly over all areas, 100% = one area only" />
                </section>
                <section>
                  <h2 className="mb-4 text-2xl">Words that describe your library</h2>
                  <p className="flex flex-wrap gap-x-4 gap-y-2">
                    {profile.data.keywords.map(({ keyword, n_papers }) => (
                      <span key={keyword}>{keyword} <span className="text-xs text-muted-foreground tabular-nums">{n_papers}</span></span>
                    ))}
                  </p>
                </section>
              </>
            )}
        {profile.data && (
          <section>
            <h2 className="mb-1 text-2xl">Your topics</h2>
            <p className="mb-4 text-muted-foreground">Boost a topic to see more of it. Mute it to hide it from every list.</p>
            <TopicPreferences topics={profile.data.topics} />
          </section>
        )}
        <section>
          <h2 className="mb-4 text-2xl">Account</h2>
          {me.isError ? <ErrorState title="Your account could not be loaded" error={me.error} onRetry={() => void me.refetch()} />
            : me.data ? <AccountForm key={me.data.id} me={me.data} /> : <RowsSkeleton count={2} />}
        </section>
      </div>
    </>
  )
}
