import type { FormEvent } from 'react'
import { ArrowRight, LogOut, UserRound } from 'lucide-react'
import { Link } from 'react-router'
import { useInterestProfile, useMe, useUpdateMe } from '@/api/queries'
import { endSession } from '@/api/session'
import type { InterestProfile, User } from '@/api/types'
import { PageHeader } from '@/components/PageHeader'
import { BubbleGauge } from '@/components/profile/BubbleGauge'
import { InterestEditor } from '@/components/profile/InterestEditor'
import { RowsSkeleton, TilesSkeleton } from '@/components/Skeletons'
import { EmptyState, ErrorState } from '@/components/States'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

/** The stronger the keyword in the library, the larger and darker its chip. */
function Keywords({ keywords }: { keywords: InterestProfile['keywords'] }) {
  const strongest = Math.max(...keywords.map((keyword) => keyword.weight), 0)
  return (
    <ul className="flex flex-wrap items-center gap-2">
      {keywords.map(({ keyword, weight, n_papers }) => {
        const strength = strongest ? weight / strongest : 0
        return (
          <li key={keyword}>
            <Link to={`/search?${new URLSearchParams({ keyword })}`} title={`In ${n_papers} of your papers. Search it.`}
              className="inline-block rounded-sm border px-2 py-0.5 hover:border-primary"
              style={{ fontSize: `${0.8 + 0.45 * strength}rem`, background: `color-mix(in srgb, var(--accent) ${Math.round(100 * strength)}%, var(--card))` }}>
              {keyword}
            </Link>
          </li>
        )
      })}
    </ul>
  )
}

function TopicBars({ topics }: { topics: InterestProfile['topics'] }) {
  const largest = Math.max(...topics.map((topic) => topic.share), 0)
  return (
    <ul className="space-y-3">
      {topics.map((topic) => (
        <li key={topic.topic_id} title={topic.parent_name}>
          <div className="mb-1 flex justify-between gap-4 text-sm">
            <span className="truncate">{topic.name}</span>
            <span className="shrink-0 text-muted-foreground tabular-nums">{topic.n_papers} · {Math.round(topic.share * 100)}%</span>
          </div>
          <div className="h-2 rounded-r-sm bg-muted"><div className="h-full rounded-r-sm bg-primary" style={{ width: `${(topic.share / largest) * 100}%` }} /></div>
        </li>
      ))}
    </ul>
  )
}

function Clusters({ clusters }: { clusters: InterestProfile['clusters'] }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      {clusters.map((cluster, index) => (
        <article key={index} className="border-l-2 py-1 pl-4">
          <h3 className="text-lg">{cluster.keywords.join(', ')}</h3>
          <p className="text-sm text-muted-foreground">{cluster.size} {cluster.size === 1 ? 'paper' : 'papers'}, {Math.round(cluster.share * 100)}% of your library</p>
          <ul className="mt-2 space-y-1.5 leading-5">
            {cluster.representative_papers.map((paper) => (
              <li key={paper.id}><Link to={`/papers/${paper.id}`} className="text-primary underline-offset-4 hover:underline">{paper.title}</Link></li>
            ))}
          </ul>
        </article>
      ))}
    </div>
  )
}

function AccountForm({ me }: { me: User }) {
  const update = useUpdateMe()
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const text = (name: string) => String(form.get(name) ?? '').trim() || null
    update.mutate({ name: text('name'), institution: text('institution'), research_statement: text('research_statement') })
  }
  return (
    <form onSubmit={submit} className="grid gap-5 sm:grid-cols-2">
      <p className="text-sm text-muted-foreground sm:col-span-2">
        Signed in as <span className="font-medium text-foreground">{me.email}</span>, since {new Date(me.created_at).toLocaleDateString('en-GB', { dateStyle: 'long' })}
      </p>
      <div className="space-y-2"><Label htmlFor="name">Name</Label><Input id="name" name="name" defaultValue={me.name ?? ''} maxLength={200} autoComplete="name" /></div>
      <div className="space-y-2"><Label htmlFor="institution">Institution</Label><Input id="institution" name="institution" defaultValue={me.institution ?? ''} maxLength={200} autoComplete="organization" /></div>
      <div className="space-y-2 sm:col-span-2">
        <Label htmlFor="research_statement">Your research in one sentence</Label>
        <Input id="research_statement" name="research_statement" defaultValue={me.research_statement ?? ''} maxLength={500} aria-describedby="statement-hint" />
        <p id="statement-hint" className="text-xs text-muted-foreground">Used while your library is empty.</p>
      </div>
      <div className="flex gap-2 sm:col-span-2">
        <Button type="submit" disabled={update.isPending}>{update.isPending ? 'Saving…' : 'Save account'}</Button>
        <Button type="button" variant="outline" onClick={endSession}><LogOut aria-hidden /> Log out</Button>
      </div>
    </form>
  )
}

/** What the system believes about the user, the evidence for it, and the switches to correct it. */
export function ProfilePage() {
  const me = useMe()
  const { data: profile, isError, error, refetch } = useInterestProfile()
  return (
    <>
      <PageHeader title="Your profile">What ResearchHub believes you work on. Correct it here, and your feed follows.</PageHeader>
      <div className="space-y-4">
        {isError ? <ErrorState title="Your interest profile could not be loaded" error={error} onRetry={() => void refetch()} />
          : !profile ? <TilesSkeleton />
            : profile.library_size === 0 ? (
              <EmptyState icon={UserRound} title="Your profile is still empty" action={<Button asChild><Link to="/onboarding">Tell us what you work on</Link></Button>}>
                Keywords, interests and your Bubble Meter appear once you have saved papers.
              </EmptyState>
            ) : (
              <div className="grid items-start gap-4 lg:grid-cols-[1fr_22rem]">
                <div className="space-y-4">
                  <section className="sheet p-4 sm:p-6">
                    <h2 className="section-label mb-4 border-b pb-1.5 text-xl">Keywords of your {profile.library_size.toLocaleString('en')} papers</h2>
                    <Keywords keywords={profile.keywords} />
                  </section>
                  <section className="sheet p-4 sm:p-6">
                    <h2 className="section-label mb-4 border-b pb-1.5 text-xl">Topics you read</h2>
                    <TopicBars topics={profile.topics} />
                  </section>
                </div>
                <BubbleGauge bubble={profile.bubble} />
              </div>
            )}
        {profile && (
          <section className="sheet p-4 sm:p-6">
            <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
              <div>
                <h2 className="section-label text-xl">Tune your interests</h2>
                <p className="mt-1 text-ink-soft italic">Boost a topic to see more of it. Mute it to hide it from every list.</p>
              </div>
              <Button asChild variant="link" className="px-0"><Link to="/feed">See the effect on your feed <ArrowRight aria-hidden /></Link></Button>
            </div>
            <InterestEditor libraryTopics={profile.topics} />
          </section>
        )}
        {profile && profile.clusters.length > 0 && (
          <section className="sheet p-4 sm:p-6">
            <h2 className="section-label text-xl">Your interest groups</h2>
            <p className="mt-1 mb-4 border-b pb-3 text-ink-soft italic">SPECTER2 groups your papers by meaning, and searches around each group.</p>
            <Clusters clusters={profile.clusters} />
          </section>
        )}
        <section className="sheet p-4 sm:p-6">
          <h2 className="section-label mb-4 border-b pb-1.5 text-xl">Account</h2>
          {me.isError ? <ErrorState title="Your account could not be loaded" error={me.error} onRetry={() => void me.refetch()} />
            : me.data ? <AccountForm key={me.data.id} me={me.data} /> : <RowsSkeleton count={2} />}
        </section>
      </div>
    </>
  )
}
