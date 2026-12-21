import { Link } from 'react-router'
import type { Recommendation } from '@/api/types'
import { useSessionStatus } from '@/api/session'
import { ContributionLegend } from '@/components/ContributionBar'
import { Logo } from '@/components/layout/Logo'
import { ThemeToggle } from '@/components/layout/ThemeToggle'
import { PaperCard } from '@/components/PaperCard'
import { Button } from '@/components/ui/button'

/** A real answer of GET /recommendations for demo researcher 503 (hybrid, interest mode), copied on 2026-12-21. */
const EXAMPLE: Recommendation = {
  rank: 1,
  paper: {
    id: 6648, title: 'Game Design Workshop: Designing, Prototyping, and Playtesting Games',
    topic: { id: 38, name: 'games, game, virtual', parent_id: 5, parent_name: 'design, user, interaction' },
    authors: [], top_tags: ['theory', 'design', 'games'],
  },
  final_score: 0.8438,
  components: { tfidf: 0.1778, specter2: 0.0846, itemknn: 0.0702, als: 0.5112 },
  reason: '',
  explanations: [
    { rule_id: 'keywords', sentence: 'Shares the keywords game design, game, prototyping with 9 papers in your library' },
    { rule_id: 'similar_paper', sentence: 'Very close to “Rules of Play : Game Design Fundamentals” (similarity 0.75)' },
    { rule_id: 'community', sentence: '6 researchers with libraries like yours saved it' },
  ],
}

export function LandingPage() {
  const signedIn = useSessionStatus() === 'signed-in'
  return (
    <div className="mx-auto min-h-dvh max-w-6xl px-4 sm:px-8">
      <header className="flex h-20 items-center justify-between border-b">
        <Logo />
        <div className="flex items-center gap-2">
          <ThemeToggle />
          {signedIn
            ? <Button asChild><Link to="/feed">Open your feed</Link></Button>
            : <Button asChild variant="ghost"><Link to="/login">Log in</Link></Button>}
        </div>
      </header>
      <main>
        <section className="max-w-4xl pt-16 pb-16 sm:pt-24">
          <h1 className="text-4xl leading-[1.12] sm:text-6xl">
            <span className="text-muted-foreground">Most recommenders tell you what to read.</span>{' '}
            ResearchHub also tells you why, and what you’re missing.
          </h1>
          {!signedIn && (
            <div className="mt-10 flex flex-wrap gap-3">
              <Button asChild size="lg"><Link to="/register">Create an account</Link></Button>
              <Button asChild size="lg" variant="outline"><Link to="/login">Log in</Link></Button>
            </div>
          )}
        </section>
        <section className="grid gap-8 border-t py-16 lg:grid-cols-[1fr_2fr] lg:gap-16" aria-labelledby="example">
          <div>
            <h2 id="example" className="text-2xl">What a recommendation looks like</h2>
            <p className="mt-4 leading-7 text-muted-foreground">
              Every paper comes with the evidence behind it, in sentences you can check. The bar shows how much each
              of the four methods added to its score.
            </p>
            <p className="mt-4 text-sm text-muted-foreground">A real result, for one of the 5,551 researchers in the CiteULike-a dataset.</p>
          </div>
          <div className="space-y-4">
            <PaperCard item={EXAMPLE} />
            <ContributionLegend items={[EXAMPLE.components]} />
          </div>
        </section>
        <section className="grid gap-8 border-t py-16 sm:grid-cols-3" aria-label="What you can do">
          {[
            ['See why', 'Shared keywords, close papers, citations, and what similar researchers saved.'],
            ['Choose how', 'Compare four methods and their blend. The list re-orders in front of you.'],
            ['Leave your bubble', 'Discovery mode leaves your main topics and looks at the ones next to them.'],
          ].map(([title, text]) => (
            <div key={title}><h2 className="text-xl">{title}</h2><p className="mt-2 leading-7 text-muted-foreground">{text}</p></div>
          ))}
        </section>
      </main>
      <footer className="border-t py-8 text-sm text-muted-foreground">
        ResearchHub, a machine learning course project (IT430, Tunis Business School). Data: CiteULike-a, 16,980 papers.
      </footer>
    </div>
  )
}
