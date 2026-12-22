import { Link } from 'react-router'
import type { Recommendation } from '@/api/types'
import { useSessionStatus } from '@/api/session'
import { ContributionLegend } from '@/components/ContributionBar'
import { Logo } from '@/components/layout/Logo'
import { ThemeToggle } from '@/components/layout/ThemeToggle'
import { PaperCard } from '@/components/PaperCard'
import { Button } from '@/components/ui/button'

/** A real answer of GET /recommendations for demo researcher 503 (hybrid, interest mode, OpenAlex topics), copied on 2026-12-22. */
const EXAMPLE: Recommendation = {
  rank: 1,
  paper: {
    id: 10428, title: 'Mediating intimacy: designing technologies to support strong-tie relationships',
    year: 2005, venue: 'CHI Conference on Human Factors in Computing Systems', doc_type: 'conference-paper', is_retracted: false,
    topic: { id: 1709, name: 'Human-Computer Interaction', parent_id: 17, parent_name: 'Computer Science' },
    topic_inferred: false,
    authors: ['Frank Vetere', 'Martin R. Gibbs', 'Jesper Kjeldskov', 'Steve Howard', 'Florian Mueller', 'Sonja Pedell', 'Karen Mecoles', 'Marcus Bunyan'],
    top_tags: ['knowledge', 'communication', '2005'],
  },
  final_score: 0.8743,
  components: { tfidf: 0.0292, specter2: 0.0668, itemknn: 0.0783, als: 0.7 },
  reason: '',
  explanations: [
    { rule_id: 'keywords', sentence: 'Shares the keywords relationships, interactive with 4 papers in your library' },
    { rule_id: 'community', sentence: '8 researchers with libraries like yours saved it' },
    { rule_id: 'similar_researchers_topic', sentence: 'Addresses “Human-Computer Interaction”, a topic frequently explored by researchers with similar reading histories' },
  ],
}

export function LandingPage() {
  const signedIn = useSessionStatus() === 'signed-in'
  return (
    <div className="min-h-dvh">
      <header className="border-b bg-card">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-8">
          <Logo />
          <div className="flex items-center gap-2">
            <ThemeToggle />
            {signedIn
              ? <Button asChild><Link to="/feed">Open your feed</Link></Button>
              : <Button asChild variant="ghost"><Link to="/login">Log in</Link></Button>}
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-3xl space-y-6 px-4 py-10 sm:py-16">
        <section className="sheet px-6 py-12 text-center sm:px-16 sm:py-16" aria-labelledby="title">
          <h1 id="title" className="text-5xl font-normal sm:text-7xl">ResearchHub</h1>
          <p className="mt-3 text-xl text-ink-soft italic sm:text-2xl">Paper recommendations that explain themselves</p>
          <div className="mx-auto mt-12 max-w-xl">
            <h2 className="section-label text-xl">Abstract</h2>
            <p className="mt-2 text-left text-xl leading-8 sm:text-justify">
              Most recommenders tell you what to read. ResearchHub also tells you why, and what you’re missing.
            </p>
            <p className="mt-4 text-left text-lg text-ink-soft"><span className="font-medium text-foreground italic">Keywords:</span> recommender systems · explainability · research discovery</p>
          </div>
          {!signedIn && (
            <div className="mt-12 flex flex-wrap justify-center gap-3 border-t pt-8">
              <Button asChild size="lg"><Link to="/register">Create an account</Link></Button>
              <Button asChild size="lg" variant="outline"><Link to="/login">Log in</Link></Button>
            </div>
          )}
        </section>
        <section className="sheet px-6 py-8 sm:px-10" aria-labelledby="example">
          <h2 id="example" className="section-label border-b pb-1.5 text-xl">What a recommendation looks like</h2>
          <p className="mt-4 mb-6 text-lg leading-7">
            Every paper comes with the evidence behind it, as footnotes you can check. The bar shows how much each
            of the four methods added to its score.
          </p>
          <PaperCard item={EXAMPLE} />
          <div className="mt-3"><ContributionLegend items={[EXAMPLE.components]} /></div>
          <p className="mt-3 text-ink-soft italic">A real result, for one of the 5,551 researchers in the CiteULike-a dataset.</p>
        </section>
        <section className="sheet px-6 py-8 sm:px-10" aria-label="What you can do">
          <div className="grid gap-8 sm:grid-cols-3">
            {[
              ['See why', 'Shared keywords, close papers, citations, and what similar researchers saved.'],
              ['Choose how', 'Compare four methods and their blend. The list re-orders in front of you.'],
              ['Leave your bubble', 'Discovery mode leaves your main topics and looks at the ones next to them.'],
            ].map(([title, text]) => (
              <div key={title}><h2 className="section-label text-lg">{title}</h2><p className="mt-1 leading-6">{text}</p></div>
            ))}
          </div>
          <footer className="mt-8 border-t pt-4 text-ink-soft italic">
            ResearchHub, a machine learning course project (IT430, Tunis Business School). Data: CiteULike-a, 16,980 papers.
          </footer>
        </section>
      </main>
    </div>
  )
}
