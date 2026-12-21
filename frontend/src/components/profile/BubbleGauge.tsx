import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router'
import type { InterestProfile } from '@/api/types'
import { Button } from '@/components/ui/button'

const RADIUS = 80
const ARC = `M 20 100 A ${RADIUS} ${RADIUS} 0 0 1 180 100`
const ARC_LENGTH = Math.PI * RADIUS

/** The Bubble Meter: how concentrated the reading is. Empty arc = many areas, full arc = a single one. */
export function BubbleGauge({ bubble }: { bubble: InterestProfile['bubble'] }) {
  const score = bubble.bubble_score ?? 0
  const percent = Math.round(score * 100)
  return (
    <section aria-labelledby="bubble" className="flex flex-col sheet p-4 sm:p-6">
      <h2 id="bubble" className="section-label border-b pb-1.5 text-xl">Bubble Meter</h2>
      <svg viewBox="0 0 200 128" role="img" aria-label={`Bubble Meter: ${percent} out of 100`} className="mx-auto my-4 w-full max-w-64">
        <path d={ARC} fill="none" stroke="var(--muted)" strokeWidth="14" strokeLinecap="round" />
        {score > 0 && (
          <path d={ARC} fill="none" stroke="var(--primary)" strokeWidth="14" strokeLinecap="round"
            strokeDasharray={`${score * ARC_LENGTH} ${ARC_LENGTH}`} />
        )}
        <text x="100" y="94" textAnchor="middle" className="fill-foreground font-sans text-4xl font-medium">{percent}</text>
        <text x="20" y="123" textAnchor="middle" className="fill-muted-foreground font-sans text-[10px]">Open</text>
        <text x="180" y="123" textAnchor="middle" className="fill-muted-foreground font-sans text-[10px]">Closed</text>
      </svg>
      <p className="text-lg leading-7">
        Your reading covers {bubble.groups_covered} of {bubble.groups_total} research areas.
        {bubble.percentile !== null && ` ${Math.round(100 - bubble.percentile)}% of CiteULike researchers read in a tighter bubble than you.`}
      </p>
      <Button asChild className="mt-4 self-start">
        <Link to="/feed?mode=discovery">Try Discovery mode <ArrowRight aria-hidden /></Link>
      </Button>
    </section>
  )
}
