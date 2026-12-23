/** Words for the external venue rank (engine/venues.py): CORE A*-C conferences, SCImago Q1-Q4 journals. */

export const VENUE_TIERS = [
  { tier: 1, label: 'A* or Q1' },
  { tier: 2, label: 'A / Q2 or better' },
  { tier: 3, label: 'B / Q3 or better' },
  { tier: 4, label: 'Any ranked venue' },
] as const

export function venueRankText(rank: string, source?: string | null): { label: string; tooltip: string } {
  const journal = rank.startsWith('Q')
  const kind = journal ? `${rank} journal` : `${rank} conference`
  const article = rank.startsWith('A') ? 'an' : 'a'
  const from = source ? ` (${source})` : ''
  return {
    label: `Venue rank ${rank}`,
    tooltip: `Published in ${article} ${kind}${from}. An external rating of the venue, not a judgement of this paper.`,
  }
}
