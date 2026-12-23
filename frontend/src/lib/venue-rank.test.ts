import { describe, expect, it } from 'vitest'
import { VENUE_TIERS, venueRankText } from './venue-rank'

describe('venueRankText', () => {
  it('names conferences and journals and keeps the caveat', () => {
    expect(venueRankText('A*', 'CORE ICORE2026').tooltip).toBe(
      'Published in an A* conference (CORE ICORE2026). An external rating of the venue, not a judgement of this paper.',
    )
    expect(venueRankText('B').tooltip).toContain('in a B conference')
    expect(venueRankText('Q1', 'SJR 2025').tooltip).toContain('Q1 journal (SJR 2025)')
    expect(venueRankText('B').label).toBe('Venue rank B')
  })

  it('offers four tiers, best first', () => {
    expect(VENUE_TIERS.map((t) => t.tier)).toEqual([1, 2, 3, 4])
  })
})
