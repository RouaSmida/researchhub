import { describe, expect, it } from 'vitest'
import { citationIntro, directionNote } from './citations'

describe('citation links', () => {
  it('names the direction from the point of view of the paper on screen', () => {
    expect(directionNote('cites')).toBe('cited by this paper')
    expect(directionNote('cited_by')).toBe('cites this paper')
    expect(directionNote('unknown')).toBe('citation link, direction unknown')
  })

  it('says how many links have a direction', () => {
    expect(citationIntro(0, 0, 5)).toMatch(/cite this one/)
    expect(citationIntro(12, 9, 5)).toBe('12 papers are linked to this one by a citation, 9 with a known direction (OpenAlex). The first 5, directed links first:')
    expect(citationIntro(1, 1, 5)).toBe('1 paper is linked to this one by a citation, all with their direction.')
  })
})
