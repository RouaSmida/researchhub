import { describe, expect, it } from 'vitest'
import { attributionParts, shadePercent } from './attribution'

const text = 'Collaborative filtering for recommender systems.'

describe('attributionParts', () => {
  it('cuts the text at the attributed words of the segment, in order', () => {
    const parts = attributionParts(text, [
      { text: 'recommender', segment: 'abstract', start: 28, end: 39, weight: 1 },
      { text: 'Collaborative', segment: 'abstract', start: 0, end: 13, weight: 0.4 },
      { text: 'systems', segment: 'title', start: 40, end: 47, weight: 0.9 },
    ], 'abstract')
    expect(parts).toEqual([
      { text: 'Collaborative', weight: 0.4 },
      { text: ' filtering for ', weight: null },
      { text: 'recommender', weight: 1 },
      { text: ' systems.', weight: null },
    ])
  })

  it('skips a word whose offsets no longer match the text', () => {
    const parts = attributionParts(text, [{ text: 'filtering', segment: 'abstract', start: 0, end: 9, weight: 1 }], 'abstract')
    expect(parts).toEqual([{ text, weight: null }])
  })
})

describe('shadePercent', () => {
  it('maps weights 0..1 to a visible band and clamps', () => {
    expect(shadePercent(0)).toBe(12)
    expect(shadePercent(1)).toBe(55)
    expect(shadePercent(2)).toBe(55)
  })
})
