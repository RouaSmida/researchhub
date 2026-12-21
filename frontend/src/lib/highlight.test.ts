import { describe, expect, it } from 'vitest'
import { splitByKeywords } from './highlight'

const matches = (text: string, keywords: string[]) => splitByKeywords(text, keywords).filter((part) => part.match).map((part) => part.text)

describe('splitByKeywords', () => {
  it('finds whole words in any case, and never changes the text', () => {
    const text = 'Games and gamete: a Game, the endgame.'
    expect(matches(text, ['game'])).toEqual(['Game'])
    expect(splitByKeywords(text, ['game']).map((part) => part.text).join('')).toBe(text)
  })

  it('prefers the longest keyword', () => {
    expect(matches('Game design is not a game.', ['game', 'game design'])).toEqual(['Game design', 'game'])
  })

  it('accepts hyphens and removed stop words inside a two-word keyword, but not other words', () => {
    expect(matches('peer-to-peer, design of the games, design some games', ['peer peer', 'design games'])).toEqual(['peer-to-peer', 'design of the games'])
  })

  it('treats special characters as text', () => {
    expect(matches('We use C++ (and more).', ['c++', '(', '.*'])).toEqual(['C++'])
    expect(splitByKeywords('a < b & <b>c</b>', [])).toEqual([{ text: 'a < b & <b>c</b>', match: false }])
  })

  it('handles accents and empty input', () => {
    expect(matches('Schrödinger equation', ['schr'])).toEqual([])
    expect(matches('The naïve method', ['naïve'])).toEqual(['naïve'])
    expect(splitByKeywords('', ['x'])).toEqual([])
  })
})
