import { describe, expect, it } from 'vitest'
import { citationNumbers, parseAnswer, shortAuthors } from './assistant-text'

describe('citationNumbers', () => {
  it('numbers cited papers by first appearance and ignores unknown ids', () => {
    const numbers = citationNumbers('A [P9]. B [P4][P9]. C [P77].', [4, 9])
    expect([...numbers]).toEqual([[9, 1], [4, 2]])
  })

  it('appends cited papers that never appear inline', () => {
    expect([...citationNumbers('No markers.', [3])]).toEqual([[3, 1]])
  })
})

describe('parseAnswer', () => {
  it('turns citations into numbered markers attached to the preceding word', () => {
    const numbers = citationNumbers('Hubs dominate [P5].', [5])
    const [block] = parseAnswer('Hubs dominate [P5].', numbers)
    expect(block).toEqual({ kind: 'para', inline: [
      { kind: 'text', text: 'Hubs dominate', strong: false },
      { kind: 'cite', paperId: 5, n: 1 },
      { kind: 'text', text: '.', strong: false },
    ] })
  })

  it('groups bullets into one list and keeps bold spans', () => {
    const blocks = parseAnswer('Intro\n- **One** [P1]\n* Two', citationNumbers('[P1]', [1]))
    expect(blocks).toHaveLength(2)
    expect(blocks[1].kind).toBe('list')
    if (blocks[1].kind === 'list') {
      expect(blocks[1].items).toHaveLength(2)
      expect(blocks[1].items[0][0]).toEqual({ kind: 'text', text: 'One', strong: true })
    }
  })

  it('never renders a citation that is not in the checked list', () => {
    const blocks = parseAnswer('Claim [P42].', citationNumbers('Claim [P42].', []))
    expect(JSON.stringify(blocks)).not.toContain('cite')
  })
})

it('shortens author lists', () => {
  expect(shortAuthors(['A', 'B', 'C', 'D'])).toBe('A, B, C et al.')
  expect(shortAuthors([])).toBe('')
})
