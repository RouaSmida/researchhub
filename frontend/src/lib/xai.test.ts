import { describe, expect, it } from 'vitest'
import { labUser, moveOf, parseDatasetUser } from './xai'

describe('parseDatasetUser', () => {
  it('accepts the ids of the dataset only', () => {
    expect(parseDatasetUser('0')).toBe(0)
    expect(parseDatasetUser(' 5550 ')).toBe(5550)
    for (const text of ['5551', '-1', '1.5', 'abc', '', null]) expect(parseDatasetUser(text)).toBeNull()
  })
})

describe('labUser', () => {
  it('shows researchers their own lists, whatever the URL says', () => {
    expect(labUser('503', false)).toBeUndefined()
  })

  it('lets an admin choose, starting with a demo user', () => {
    expect(labUser('42', true)).toBe(42)
    expect(labUser('me', true)).toBeUndefined()
    expect(labUser(null, true)).toBe(503)
    expect(labUser('99999', true)).toBe(503)
  })
})

describe('moveOf', () => {
  it('compares a position with the Interest list', () => {
    const interest = [10, 20, 30]
    expect(moveOf(10, interest, 0)).toEqual({ kind: 'same' })
    expect(moveOf(30, interest, 0)).toEqual({ kind: 'up', places: 2 })
    expect(moveOf(10, interest, 2)).toEqual({ kind: 'down', places: 2 })
    expect(moveOf(99, interest, 1)).toEqual({ kind: 'new' })
  })
})
