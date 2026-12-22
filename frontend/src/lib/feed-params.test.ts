import { describe, expect, it } from 'vitest'
import { DEFAULT_FEED, readFeedParams, writeFeedParams } from './feed-params'

describe('feed controls in the URL', () => {
  it('writes only what differs from the defaults, and reads it back', () => {
    expect(writeFeedParams(new URLSearchParams(), DEFAULT_FEED).toString()).toBe('')
    const params = { ...DEFAULT_FEED, strategy: 'als', mode: 'diversity', explore: 0, yearFrom: 2005, excludeRetracted: true } as const
    const search = writeFeedParams(new URLSearchParams('paper=12'), params)
    expect(search.toString()).toBe('paper=12&strategy=als&mode=diversity&explore=0&year_from=2005&exclude_retracted=true')
    expect(readFeedParams(search)).toMatchObject(params)
  })

  it('replaces invalid values with the defaults', () => {
    const params = readFeedParams(new URLSearchParams('strategy=magic&mode=cold_start&explore=7&trend=abc&year_from=20'))
    expect(params).toMatchObject({ strategy: 'hybrid', mode: 'interest', explore: 1, trend: 0.2, yearFrom: undefined })
  })
})
