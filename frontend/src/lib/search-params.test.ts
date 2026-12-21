import { describe, expect, it } from 'vitest'
import { readSearchParams, toSearchQuery, writeSearchParams } from './search-params'

describe('search filters in the URL', () => {
  it('survives a round trip, with several keywords', () => {
    const url = 'q=graph+theory&title=random&keyword=networks&keyword=small+world&topic=14&year_from=2001&exclude_retracted=true&page=3'
    expect(writeSearchParams(readSearchParams(new URLSearchParams(url))).toString()).toBe(url)
  })

  it('ignores invalid values and turns the page into an offset', () => {
    const params = readSearchParams(new URLSearchParams('topic=x&year_from=20&page=-2&keyword=&keyword=a&keyword=a'))
    expect(params).toMatchObject({ topic: undefined, yearFrom: undefined, page: 1, keywords: ['a'] })
    expect(toSearchQuery({ ...params, page: 3 })).toMatchObject({ limit: 20, offset: 40, keyword: ['a'], q: undefined })
  })
})
