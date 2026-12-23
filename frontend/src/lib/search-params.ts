/** The search filters live in the URL, like the feed controls: links can be shared and "back" works. */
export const PAGE_SIZE = 20

export interface SearchParams {
  q: string
  title: string
  author: string
  /** Tags or phrases; a paper must match all of them. */
  keywords: string[]
  /** Taxonomy node id: a broad area or one of its topics. */
  topic?: number
  yearFrom?: number
  yearTo?: number
  type?: string
  /** OpenAlex source type: journal, conference, repository... */
  venueType?: string
  excludeRetracted: boolean
  /** Venue rank at least: 1 = A* or Q1 ... 4 = C or Q4 (unranked papers left out). */
  venueTier?: number
  page: number
}

const wholeNumber = (value: string | null, pattern = /^\d{1,9}$/) => (value && pattern.test(value) ? Number(value) : undefined)

export function readSearchParams(search: URLSearchParams): SearchParams {
  return {
    q: search.get('q') ?? '',
    title: search.get('title') ?? '',
    author: search.get('author') ?? '',
    keywords: [...new Set(search.getAll('keyword').map((word) => word.trim()).filter(Boolean))],
    topic: wholeNumber(search.get('topic')),
    yearFrom: wholeNumber(search.get('year_from'), /^\d{4}$/),
    yearTo: wholeNumber(search.get('year_to'), /^\d{4}$/),
    type: search.get('type') || undefined,
    venueType: search.get('venue_type') || undefined,
    excludeRetracted: search.get('exclude_retracted') === 'true',
    venueTier: wholeNumber(search.get('venue_tier'), /^[1-4]$/),
    page: Math.max(1, wholeNumber(search.get('page')) ?? 1),
  }
}

export function writeSearchParams(params: SearchParams): URLSearchParams {
  const search = new URLSearchParams()
  const put = (key: string, value: string | number | undefined) => value !== undefined && value !== '' && search.set(key, String(value))
  put('q', params.q)
  put('title', params.title)
  put('author', params.author)
  params.keywords.forEach((word) => search.append('keyword', word))
  put('topic', params.topic)
  put('year_from', params.yearFrom)
  put('year_to', params.yearTo)
  put('type', params.type)
  put('venue_type', params.venueType)
  if (params.excludeRetracted) search.set('exclude_retracted', 'true')
  put('venue_tier', params.venueTier)
  if (params.page > 1) search.set('page', String(params.page))
  return search
}

export function toSearchQuery(params: SearchParams) {
  return {
    q: params.q || undefined,
    title: params.title || undefined,
    author: params.author || undefined,
    keyword: params.keywords.length ? params.keywords : undefined,
    field: params.topic === undefined ? undefined : [params.topic],
    year_from: params.yearFrom,
    year_to: params.yearTo,
    type: params.type,
    venue_type: params.venueType,
    exclude_retracted: params.excludeRetracted || undefined,
    venue_tier: params.venueTier,
    limit: PAGE_SIZE,
    offset: (params.page - 1) * PAGE_SIZE,
  }
}
