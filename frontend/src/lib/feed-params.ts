/**
 * The feed controls live in the URL query string: a view can be shared as a link, and the browser's
 * back button returns to the previous view. Default values are left out to keep links short.
 */
import type { Strategy } from '@/api/types'
import { MODES, STRATEGIES, type SelectableMode } from './engine-labels'

export interface FeedParams {
  strategy: Strategy
  mode: SelectableMode
  /** 0 = only relevance, 1 = only variety. The re-ranker uses it in diversity mode (MMR lambda = 1 - explore). */
  explore: number
  /** Weight beta of the trend score, used in trend mode (validated: 0.1-0.3; 0.2 is the default). */
  trend: number
  yearFrom?: number
  yearTo?: number
  type?: string
  excludeRetracted: boolean
  /** Venue rank at least: 1 = A* or Q1 ... 4 = C or Q4 (unranked papers left out). */
  venueTier?: number
}

export const DEFAULT_FEED: FeedParams = {
  strategy: 'hybrid', mode: 'interest', explore: 0.3, trend: 0.2, excludeRetracted: false,
}

function oneOf<T extends string>(value: string | null, options: { value: T }[], fallback: T): T {
  return options.find((option) => option.value === value)?.value ?? fallback
}

function fraction(value: string | null, fallback: number): number {
  const number = value === null || value === '' ? NaN : Number(value)
  return Number.isFinite(number) ? Math.min(1, Math.max(0, number)) : fallback
}

function year(value: string | null): number | undefined {
  return value && /^\d{4}$/.test(value) ? Number(value) : undefined
}

/** Anything invalid in a hand-edited URL falls back to the default instead of breaking the page. */
export function readFeedParams(search: URLSearchParams): FeedParams {
  return {
    strategy: oneOf(search.get('strategy'), STRATEGIES, DEFAULT_FEED.strategy),
    mode: oneOf(search.get('mode'), MODES, DEFAULT_FEED.mode),
    explore: fraction(search.get('explore'), DEFAULT_FEED.explore),
    trend: fraction(search.get('trend'), DEFAULT_FEED.trend),
    yearFrom: year(search.get('year_from')),
    yearTo: year(search.get('year_to')),
    type: search.get('type') || undefined,
    excludeRetracted: search.get('exclude_retracted') === 'true',
    venueTier: /^[1-4]$/.test(search.get('venue_tier') ?? '') ? Number(search.get('venue_tier')) : undefined,
  }
}

/** Write the controls into the query string, keeping unrelated parameters. */
export function writeFeedParams(current: URLSearchParams, params: FeedParams): URLSearchParams {
  const next = new URLSearchParams(current)
  const put = (key: string, value: string | number | boolean | undefined, fallback?: string | number | boolean) => {
    if (value === undefined || value === fallback) next.delete(key)
    else next.set(key, String(value))
  }
  put('strategy', params.strategy, DEFAULT_FEED.strategy)
  put('mode', params.mode, DEFAULT_FEED.mode)
  put('explore', params.explore, DEFAULT_FEED.explore)
  put('trend', params.trend, DEFAULT_FEED.trend)
  put('year_from', params.yearFrom)
  put('year_to', params.yearTo)
  put('type', params.type)
  put('exclude_retracted', params.excludeRetracted, false)
  put('venue_tier', params.venueTier)
  return next
}

/** What the API needs. Sliders are sent only in the mode that uses them, so other views stay cached. */
export function toApiQuery(params: FeedParams) {
  return {
    strategy: params.strategy,
    mode: params.mode,
    explore: params.mode === 'diversity' ? params.explore : undefined,
    trend: params.mode === 'trend' ? params.trend : undefined,
    year_from: params.yearFrom,
    year_to: params.yearTo,
    type: params.type,
    exclude_retracted: params.excludeRetracted || undefined,
    venue_tier: params.venueTier,
    k: 10,
  }
}
