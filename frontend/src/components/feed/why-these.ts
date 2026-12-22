import type { MetadataStatus, Recommendations } from '@/api/types'
import { MODES, STRATEGIES } from '@/lib/engine-labels'
import type { FeedParams } from '@/lib/feed-params'

export interface ColdStartFacts {
  topicCount: number
  hasStatement: boolean
}

function coldStartText({ topicCount, hasStatement }: ColdStartFacts): string {
  const sources = [topicCount > 0 && (topicCount === 1 ? 'the topic you chose' : `the ${topicCount} topics you chose`), hasStatement && 'your description']
  const used = sources.filter(Boolean).join(' and ')
  if (!used) return 'Your library is empty, so these are the papers most researchers saved. Save one to get personal recommendations.'
  return `Your library is empty, so these papers come from ${used}. Save one to get recommendations based on your reading.`
}

/** The "Why these?" line: what the engine did for the list on screen, in plain words. */
export function whyThese(list: Recommendations, params: FeedParams, cold: ColdStartFacts, metadata?: MetadataStatus): string {
  if (list.mode === 'cold_start') return coldStartText(cold)
  const strategy = STRATEGIES.find((option) => option.value === list.strategy)!
  const mode = MODES.find((option) => option.value === list.mode)!
  const papers = list.library_size === 1 ? 'the paper' : `the ${list.library_size} papers`
  const base = `${strategy.label} ${strategy.summary}. It starts from ${papers} in your library.`
  if (list.mode === 'diversity') {
    const variety = Math.round(params.explore * 100)
    return `${base} ${mode.summary} Variety counts for ${variety}% and match for ${100 - variety}%, with at most 3 papers per topic.`
  }
  if (list.mode === 'trend' && metadata && !metadata.trends) {
    return `${base} Trend data is not loaded yet, so this list is the same as in Interest mode.`
  }
  if (list.mode === 'trend') {
    return `${base} ${mode.summary} The trend weight is ${params.trend.toFixed(2)}: subfields whose number of published papers grew most in recent years get a bonus. CiteULike has no save dates, so the trend comes from OpenAlex publication years.`
  }
  return `${base} ${mode.summary}`
}
