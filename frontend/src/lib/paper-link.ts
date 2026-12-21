import { readFeedParams } from './feed-params'

/**
 * The address of a paper page. From the feed it carries the method and mode of the list, because
 * the reasons and the score depend on them: the page must explain the recommendation that was shown.
 */
export function paperPagePath(paperId: number, feedSearch?: URLSearchParams): string {
  if (!feedSearch) return `/papers/${paperId}`
  const { strategy, mode } = readFeedParams(feedSearch)
  return `/papers/${paperId}?strategy=${strategy}&mode=${mode}`
}
