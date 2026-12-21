import type { Paper } from '@/api/types'

const MAX_AUTHORS = 3

/** "A. Author, B. Author +2 · 2008 · Venue": only the parts we know. */
export function paperMetaText(paper: Pick<Paper, 'authors' | 'year' | 'venue'>): string {
  const hidden = paper.authors.length - MAX_AUTHORS
  const authors = paper.authors.slice(0, MAX_AUTHORS).join(', ') + (hidden > 0 ? ` +${hidden}` : '')
  return [authors, paper.year, paper.venue].filter(Boolean).join(' · ')
}
