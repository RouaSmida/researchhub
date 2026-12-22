/** Citation links of a paper, as the paper page shows them (GET /papers/{id}/citations). */
import type { components } from '@/api/schema'

export type CitationDirection = components['schemas']['CitationLink']['direction']

/** The note beside a linked paper, seen from the paper on screen. */
export function directionNote(direction: CitationDirection): string {
  switch (direction) {
    case 'cites': return 'cited by this paper'      // the paper on screen cites it
    case 'cited_by': return 'cites this paper'      // it cites the paper on screen
    case 'both': return 'cites it and is cited by it'
    default: return 'citation link, direction unknown'
  }
}

/** The introduction of the citation list: how many links, and how many have a known direction. */
export function citationIntro(total: number, directed: number, shown: number): string {
  if (total === 0) return 'Papers in the dataset that cite this one or are cited by it.'
  const known = directed === total ? 'all with their direction' : `${directed.toLocaleString('en')} with a known direction (OpenAlex)`
  const lead = `${total.toLocaleString('en')} ${total === 1 ? 'paper is' : 'papers are'} linked to this one by a citation, ${known}.`
  return total > shown ? `${lead} The first ${shown}, directed links first:` : lead
}
