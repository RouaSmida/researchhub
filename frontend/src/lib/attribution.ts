/** Splitting a text into plain and attributed parts for the "words that drove the match" view. */

export interface AttributedSpan {
  text: string
  segment: string
  start: number
  end: number
  weight: number
}

export interface AttributionPart {
  text: string
  weight: number | null // null = not one of the top words
}

/**
 * The text cut at the attributed words of one segment ("abstract" or "title").
 * Offsets are JavaScript string indices; a word whose offsets do not match the text
 * (the text changed since it was computed) is skipped rather than marking the wrong letters.
 */
export function attributionParts(text: string, words: AttributedSpan[], segment: string): AttributionPart[] {
  const spans = words
    .filter((word) => word.segment === segment && text.slice(word.start, word.end) === word.text)
    .sort((a, b) => a.start - b.start)
  const parts: AttributionPart[] = []
  let cursor = 0
  for (const span of spans) {
    if (span.start < cursor) continue // overlapping span: keep the first
    if (span.start > cursor) parts.push({ text: text.slice(cursor, span.start), weight: null })
    parts.push({ text: span.text, weight: span.weight })
    cursor = span.end
  }
  if (cursor < text.length) parts.push({ text: text.slice(cursor), weight: null })
  return parts
}

/** Background strength of a word: the weakest shown word stays visible, the strongest is the darkest. */
export function shadePercent(weight: number): number {
  return Math.round(12 + 43 * Math.min(1, Math.max(0, weight)))
}
