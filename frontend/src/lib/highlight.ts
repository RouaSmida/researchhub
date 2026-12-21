/**
 * Finds the explanation keywords inside a text, so the reader sees where the evidence is.
 *
 * The keywords are TF-IDF terms: lower case, one or two words, with stop words already removed.
 * "design games" can therefore come from "design of games", so a pair may have up to two short
 * linking words in between. Only whole words match: "game" does not light up "gamete".
 */
export interface TextPart {
  text: string
  match: boolean
}

const LINKING_WORDS = 'a|an|and|as|at|by|for|from|in|into|is|of|on|or|the|to|with'
const GAP = `[^\\p{L}\\p{N}]+(?:(?:${LINKING_WORDS})[^\\p{L}\\p{N}]+){0,2}`
const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

function keywordPattern(keywords: string[]): RegExp | null {
  const terms = keywords
    .map((keyword) => keyword.trim())
    .filter(Boolean)
    .sort((a, b) => b.length - a.length) // "game design" before "game"
    .map((keyword) => keyword.split(/\s+/).map(escapeRegExp).join(GAP))
  return terms.length ? new RegExp(`(?<![\\p{L}\\p{N}_])(?:${terms.join('|')})(?![\\p{L}\\p{N}_])`, 'giu') : null
}

/** The text cut in pieces; joining them gives back exactly the same text. */
export function splitByKeywords(text: string, keywords: string[]): TextPart[] {
  const pattern = keywordPattern(keywords)
  if (!pattern) return text ? [{ text, match: false }] : []
  const parts: TextPart[] = []
  let position = 0
  for (const found of text.matchAll(pattern)) {
    if (found.index > position) parts.push({ text: text.slice(position, found.index), match: false })
    parts.push({ text: found[0], match: true })
    position = found.index + found[0].length
  }
  if (position < text.length) parts.push({ text: text.slice(position), match: false })
  return parts
}
