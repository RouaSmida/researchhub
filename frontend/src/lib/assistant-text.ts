/**
 * Turns an Assistant answer into blocks the drawer can render without HTML injection.
 *
 * The API answers in plain text with light Markdown (paragraphs, "- " or "* " bullets, **bold**) and
 * citations [P<id>], already checked against the papers the tools returned. Each cited paper gets a
 * number in order of first appearance; the drawer shows it as a superscript in ink red, and the
 * Sources list under the answer uses the same numbers.
 */

export type Inline =
  | { kind: 'text'; text: string; strong: boolean }
  | { kind: 'cite'; paperId: number; n: number }

export type Block = { kind: 'para'; inline: Inline[] } | { kind: 'list'; items: Inline[][] }

const CITATION = /\[P(\d+)\]/g
const BULLET = /^\s*(?:[-*•]|\d+\.)\s+/

/** Numbers 1..n for the cited papers, in order of first citation in the text; papers never cited inline come last. */
export function citationNumbers(text: string, citedIds: number[]): Map<number, number> {
  const allowed = new Set(citedIds)
  const numbers = new Map<number, number>()
  for (const match of text.matchAll(CITATION)) {
    const id = Number(match[1])
    if (allowed.has(id) && !numbers.has(id)) numbers.set(id, numbers.size + 1)
  }
  for (const id of citedIds) if (!numbers.has(id)) numbers.set(id, numbers.size + 1)
  return numbers
}

function inlineParts(line: string, numbers: Map<number, number>): Inline[] {
  const parts: Inline[] = []
  const pushText = (text: string) => {
    // **bold** spans; an unmatched ** stays as text
    text.split(/(\*\*[^*]+\*\*)/g).forEach((piece) => {
      if (!piece) return
      const strong = piece.startsWith('**') && piece.endsWith('**') && piece.length > 4
      parts.push({ kind: 'text', text: strong ? piece.slice(2, -2) : piece, strong })
    })
  }
  let last = 0
  for (const match of line.matchAll(CITATION)) {
    const start = match.index ?? 0
    pushText(line.slice(last, start).replace(/\s+$/, start < line.length ? '' : ' '))
    const id = Number(match[1])
    const n = numbers.get(id)
    if (n !== undefined) parts.push({ kind: 'cite', paperId: id, n })
    last = start + match[0].length
  }
  pushText(line.slice(last))
  return parts
}

/** Paragraphs and bullet lists, with citations as numbered markers. */
export function parseAnswer(text: string, numbers: Map<number, number>): Block[] {
  const blocks: Block[] = []
  for (const line of text.split('\n')) {
    if (!line.trim()) {
      blocks.push({ kind: 'para', inline: [] })
      continue
    }
    if (BULLET.test(line)) {
      const item = inlineParts(line.replace(BULLET, ''), numbers)
      const previous = blocks[blocks.length - 1]
      if (previous?.kind === 'list') previous.items.push(item)
      else blocks.push({ kind: 'list', items: [item] })
    } else {
      blocks.push({ kind: 'para', inline: inlineParts(line, numbers) })
    }
  }
  return blocks.filter((block) => block.kind === 'list' || block.inline.length > 0)
}

/** "A. Barabási, R. Albert et al." from an author list. */
export function shortAuthors(authors: string[], max = 3): string {
  if (authors.length === 0) return ''
  const shown = authors.slice(0, max).join(', ')
  return authors.length > max ? `${shown} et al.` : shown
}
