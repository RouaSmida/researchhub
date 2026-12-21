import type { Library } from '@/api/types'

export type LibraryEntry = Library['papers'][number]
export type LibrarySort = 'recent' | 'title' | 'topic' | 'year'

const byTitle = (a: LibraryEntry, b: LibraryEntry) => a.paper.title.localeCompare(b.paper.title, 'en')
const savedAt = (entry: LibraryEntry) => (entry.saved_at ? Date.parse(entry.saved_at) : 0)

/** A sorted copy. Missing values go last, and equal papers are in title order. */
export function sortLibrary(entries: LibraryEntry[], sort: LibrarySort): LibraryEntry[] {
  const order: Record<LibrarySort, (a: LibraryEntry, b: LibraryEntry) => number> = {
    recent: (a, b) => savedAt(b) - savedAt(a),
    title: byTitle,
    topic: (a, b) => (a.paper.topic?.name ?? '\uffff').localeCompare(b.paper.topic?.name ?? '\uffff', 'en'),
    year: (a, b) => (b.paper.year ?? 0) - (a.paper.year ?? 0),
  }
  return [...entries].sort((a, b) => order[sort](a, b) || byTitle(a, b))
}
