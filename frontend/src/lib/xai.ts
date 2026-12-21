/** Small rules of the XAI Lab: who is shown, the order of the columns, and how far a paper moved. */
import type { Strategy } from '@/api/types'

/** Dataset user ids go from 0 to 5,550. */
export const LAST_DATASET_USER = 5_550

/** Three CiteULike researchers with clearly different libraries, for the demo. */
export const DEMO_USERS = [
  { id: 503, name: 'Game designer', detail: 'design and games' },
  { id: 2315, name: 'Specialist', detail: 'image analysis only' },
  { id: 4783, name: 'Wide reader', detail: 'eight research areas' },
]

/** Column order: content-based, collaborative, then the blend. The labels are the API's list names. */
export const LAB_STRATEGIES: { strategy: Strategy; label: string; family: string; color?: string }[] = [
  { strategy: 'tfidf', label: 'TF-IDF', family: 'Content: shared words', color: 'var(--score-tfidf)' },
  { strategy: 'specter2', label: 'SPECTER2', family: 'Content: meaning', color: 'var(--score-specter2)' },
  { strategy: 'itemknn', label: 'ItemKNN', family: 'Community: saved together', color: 'var(--score-itemknn)' },
  { strategy: 'als', label: 'ALS', family: 'Community: reader patterns', color: 'var(--score-als)' },
  { strategy: 'hybrid', label: 'Hybrid', family: 'All four, weighted' },
]

/** A dataset user id typed by hand, or null when it is not one. */
export function parseDatasetUser(text: string | null): number | null {
  if (!text || !/^\d{1,4}$/.test(text.trim())) return null
  const id = Number(text)
  return id <= LAST_DATASET_USER ? id : null
}

/**
 * Whose lists to show, from ?user=. undefined = the signed-in user. Researchers always see themselves;
 * an admin starts with the first demo user, because the admin account has no reading history.
 */
export function labUser(param: string | null, isAdmin: boolean): number | undefined {
  if (!isAdmin || param === 'me') return undefined
  return parseDatasetUser(param) ?? DEMO_USERS[0].id
}

export type Move = { kind: 'new' } | { kind: 'same' } | { kind: 'up' | 'down'; places: number }

/** How a paper moved between the Interest list and another mode's list (positions count from 0). */
export function moveOf(paperId: number, interestIds: number[], position: number): Move {
  const before = interestIds.indexOf(paperId)
  if (before === -1) return { kind: 'new' }
  if (before === position) return { kind: 'same' }
  return { kind: before > position ? 'up' : 'down', places: Math.abs(before - position) }
}
