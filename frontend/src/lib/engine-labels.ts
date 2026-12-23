/** Plain-language names and descriptions of the ML parts the UI shows: strategies, modes, rules. */
import {
  Award, Compass, Flame, Layers, Link2, Quote, Sparkles, Star, Tags, Target, Telescope, TrendingUp, UserRound, Users, UsersRound,
  type LucideIcon,
} from 'lucide-react'
import type { Mode, Strategy } from '@/api/types'

export const STRATEGIES: { value: Strategy; label: string; summary: string }[] = [
  { value: 'hybrid', label: 'Hybrid', summary: 'blends all four methods: shared words, similar meaning, papers saved together and reader patterns' },
  { value: 'tfidf', label: 'TF-IDF', summary: 'looks for papers that use the same distinctive words as your library' },
  { value: 'specter2', label: 'SPECTER2', summary: 'looks for papers whose meaning is closest to your library, even with different words' },
  { value: 'itemknn', label: 'ItemKNN', summary: 'looks for papers often saved by the same people as the papers you saved' },
  { value: 'als', label: 'ALS', summary: 'looks for papers that fit the reading patterns learned from 5,551 researchers' },
]

export type SelectableMode = Exclude<Mode, 'cold_start'>

export const MODES: { value: SelectableMode; label: string; icon: LucideIcon; summary: string }[] = [
  { value: 'interest', label: 'Interest', icon: Target, summary: 'Best matches first.' },
  { value: 'diversity', label: 'Diversity', icon: Layers, summary: 'Each paper must also differ from the ones above it.' },
  { value: 'discovery', label: 'Discovery', icon: Telescope, summary: 'It leaves your main topics and favours the ones next to them.' },
  { value: 'trend', label: 'Trend', icon: TrendingUp, summary: 'Papers in rising topics move up.' },
]

/** The parts of a score, in the fixed order of the contribution bar. */
export const SCORE_PARTS: { key: string; label: string; meaning: string; color?: string; className?: string }[] = [
  { key: 'tfidf', label: 'TF-IDF', meaning: 'shared words', color: 'var(--score-tfidf)' },
  { key: 'specter2', label: 'SPECTER2', meaning: 'similar meaning', color: 'var(--score-specter2)' },
  { key: 'itemknn', label: 'ItemKNN', meaning: 'saved together', color: 'var(--score-itemknn)' },
  { key: 'als', label: 'ALS', meaning: 'reader patterns', color: 'var(--score-als)' },
  { key: 'interest_boost', label: 'Your topics', meaning: 'topics you boosted', className: 'score-boost' },
]

/** One icon per explanation rule (engine/explainer.py). */
export const RULE_ICONS: Record<string, { icon: LucideIcon; label: string }> = {
  keywords: { icon: Tags, label: 'Shared keywords' },
  similar_paper: { icon: Link2, label: 'Similar to a paper you saved' },
  community: { icon: Users, label: 'Saved by similar researchers' },
  citation: { icon: Quote, label: 'Citation link' },
  same_author: { icon: UserRound, label: 'Same author' },
  trending: { icon: Flame, label: 'Trending topic' },
  venue: { icon: Award, label: 'Venue rank' },
  discovery: { icon: Compass, label: 'New topic for you' },
  interest: { icon: Star, label: 'Your stated interests' },
  similar_researchers_topic: { icon: UsersRound, label: 'Topic read by similar researchers' },
}
export const UNKNOWN_RULE = { icon: Sparkles, label: 'Reason' }
