/** Short names for the generated API types, plus the two answers the backend does not type. */
import type { components } from './schema'

type Schemas = components['schemas']
export type Paper = Schemas['PaperBrief']
export type PaperDetail = Schemas['PaperDetail']
export type Topic = Schemas['TopicOut']
export type Recommendation = Schemas['RecommendationOut']
export type Recommendations = Schemas['RecommendationsOut']
export type Rule = Schemas['RuleOut']
export type ExplainedRule = Schemas['ExplainedRuleOut']
export type Explanation = Schemas['ExplanationOut']
export type Library = Schemas['LibraryOut']
export type User = Schemas['UserOut']
export type Interest = Schemas['InterestOut']
export type Taxonomy = Schemas['TaxonomyOut']
export type MetadataStatus = Schemas['MetadataStatus']
export type Comparison = Schemas['CompareOut']
export type PaperComparison = Schemas['PaperComparisonOut']
export type Strategy = Recommendations['strategy']
export type Mode = Recommendations['mode']

/** GET /me/interest-profile (backend/app/services/engine.py, interest_profile). */
export interface InterestProfile {
  library_size: number
  keywords: { keyword: string; weight: number; n_papers: number }[]
  topics: { topic_id: number; name: string; parent_name: string; n_papers: number; share: number }[]
  clusters: { size: number; share: number; keywords: string[]; representative_papers: { id: number; title: string }[] }[]
  bubble: {
    bubble_score: number | null
    groups_covered: number
    groups_total: number
    percentile: number | null
    message: string
  }
}

/** GET /metrics/offline (reports/metrics_val.json): {method name: {metric name: value}} for each experiment. */
export interface OfflineMetrics {
  created_at: string
  /** Known researchers and papers, on the validation split. */
  warm_val: Record<string, Record<string, number>>
  /** Papers without any save in the training data. Methods that cannot score them are absent. */
  cold_start: Record<string, Record<string, number>>
}
