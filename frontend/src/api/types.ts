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
export type Attribution = Schemas['AttributionOut']
export type Library = Schemas['LibraryOut']
export type User = Schemas['UserOut']
export type Interest = Schemas['InterestOut']
export type Taxonomy = Schemas['TaxonomyOut']
export type MetadataStatus = Schemas['MetadataStatus']
export type Comparison = Schemas['CompareOut']
export type PaperComparison = Schemas['PaperComparisonOut']
export type Strategy = Recommendations['strategy']
export type Mode = Recommendations['mode']
export type ChatAnswer = Schemas['ChatOut']
export type ChatMessage = Schemas['HistoryMessage']
export type CitedPaper = Schemas['CitedPaper']
export type ToolStep = Schemas['ToolStepOut']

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

// --------------------------------------------------------------------------------------------- //
// GET /insights/{name}: precomputed by pipeline/build_insights.py (the backend serves them as JSON).
// --------------------------------------------------------------------------------------------- //
export type InsightName = 'eda_summary' | 'trends_by_year' | 'emerging' | 'trend_backtest' | 'taxonomy_sunburst'
  | 'research_map' | 'bubble_distribution' | 'metrics_summary'

export interface EdaSummary {
  users: number
  papers: number
  interactions: number
  density: number
  median_library: number
  max_library: number
  median_readers: number
  max_readers: number
  tags: number
  citation_links_citeulike: number
  openalex_match_rate: number
  openalex_matched: number
  years: { min: number; max: number; median: number; effective_range: [number, number] }
  with_authors: number
  retracted: number
  distinct_taxonomy: { domain: number; field: number; subfield: number; topic: number }
  directed_citations: number
  citeulike_links_with_direction: number
  inferred_topics: number
  doc_type: Record<string, number>
  venue_type: Record<string, number>
}

export interface TrendsByYear {
  years: number[]
  window: number[]
  all_papers: number[]
  fields: { id: number; name: string; n_papers: number; trend_score: number | null; growth: number | null; series: number[]; saves_series: number[] }[]
}

export interface EmergingRow {
  id: number
  name: string
  parent_name: string
  trend_score: number
  growth: number | null
  support: number
  n_papers: number
  emerging: boolean
  series: number[]
}

export interface EmergingInsight {
  window: number[]
  min_support: number
  share: number
  n_supported: number
  emerging_ids: number[]
  top: EmergingRow[]
}

export interface BacktestRow {
  cutoff_year: number
  window: number[]
  n_supported: number
  n_flagged: number
  hits: number
  precision: number
  base_rate: number
  random_mean: number
  random_p95: number
}

export interface TrendBacktest {
  rows: BacktestRow[]
  window_years: number
  share: number
  min_support: number
}

export interface SunburstNode {
  name: string
  value: number
  children?: SunburstNode[]
}

export interface ResearchMap {
  method: string
  random_state: number
  legend: { group: number; name: string; n_papers: number }[]
  paper_id: number[]
  x: number[]
  y: number[]
  field: number[]
}

export interface BubbleDistribution {
  topic_source: string
  groups_total: number
  users: number
  bins: { from: number; to: number; users: number }[]
  percentiles: Record<string, number>
  users_in_a_single_group: number
}

export interface MetricCell {
  mean: number
  ci: [number, number] | null
}

export interface MetricsSummary {
  protocol: string
  test_users: number
  rows: { strategy: string; val: Record<string, number>; test: Record<string, MetricCell> }[]
  hybrid_vs_best_single: { comparison: string; difference: number; ci: [number, number]; relative: number }
}
