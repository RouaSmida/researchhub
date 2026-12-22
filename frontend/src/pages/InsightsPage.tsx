/**
 * Insights: the dataset, the OpenAlex taxonomy and trends, the Research Map, the Bubble Meter of
 * everyone and the locked TEST results. Every number comes from artifacts/insights/*.json
 * (pipeline/build_insights.py), served by GET /insights/{name}.
 */
import type { ReactNode } from 'react'
import { useInsight, useInterestProfile, useLibrary, useRecommendations } from '@/api/queries'
import type {
  BubbleDistribution, EdaSummary, EmergingInsight, InsightName, MetricsSummary, ResearchMap as ResearchMapData,
  SunburstNode, TrendBacktest, TrendsByYear,
} from '@/api/types'
import { BubbleHistogram, SmallMultiple, Sparkline, Sunburst, YearBars } from '@/components/insights/charts'
import { ResearchMap } from '@/components/insights/ResearchMap'
import { PageHeader } from '@/components/PageHeader'
import { StatTile } from '@/components/StatTile'
import { ErrorState } from '@/components/States'
import { Skeleton } from '@/components/ui/skeleton'
import { DEFAULT_FEED } from '@/lib/feed-params'

const number = (value: number) => value.toLocaleString('en-US')
const percent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`
const signedPercent = (value: number) => `${value >= 0 ? '+' : ''}${Math.round(value * 100)}%`

/** A titled sheet that loads one insights file and renders it, with a skeleton and an error state. */
function InsightSection<T>({ name, title, intro, children }: { name: InsightName; title: string; intro?: ReactNode; children: (data: T) => ReactNode }) {
  const query = useInsight<T>(name)
  const id = `insight-${name}`
  return (
    <section aria-labelledby={id} className="sheet p-5 sm:p-8">
      <h2 id={id} className="section-label text-xl">{title}</h2>
      {intro && <p className="mb-4 max-w-3xl border-b pb-3 text-ink-soft italic">{intro}</p>}
      {query.isError ? <ErrorState title={`${title} could not be loaded`} error={query.error} onRetry={() => void query.refetch()} />
        : query.data ? children(query.data) : <Skeleton className="h-56 rounded-lg" />}
    </section>
  )
}

function DatasetOverview({ eda }: { eda: EdaSummary }) {
  const [from, to] = eda.years.effective_range
  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      <StatTile label="Researchers" value={number(eda.users)} detail={`median library ${eda.median_library} papers, largest ${number(eda.max_library)}`} />
      <StatTile label="Papers" value={number(eda.papers)} detail={`${number(eda.interactions)} saves, density ${percent(eda.density, 2)}`} />
      <StatTile label="Matched in OpenAlex" value={percent(eda.openalex_match_rate)} detail={`${number(eda.openalex_matched)} papers; ${number(eda.with_authors)} with authors; ${eda.retracted} retracted`} />
      <StatTile label="Publication years" value={`${from}–${to}`} detail={`used for trends; all years ${eda.years.min}–${eda.years.max}, median ${eda.years.median}`} />
      <StatTile label="OpenAlex taxonomy" value={`${eda.distinct_taxonomy.field} fields`}
        detail={`${eda.distinct_taxonomy.domain} domains, ${eda.distinct_taxonomy.subfield} subfields, ${number(eda.distinct_taxonomy.topic)} topics`} />
      <StatTile label="Topics inferred" value={number(eda.inferred_topics)} detail="papers without an OpenAlex topic take the most common subfield of their 10 nearest SPECTER2 neighbours" />
      <StatTile label="Citation links" value={number(eda.citation_links_citeulike)} detail={`${number(eda.citeulike_links_with_direction)} get a direction from OpenAlex`} />
      <StatTile label="Directed citations" value={number(eda.directed_citations)} detail="between two dataset papers, from OpenAlex references" />
      <StatTile label="Tags" value={number(eda.tags)} detail={`median ${eda.median_readers} readers per paper, most read ${number(eda.max_readers)}`} />
    </div>
  )
}

function TopFields({ trends }: { trends: TrendsByYear }) {
  return (
    <div className="space-y-6">
      <YearBars years={trends.years} counts={trends.all_papers} window={trends.window} label={`Papers per publication year, ${trends.years[0]}–${trends.years[trends.years.length - 1]}`} />
      <p className="font-sans text-xs text-muted-foreground">
        Dark bars: the trend window {trends.window[0]}–{trends.window[trends.window.length - 1]}. Earlier and later years are too sparse for trends (2010 is incomplete).
      </p>
      <h3 className="section-label text-base">The 10 largest fields, papers per year</h3>
      <div className="grid gap-x-6 gap-y-5 sm:grid-cols-2 lg:grid-cols-5">
        {trends.fields.map((field) => (
          <SmallMultiple key={field.id} name={field.name} years={trends.years} values={field.series} window={trends.window}
            note={field.growth === null ? undefined : `${signedPercent(field.growth)} in window`} />
        ))}
      </div>
      <p className="font-sans text-xs text-muted-foreground">Each panel has its own scale; the shaded band is the trend window. CiteULike has no save dates, so publication years are the only time signal.</p>
    </div>
  )
}

function EmergingTable({ emerging }: { emerging: EmergingInsight }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full font-sans text-sm">
        <caption className="mb-2 text-left text-muted-foreground">
          Top 10 subfields by trend score (slope of papers per year over {emerging.window[0]}–{emerging.window[emerging.window.length - 1]} ÷ mean per year;
          at least {emerging.min_support} papers in the window). The top {percent(emerging.share, 0)} of {emerging.n_supported} supported subfields are flagged emerging.
        </caption>
        <thead>
          <tr className="border-b text-left text-muted-foreground">
            <th className="py-1.5 font-normal">Subfield</th><th className="py-1.5 font-normal">Field</th>
            <th className="py-1.5 pl-3 text-right font-normal">Trend score</th><th className="py-1.5 pl-3 text-right font-normal">Growth</th>
            <th className="py-1.5 pl-3 text-right font-normal">Papers in window</th><th className="py-1.5 pl-4 font-normal">Per year</th>
          </tr>
        </thead>
        <tbody>
          {emerging.top.map((row) => (
            <tr key={row.id} className="border-b">
              <td className="py-1.5">{row.name}{row.emerging && <span className="ml-2 rounded-sm border border-annotation-rule px-1 text-xs text-annotation">emerging</span>}</td>
              <td className="py-1.5 text-muted-foreground">{row.parent_name}</td>
              <td className="py-1.5 pl-3 text-right tabular-nums">{row.trend_score.toFixed(3)}</td>
              <td className="py-1.5 pl-3 text-right tabular-nums">{row.growth === null ? '–' : signedPercent(row.growth)}</td>
              <td className="py-1.5 pl-3 text-right tabular-nums">{number(row.support)}</td>
              <td className="py-1.5 pl-4"><Sparkline values={row.series} /></td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 font-sans text-xs text-muted-foreground">Growth is missing where the fitted line starts at or below zero papers.</p>
    </div>
  )
}

function BacktestTable({ backtest }: { backtest: TrendBacktest }) {
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length)
  const meanPrecision = mean(backtest.rows.map((row) => row.precision))
  const meanBase = mean(backtest.rows.map((row) => row.base_rate))
  const beatsRandom = backtest.rows.filter((row) => row.precision > row.random_p95).length
  return (
    <div className="overflow-x-auto">
      <table className="w-full max-w-3xl font-sans text-sm">
        <caption className="mb-2 text-left text-muted-foreground">
          For each cut-off year Y, trend scores use years up to Y only; a flagged subfield is a hit if its share of papers grew in Y+1.
          Random: 1,000 draws of the same number of subfields.
        </caption>
        <thead>
          <tr className="border-b text-left text-muted-foreground">
            <th className="py-1.5 font-normal">Cut-off Y</th><th className="py-1.5 pl-3 text-right font-normal">Flagged</th><th className="py-1.5 pl-3 text-right font-normal">Hits</th>
            <th className="py-1.5 pl-3 text-right font-normal">Precision</th><th className="py-1.5 pl-3 text-right font-normal">Base rate</th><th className="py-1.5 pl-3 text-right font-normal">Random 95th pct.</th>
          </tr>
        </thead>
        <tbody>
          {backtest.rows.map((row) => (
            <tr key={row.cutoff_year} className="border-b tabular-nums">
              <td className="py-1.5">{row.cutoff_year}</td><td className="py-1.5 pl-3 text-right">{row.n_flagged}</td><td className="py-1.5 pl-3 text-right">{row.hits}</td>
              <td className="py-1.5 pl-3 text-right">{row.precision.toFixed(2)}</td><td className="py-1.5 pl-3 text-right">{row.base_rate.toFixed(2)}</td><td className="py-1.5 pl-3 text-right">{row.random_p95.toFixed(2)}</td>
            </tr>
          ))}
          <tr className="font-medium tabular-nums">
            <td className="py-1.5">Mean</td><td /><td />
            <td className="py-1.5 pl-3 text-right">{meanPrecision.toFixed(2)}</td>
            <td className="py-1.5 pl-3 text-right">{meanBase.toFixed(2)}</td><td />
          </tr>
        </tbody>
      </table>
      <p className="mt-2 max-w-3xl text-ink-soft">
        {beatsRandom === 0
          ? `The trend signal is weak: precision ${meanPrecision >= meanBase ? 'only slightly above' : 'below'} the base rate on average, and never above the random 95th percentile. Trend mode therefore stays an option, not the default.`
          : `Precision beats the random 95th percentile in ${beatsRandom} of ${backtest.rows.length} cut-off years.`}
      </p>
    </div>
  )
}

const METRIC_COLUMNS = ['NDCG@10', 'Recall@10', 'MAP@10', 'coverage@10', 'diversity@10', 'novelty@10']

function TestResults({ metrics }: { metrics: MetricsSummary }) {
  const format = (metric: string, value: number) => metric.startsWith('novelty') ? value.toFixed(2) : value.toFixed(4)
  const best = (metric: string) => Math.max(...metrics.rows.map((row) => row.test[metric]?.mean ?? -Infinity))
  return (
    <div className="overflow-x-auto">
      <table className="w-full font-sans text-sm">
        <caption className="mb-2 text-left text-muted-foreground">{metrics.protocol}. {number(metrics.test_users)} test researchers; mean with [95% CI].</caption>
        <thead>
          <tr className="border-b text-left text-muted-foreground">
            <th className="py-1.5 font-normal">Method</th>
            {METRIC_COLUMNS.map((metric) => <th key={metric} className="py-1.5 pl-3 text-right font-normal">{metric}</th>)}
          </tr>
        </thead>
        <tbody>
          {metrics.rows.map((row) => (
            <tr key={row.strategy} className="border-b align-top">
              <td className="py-1.5">{row.strategy}</td>
              {METRIC_COLUMNS.map((metric) => {
                const cell = row.test[metric]
                if (!cell) return <td key={metric} className="py-1.5 pl-3 text-right text-muted-foreground">–</td>
                const top = ['NDCG@10', 'Recall@10', 'MAP@10'].includes(metric) && cell.mean === best(metric)
                return (
                  <td key={metric} className={`py-1.5 pl-3 text-right tabular-nums ${top ? 'font-semibold' : ''}`}>
                    {format(metric, cell.mean)}
                    {cell.ci && <span className="block text-xs font-normal text-muted-foreground">[{format(metric, cell.ci[0])}, {format(metric, cell.ci[1])}]</span>}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-3 max-w-3xl text-ink-soft">
        {metrics.hybrid_vs_best_single.comparison}: NDCG@10 difference {metrics.hybrid_vs_best_single.difference.toFixed(4)}
        {' '}[{metrics.hybrid_vs_best_single.ci[0].toFixed(4)}, {metrics.hybrid_vs_best_single.ci[1].toFixed(4)}], {signedPercent(metrics.hybrid_vs_best_single.relative)} relative.
        {metrics.hybrid_vs_best_single.ci[0] > 0 ? ' The interval excludes zero, so the hybrid is reliably better than its best single part.' : ' The interval includes zero.'}
      </p>
    </div>
  )
}

function MapSection() {
  const library = useLibrary()
  const feed = useRecommendations(DEFAULT_FEED)
  const libraryIds = new Set((library.data?.papers ?? []).map((entry) => entry.paper.id))
  const recommended = (feed.data?.items ?? []).slice(0, 10).map((item) => item.paper.id)
  return (
    <InsightSection<ResearchMapData> name="research_map" title="Research Map"
      intro="All papers placed by their SPECTER2 abstract vectors (UMAP, fixed seed), coloured by OpenAlex field. Your library and your current top-10 recommendations are marked.">
      {(map) => <ResearchMap map={map} library={libraryIds} recommended={recommended} />}
    </InsightSection>
  )
}

function BubbleSection() {
  const profile = useInterestProfile()
  const you = profile.data?.bubble.bubble_score ?? null
  return (
    <InsightSection<BubbleDistribution> name="bubble_distribution" title="Bubble Meter of all researchers"
      intro="How concentrated each researcher's library is over the OpenAlex fields: 0 = spread evenly, 100 = a single field.">
      {(distribution) => (
        <>
          <BubbleHistogram distribution={distribution} you={you} />
          <p className="mt-2 font-sans text-sm text-muted-foreground">
            {number(distribution.users)} researchers over {distribution.groups_total} fields; median {Math.round(distribution.percentiles.p50 * 100)},
            {' '}{number(distribution.users_in_a_single_group)} read in a single field.
            {you === null && ' Save a few papers to see where you are.'}
          </p>
        </>
      )}
    </InsightSection>
  )
}

export function InsightsPage() {
  return (
    <div className="space-y-4">
      <PageHeader title="Insights">The dataset, its topics and trends, the map of all papers, and the final test results of each method.</PageHeader>
      <InsightSection<EdaSummary> name="eda_summary" title="Dataset overview" intro="CiteULike-a, enriched with OpenAlex metadata.">
        {(eda) => <DatasetOverview eda={eda} />}
      </InsightSection>
      <InsightSection<TrendsByYear> name="trends_by_year" title="Papers per year and field trends">
        {(trends) => <TopFields trends={trends} />}
      </InsightSection>
      <InsightSection<EmergingInsight> name="emerging" title="Emerging subfields">
        {(emerging) => <EmergingTable emerging={emerging} />}
      </InsightSection>
      <InsightSection<TrendBacktest> name="trend_backtest" title="Do the trend flags predict growth?">
        {(backtest) => <BacktestTable backtest={backtest} />}
      </InsightSection>
      <InsightSection<SunburstNode> name="taxonomy_sunburst" title="OpenAlex taxonomy" intro="Papers per domain, field and subfield (inferred topics included).">
        {(root) => <Sunburst root={root} />}
      </InsightSection>
      <MapSection />
      <BubbleSection />
      <InsightSection<MetricsSummary> name="metrics_summary" title="Final results on the test split">
        {(metrics) => <TestResults metrics={metrics} />}
      </InsightSection>
    </div>
  )
}
