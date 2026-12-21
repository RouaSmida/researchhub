import { cn } from 'cn'
import { useOfflineMetrics } from '@/api/queries'
import type { OfflineMetrics } from '@/api/types'
import { ErrorState } from '@/components/States'
import { Skeleton } from '@/components/ui/skeleton'
import { bestMethod, METHODS, metricsReading } from '@/lib/metrics-reading'

const decimals = (digits: number) => (value: number) => value.toFixed(digits)
const COLUMNS: { metric: string; label: string; meaning: string; format: (value: number) => string }[] = [
  { metric: 'Precision@10', label: 'P@10', meaning: 'share of the 10 papers that the researcher really saved', format: decimals(3) },
  { metric: 'Recall@10', label: 'R@10', meaning: 'share of the hidden saved papers found in the 10', format: decimals(3) },
  { metric: 'NDCG@10', label: 'NDCG@10', meaning: 'like recall, but hits near the top count more', format: decimals(3) },
  { metric: 'MAP@10', label: 'MAP@10', meaning: 'precision averaged over the position of every hit', format: decimals(3) },
  { metric: 'MRR@10', label: 'MRR', meaning: '1 divided by the rank of the first hit in the 10', format: decimals(3) },
  { metric: 'coverage@10', label: 'Coverage', meaning: 'share of the catalogue recommended to at least one researcher', format: (value) => `${Math.round(value * 100)}%` },
  { metric: 'diversity@10', label: 'ILD', meaning: 'intra-list diversity: how different the 10 papers are from each other', format: decimals(3) },
  { metric: 'novelty@10', label: 'Novelty', meaning: 'higher when the papers are less popular (bits)', format: decimals(2) },
]

export function MetricsTable({ metrics }: { metrics: OfflineMetrics }) {
  const { warm_val: warm, cold_start: cold } = metrics
  const bestOnNew = bestMethod(cold, 'NDCG@10')
  const cell = (best: boolean) => cn('px-3 py-2 text-right tabular-nums', best && 'bg-accent font-semibold text-accent-foreground')
  return (
    <div className="relative overflow-x-auto rounded-lg border bg-card">
      <table className="w-full min-w-[56rem] text-sm">
        <caption className="sr-only">Offline results of the five methods. The best value of each column is marked.</caption>
        <thead>
          <tr className="border-b text-xs text-muted-foreground">
            <th scope="col" className="px-3 py-2.5 text-left font-medium">Method</th>
            {COLUMNS.map(({ metric, label, meaning }) => <th key={metric} scope="col" title={meaning} className="px-3 py-2.5 text-right font-medium">{label}</th>)}
            <th scope="col" className="border-l px-3 py-2.5 text-right font-medium">New papers, NDCG@10</th>
          </tr>
        </thead>
        <tbody>
          {METHODS.filter((name) => warm[name]).map((name) => (
            <tr key={name} className="border-b last:border-0">
              <th scope="row" className="px-3 py-2 text-left font-medium">{name}</th>
              {COLUMNS.map(({ metric, format }) => {
                const best = bestMethod(warm, metric) === name
                return <td key={metric} className={cell(best)}>{format(warm[name][metric])}{best && <span className="sr-only"> (best)</span>}</td>
              })}
              <td className={cn('border-l', cell(bestOnNew === name))}>
                {cold[name] ? cold[name]['NDCG@10'].toFixed(3) : <span className="text-muted-foreground">cannot rank</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** The measured quality of the methods over all researchers, with a short reading. */
export function MetricsPanel() {
  const { data: metrics, isError, error, refetch } = useOfflineMetrics()
  if (isError) return <ErrorState title="The offline results could not be loaded" error={error} onRetry={() => void refetch()} />
  if (!metrics) return <Skeleton role="status" aria-label="Loading results" className="h-72 rounded-lg" />
  const researchers = metrics.warm_val.Hybrid?.n_users
  return (
    <div className="space-y-5">
      <ul className="max-w-3xl list-disc space-y-1.5 pl-5 leading-7" aria-label="How to read the results">
        {metricsReading(metrics).map((sentence) => <li key={sentence}>{sentence}</li>)}
      </ul>
      <MetricsTable metrics={metrics} />
      <p className="max-w-3xl text-sm leading-6 text-muted-foreground">
        Measured on the validation papers of {researchers?.toLocaleString('en')} researchers, hidden during training. The Hybrid weights were chosen on
        these same papers, so the final test run may be slightly lower. New papers compete only with other new papers: do not compare that column with the others.
      </p>
      <details className="text-sm">
        <summary className="w-fit cursor-pointer font-medium text-primary">What the columns mean</summary>
        <dl className="mt-3 grid max-w-4xl gap-x-8 gap-y-2 sm:grid-cols-2">
          {COLUMNS.map(({ metric, label, meaning }) => (
            <div key={metric} className="flex gap-3"><dt className="w-20 shrink-0 font-medium">{label}</dt><dd className="text-muted-foreground">{meaning}</dd></div>
          ))}
        </dl>
      </details>
    </div>
  )
}
