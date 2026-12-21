/**
 * The offline results in plain words. Every name and number is computed from the evaluation report,
 * so the text can never claim something the table does not show.
 */
import type { OfflineMetrics } from '@/api/types'

export const ACCURACY = ['Precision@10', 'Recall@10', 'NDCG@10', 'MAP@10', 'MRR@10']
export const SINGLE_METHODS = ['TF-IDF', 'SPECTER2', 'ItemKNN', 'ALS']
export const METHODS = [...SINGLE_METHODS, 'Hybrid']
const HYBRID = 'Hybrid'

type Results = Record<string, Record<string, number>>

/** The method with the highest value of a metric, among those that have one. */
export function bestMethod(results: Results, metric: string, methods = METHODS): string | null {
  const measured = methods.filter((name) => results[name]?.[metric] !== undefined)
  return measured.length ? measured.reduce((best, name) => (results[name][metric] > results[best][metric] ? name : best)) : null
}

const joined = (names: string[]) => names.join(' and ')

export function metricsReading({ warm_val: warm, cold_start: cold }: OfflineMetrics): string[] {
  const value = (results: Results, name: string, metric = 'NDCG@10') => results[name][metric].toFixed(3)
  const sentences: string[] = []

  const single = bestMethod(warm, 'NDCG@10', SINGLE_METHODS)
  if (single) sentences.push(`${single} is the most accurate single method for known researchers and papers (NDCG@10 ${value(warm, single)}).`)

  const ranksNewPapers = SINGLE_METHODS.filter((name) => cold[name])
  const needsSaves = SINGLE_METHODS.filter((name) => !cold[name])
  if (ranksNewPapers.length && needsSaves.length) {
    sentences.push(`${joined(ranksNewPapers)} read the text, so they are the only single methods that work for new papers. ${joined(needsSaves)} need papers that somebody already saved.`)
  }

  if (warm[HYBRID] && single) {
    const wins = ACCURACY.filter((metric) => bestMethod(warm, metric) === HYBRID).length
    const accuracy = wins === ACCURACY.length
      ? `It is the most accurate on all ${wins} accuracy metrics (NDCG@10 ${value(warm, HYBRID)})`
      : `It is the most accurate on ${wins} of ${ACCURACY.length} accuracy metrics (NDCG@10 ${value(warm, HYBRID)})`
    const newPapers = bestMethod(cold, 'NDCG@10') === HYBRID ? ', and also the best on new papers' : cold[HYBRID] ? ', and it can rank new papers' : ''
    sentences.push(`Hybrid combines both. ${accuracy}${newPapers}.`)

    const varied = bestMethod(warm, 'diversity@10')
    if (varied && varied !== HYBRID) {
      sentences.push(`The price is variety: ${varied} makes the most varied lists (${value(warm, varied, 'diversity@10')}, Hybrid ${value(warm, HYBRID, 'diversity@10')}). Diversity mode exists to win some of it back.`)
    }
  }
  return sentences
}
