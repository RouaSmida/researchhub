import { describe, expect, it } from 'vitest'
import type { OfflineMetrics } from '@/api/types'
import { ACCURACY, bestMethod, metricsReading } from './metrics-reading'

const method = (accuracy: number, diversity: number) =>
  ({ ...Object.fromEntries(ACCURACY.map((metric) => [metric, accuracy])), 'diversity@10': diversity })

const metrics = (hybrid: number): OfflineMetrics => ({
  created_at: '',
  warm_val: { 'TF-IDF': method(0.08, 0.1), SPECTER2: method(0.06, 0.07), ItemKNN: method(0.11, 0.12), ALS: method(0.15, 0.11), Hybrid: method(hybrid, 0.1) },
  cold_start: { 'TF-IDF': method(0.35, 0.1), SPECTER2: method(0.29, 0.1), Hybrid: method(0.37, 0.1) },
})

describe('metricsReading', () => {
  it('names the winners that the numbers show', () => {
    const text = metricsReading(metrics(0.16)).join(' ')
    expect(text).toContain('ALS is the most accurate single method for known researchers and papers (NDCG@10 0.150)')
    expect(text).toContain('TF-IDF and SPECTER2 read the text, so they are the only single methods that work for new papers')
    expect(text).toContain('most accurate on all 5 accuracy metrics (NDCG@10 0.160), and also the best on new papers')
    expect(text).toContain('ItemKNN makes the most varied lists (0.120, Hybrid 0.100)')
  })

  it('does not praise the hybrid when it loses', () => {
    expect(metricsReading(metrics(0.12)).join(' ')).toContain('most accurate on 0 of 5 accuracy metrics')
  })

  it('ignores methods without a value', () => {
    expect(bestMethod(metrics(0.16).cold_start, 'NDCG@10')).toBe('Hybrid')
    expect(bestMethod({}, 'NDCG@10')).toBeNull()
  })
})
