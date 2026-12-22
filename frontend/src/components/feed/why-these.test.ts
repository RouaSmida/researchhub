import { describe, expect, it } from 'vitest'
import type { MetadataStatus, Recommendations } from '@/api/types'
import { DEFAULT_FEED } from '@/lib/feed-params'
import { whyThese } from './why-these'

const list = { user_id: 1, strategy: 'hybrid', mode: 'trend', library_size: 12, excluded_downvoted: 0, items: [] } as unknown as Recommendations
const cold = { topicCount: 0, hasStatement: false }

describe('whyThese in trend mode', () => {
  it('names the trend weight and where the trend comes from', () => {
    const text = whyThese(list, { ...DEFAULT_FEED, mode: 'trend', trend: 0.2 }, cold, { trends: true } as MetadataStatus)
    expect(text).toContain('The trend weight is 0.20')
    expect(text).toContain('OpenAlex publication years')
  })

  it('says when trend data is missing', () => {
    const text = whyThese(list, { ...DEFAULT_FEED, mode: 'trend' }, cold, { trends: false } as MetadataStatus)
    expect(text).toContain('Trend data is not loaded yet')
  })
})
