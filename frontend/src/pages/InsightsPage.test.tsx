import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { InsightsPage } from './InsightsPage'

const YEARS = [2005, 2006, 2007, 2008, 2009]
const INSIGHTS: Record<string, unknown> = {
  eda_summary: {
    users: 5551, papers: 16980, interactions: 204986, density: 0.0022, median_library: 22, max_library: 403, median_readers: 6, max_readers: 321,
    tags: 46391, citation_links_citeulike: 44661, openalex_match_rate: 0.971, openalex_matched: 16493, years: { min: 1748, max: 2026, median: 2005, effective_range: [1994, 2009] },
    with_authors: 16374, retracted: 0, distinct_taxonomy: { domain: 4, field: 24, subfield: 197, topic: 1189 }, directed_citations: 119039,
    citeulike_links_with_direction: 38239, inferred_topics: 496, doc_type: { article: 14000 }, venue_type: { journal: 13000 },
  },
  trends_by_year: { years: YEARS, window: YEARS, all_papers: [1629, 1513, 1601, 1575, 1333],
    fields: [{ id: 13, name: 'Biochemistry', n_papers: 5250, trend_score: 0.1, growth: 0.2, series: [300, 310, 320, 330, 340], saves_series: [1, 2, 3, 4, 5] }] },
  emerging: { window: YEARS, min_support: 20, share: 0.1, n_supported: 40, emerging_ids: [1306],
    top: [{ id: 1306, name: 'Cancer Research', parent_name: 'Biochemistry', trend_score: 0.187, growth: 1.19, support: 233, n_papers: 400, emerging: true, series: [30, 40, 50, 60, 70] }] },
  trend_backtest: { window_years: 5, share: 0.1, min_support: 20, rows: [
    { cutoff_year: 2006, window: [2002, 2006], n_supported: 40, n_flagged: 5, hits: 3, precision: 0.6, base_rate: 0.35, random_mean: 0.35, random_p95: 0.6 },
    { cutoff_year: 2007, window: [2003, 2007], n_supported: 40, n_flagged: 5, hits: 2, precision: 0.4, base_rate: 0.39, random_mean: 0.39, random_p95: 0.8 }] },
  taxonomy_sunburst: { name: 'All', value: 100, source: 'openalex', includes_inferred: 1,
    children: [{ name: 'Life Sciences', value: 60, children: [{ name: 'Biochemistry', value: 60, children: [{ name: 'Cancer Research', value: 60 }] }] },
      { name: 'Physical Sciences', value: 40, children: [] }] },
  research_map: { method: 'umap', random_state: 42, legend: [{ group: 0, name: 'Biochemistry', n_papers: 2 }, { group: 1, name: 'Other fields', n_papers: 1 }],
    paper_id: [0, 1, 2], x: [0, 1, 2], y: [0, 2, 1], field: [0, 0, 1] },
  bubble_distribution: { topic_source: 'openalex', groups_total: 24, users: 5551, users_in_a_single_group: 814,
    bins: [{ from: 0, to: 0.5, users: 1000 }, { from: 0.5, to: 1, users: 4551 }], percentiles: { p50: 0.7685 } },
  metrics_summary: { protocol: 'TEST: fitted on train + val, scored once on test', test_users: 5000,
    rows: [{ strategy: 'Hybrid', val: {}, test: { 'NDCG@10': { mean: 0.2626, ci: [0.25, 0.27] } } }],
    hybrid_vs_best_single: { comparison: 'Hybrid vs ALS', difference: 0.0187, ci: [0.0163, 0.021], relative: 0.0766 } },
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.stubGlobal('fetch', async (request: Request) => {
    const path = new URL(request.url).pathname
    const json = (body: unknown) => new Response(JSON.stringify(body), { headers: { 'Content-Type': 'application/json' } })
    if (path.includes('/insights/')) return json(INSIGHTS[path.split('/').pop()!])
    if (path.endsWith('/me/interest-profile')) return json({ library_size: 3, keywords: [], topics: [], clusters: [],
      bubble: { bubble_score: 0.42, groups_covered: 3, groups_total: 24, percentile: 20, message: '' } })
    if (path.endsWith('/library')) return json({ size: 1, papers: [{ paper: { id: 1 }, source: 'dataset' }] })
    if (path.endsWith('/recommendations')) return json({ items: [{ paper: { id: 2 } }] })
    return json({})
  })
})
afterEach(() => vi.unstubAllGlobals())

function show() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><MemoryRouter><InsightsPage /></MemoryRouter></QueryClientProvider>)
}

describe('InsightsPage', () => {
  it('shows the dataset, the emerging subfields and the backtest from the insights files', async () => {
    show()
    expect(await screen.findByText('97.1%')).toBeInTheDocument()
    expect(screen.getByText('1994–2009')).toBeInTheDocument()
    const emerging = (await screen.findByText('Cancer Research', { selector: 'td' })).closest('tr')!
    expect(within(emerging).getByText('emerging')).toBeInTheDocument()
    expect(within(emerging).getByText('+119%')).toBeInTheDocument()
    expect(await screen.findByText(/never above the random 95th percentile/)).toBeInTheDocument()
  })

  it('marks the user on the Bubble Meter and shows the test results with intervals', async () => {
    show()
    expect(await screen.findByText('you are here (42)')).toBeInTheDocument()
    expect(await screen.findByText('[0.2500, 0.2700]')).toBeInTheDocument()
    expect(screen.getByText(/The interval excludes zero/)).toBeInTheDocument()
  })

  it('offers the map as a table, with the library count per field', async () => {
    show()
    await userEvent.click(await screen.findByRole('button', { name: 'Show as a table' }))
    const table = screen.getByRole('table', { name: /Papers per field on the map/ })
    const row = within(table).getByRole('cell', { name: 'Biochemistry' }).closest('tr')!
    expect(within(row).getAllByRole('cell').map((cell) => cell.textContent)).toEqual(['Biochemistry', '2', '1'])
  })
})
