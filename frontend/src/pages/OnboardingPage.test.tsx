import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { OnboardingPage } from './OnboardingPage'

const subfield = (node_id: number, name: string) => ({ node_id, topic_id: node_id, name, level: 'subfield', n_papers: 40 })
const TAXONOMY = { source: 'openalex', fields: [{ node_id: 17, name: 'Computer Science', level: 'field', n_papers: 80, domain: 'Physical Sciences',
  children: [subfield(1709, 'Human-Computer Interaction'), subfield(1702, 'Artificial Intelligence')] }] }
const ME = { id: 10_001, email: 'new@example.org', role: 'researcher', name: 'New', institution: null, research_statement: null, onboarded: false }
const brief = (id: number, title: string) => ({ id, title, topic: null, topic_inferred: false, authors: [], top_tags: [] })

/** The search requests the page made, as query strings. */
const searches: string[] = []

beforeEach(() => {
  searches.length = 0
  vi.stubGlobal('fetch', async (request: Request) => {
    const url = new URL(request.url)
    const json = (body: unknown) => new Response(JSON.stringify(body), { headers: { 'Content-Type': 'application/json' } })
    if (url.pathname.endsWith('/me')) return json(ME)
    if (url.pathname.endsWith('/profile/interests')) return json([])
    if (url.pathname.endsWith('/taxonomy')) return json(TAXONOMY)
    if (url.pathname.endsWith('/papers/search')) {
      searches.push(url.search)
      if (url.searchParams.get('sort') === 'popular') return json({ total: 2, results: [brief(1, 'Popular HCI paper'), brief(2, 'Another HCI classic')] })
      return json({ total: 1, results: [brief(3, 'Searched paper about interaction')] })
    }
    return json({})
  })
})
afterEach(() => vi.unstubAllGlobals())

function show() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><MemoryRouter><OnboardingPage /></MemoryRouter></QueryClientProvider>)
}

describe('OnboardingPage', () => {
  it('leads with picking 3 papers and says why', async () => {
    show()
    const headings = (await screen.findAllByRole('heading', { level: 2 })).map((heading) => heading.textContent)
    expect(headings[0]).toBe('Pick 3 papers you like')
    expect(headings[1]).toMatch(/^Choose topics/)
    expect(screen.getByText(/3 papers give much better first recommendations than topics alone/)).toBeInTheDocument()
    expect(screen.getByText('0 of 3 picked: 3 more papers to go')).toBeInTheDocument()
  })

  it('suggests popular papers of a chosen topic and counts the picks', async () => {
    show()
    await userEvent.click(await screen.findByRole('button', { name: /Human-Computer Interaction/ }))
    expect(await screen.findByText('Popular in Human-Computer Interaction')).toBeInTheDocument()
    await userEvent.click(await screen.findByRole('button', { name: 'Pick Popular HCI paper' }))
    expect(screen.getByText('1 of 3 picked: 2 more papers to go')).toBeInTheDocument()
    expect(screen.getByRole('list', { name: 'Papers you picked' })).toHaveTextContent('Popular HCI paper')
    expect(searches.some((search) => search.includes('field=1709') && search.includes('sort=popular'))).toBe(true)
  })

  it('can limit the paper search to the chosen topics', async () => {
    show()
    await userEvent.click(await screen.findByRole('button', { name: /Artificial Intelligence/ }))
    await userEvent.click(screen.getByRole('checkbox', { name: 'Only in my chosen topics' }))
    await userEvent.type(screen.getByRole('searchbox', { name: 'Search papers' }), 'interaction')
    expect(await screen.findByRole('button', { name: 'Pick Searched paper about interaction' })).toBeInTheDocument()
    expect(searches.some((search) => search.includes('q=interaction') && search.includes('field=1702'))).toBe(true)
  })
})
