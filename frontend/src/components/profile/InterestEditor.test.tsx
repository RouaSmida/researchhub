import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { InterestEditor } from './InterestEditor'

const topic = (node_id: number, topic_id: number, name: string) => ({ node_id, topic_id, name, level: 'subfield', n_papers: 10 })
const TAXONOMY = { source: 'kmeans', fields: [{ node_id: 1, name: 'design', level: 'field', n_papers: 30,
  children: [topic(11, 38, 'games, play'), topic(12, 40, 'hci, user'), topic(13, 41, 'graphs, charts')] }] }

/** A fake API that remembers the interests, like the real one. */
let weights: Map<number, number>
const writes: string[] = []

beforeEach(() => {
  weights = new Map([[12, 2]])
  writes.length = 0
  vi.stubGlobal('fetch', async (request: Request) => {
    const path = new URL(request.url).pathname
    const nodeId = Number(path.split('/').pop())
    if (request.method !== 'GET') writes.push(`${request.method} ${nodeId}`)
    if (request.method === 'PUT') weights.set(nodeId, (await request.json()).weight)
    if (request.method === 'DELETE') weights.delete(nodeId)
    const names = new Map(TAXONOMY.fields[0].children.map((child) => [child.node_id, child.name]))
    const interests = [...weights].map(([node_id, weight]) => ({
      node_id, weight, name: names.get(node_id), level: 'subfield', status: weight > 0 ? 'boosted' : 'muted' }))
    return new Response(JSON.stringify(path.endsWith('/taxonomy') ? TAXONOMY : interests), { headers: { 'Content-Type': 'application/json' } })
  })
})
afterEach(() => vi.unstubAllGlobals())

async function show() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  client.setQueryData(['recommendations', {}], { items: [] })
  render(<QueryClientProvider client={client}><InterestEditor libraryTopics={[{ topic_id: 38, name: 'games, play' }]} /></QueryClientProvider>)
  await screen.findByRole('list', { name: 'Your topics' })
  return client
}
const chip = (name: string) => screen.getByText(name).closest('li')!

describe('InterestEditor', () => {
  it('shows library topics as normal and chosen topics with their state', async () => {
    await show()
    expect(chip('games, play')).toHaveAttribute('data-state', 'normal')
    expect(chip('hci, user')).toHaveAttribute('data-state', 'boosted')
    expect(screen.queryByText('graphs, charts')).not.toBeInTheDocument()
  })

  it('mutes a topic, unmutes it, and marks the feed as out of date', async () => {
    const client = await show()
    await userEvent.click(screen.getByRole('button', { name: 'Mute games, play' }))
    expect(await within(chip('games, play')).findByText('muted')).toBeInTheDocument()
    expect(weights.get(11)).toBe(-1)
    expect(client.getQueryState(['recommendations', {}])?.isInvalidated).toBe(true)

    await userEvent.click(screen.getByRole('button', { name: 'Mute games, play' }))
    await vi.waitFor(() => expect(chip('games, play')).toHaveAttribute('data-state', 'normal'))
    expect(writes).toEqual(['PUT 11', 'DELETE 11'])
  })

  it('switches directly from boosted to muted', async () => {
    await show()
    await userEvent.click(screen.getByRole('button', { name: 'Mute hci, user' }))
    await vi.waitFor(() => expect(chip('hci, user')).toHaveAttribute('data-state', 'muted'))
    expect(weights.get(12)).toBe(-1)
  })

  it('adds a topic that is not in the library', async () => {
    Element.prototype.scrollIntoView ??= () => {}
    await show()
    await userEvent.click(screen.getByRole('button', { name: 'Add a topic' }))
    await userEvent.type(screen.getByPlaceholderText('Search topics'), 'graph')
    await userEvent.click(await screen.findByText('graphs, charts'))
    await vi.waitFor(() => expect(chip('graphs, charts')).toHaveAttribute('data-state', 'boosted'))
  })
})
