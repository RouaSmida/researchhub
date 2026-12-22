import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import type { Recommendation } from '@/api/types'
import { PaperCard } from '@/components/PaperCard'
import { TooltipProvider } from '@/components/ui/tooltip'

const item: Recommendation = {
  rank: 1,
  paper: { id: 7, title: 'A paper about games', year: null, venue: null, authors: [], top_tags: ['design', 'games'], topic_inferred: false,
    topic: { id: 3, name: 'games, play', parent_id: 1, parent_name: 'design' } },
  final_score: 0.8,
  components: { tfidf: 0.2, specter2: 0.1, itemknn: 0, als: 0.5 },
  reason: '',
  explanations: [
    { rule_id: 'keywords', sentence: 'Shares the keyword game with 9 papers' },
    { rule_id: 'community', sentence: '6 researchers saved it' },
    { rule_id: 'citation', sentence: 'Linked by citation to a paper of yours' },
  ],
}

const show = (props: Partial<Parameters<typeof PaperCard>[0]> = {}) =>
  render(<TooltipProvider><PaperCard item={item} onSave={vi.fn()} onVote={vi.fn()} {...props} /></TooltipProvider>)

describe('PaperCard', () => {
  it('shows the first two rule sentences, then the rest on request', async () => {
    show()
    const reasons = screen.getByRole('list', { name: 'Why this paper' })
    expect(within(reasons).getAllByRole('listitem')).toHaveLength(2)
    expect(screen.queryByText(/Linked by citation/)).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: '+1 more' }))
    expect(screen.getByText(/Linked by citation/)).toBeInTheDocument()
  })

  it('puts the reason for the discovery mode first', () => {
    show({ item: { ...item, explanations: [...item.explanations, { rule_id: 'discovery', sentence: 'Outside your usual topics' }] } })
    expect(within(screen.getByRole('list', { name: 'Why this paper' })).getAllByRole('listitem')[0]).toHaveTextContent('Outside your usual topics')
  })

  it('draws one bar segment per method that contributed, sized by its part of the score', () => {
    show()
    const segments = [...screen.getByTestId('contribution-bar').children] as HTMLElement[]
    expect(segments.map((segment) => segment.dataset.part)).toEqual(['tfidf', 'specter2', 'als'])
    expect(segments.map((segment) => Math.round(parseFloat(segment.style.width)))).toEqual([20, 10, 50])
    expect(screen.getByRole('button', { name: 'Match score 0.80, made of TF-IDF 25%, SPECTER2 13%, ALS 63%' })).toBeInTheDocument()
  })

  it('leaves out missing metadata, and shows it when it exists', () => {
    const { container, unmount } = show()
    expect(container.textContent).not.toMatch(/null|undefined|·/)
    unmount()
    show({ item: { ...item, paper: { ...item.paper, authors: ['A', 'B', 'C', 'D'], year: 2008, venue: 'CHI' } } })
    expect(screen.getByText('A, B, C +1 · 2008 · CHI')).toBeInTheDocument()
  })

  it('reports save, vote and vote withdrawal', async () => {
    const onSave = vi.fn()
    const onVote = vi.fn()
    show({ onSave, onVote, item: { ...item, my_vote: 1 } })
    await userEvent.click(screen.getByRole('button', { name: 'Save' }))
    await userEvent.click(screen.getByRole('button', { name: 'Thumbs up' }))
    await userEvent.click(screen.getByRole('button', { name: 'Thumbs down' }))
    expect(onSave).toHaveBeenCalledWith(true)
    expect(onVote.mock.calls).toEqual([[null], [-1]])
  })
})
