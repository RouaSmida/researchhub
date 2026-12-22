import { useState } from 'react'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { describe, expect, it, vi } from 'vitest'
import type { Comparison, Paper, PaperComparison } from '@/api/types'
import { TooltipProvider } from '@/components/ui/tooltip'
import { OverlapMatrix } from './OverlapMatrix'
import { MethodViews } from './PaperDrawer'
import { StrategyColumns } from './StrategyColumns'
import { UserPicker } from './UserPicker'

const paper = (id: number): Paper => ({ id, title: `Paper ${id}`, year: null, venue: null, topic: null, topic_inferred: false, authors: [], top_tags: [] })
const comparison: Comparison = {
  user_id: 503, library_size: 22, k: 10, note: null,
  lists: { 'TF-IDF': [paper(1), paper(2)], SPECTER2: [paper(3)], ItemKNN: [paper(4)], ALS: [paper(1), paper(5)], Hybrid: [paper(1), paper(5)] },
  overlap: [{ a: 'TF-IDF', b: 'ALS', jaccard: 0.333, shared: [1] }, { a: 'ALS', b: 'Hybrid', jaccard: 1, shared: [1, 5] }],
  paper_in_n_lists: { 1: 3, 2: 1, 3: 1, 4: 1, 5: 2 },
}

function Linked({ onOpen = vi.fn() }: { onOpen?: (id: number) => void }) {
  const [highlighted, setHighlighted] = useState<number[]>([])
  return (
    <>
      <StrategyColumns comparison={comparison} highlighted={highlighted} onHighlight={setHighlighted} onOpen={onOpen} />
      <OverlapMatrix comparison={comparison} onHighlight={setHighlighted} />
    </>
  )
}
const marked = () => [...document.querySelectorAll('[data-marked]')].map((element) => element.getAttribute('data-paper'))

describe('strategy columns', () => {
  it('marks a paper in every list that contains it', async () => {
    render(<Linked />)
    await userEvent.hover(within(screen.getByRole('list', { name: 'Top 10 of TF-IDF' })).getByRole('button', { name: /Paper 1/ }))
    expect(marked()).toEqual(['1', '1', '1'])
  })

  it('shows a count only on shared papers, and opens a paper', async () => {
    const onOpen = vi.fn()
    render(<Linked onOpen={onOpen} />)
    expect(screen.getAllByText('in 3 lists')).toHaveLength(3)
    const single = screen.getByRole('button', { name: /Paper 3/ })
    expect(single).not.toHaveTextContent('lists')
    await userEvent.click(single)
    expect(onOpen).toHaveBeenCalledWith(3)
  })

  it('marks the shared papers of a matrix cell', async () => {
    render(<Linked />)
    await userEvent.hover(screen.getByRole('button', { name: 'TF-IDF and ALS share 1 paper, Jaccard 0.33' }))
    expect(marked()).toEqual(['1', '1', '1'])
    await userEvent.unhover(screen.getByRole('button', { name: 'TF-IDF and ALS share 1 paper, Jaccard 0.33' }))
    expect(marked()).toEqual([])
  })
})

describe('MethodViews', () => {
  const keywords = { rule_id: 'keywords', sentence: 'Shares the keyword game', evidence: { keywords: ['game'] }, evidence_papers: [] }
  const view: PaperComparison = {
    paper: paper(1), user_id: 503, in_library: false, components: { tfidf: 0.2, specter2: 0, itemknn: 0, als: 0.5 },
    strategies: [
      { strategy: 'tfidf', rank: 1, rules: [keywords] }, { strategy: 'specter2', rank: 34, rules: [] },
      { strategy: 'itemknn', rank: null, rules: [] }, { strategy: 'als', rank: 2, rules: [] }, { strategy: 'hybrid', rank: 1, rules: [keywords] },
    ],
  }

  it('gives a rank and a reason for the methods that ranked the paper, and names the others', () => {
    render(<MemoryRouter><TooltipProvider><MethodViews comparison={view} /></TooltipProvider></MemoryRouter>)
    const methods = screen.getByRole('list', { name: 'Methods that ranked this paper' })
    expect(within(methods).getAllByRole('heading').map((heading) => heading.textContent)).toEqual(['TF-IDF', 'SPECTER2', 'ALS', 'Hybrid'])
    expect(screen.getByText(/outside its top 10/)).toBeInTheDocument()
    expect(screen.getByText('Not ranked by ItemKNN.')).toBeInTheDocument()
    expect(screen.getByRole('list', { name: 'Parts of the match score' })).toBeInTheDocument()
  })
})

describe('UserPicker', () => {
  it('opens a typed researcher and refuses a number outside the dataset', async () => {
    const onPick = vi.fn()
    render(<UserPicker userId={503} onPick={onPick} />)
    const input = screen.getByRole('textbox', { name: /Any researcher/ })
    await userEvent.type(input, '6000{Enter}')
    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(onPick).not.toHaveBeenCalled()
    await userEvent.clear(input)
    await userEvent.type(input, '42{Enter}')
    expect(onPick).toHaveBeenCalledWith(42)
  })
})
