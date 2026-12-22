import { ChevronLeft, ChevronRight, Search, SearchX } from 'lucide-react'
import { cn } from 'cn'
import { useSearchParams } from 'react-router'
import { useSearch } from '@/api/queries'
import { CompactPaperCard } from '@/components/CompactPaperCard'
import { PageHeader } from '@/components/PageHeader'
import { SaveButton } from '@/components/SaveButton'
import { SearchFilters, SettledInput } from '@/components/search/SearchFilters'
import { RowsSkeleton } from '@/components/Skeletons'
import { EmptyState, ErrorState } from '@/components/States'
import { Button } from '@/components/ui/button'
import { PAGE_SIZE, readSearchParams, writeSearchParams, type SearchParams } from '@/lib/search-params'

const NO_FILTERS: Partial<SearchParams> = {
  title: '', author: '', keywords: [], topic: undefined, yearFrom: undefined, yearTo: undefined, type: undefined, venueType: undefined, excludeRetracted: false,
}

function Pagination({ page, pages, onChange }: { page: number; pages: number; onChange: (page: number) => void }) {
  if (pages <= 1) return null
  return (
    <nav aria-label="Pages" className="sheet mx-auto mt-4 flex w-fit items-center justify-center gap-4 p-2">
      <Button variant="outline" size="sm" disabled={page <= 1} onClick={() => onChange(page - 1)}><ChevronLeft aria-hidden /> Previous</Button>
      <span className="text-sm text-muted-foreground tabular-nums">Page {page.toLocaleString('en')} of {pages.toLocaleString('en')}</span>
      <Button variant="outline" size="sm" disabled={page >= pages} onClick={() => onChange(page + 1)}>Next <ChevronRight aria-hidden /></Button>
    </nav>
  )
}

/** Search and browse all papers: full text plus filters, all kept in the URL. */
export function SearchPage() {
  const [search, setSearch] = useSearchParams()
  const params = readSearchParams(search)
  const { data, isError, error, refetch, isPlaceholderData } = useSearch(params)

  // Typing replaces the history entry (one step back, not one per pause); every other change adds one.
  const change = (part: Partial<SearchParams>, { typing = false } = {}) =>
    setSearch((current) => writeSearchParams({ ...readSearchParams(current), page: 1, ...part }), { replace: typing, preventScrollReset: true })
  const goToPage = (page: number) => {
    change({ page })
    window.scrollTo({ top: 0 })
  }

  const pages = Math.max(1, Math.ceil((data?.total ?? 0) / PAGE_SIZE))
  const filtered = Boolean(params.title || params.author || params.keywords.length || params.topic || params.yearFrom || params.yearTo || params.type || params.venueType || params.excludeRetracted)
  const heading = !data ? 'Searching…'
    : `${data.total.toLocaleString('en')} ${data.total === 1 ? 'paper' : 'papers'}${params.q ? ', best match first' : ''}`

  return (
    <>
      <PageHeader title="Search" />
      <div className="relative mb-3">
        <Search aria-hidden className="pointer-events-none absolute top-1/2 left-4 size-5 -translate-y-1/2 text-muted-foreground" />
        <SettledInput type="search" aria-label="Search titles and abstracts" placeholder="Search titles and abstracts" autoFocus
          value={params.q} onSettle={(q) => change({ q }, { typing: true })} className="h-12 bg-card pl-12 text-base md:text-base" />
      </div>
      <SearchFilters params={params} onChange={change} />
      <div className="sheet mt-4 mb-2 flex min-h-13 items-center justify-between gap-4 px-5 py-2 sm:px-6">
        <h2 role="status" className="section-label text-lg">{isError ? 'No results' : heading}</h2>
        {filtered && <Button variant="ghost" size="sm" onClick={() => change(NO_FILTERS)}>Clear filters</Button>}
      </div>
      {isError ? <ErrorState title="Search did not work" error={error} onRetry={() => void refetch()} />
        : !data ? <RowsSkeleton />
          : data.results.length === 0 ? (
            <EmptyState icon={SearchX} title={data.total > 0 ? 'This page is past the last result' : 'No paper matches'}
              action={data.total > 0 ? <Button onClick={() => goToPage(1)}>Go to the first page</Button>
                : filtered ? <Button onClick={() => change(NO_FILTERS)}>Clear filters</Button>
                  : <Button onClick={() => change({ q: '' })}>Browse all papers</Button>}>
              {data.total > 0 ? 'There are fewer pages than the link asks for.' : 'Try fewer or more general words.'}
            </EmptyState>
          ) : (
            <>
              <ul className={cn('divide-y sheet transition-opacity', isPlaceholderData && 'opacity-60')} aria-busy={isPlaceholderData} aria-label="Search results">
                {data.results.map((paper) => <li key={paper.id}><CompactPaperCard paper={paper} action={<SaveButton paper={paper} />} /></li>)}
              </ul>
              <Pagination page={params.page} pages={pages} onChange={goToPage} />
            </>
          )}
    </>
  )
}
