import { useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { BookOpen, Trash2 } from 'lucide-react'
import { Link } from 'react-router'
import { useContributions, useLibrary, useSavePaper } from '@/api/queries'
import { CompactPaperCard } from '@/components/CompactPaperCard'
import { AFTER_ENRICHMENT } from '@/components/DisabledHint'
import { PageHeader } from '@/components/PageHeader'
import { RowsSkeleton } from '@/components/Skeletons'
import { EmptyState, ErrorState } from '@/components/States'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { sortLibrary, type LibraryEntry, type LibrarySort } from '@/lib/sort-library'

const SORTS: { value: LibrarySort; label: string }[] = [
  { value: 'recent', label: 'Recently saved' },
  { value: 'title', label: 'Title' },
  { value: 'topic', label: 'Topic' },
  { value: 'year', label: 'Newest publication' },
]

/** What this user added to the living dataset, apart from the frozen CiteULike-a data. */
function Contributions() {
  const { data, isError, refetch } = useContributions()
  if (isError) return <p className="sheet mb-4 px-6 py-4 text-muted-foreground">Your contributions could not be counted. <button type="button" className="font-medium text-primary hover:underline" onClick={() => void refetch()}>Try again</button></p>
  const counts = [['Saved papers', data?.saves], ['Votes', data?.votes], ['Added tags', data?.tags], ['Rated explanations', data?.ratings]] as const
  return (
    <section aria-labelledby="contributions" className="sheet mb-4 p-4 sm:px-6 sm:py-5">
      <h2 id="contributions" className="section-label border-b pb-1.5 text-lg">Your contributions to the dataset</h2>
      <dl className="mt-3 grid grid-cols-2 gap-4 sm:grid-cols-4">
        {counts.map(([label, value]) => (
          <div key={label} className="flex flex-col-reverse">
            <dt className="text-sm text-muted-foreground">{label}</dt>
            <dd className="font-sans text-2xl font-medium tabular-nums">{value === undefined ? <Skeleton className="h-9 w-12" /> : value.toLocaleString('en')}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

const savedNote = ({ source, saved_at }: LibraryEntry) => source === 'dataset' ? 'From CiteULike'
  : saved_at ? `Saved ${new Date(saved_at).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })}` : 'Saved here'

/** The saved papers: what every personal recommendation is computed from. */
export function LibraryPage() {
  const { data: library, isError, error, refetch } = useLibrary()
  const save = useSavePaper()
  const [text, setText] = useState('')
  const [sort, setSort] = useState<LibrarySort>('recent')
  const hasYears = library?.papers.some((entry) => entry.paper.year) ?? false
  const wanted = text.trim().toLowerCase()
  const entries = sortLibrary(library?.papers ?? [], sort).filter(({ paper }) =>
    `${paper.title} ${paper.authors.join(' ')} ${paper.topic?.name ?? ''} ${paper.top_tags.join(' ')}`.toLowerCase().includes(wanted))

  return (
    <>
      <PageHeader title="Your library">
        {library ? `${library.size.toLocaleString('en')} saved ${library.size === 1 ? 'paper' : 'papers'}. Your recommendations start from these.` : 'The papers your recommendations start from.'}
      </PageHeader>
      <Contributions />
      {library && library.size > 0 && (
        <div className="mb-4 flex flex-wrap gap-3">
          <Input type="search" aria-label="Filter your library" placeholder="Filter by title, topic or tag" value={text} onChange={(event) => setText(event.target.value)} className="h-9 max-w-sm flex-1 bg-card" />
          <Select value={sort} onValueChange={(value) => setSort(value as LibrarySort)}>
            <SelectTrigger aria-label="Sort by" className="ml-auto w-52 bg-card"><SelectValue /></SelectTrigger>
            <SelectContent>
              {SORTS.map(({ value, label }) => (
                <SelectItem key={value} value={value} disabled={value === 'year' && !hasYears} title={value === 'year' && !hasYears ? AFTER_ENRICHMENT : undefined}>{label}</SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      )}
      {isError ? <ErrorState title="Your library could not be loaded" error={error} onRetry={() => void refetch()} />
        : !library ? <RowsSkeleton />
          : library.size === 0 ? (
            <EmptyState icon={BookOpen} title="No papers yet" action={<><Button asChild><Link to="/feed">Go to your feed</Link></Button><Button asChild variant="outline"><Link to="/search">Search papers</Link></Button></>}>
              Save papers from your feed, or search for one you already know.
            </EmptyState>
          ) : entries.length === 0 ? <p role="status" className="sheet px-6 py-8 text-ink-soft">No saved paper matches “{text}”.</p> : (
            <ul className="divide-y sheet">
              <AnimatePresence initial={false}>
                {entries.map((entry) => (
                  <motion.li key={entry.paper.id} layout="position" exit={{ opacity: 0, height: 0 }} className="overflow-hidden">
                    <CompactPaperCard paper={entry.paper} note={<span>{savedNote(entry)}</span>} action={
                      <Button variant="ghost" size="icon-sm" aria-label={`Remove ${entry.paper.title}`} title="Remove from library" onClick={() => save.mutate({ paper: entry.paper, save: false })}><Trash2 aria-hidden /></Button>
                    } />
                  </motion.li>
                ))}
              </AnimatePresence>
            </ul>
          )}
    </>
  )
}
