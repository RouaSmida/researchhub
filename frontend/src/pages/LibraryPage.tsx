import { useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { BookOpen, Trash2 } from 'lucide-react'
import { Link } from 'react-router'
import { useLibrary, useSavePaper } from '@/api/queries'
import { PageHeader } from '@/components/PageHeader'
import { PaperMeta } from '@/components/PaperMeta'
import { RowsSkeleton } from '@/components/Skeletons'
import { EmptyState, ErrorState } from '@/components/States'
import { TopicChip } from '@/components/TopicChip'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useOpenPaper } from '@/hooks/use-open-paper'

/** The saved papers: what every personal recommendation is computed from. */
export function LibraryPage() {
  const { data: library, isError, error, refetch } = useLibrary()
  const save = useSavePaper()
  const openPaper = useOpenPaper()
  const [text, setText] = useState('')
  const wanted = text.trim().toLowerCase()
  const entries = [...(library?.papers ?? [])]
    .sort((a, b) => Number(b.source === 'portal') - Number(a.source === 'portal')) // papers saved here come first
    .filter(({ paper }) => `${paper.title} ${paper.topic?.name ?? ''} ${paper.top_tags.join(' ')}`.toLowerCase().includes(wanted))

  return (
    <>
      <PageHeader title="Your library" action={library && library.size > 0 && (
        <Input type="search" aria-label="Filter your library" placeholder="Filter by title, topic or tag" value={text} onChange={(event) => setText(event.target.value)} className="h-10 w-72 bg-card" />
      )}>
        {library ? `${library.size.toLocaleString('en')} saved ${library.size === 1 ? 'paper' : 'papers'}. Your recommendations start from these.` : 'The papers your recommendations start from.'}
      </PageHeader>
      {isError ? <ErrorState title="Your library could not be loaded" error={error} onRetry={() => void refetch()} />
        : !library ? <RowsSkeleton />
          : library.size === 0 ? (
            <EmptyState icon={BookOpen} title="No papers yet" action={<><Button asChild><Link to="/feed">Go to your feed</Link></Button><Button asChild variant="outline"><Link to="/onboarding">Choose topics</Link></Button></>}>
              Save papers from your feed, or press Ctrl+K to search for one you already know.
            </EmptyState>
          ) : entries.length === 0 ? <p role="status" className="py-8 text-muted-foreground">No saved paper matches “{text}”.</p> : (
            <ul className="divide-y rounded-lg border bg-card">
              <AnimatePresence initial={false}>
                {entries.map(({ paper, source }) => (
                  <motion.li key={paper.id} exit={{ opacity: 0, height: 0 }} className="flex items-start gap-4 overflow-hidden p-4 sm:px-6">
                    <div className="min-w-0 flex-1 space-y-2">
                      <h2 className="text-lg leading-snug">
                        <button type="button" onClick={() => openPaper(paper.id)} className="text-left decoration-primary decoration-1 underline-offset-4 hover:underline">{paper.title}</button>
                      </h2>
                      <PaperMeta paper={paper} />
                      <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
                        {paper.topic && <TopicChip name={paper.topic.name} parentName={paper.topic.parent_name} />}
                        <span>{source === 'portal' ? 'Saved here' : 'From CiteULike'}</span>
                      </div>
                    </div>
                    <Button variant="ghost" size="icon-sm" aria-label={`Remove ${paper.title}`} title="Remove from library" onClick={() => save.mutate({ paper, save: false })}><Trash2 aria-hidden /></Button>
                  </motion.li>
                ))}
              </AnimatePresence>
            </ul>
          )}
    </>
  )
}
