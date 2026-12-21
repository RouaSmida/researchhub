import { useState, type FormEvent } from 'react'
import { Bookmark, BookmarkCheck } from 'lucide-react'
import { useAddTag, useLibrary, usePaper, useSavePaper } from '@/api/queries'
import { PaperMeta } from '@/components/PaperMeta'
import { ErrorState } from '@/components/States'
import { TopicChip } from '@/components/TopicChip'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from '@/components/ui/sheet'
import { Skeleton } from '@/components/ui/skeleton'

function AddTagForm({ paperId }: { paperId: number }) {
  const [tag, setTag] = useState('')
  const addTag = useAddTag(paperId)
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (tag.trim()) addTag.mutate(tag, { onSuccess: () => setTag('') })
  }
  return (
    <form onSubmit={submit} className="flex gap-2">
      <Input aria-label="New tag" placeholder="Add a tag" maxLength={100} value={tag} onChange={(event) => setTag(event.target.value)} />
      <Button type="submit" variant="outline" disabled={!tag.trim() || addTag.isPending}>Add</Button>
    </form>
  )
}

/** Quick look at one paper (?paper=ID): abstract, tags, save. The full paper page is a later stage. */
export function PaperPanel({ paperId, onClose }: { paperId: number | null; onClose: () => void }) {
  const { data: paper, isError, error, refetch } = usePaper(paperId)
  const library = useLibrary()
  const save = useSavePaper()
  const saved = library.data?.papers.some((entry) => entry.paper.id === paperId) ?? paper?.in_library ?? false
  const tags = paper ? [...new Set([...paper.tags.map((entry) => String(entry.tag)), ...paper.dataset_tags])] : []

  return (
    <Sheet open={paperId !== null} onOpenChange={(open) => !open && onClose()}>
      <SheetContent className="w-full gap-0 overflow-y-auto shadow-none sm:max-w-xl">
        <SheetHeader className="gap-3 p-6 pr-12">
          <SheetTitle className="text-2xl leading-snug font-medium">{paper?.title ?? 'Paper'}</SheetTitle>
          <SheetDescription className="sr-only">Abstract, tags and actions</SheetDescription>
          {paper && <PaperMeta paper={paper} />}
        </SheetHeader>
        <div className="space-y-6 px-6 pb-8">
          {isError && <ErrorState title="This paper could not be loaded" error={error} onRetry={() => void refetch()} />}
          {!paper && !isError && (
            <div role="status" aria-label="Loading paper" className="space-y-3">
              {[0, 1, 2, 3, 4, 5].map((line) => <Skeleton key={line} className="h-4 w-full" />)}
            </div>
          )}
          {paper && (
            <>
              <div className="flex flex-wrap items-center gap-3">
                <Button variant={saved ? 'secondary' : 'default'} aria-pressed={saved} onClick={() => save.mutate({ paper, save: !saved })}>
                  {saved ? <BookmarkCheck aria-hidden /> : <Bookmark aria-hidden />}{saved ? 'Saved' : 'Save to library'}
                </Button>
                {paper.topic && <TopicChip name={paper.topic.name} parentName={paper.topic.parent_name} />}
              </div>
              <section>
                <h3 className="text-lg">Abstract</h3>
                <p className="mt-2 text-[15px] leading-7 whitespace-pre-line">{paper.abstract || 'No abstract in the dataset for this paper.'}</p>
              </section>
              <p className="text-sm text-muted-foreground">
                Saved by {paper.n_savers_train.toLocaleString('en')} CiteULike researchers
                {paper.cited_by != null && ` · cited by ${paper.cited_by.toLocaleString('en')}`}
              </p>
              <section className="space-y-3">
                <h3 className="text-lg">Tags</h3>
                {tags.length > 0
                  ? <p className="flex flex-wrap gap-x-3 gap-y-1 text-sm text-muted-foreground">{tags.slice(0, 20).map((tag) => <span key={tag}>#{tag}</span>)}</p>
                  : <p className="text-sm text-muted-foreground">No tags yet. Add the first one.</p>}
                <AddTagForm key={paper.id} paperId={paper.id} />
              </section>
            </>
          )}
        </div>
      </SheetContent>
    </Sheet>
  )
}
