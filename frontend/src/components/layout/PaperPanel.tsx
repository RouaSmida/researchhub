import { ArrowRight } from 'lucide-react'
import { Link, useLocation, useSearchParams } from 'react-router'
import { usePaper } from '@/api/queries'
import { PaperMeta } from '@/components/PaperMeta'
import { SaveButton } from '@/components/SaveButton'
import { ErrorState } from '@/components/States'
import { TopicChip } from '@/components/TopicChip'
import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from '@/components/ui/sheet'
import { Skeleton } from '@/components/ui/skeleton'
import { paperPagePath } from '@/lib/paper-link'

/** Quick look at one paper (?paper=ID) without leaving the list. The paper page has the full explanation. */
export function PaperPanel({ paperId, onClose }: { paperId: number | null; onClose: () => void }) {
  const { data: paper, isError, error, refetch } = usePaper(paperId)
  const [search] = useSearchParams()
  const onFeed = useLocation().pathname === '/feed'

  return (
    <Sheet open={paperId !== null} onOpenChange={(open) => !open && onClose()}>
      <SheetContent className="w-full gap-0 overflow-y-auto sm:max-w-xl">
        <SheetHeader className="gap-3 p-6 pr-12">
          <SheetTitle className="text-2xl leading-snug font-medium">{paper?.title ?? 'Paper'}</SheetTitle>
          <SheetDescription className="sr-only">Abstract and actions</SheetDescription>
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
              <div className="flex flex-wrap items-center gap-2">
                <Button asChild>
                  <Link to={paperPagePath(paper.id, onFeed ? search : undefined)}>See why, and similar papers <ArrowRight aria-hidden /></Link>
                </Button>
                <SaveButton paper={paper} size="default" />
              </div>
              {paper.topic && <TopicChip name={paper.topic.name} parentName={paper.topic.parent_name} />}
              <section>
                <h3 className="section-label border-b pb-1 text-lg">Abstract</h3>
                <p className="mt-2 text-lg leading-7 whitespace-pre-line">{paper.abstract || 'No abstract in the dataset for this paper.'}</p>
              </section>
            </>
          )}
        </div>
      </SheetContent>
    </Sheet>
  )
}
