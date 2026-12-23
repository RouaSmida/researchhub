import { ExternalLink, FileQuestion, MessagesSquare } from 'lucide-react'
import { Link, useParams, useSearchParams } from 'react-router'
import { ApiError } from '@/api/client'
import { useCitationLinks, useExplanation, usePaper, useSimilarPapers } from '@/api/queries'
import type { Mode, PaperDetail, Strategy } from '@/api/types'
import { AddTagForm } from '@/components/AddTagForm'
import { useAssistant } from '@/components/assistant/context'
import { Highlighted } from '@/components/Highlighted'
import { PaperList } from '@/components/paper/PaperList'
import { VoteButtons } from '@/components/paper/VoteButtons'
import { WhyPanel } from '@/components/paper/WhyPanel'
import { PaperMeta } from '@/components/PaperMeta'
import { SaveButton } from '@/components/SaveButton'
import { EmptyState, ErrorState } from '@/components/States'
import { TopicChip } from '@/components/TopicChip'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { citationIntro, directionNote } from '@/lib/citations'
import { readFeedParams } from '@/lib/feed-params'

const MAX_TAGS = 12

/** The keywords the explanation rules used as evidence, without repeats. */
function useEvidenceKeywords(paperId: number, strategy: Strategy, mode: Mode): string[] {
  const { data } = useExplanation(paperId, strategy, mode)
  return [...new Set((data?.rules ?? []).flatMap((rule) => (rule.evidence?.keywords as string[] | undefined) ?? []))]
}

/** Opens the Assistant with this paper as the subject of the questions. */
function AskAboutPaper({ paper }: { paper: PaperDetail }) {
  const assistant = useAssistant()
  return (
    <Button variant="outline" className="font-sans" onClick={() => assistant.open({ paper: { id: paper.id, title: paper.title } })}>
      <MessagesSquare aria-hidden className="text-annotation" /> Ask about this paper
    </Button>
  )
}

function Tags({ paper }: { paper: PaperDetail }) {
  const tags = [...new Set([...paper.tags.map((entry) => entry.tag), ...paper.dataset_tags])]
  return (
    <section className="space-y-3">
      <h2 className="section-label border-b pb-1.5 text-xl">Tags</h2>
      {tags.length > 0 ? (
        <p className="flex flex-wrap gap-x-3 gap-y-1">
          {tags.slice(0, MAX_TAGS).map((tag) => (
            <Link key={tag} to={`/search?${new URLSearchParams({ keyword: tag })}`} className="text-muted-foreground underline-offset-4 hover:text-primary hover:underline">#{tag}</Link>
          ))}
          {tags.length > MAX_TAGS && <span className="text-muted-foreground">and {tags.length - MAX_TAGS} more</span>}
        </p>
      ) : <p className="text-ink-soft italic">No tags yet. Add the first one.</p>}
      <AddTagForm paperId={paper.id} />
    </section>
  )
}

const BADGE = 'rounded-sm border px-1.5 py-0.5 text-xs font-medium'

/** Document type, venue type, where the topic comes from, and links to the paper outside ResearchHub. */
function MetadataBadges({ paper }: { paper: PaperDetail }) {
  return (
    <>
      {paper.doc_type && <span className={BADGE}>{paper.doc_type}</span>}
      {paper.venue_type && <span className={BADGE}>{paper.venue_type}</span>}
      {paper.topic_inferred && (
        <Tooltip>
          <TooltipTrigger asChild>
            <span tabIndex={0} className={`${BADGE} border-dashed`}>topic inferred</span>
          </TooltipTrigger>
          <TooltipContent>OpenAlex gives no topic for this paper: it takes the most common subfield of its 10 most similar papers.</TooltipContent>
        </Tooltip>
      )}
      {paper.doi && (
        <a href={paper.doi} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 underline-offset-4 hover:text-primary hover:underline">
          DOI <ExternalLink aria-hidden className="size-3.5" />
        </a>
      )}
      {paper.openalex_id && (
        <a href={`https://openalex.org/${paper.openalex_id}`} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 underline-offset-4 hover:text-primary hover:underline">
          OpenAlex <ExternalLink aria-hidden className="size-3.5" />
        </a>
      )}
    </>
  )
}

function PaperContent({ paper, strategy, mode }: { paper: PaperDetail; strategy: Strategy; mode: Mode }) {
  const keywords = useEvidenceKeywords(paper.id, strategy, mode)
  const similar = useSimilarPapers(paper.id)
  const citations = useCitationLinks(paper.id)
  const total = citations.data?.total ?? 0
  return (
    <>
      <article className="sheet px-5 py-6 sm:px-10 sm:py-9">
        <header className="mb-7 space-y-3 border-b pb-6">
          <h1 className="text-3xl leading-tight sm:text-[2.6rem]"><Highlighted text={paper.title} keywords={keywords} /></h1>
          <PaperMeta paper={paper} />
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2 text-muted-foreground">
            <MetadataBadges paper={paper} />
            {paper.topic && <TopicChip name={paper.topic.name} parentName={paper.topic.parent_name} />}
            {paper.domain && <span className="text-ink-soft italic">{paper.domain}</span>}
            <span className="text-ink-soft italic">Saved by {paper.n_savers_train.toLocaleString('en')} CiteULike researchers</span>
            {paper.cited_by != null && <span className="text-ink-soft italic">Cited {paper.cited_by.toLocaleString('en')} times (OpenAlex)</span>}
          </div>
          {paper.openalex_topic && <p className="text-ink-soft italic">OpenAlex topic: {paper.openalex_topic}</p>}
          <div className="flex items-center gap-2 pt-1">
            <SaveButton paper={paper} size="default" prominent />
            <VoteButtons paperId={paper.id} vote={paper.my_vote} strategy={strategy} mode={mode} />
            <AskAboutPaper paper={paper} />
          </div>
        </header>
        {/* The text on the left, the notes in its margin on the right; below 1024 px the notes come after the text. */}
        <div className="grid gap-10 lg:grid-cols-[minmax(0,1fr)_18.5rem]">
          <div className="min-w-0 space-y-10">
            <section>
              <h2 className="section-label border-b pb-1.5 text-xl">Abstract</h2>
              <p data-annotated-text className="mt-3 text-[1.2rem] leading-8 whitespace-pre-line">
                {paper.abstract ? <Highlighted text={paper.abstract} keywords={keywords} /> : 'No abstract in the dataset for this paper.'}
              </p>
              {keywords.length > 0 && <p className="mt-3 text-muted-foreground italic">Marked words are the ones behind the explanation.</p>}
            </section>
            <Tags paper={paper} />
          </div>
          <aside><WhyPanel paperId={paper.id} strategy={strategy} mode={mode} /></aside>
        </div>
      </article>
      <div className="mt-4 space-y-4">
        <PaperList title="Similar papers" intro="Closest in meaning, whoever reads them (SPECTER2 embeddings)."
          rows={similar.data?.similar.map((entry) => ({ paper: entry.paper, note: `similarity ${entry.similarity.toFixed(2)}` }))}
          empty="No similar paper found." error={similar.error} onRetry={() => void similar.refetch()} />
        <PaperList title="Citation links"
          intro={citationIntro(total, citations.data?.n_directed ?? 0, 5)}
          rows={citations.data?.links.map((link) => ({ paper: link.paper, note: directionNote(link.direction) }))}
          empty="The dataset has no citation link for this paper." error={citations.error} onRetry={() => void citations.refetch()} />
      </div>
    </>
  )
}

/** The "why" screen of one paper. ?strategy and ?mode say which recommendation is being explained. */
export function PaperPage() {
  const { id = '' } = useParams()
  const [search] = useSearchParams()
  const { strategy, mode } = readFeedParams(search)
  const paperId = /^\d{1,9}$/.test(id) ? Number(id) : null
  const { data: paper, isError, error, refetch } = usePaper(paperId)

  if (paperId === null || (error instanceof ApiError && error.status === 404)) {
    return (
      <EmptyState icon={FileQuestion} title="This paper does not exist" action={<Button asChild><Link to="/search">Search papers</Link></Button>}>
        The link may be old or mistyped.
      </EmptyState>
    )
  }
  if (isError) return <ErrorState title="This paper could not be loaded" error={error} onRetry={() => void refetch()} />
  if (!paper) {
    return (
      <div role="status" aria-label="Loading paper" className="sheet space-y-6 p-6 sm:p-10">
        <Skeleton className="h-12 w-4/5" /><Skeleton className="h-6 w-1/3" />
        <div className="grid gap-10 lg:grid-cols-[1fr_18.5rem]"><Skeleton className="h-72" /><Skeleton className="h-96" /></div>
      </div>
    )
  }
  return <PaperContent key={paper.id} paper={paper} strategy={strategy} mode={mode} />
}
