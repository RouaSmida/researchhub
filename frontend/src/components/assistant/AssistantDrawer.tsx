import { Fragment, useEffect, useRef, type FormEvent, type KeyboardEvent } from 'react'
import { ArrowUp, FileText, Trash2, X } from 'lucide-react'
import { Link } from 'react-router'
import { useAskAssistant, useChatHistory, useClearChat, useInterestProfile } from '@/api/queries'
import type { ChatMessage, ToolStep } from '@/api/types'
import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from '@/components/ui/sheet'
import { citationNumbers, parseAnswer, shortAuthors, type Inline } from '@/lib/assistant-text'
import type { PaperContext } from './context'

interface DrawerProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  paper: PaperContext | null
  onClearPaper: () => void
  draft: string
  onDraftChange: (text: string) => void
}

const TOOL_VERBS: Record<string, string> = {
  search_papers: 'search',
  recommend: 'recommender',
  explain: 'explanation',
  get_profile: 'profile',
  get_trends: 'trends',
}

function suggestions(paper: PaperContext | null, keyword: string | undefined): string[] {
  if (paper) {
    return [
      'Summarise this paper',
      'Why was this paper recommended to me?',
      'Find related papers outside my usual topics',
      `What do other papers say about ${paper.title.split(/[:.?]/)[0].slice(0, 60).trim()}?`,
    ]
  }
  return [
    'What are my main research interests?',
    'Why was my top recommendation suggested to me?',
    'Find recent papers outside my usual topics',
    `Summarise what my library says about ${keyword ?? 'networks'}`,
  ]
}

/** The tool calls of a turn, in one discreet line: "searched the corpus: 8 papers · read the explanation of P12". */
function Steps({ steps }: { steps: ToolStep[] }) {
  if (steps.length === 0) return null
  return (
    <p className="mb-1.5 font-sans text-xs text-muted-foreground" data-testid="assistant-steps">
      {steps.map((step, index) => (
        <Fragment key={index}>
          {index > 0 && <span aria-hidden> · </span>}
          <span title={`${TOOL_VERBS[step.name] ?? step.name}, ${Math.round(step.milliseconds)} ms`}>
            {step.error ? `${step.name} failed` : step.summary}
          </span>
        </Fragment>
      ))}
    </p>
  )
}

function InlineText({ parts, titles }: { parts: Inline[]; titles: Map<number, string> }) {
  return parts.map((part, index) => part.kind === 'cite'
    ? (
      <sup key={index} className="ml-px font-sans text-[0.68em] font-medium">
        {parts[index - 1]?.kind === 'cite' && <span className="text-annotation">,</span>}
        <Link to={`/papers/${part.paperId}`} className="text-annotation no-underline hover:underline"
              aria-label={`Source ${part.n}: ${titles.get(part.paperId) ?? `paper ${part.paperId}`}`}>
          {part.n}
        </Link>
      </sup>
    )
    : part.strong ? <strong key={index} className="font-semibold">{part.text}</strong> : <Fragment key={index}>{part.text}</Fragment>)
}

function Answer({ message }: { message: ChatMessage }) {
  const ids = message.cited.map((paper) => paper.paper_id)
  const numbers = citationNumbers(message.content, ids)
  const titles = new Map(message.cited.map((paper) => [paper.paper_id, paper.title]))
  const blocks = parseAnswer(message.content, numbers)
  const sources = [...message.cited].sort((a, b) => (numbers.get(a.paper_id) ?? 0) - (numbers.get(b.paper_id) ?? 0))
  return (
    <article className="text-[1.08rem] leading-7" data-testid="assistant-answer">
      <Steps steps={message.steps} />
      {blocks.map((block, index) => block.kind === 'para'
        ? <p key={index} className="mb-2"><InlineText parts={block.inline} titles={titles} /></p>
        : (
          <ul key={index} className="mb-2 list-disc space-y-1 pl-5 marker:text-ink-soft">
            {block.items.map((item, itemIndex) => <li key={itemIndex}><InlineText parts={item} titles={titles} /></li>)}
          </ul>
        ))}
      {message.mode === 'extractive' && (
        <p className="font-sans text-xs text-muted-foreground">Quoted from the papers (extractive mode, no language model).</p>
      )}
      {sources.length > 0 && (
        <section className="mt-3 border-t pt-2" aria-label="Sources">
          <h4 className="section-label text-base">Sources</h4>
          <ol className="mt-1 space-y-1.5">
            {sources.map((paper) => (
              <li key={paper.paper_id} className="flex gap-2 text-[0.95rem] leading-5">
                <span className="w-4 shrink-0 text-right font-sans text-xs leading-5 text-annotation">{numbers.get(paper.paper_id)}</span>
                <span className="min-w-0">
                  <Link to={`/papers/${paper.paper_id}`} className="text-primary hover:underline">{paper.title}</Link>
                  <span className="block text-sm text-ink-soft">
                    {[paper.year, shortAuthors(paper.authors)].filter(Boolean).join(' · ')}
                  </span>
                </span>
              </li>
            ))}
          </ol>
        </section>
      )}
    </article>
  )
}

export function AssistantDrawer({ open, onOpenChange, paper, onClearPaper, draft, onDraftChange }: DrawerProps) {
  const history = useChatHistory(open)
  const ask = useAskAssistant()
  const clear = useClearChat()
  const profile = useInterestProfile()
  const bottom = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const messages = history.data ?? []

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: 'end' })
  }, [messages.length, ask.isPending, open])

  const send = (text: string) => {
    const message = text.trim()
    if (!message || ask.isPending) return
    ask.mutate({ message, paperId: paper?.id ?? null })
    onDraftChange('')
  }
  const onSubmit = (event: FormEvent) => {
    event.preventDefault()
    send(draft)
  }
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      send(draft)
    }
  }
  const keyword = profile.data?.keywords[0]?.keyword

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="flex w-full flex-col gap-0 sm:max-w-xl" onOpenAutoFocus={(event) => {
        event.preventDefault()
        input.current?.focus()
      }}>
        <SheetHeader className="gap-1 border-b px-6 pt-5 pb-3 pr-12">
          <div className="flex items-center gap-2">
            <SheetTitle className="text-2xl font-medium">Assistant</SheetTitle>
            {messages.length > 0 && (
              <Button variant="ghost" size="xs" className="ml-auto text-muted-foreground" disabled={clear.isPending}
                      onClick={() => clear.mutate()} aria-label="Delete this conversation">
                <Trash2 aria-hidden /> Delete history
              </Button>
            )}
          </div>
          <SheetDescription className="font-sans text-xs">
            Answers come only from papers in ResearchHub, each claim with its source.
          </SheetDescription>
        </SheetHeader>

        <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-6 py-4" aria-live="polite">
          {messages.length === 0 && !ask.isPending && (
            <p className="text-ink-soft italic">Ask about the papers, your recommendations or your interests.</p>
          )}
          {messages.map((message) => message.role === 'user'
            ? (
              <p key={message.id} className="ml-auto w-fit max-w-[85%] rounded-md bg-muted px-3 py-2 font-sans text-sm whitespace-pre-line">
                {message.content}
              </p>
            )
            : <Answer key={message.id} message={message} />)}
          {ask.isPending && (
            <p role="status" className="font-sans text-xs text-muted-foreground">
              Reading the papers<span className="animate-pulse">…</span>
            </p>
          )}
          <div ref={bottom} />
        </div>

        <div className="border-t px-6 pt-3 pb-4">
          {messages.length === 0 && (
            <div className="mb-3 flex flex-wrap gap-1.5" aria-label="Suggested questions">
              {suggestions(paper, keyword).map((question) => (
                <button key={question} type="button" onClick={() => send(question)} disabled={ask.isPending}
                        className="rounded-md border bg-card px-2.5 py-1 text-left font-sans text-xs text-foreground hover:border-input hover:bg-accent">
                  {question}
                </button>
              ))}
            </div>
          )}
          {paper && (
            <p className="mb-2 flex items-center gap-1.5 font-sans text-xs text-muted-foreground">
              <FileText aria-hidden className="size-3.5 shrink-0" />
              <span className="min-w-0 truncate">About: {paper.title}</span>
              <button type="button" onClick={onClearPaper} className="ml-1 rounded-sm p-0.5 hover:bg-muted" aria-label="Stop asking about this paper">
                <X aria-hidden className="size-3.5" />
              </button>
            </p>
          )}
          <form onSubmit={onSubmit} className="flex items-end gap-2">
            <label htmlFor="assistant-input" className="sr-only">Your question</label>
            <textarea
              id="assistant-input" ref={input} rows={2} maxLength={1000} value={draft}
              onChange={(event) => onDraftChange(event.target.value)} onKeyDown={onKeyDown}
              placeholder={paper ? 'Ask about this paper…' : 'Ask a research question…'}
              className="min-h-[2.75rem] flex-1 resize-none rounded-md border bg-card px-3 py-2 font-sans text-sm outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30"
            />
            <Button type="submit" size="icon" disabled={!draft.trim() || ask.isPending} aria-label="Send">
              <ArrowUp aria-hidden />
            </Button>
          </form>
        </div>
      </SheetContent>
    </Sheet>
  )
}
