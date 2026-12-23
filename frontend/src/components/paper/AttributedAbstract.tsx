import { LoaderCircle } from 'lucide-react'
import { useId, useState } from 'react'
import { Link } from 'react-router'
import { useAttribution } from '@/api/queries'
import type { PaperDetail } from '@/api/types'
import { Highlighted } from '@/components/Highlighted'
import { Switch } from '@/components/ui/switch'
import { attributionParts, shadePercent } from '@/lib/attribution'

/** One attributed word: an ink-red wash whose strength follows the word's share of the match. */
function Shaded({ text, weight }: { text: string; weight: number }) {
  return (
    <span data-attribution-weight={weight}
      title={`${Math.round(weight * 100)}% of the strongest word's contribution`}
      className="rounded-[2px] px-[1px]"
      style={{ backgroundColor: `color-mix(in srgb, var(--annotation) ${shadePercent(weight)}%, transparent)` }}>
      {text}
    </span>
  )
}

/**
 * The abstract, with a toggle that replaces the yellow keyword marks by the words that drove the
 * SPECTER2 match (Integrated Gradients). The attribution is fetched only when the toggle is turned on,
 * so the page never waits for it.
 */
export function AttributedAbstract({ paper, keywords }: { paper: PaperDetail; keywords: string[] }) {
  const [on, setOn] = useState(false)
  const id = useId()
  const attribution = useAttribution(paper.id, on && !!paper.abstract)
  const data = on ? attribution.data : undefined
  const titleWords = data?.words.filter((word) => word.segment === 'title').map((word) => word.text) ?? []

  if (!paper.abstract) return <p className="mt-3 text-[1.2rem] leading-8">No abstract in the dataset for this paper.</p>

  return (
    <>
      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 font-sans text-sm">
        <Switch id={id} checked={on} onCheckedChange={setOn} />
        <label htmlFor={id} className="cursor-pointer">Words that drove the semantic match</label>
        {on && attribution.isFetching && (
          <span role="status" className="flex items-center gap-1.5 text-muted-foreground">
            <LoaderCircle aria-hidden className="size-4 animate-spin" /> Weighing each word (a few seconds the first time)…
          </span>
        )}
      </div>
      <p data-annotated-text className="mt-3 text-[1.2rem] leading-8 whitespace-pre-line">
        {data && data.words.length > 0
          ? attributionParts(paper.abstract, data.words, 'abstract').map((part, index) => part.weight == null
            ? part.text
            : <Shaded key={index} text={part.text} weight={part.weight} />)
          : <Highlighted text={paper.abstract} keywords={on ? [] : keywords} />}
      </p>
      {!on && keywords.length > 0 && <p className="mt-3 text-muted-foreground italic">Marked words are the ones behind the explanation.</p>}
      {on && attribution.isError && (
        <p role="alert" className="mt-3 text-destructive">
          The word attribution could not be computed. <button type="button" className="underline" onClick={() => void attribution.refetch()}>Try again</button>
        </p>
      )}
      {data && (
        <div className="mt-3 space-y-1 text-muted-foreground italic" data-testid="attribution-legend">
          {data.library_paper ? (
            <p>
              Darker red = the word raised the similarity ({data.similarity?.toFixed(2)}) to your library paper{' '}
              <Link className="underline decoration-annotation-rule" to={`/papers/${data.library_paper.id}`}>“{data.library_paper.title}”</Link>{' '}
              more (Integrated Gradients on SPECTER2).
            </p>
          ) : <p>{data.note}</p>}
          {titleWords.length > 0 && <p>Also from the title: {titleWords.join(', ')}.</p>}
          {data.library_paper && data.note && <p>{data.note}</p>}
        </div>
      )}
    </>
  )
}
