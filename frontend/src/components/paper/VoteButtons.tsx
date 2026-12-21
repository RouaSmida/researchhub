import { ThumbsDown, ThumbsUp } from 'lucide-react'
import { useVote } from '@/api/queries'
import type { Mode, Strategy } from '@/api/types'
import { Button } from '@/components/ui/button'

interface VoteButtonsProps {
  paperId: number
  vote: 1 | -1 | null | undefined
  strategy: Strategy
  mode: Mode
}

/** Thumbs up / down on the paper page. A second click on the same button withdraws the vote. */
export function VoteButtons({ paperId, vote, strategy, mode }: VoteButtonsProps) {
  const mutation = useVote()
  return (
    <>
      {[{ value: 1 as const, label: 'Thumbs up', icon: ThumbsUp }, { value: -1 as const, label: 'Thumbs down', icon: ThumbsDown }].map(({ value, label, icon: Icon }) => (
        <Button key={label} variant="outline" size="icon" aria-label={label} aria-pressed={vote === value}
          title={value === 1 ? 'Good recommendation' : 'Not for me: hide this paper'}
          className={vote === value ? 'border-primary bg-accent text-accent-foreground' : undefined}
          onClick={() => mutation.mutate({ paperId, vote: vote === value ? null : value, strategy, mode })}>
          <Icon aria-hidden fill={vote === value ? 'currentColor' : 'none'} />
        </Button>
      ))}
    </>
  )
}
