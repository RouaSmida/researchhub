import { Bookmark, BookmarkCheck } from 'lucide-react'
import { useLibrary, useSavePaper } from '@/api/queries'
import type { Paper } from '@/api/types'
import { Button } from '@/components/ui/button'

interface SaveButtonProps {
  paper: Paper
  size?: 'sm' | 'default'
  /** The main action of its page (paper page, side panel). */
  prominent?: boolean
}

/** Save to / remove from the library; the state comes from the library itself, so it is the same on every page. */
export function SaveButton({ paper, size = 'sm', prominent = false }: SaveButtonProps) {
  const library = useLibrary()
  const save = useSavePaper()
  const saved = library.data?.papers.some((entry) => entry.paper.id === paper.id) ?? false
  return (
    <Button size={size} variant={saved ? 'secondary' : prominent ? 'default' : 'outline'} aria-pressed={saved} disabled={!library.data}
      title={saved ? 'Remove from your library' : undefined} onClick={() => save.mutate({ paper, save: !saved })}>
      {saved ? <BookmarkCheck aria-hidden /> : <Bookmark aria-hidden />}{saved ? 'Saved' : 'Save'}
    </Button>
  )
}
