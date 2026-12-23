import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { AssistantDrawer } from './AssistantDrawer'
import { AssistantContext, type AssistantControls, type PaperContext } from './context'

/** Holds the drawer state for the whole signed-in app and listens for Ctrl+J (Cmd+J on a Mac). */
export function AssistantProvider({ children }: { children: ReactNode }) {
  const [isOpen, setOpen] = useState(false)
  const [paper, setPaper] = useState<PaperContext | null>(null)
  const [draft, setDraft] = useState('')

  const open = useCallback<AssistantControls['open']>((options) => {
    if (options?.paper) setPaper(options.paper)
    if (options?.question !== undefined) setDraft(options.question)
    setOpen(true)
  }, [])
  const toggle = useCallback(() => setOpen((value) => !value), [])

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'j') {
        event.preventDefault() // Ctrl+J opens the downloads list in some browsers
        toggle()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [toggle])

  const controls = useMemo(() => ({ open, toggle }), [open, toggle])
  return (
    <AssistantContext.Provider value={controls}>
      {children}
      <AssistantDrawer
        open={isOpen} onOpenChange={setOpen} paper={paper} onClearPaper={() => setPaper(null)}
        draft={draft} onDraftChange={setDraft}
      />
    </AssistantContext.Provider>
  )
}
