import { useLayoutEffect, useRef } from 'react'

/**
 * Moves the "shared keywords" margin note down to the line of the first marked word of the abstract,
 * when the notes stand beside the text. The other notes speak about the whole paper, so they follow it.
 */
export function useNoteBesideText(explanation: unknown) {
  const notes = useRef<HTMLUListElement>(null)
  useLayoutEffect(() => {
    const text = document.querySelector<HTMLElement>('[data-annotated-text]')
    const note = notes.current?.querySelector<HTMLElement>('[data-rule=keywords]')
    if (!text || !note) return
    const align = () => {
      note.style.marginTop = ''
      const word = text.querySelector('mark')?.getBoundingClientRect()
      const box = note.getBoundingClientRect()
      const isBeside = box.left >= text.getBoundingClientRect().right
      if (word && isBeside && word.top > box.top) note.style.marginTop = `${word.top - box.top}px`
    }
    align()
    const observer = new ResizeObserver(align) // window size, fonts arriving
    observer.observe(text)
    return () => observer.disconnect()
  }, [explanation])
  return notes
}
