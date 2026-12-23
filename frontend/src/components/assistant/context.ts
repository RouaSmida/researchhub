/** Opening the Assistant from anywhere: the top bar, Ctrl+J, or "Ask about this paper". */
import { createContext, useContext } from 'react'

export interface PaperContext {
  id: number
  title: string
}

export interface AssistantControls {
  open: (options?: { paper?: PaperContext; question?: string }) => void
  toggle: () => void
}

export const AssistantContext = createContext<AssistantControls | null>(null)

export function useAssistant(): AssistantControls {
  const controls = useContext(AssistantContext)
  if (!controls) throw new Error('useAssistant must be used inside <AssistantProvider>')
  return controls
}
