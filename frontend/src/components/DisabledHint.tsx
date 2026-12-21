import type { ReactNode } from 'react'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'

export const AFTER_ENRICHMENT = 'Available after enrichment'

interface DisabledHintProps {
  /** Why the control is off; undefined = it works, and nothing is added. */
  reason?: string
  children: ReactNode
  className?: string
}

/**
 * Explains a disabled control in a tooltip. Browsers send no hover or focus events to disabled
 * elements, so the tooltip hangs on a focusable wrapper: it works with the mouse and the keyboard.
 */
export function DisabledHint({ reason, children, className }: DisabledHintProps) {
  if (!reason) return <>{children}</>
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span tabIndex={0} className={className ?? 'inline-flex cursor-not-allowed rounded-md'} aria-label={reason}>
          {children}
        </span>
      </TooltipTrigger>
      <TooltipContent>{reason}</TooltipContent>
    </Tooltip>
  )
}
