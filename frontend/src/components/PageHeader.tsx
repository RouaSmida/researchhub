import type { ReactNode } from 'react'

interface PageHeaderProps {
  title: string
  children?: ReactNode
  action?: ReactNode
  /** More content on the same sheet, under a thin rule. */
  below?: ReactNode
}

/** The title block of a page, on its own sheet. */
export function PageHeader({ title, children, action, below }: PageHeaderProps) {
  return (
    <header className="sheet mb-4 px-5 py-5 sm:px-8 sm:py-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-3xl sm:text-4xl">{title}</h1>
        {children && <p className="mt-2 max-w-2xl text-lg leading-6 text-ink-soft italic">{children}</p>}
      </div>
      {action}
      </div>
      {below && <div className="mt-5 border-t pt-5">{below}</div>}
    </header>
  )
}
