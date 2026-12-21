import type { ReactNode } from 'react'

export function PageHeader({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-3xl sm:text-4xl">{title}</h1>
        {children && <p className="mt-2 max-w-2xl text-muted-foreground">{children}</p>}
      </div>
      {action}
    </header>
  )
}
