import type { ReactNode } from 'react'
import { Link } from 'react-router'
import { Logo } from '@/components/layout/Logo'
import { ThemeToggle } from '@/components/layout/ThemeToggle'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

export function AuthLayout({ title, intro, children, footer }: { title: string; intro: string; children: ReactNode; footer: ReactNode }) {
  return (
    <div className="flex min-h-dvh flex-col">
      <header className="border-b bg-card">
        <div className="mx-auto flex h-16 w-full max-w-6xl items-center justify-between px-4 sm:px-8"><Link to="/"><Logo /></Link><ThemeToggle /></div>
      </header>
      <main className="mx-auto w-full max-w-lg flex-1 px-4 pt-8 pb-16 sm:pt-16">
        <div className="sheet p-6 sm:p-10">
        <h1 className="text-4xl">{title}</h1>
        <p className="mt-2 text-lg leading-6 text-ink-soft italic">{intro}</p>
        <div className="mt-8">{children}</div>
        <p className="mt-8 border-t pt-6 text-muted-foreground">{footer}</p>
        </div>
      </main>
    </div>
  )
}

interface FieldProps extends React.ComponentProps<'input'> {
  id: string
  label: string
  hint?: string
}

export function Field({ id, label, hint, ...input }: FieldProps) {
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{label}</Label>
      <Input id={id} name={id} className="h-10" aria-describedby={hint ? `${id}-hint` : undefined} {...input} />
      {hint && <p id={`${id}-hint`} className="text-xs text-muted-foreground">{hint}</p>}
    </div>
  )
}

export function FormError({ error }: { error: Error | null }) {
  if (!error) return null
  return <p role="alert" className="rounded-md border border-destructive px-3 py-2 text-sm text-destructive">{error.message}</p>
}
