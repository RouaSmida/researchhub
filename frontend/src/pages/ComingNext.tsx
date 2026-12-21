import type { ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'
import { Link } from 'react-router'
import { PageHeader } from '@/components/PageHeader'
import { EmptyState } from '@/components/States'
import { Button } from '@/components/ui/button'

/** Placeholder of a page that a later stage builds: says what will be here and what works today. */
export function ComingNext({ icon, title, children }: { icon: LucideIcon; title: string; children: ReactNode }) {
  return (
    <>
      <PageHeader title={title} />
      <EmptyState icon={icon} title="Coming next" action={<Button asChild variant="outline"><Link to="/feed">Go to your feed</Link></Button>}>
        {children}
      </EmptyState>
    </>
  )
}
