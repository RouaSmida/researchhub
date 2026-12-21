import { FileQuestion } from 'lucide-react'
import { Link } from 'react-router'
import { EmptyState } from '@/components/States'
import { Button } from '@/components/ui/button'

export function NotFoundPage() {
  return (
    <main className="mx-auto max-w-2xl px-4 py-24">
      <EmptyState icon={FileQuestion} title="This page does not exist" action={<Button asChild><Link to="/feed">Go to your feed</Link></Button>}>
        The link may be old or mistyped.
      </EmptyState>
    </main>
  )
}
