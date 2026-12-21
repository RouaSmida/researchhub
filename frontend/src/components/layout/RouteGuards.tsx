import type { ReactNode } from 'react'
import { Navigate, Outlet, useLocation } from 'react-router'
import { useInterests, useLibrary, useMe } from '@/api/queries'
import { restoreSession, useSessionStatus } from '@/api/session'
import { FeedSkeleton } from '@/components/Skeletons'
import { ErrorState } from '@/components/States'
import { hasSkippedOnboarding } from '@/lib/onboarding'

/** Pages that need a login. After signing in, the user returns to the page they asked for. */
export function ProtectedRoute() {
  const status = useSessionStatus()
  const location = useLocation()
  if (status === 'signed-in') return <Outlet />
  if (status === 'signed-out') return <Navigate to="/login" replace state={{ from: location.pathname + location.search }} />
  return (
    <main className="mx-auto max-w-4xl p-8">
      {status === 'unreachable'
        ? <ErrorState title="ResearchHub is not answering" error={new Error('You are still signed in. Check that the backend is running.')} onRetry={restoreSession} />
        : <FeedSkeleton />}
    </main>
  )
}

/** Login and register: a signed-in user goes straight to the app. */
export function PublicOnlyRoute() {
  const status = useSessionStatus()
  const from = (useLocation().state as { from?: string } | null)?.from
  if (status === 'signed-in') return <Navigate to={from ?? '/feed'} replace />
  return <Outlet />
}

/** Cold start: with no saved paper, no topic and no description, the feed has nothing to work from. */
export function OnboardingGate({ children }: { children: ReactNode }) {
  const me = useMe()
  const library = useLibrary()
  const interests = useInterests()
  const failed = [me, library, interests].find((query) => query.isError)
  if (failed) {
    return <ErrorState title="Your feed could not be loaded" error={failed.error}
      onRetry={() => [me, library, interests].forEach((query) => query.isError && void query.refetch())} />
  }
  if (!me.data || !library.data || !interests.data) return <FeedSkeleton />
  const isBlank = library.data.size === 0 && interests.data.length === 0 && !me.data.research_statement
  if (isBlank && !hasSkippedOnboarding(me.data.id)) return <Navigate to="/onboarding" replace />
  return <>{children}</>
}
