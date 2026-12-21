/** What the user sees while the code of a page is downloading, or when that download fails. */
import { Component, Suspense, type ReactNode } from 'react'
import { useLocation } from 'react-router'
import { FeedSkeleton } from '@/components/Skeletons'
import { ErrorState } from '@/components/States'

interface CatchProps {
  /** The current address: moving to another page clears the error. */
  path: string
  children: ReactNode
}

/** React can only catch an error of its children in a class component. */
class CatchPageError extends Component<CatchProps, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidUpdate(previous: CatchProps) {
    if (this.state.failed && previous.path !== this.props.path) this.setState({ failed: false })
  }

  render() {
    if (!this.state.failed) return this.props.children
    // Typical cause: a new version was deployed, so the file names this tab knows are gone. A reload fixes that.
    return (
      <ErrorState
        title="This page could not be opened"
        error={new Error('Check your connection, then load the page again.')}
        onRetry={() => window.location.reload()}
      />
    )
  }
}

export function PageBoundary({ children, fallback = <FeedSkeleton /> }: { children: ReactNode; fallback?: ReactNode }) {
  const { pathname } = useLocation()
  return <CatchPageError path={pathname}><Suspense fallback={fallback}>{children}</Suspense></CatchPageError>
}
