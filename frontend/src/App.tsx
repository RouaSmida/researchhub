import { lazy, useEffect } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MotionConfig } from 'framer-motion'
import { ChartNoAxesCombined } from 'lucide-react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router'
import { Toaster } from 'sonner'
import { shouldRetry } from '@/api/queries'
import { useSessionStatus } from '@/api/session'
import { NotebookBackground } from '@/components/layout/NotebookBackground'
import { OnboardingGate, ProtectedRoute, PublicOnlyRoute } from '@/components/layout/RouteGuards'
import { PageBoundary } from '@/components/PageBoundary'
import { FeedSkeleton } from '@/components/Skeletons'
import { TooltipProvider } from '@/components/ui/tooltip'
import { useTheme } from '@/lib/theme'
import { ComingNext } from '@/pages/ComingNext'

// Each page is its own file, downloaded when it is first opened: a visitor of the landing page does not
// pay for the XAI Lab. The skeletons fill the page while it arrives.
const AppShell = lazy(() => import('@/components/layout/AppShell').then((module) => ({ default: module.AppShell })))
const FeedPage = lazy(() => import('@/pages/FeedPage').then((module) => ({ default: module.FeedPage })))
const LandingPage = lazy(() => import('@/pages/LandingPage').then((module) => ({ default: module.LandingPage })))
const LibraryPage = lazy(() => import('@/pages/LibraryPage').then((module) => ({ default: module.LibraryPage })))
const LoginPage = lazy(() => import('@/pages/LoginPage').then((module) => ({ default: module.LoginPage })))
const NotFoundPage = lazy(() => import('@/pages/NotFoundPage').then((module) => ({ default: module.NotFoundPage })))
const OnboardingPage = lazy(() => import('@/pages/OnboardingPage').then((module) => ({ default: module.OnboardingPage })))
const PaperPage = lazy(() => import('@/pages/PaperPage').then((module) => ({ default: module.PaperPage })))
const ProfilePage = lazy(() => import('@/pages/ProfilePage').then((module) => ({ default: module.ProfilePage })))
const RegisterPage = lazy(() => import('@/pages/RegisterPage').then((module) => ({ default: module.RegisterPage })))
const SearchPage = lazy(() => import('@/pages/SearchPage').then((module) => ({ default: module.SearchPage })))
const XaiLabPage = lazy(() => import('@/pages/XaiLabPage').then((module) => ({ default: module.XaiLabPage })))

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: shouldRetry, staleTime: 60_000, refetchOnWindowFocus: false } },
})

export default function App() {
  const theme = useTheme()
  const session = useSessionStatus()
  useEffect(() => {
    if (session === 'signed-out') queryClient.clear() // the next user must never see this user's data
  }, [session])

  return (
    <QueryClientProvider client={queryClient}>
      <MotionConfig reducedMotion="user">
        <TooltipProvider delayDuration={150}>
          <BrowserRouter>
            <NotebookBackground />
            <PageBoundary fallback={<main className="mx-auto max-w-4xl p-8"><FeedSkeleton /></main>}>
              <Routes>
                <Route path="/" element={<LandingPage />} />
                <Route element={<PublicOnlyRoute />}>
                  <Route path="/login" element={<LoginPage />} />
                  <Route path="/register" element={<RegisterPage />} />
                </Route>
                <Route element={<ProtectedRoute />}>
                  <Route path="/onboarding" element={<OnboardingPage />} />
                  <Route element={<AppShell />}>
                    <Route path="/feed" element={<OnboardingGate><FeedPage /></OnboardingGate>} />
                    <Route path="/library" element={<LibraryPage />} />
                    <Route path="/profile" element={<ProfilePage />} />
                    <Route path="/papers/:id" element={<PaperPage />} />
                    <Route path="/search" element={<SearchPage />} />
                    <Route path="/xai" element={<XaiLabPage />} />
                    <Route path="/xai-lab" element={<Navigate to="/xai" replace />} />
                    <Route path="/insights" element={
                      <ComingNext icon={ChartNoAxesCombined} title="Insights">
                        The dataset, the topics, the research map and the offline results of each method.
                      </ComingNext>
                    } />
                  </Route>
                </Route>
                <Route path="*" element={<NotFoundPage />} />
              </Routes>
            </PageBoundary>
          </BrowserRouter>
        </TooltipProvider>
      </MotionConfig>
      <Toaster
        theme={theme}
        position="bottom-right"
        toastOptions={{ style: { background: 'var(--popover)', color: 'var(--popover-foreground)', borderColor: 'var(--border)', fontFamily: 'inherit', boxShadow: 'none' } }}
      />
    </QueryClientProvider>
  )
}
