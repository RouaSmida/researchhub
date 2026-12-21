import { useEffect } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MotionConfig } from 'framer-motion'
import { ChartNoAxesCombined } from 'lucide-react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router'
import { Toaster } from 'sonner'
import { shouldRetry } from '@/api/queries'
import { useSessionStatus } from '@/api/session'
import { AppShell } from '@/components/layout/AppShell'
import { NotebookBackground } from '@/components/layout/NotebookBackground'
import { OnboardingGate, ProtectedRoute, PublicOnlyRoute } from '@/components/layout/RouteGuards'
import { TooltipProvider } from '@/components/ui/tooltip'
import { useTheme } from '@/lib/theme'
import { ComingNext } from '@/pages/ComingNext'
import { FeedPage } from '@/pages/FeedPage'
import { LandingPage } from '@/pages/LandingPage'
import { LibraryPage } from '@/pages/LibraryPage'
import { LoginPage } from '@/pages/LoginPage'
import { NotFoundPage } from '@/pages/NotFoundPage'
import { OnboardingPage } from '@/pages/OnboardingPage'
import { PaperPage } from '@/pages/PaperPage'
import { ProfilePage } from '@/pages/ProfilePage'
import { RegisterPage } from '@/pages/RegisterPage'
import { SearchPage } from '@/pages/SearchPage'
import { XaiLabPage } from '@/pages/XaiLabPage'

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
