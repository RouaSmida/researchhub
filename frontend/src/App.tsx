import { useEffect } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MotionConfig } from 'framer-motion'
import { ChartNoAxesCombined, FlaskConical, Search } from 'lucide-react'
import { BrowserRouter, Route, Routes } from 'react-router'
import { Toaster } from 'sonner'
import { shouldRetry } from '@/api/queries'
import { useSessionStatus } from '@/api/session'
import { AppShell } from '@/components/layout/AppShell'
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
import { ProfilePage } from '@/pages/ProfilePage'
import { RegisterPage } from '@/pages/RegisterPage'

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
                  <Route path="/search" element={
                    <ComingNext icon={Search} title="Search">
                      A full search page with filters and tags. Until then, press Ctrl+K anywhere to find a paper.
                    </ComingNext>
                  } />
                  <Route path="/xai-lab" element={
                    <ComingNext icon={FlaskConical} title="XAI Lab">
                      The four methods side by side, to see where they agree, where they differ and why. Until then,
                      switch the method on your feed and watch the list re-order.
                    </ComingNext>
                  } />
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
