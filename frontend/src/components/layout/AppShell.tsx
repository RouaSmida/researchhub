import { useEffect, useRef, useState } from 'react'
import { LogOut, MessagesSquare, Search, UserRound } from 'lucide-react'
import { cn } from 'cn'
import { Link, NavLink, Outlet, useLocation, useNavigate, useNavigationType, useSearchParams } from 'react-router'
import { useMe } from '@/api/queries'
import { endSession } from '@/api/session'
import { AssistantProvider } from '@/components/assistant/AssistantProvider'
import { useAssistant } from '@/components/assistant/context'
import { CommandPalette } from '@/components/layout/CommandPalette'
import { Logo } from '@/components/layout/Logo'
import { PAGES } from '@/components/layout/navigation'
import { PaperPanel } from '@/components/layout/PaperPanel'
import { ThemeToggle } from '@/components/layout/ThemeToggle'
import { PageBoundary } from '@/components/PageBoundary'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'

/** Left navigation. Below 1024 px it shrinks to icons, which keep their names for screen readers. */
function Sidebar() {
  return (
    <aside className="sticky top-0 flex h-dvh w-16 shrink-0 flex-col border-r bg-card px-2 py-4 lg:w-60 lg:px-4">
      <Link to="/feed" className="mb-6 flex justify-center px-2 lg:justify-start"><Logo compact /></Link>
      <nav aria-label="Main" className="space-y-1">
        {PAGES.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to} to={to} title={label}
            className={({ isActive }) => cn(
              'flex h-10 items-center justify-center gap-3 rounded-md px-3 text-sm transition-colors lg:justify-start',
              isActive ? 'bg-accent font-medium text-accent-foreground' : 'text-muted-foreground hover:bg-muted hover:text-foreground',
            )}
          >
            <Icon aria-hidden className="size-[18px] shrink-0" strokeWidth={1.75} />
            <span className="sr-only lg:not-sr-only">{label}</span>
          </NavLink>
        ))}
      </nav>
    </aside>
  )
}

function UserMenu() {
  const { data: me } = useMe()
  const navigate = useNavigate()
  const name = me?.name || me?.email || 'Account'
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="outline" size="icon" className="rounded-full font-serif text-base" aria-label="Your account">
          {me ? name.charAt(0).toUpperCase() : ''}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-64">
        <DropdownMenuLabel className="font-normal">
          <span className="block truncate font-medium">{name}</span>
          {me?.name && <span className="block truncate text-xs text-muted-foreground">{me.email}</span>}
        </DropdownMenuLabel>
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={() => void navigate('/profile')}><UserRound aria-hidden /> Profile</DropdownMenuItem>
        <DropdownMenuItem onSelect={endSession}><LogOut aria-hidden /> Log out</DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** Opens the Assistant drawer; Ctrl+J does the same from any page. */
function AssistantButton() {
  const assistant = useAssistant()
  return (
    <Button variant="outline" className="gap-2 font-sans" onClick={() => assistant.open()} aria-keyshortcuts="Control+J">
      <MessagesSquare aria-hidden className="text-annotation" /> <span className="hidden md:inline">Assistant</span>
      <kbd className="hidden rounded-sm border px-1.5 py-0.5 font-sans text-xs text-muted-foreground lg:inline">Ctrl J</kbd>
    </Button>
  )
}

export function AppShell() {
  const [paletteOpen, setPaletteOpen] = useState(false)
  const [search, setSearch] = useSearchParams()
  const paperParam = search.get('paper')
  const paperId = paperParam && /^\d+$/.test(paperParam) ? Number(paperParam) : null

  const showPaper = (id: number | null) => setSearch((current) => {
    const next = new URLSearchParams(current)
    if (id === null) next.delete('paper')
    else next.set('paper', String(id))
    return next
  }, { preventScrollReset: true })

  // A new page starts at the top; "back" keeps the place the browser restores. A new query string
  // (mode, filter, open paper) is the same page, so the view must not jump.
  const { pathname } = useLocation()
  const navigationType = useNavigationType()
  const shownPath = useRef(pathname)
  useEffect(() => {
    if (shownPath.current === pathname) return
    shownPath.current = pathname
    if (navigationType !== 'POP') window.scrollTo(0, 0)
  }, [pathname, navigationType])

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault() // Ctrl+K focuses the address bar in some browsers
        setPaletteOpen((open) => !open)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  return (
    <AssistantProvider>
    <div className="flex min-h-dvh">
      <a href="#content" className="sr-only z-50 rounded-md bg-primary px-4 py-2 text-primary-foreground focus:not-sr-only focus:fixed focus:top-2 focus:left-2">Skip to content</a>
      <Sidebar />
      <div className="min-w-0 flex-1">
        <header className="sticky top-0 z-20 flex h-16 items-center gap-2 border-b bg-card px-4 sm:px-8">
          <button
            type="button" onClick={() => setPaletteOpen(true)}
            className="flex h-10 w-full min-w-0 max-w-md items-center gap-2 rounded-md border bg-card px-3 text-sm text-muted-foreground hover:border-input"
          >
            <Search aria-hidden className="size-4 shrink-0" /> <span className="min-w-0 truncate">Search papers or jump to…</span>
            <kbd className="ml-auto hidden rounded-sm border px-1.5 py-0.5 font-sans text-xs sm:inline">Ctrl K</kbd>
          </button>
          <div className="ml-auto flex items-center gap-1"><AssistantButton /><ThemeToggle /><UserMenu /></div>
        </header>
        <main id="content" tabIndex={-1} className={cn('mx-auto px-4 py-8 outline-none sm:px-8', pathname === '/xai' ? 'max-w-7xl' : 'max-w-5xl')}>
          <PageBoundary><Outlet context={{ openPaper: showPaper }} /></PageBoundary>
        </main>
      </div>
      <CommandPalette open={paletteOpen} onOpenChange={setPaletteOpen} />
      <PaperPanel paperId={paperId} onClose={() => showPaper(null)} />
    </div>
    </AssistantProvider>
  )
}
