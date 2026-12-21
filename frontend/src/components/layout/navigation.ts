import { ChartNoAxesCombined, FlaskConical, Library, Newspaper, Search, UserRound, type LucideIcon } from 'lucide-react'

export const PAGES: { to: string; label: string; icon: LucideIcon; soon?: boolean }[] = [
  { to: '/feed', label: 'Feed', icon: Newspaper },
  { to: '/search', label: 'Search', icon: Search },
  { to: '/library', label: 'Library', icon: Library },
  { to: '/profile', label: 'Profile', icon: UserRound },
  { to: '/xai', label: 'XAI Lab', icon: FlaskConical },
  { to: '/insights', label: 'Insights', icon: ChartNoAxesCombined, soon: true },
]
