import { ChartNoAxesCombined, FlaskConical, Library, Newspaper, Search, UserRound, type LucideIcon } from 'lucide-react'

export const PAGES: { to: string; label: string; icon: LucideIcon; soon?: boolean }[] = [
  { to: '/feed', label: 'Feed', icon: Newspaper },
  { to: '/search', label: 'Search', icon: Search, soon: true },
  { to: '/library', label: 'Library', icon: Library },
  { to: '/profile', label: 'Profile', icon: UserRound },
  { to: '/xai-lab', label: 'XAI Lab', icon: FlaskConical, soon: true },
  { to: '/insights', label: 'Insights', icon: ChartNoAxesCombined, soon: true },
]
