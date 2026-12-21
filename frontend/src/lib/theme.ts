/** Light / dark / system theme. index.html applies the stored choice before the first paint. */
import { useSyncExternalStore } from 'react'

export type Theme = 'light' | 'dark' | 'system'
const THEME_KEY = 'researchhub.theme'

const listeners = new Set<() => void>()
const notify = () => listeners.forEach((listener) => listener())
const systemPrefersDark = () => window.matchMedia('(prefers-color-scheme: dark)').matches

function readTheme(): Theme {
  const stored = localStorage.getItem(THEME_KEY)
  return stored === 'light' || stored === 'dark' ? stored : 'system'
}

function applyTheme() {
  const theme = readTheme()
  document.documentElement.classList.toggle('dark', theme === 'dark' || (theme === 'system' && systemPrefersDark()))
}

export function setTheme(theme: Theme) {
  localStorage.setItem(THEME_KEY, theme)
  applyTheme()
  notify()
}

function subscribe(listener: () => void) {
  const media = window.matchMedia('(prefers-color-scheme: dark)')
  const onSystemChange = () => {
    applyTheme()
    listener()
  }
  listeners.add(listener)
  media.addEventListener('change', onSystemChange)
  return () => {
    listeners.delete(listener)
    media.removeEventListener('change', onSystemChange)
  }
}

export const useTheme = (): Theme => useSyncExternalStore(subscribe, readTheme)
