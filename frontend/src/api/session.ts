/**
 * The login session: where the two JWTs live and how the session is renewed.
 *
 * Trade-off (access token in memory, refresh token in localStorage):
 * - The access token opens every API route. It is kept in a JavaScript variable only, so it is never
 *   written to disk and disappears with the tab. It expires after 15 minutes anyway.
 * - The refresh token must survive a page reload, so it is in localStorage. A script injected in the
 *   page (XSS) could read it there. An httpOnly cookie would prevent that, but needs CSRF protection
 *   and same-site hosting of the API and the UI. For this project we accept the risk and limit it:
 *   React escapes all text, we never inject HTML from papers, and the token lasts 7 days.
 */
import { useSyncExternalStore } from 'react'

export const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8001/api/v1'
const REFRESH_KEY = 'researchhub.refresh_token'

/** 'unreachable': there is a refresh token, but the server did not answer (we do not log out for that). */
export type SessionStatus = 'restoring' | 'signed-in' | 'signed-out' | 'unreachable'

interface TokenPair {
  access_token: string
  refresh_token: string
}

let accessToken: string | null = null
let status: SessionStatus = localStorage.getItem(REFRESH_KEY) ? 'restoring' : 'signed-out'
let runningRefresh: Promise<boolean> | null = null
const listeners = new Set<() => void>()

function setStatus(next: SessionStatus) {
  status = next
  listeners.forEach((listener) => listener())
}

export const getAccessToken = () => accessToken
export const hasRefreshToken = () => localStorage.getItem(REFRESH_KEY) !== null

export function startSession(tokens: TokenPair) {
  accessToken = tokens.access_token
  localStorage.setItem(REFRESH_KEY, tokens.refresh_token)
  setStatus('signed-in')
}

export function endSession() {
  accessToken = null
  localStorage.removeItem(REFRESH_KEY)
  setStatus('signed-out')
}

async function requestNewTokens(): Promise<boolean> {
  const refreshToken = localStorage.getItem(REFRESH_KEY)
  if (!refreshToken) return false
  try {
    const response = await fetch(`${API_URL}/auth/refresh`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ refresh_token: refreshToken }),
    })
    // The user logged out (or in as someone else) while we were waiting: drop this answer.
    if (localStorage.getItem(REFRESH_KEY) !== refreshToken) return accessToken !== null
    if (response.ok) {
      startSession(await response.json())
      return true
    }
    if (response.status === 401) endSession()
    else if (status !== 'signed-in') setStatus('unreachable')
  } catch {
    if (status !== 'signed-in') setStatus('unreachable')
  }
  return false
}

/** Renew the tokens. Requests that fail together share ONE refresh call instead of starting many. */
export function refreshSession(): Promise<boolean> {
  runningRefresh ??= requestNewTokens().finally(() => {
    runningRefresh = null
  })
  return runningRefresh
}

/** On page load: turn the stored refresh token into a fresh access token. */
export function restoreSession() {
  if (!hasRefreshToken()) return
  setStatus('restoring')
  void refreshSession()
}

/** Logging out in one browser tab logs out the others. */
window.addEventListener('storage', (event) => {
  if (event.key === REFRESH_KEY && event.newValue === null) endSession()
})

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export const useSessionStatus = () => useSyncExternalStore(subscribe, () => status)
