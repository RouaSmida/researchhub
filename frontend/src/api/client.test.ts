import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError, unwrap } from './client'
import { endSession, getAccessToken, startSession } from './session'

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

/** A fake API: only `validToken` opens /me and /tags; /auth/refresh answers with `refresh()`. */
let validToken = 'token-1'
let refresh: () => Response | Promise<Response>
const calls: { path: string; token: string | null; body: string }[] = []

beforeEach(() => {
  calls.length = 0
  validToken = 'token-1'
  refresh = () => json({ access_token: 'token-2', refresh_token: 'refresh-2' })
  vi.stubGlobal('fetch', async (input: Request | string, init?: RequestInit) => {
    const request = new Request(input, init)
    const path = new URL(request.url).pathname.replace('/api/v1', '')
    const token = request.headers.get('Authorization')
    calls.push({ path, token, body: await request.text() })
    if (path === '/auth/refresh') return refresh()
    return token === `Bearer ${validToken}` ? json({ email: 'a@example.org' }) : json({ detail: 'token expired' }, 401)
  })
  startSession({ access_token: 'token-1', refresh_token: 'refresh-1' })
})
afterEach(() => {
  endSession()
  vi.unstubAllGlobals()
})

const paths = () => calls.map((call) => call.path)

describe('api client', () => {
  it('attaches the access token, and keeps it out of localStorage', async () => {
    await unwrap(api.GET('/api/v1/me'))
    expect(calls).toMatchObject([{ path: '/me', token: 'Bearer token-1' }])
    expect(JSON.stringify({ ...localStorage })).not.toContain('token-1')
  })

  it('refreshes silently on a 401 and repeats the request, body included', async () => {
    validToken = 'token-2'
    await unwrap(api.POST('/api/v1/tags', { body: { paper_id: 1, tag: 'x' } }))
    expect(paths()).toEqual(['/tags', '/auth/refresh', '/tags'])
    expect(calls[1].body).toContain('refresh-1')
    expect(calls[2]).toMatchObject({ token: 'Bearer token-2', body: calls[0].body })
    expect(localStorage.getItem('researchhub.refresh_token')).toBe('refresh-2')
  })

  it('shares one refresh between requests that fail together', async () => {
    validToken = 'token-2'
    await Promise.all([1, 2, 3].map(() => unwrap(api.GET('/api/v1/me'))))
    expect(paths().filter((path) => path === '/auth/refresh')).toHaveLength(1)
  })

  it('logs out when the refresh token is refused', async () => {
    validToken = 'nothing works'
    refresh = () => json({ detail: 'expired' }, 401)
    await expect(unwrap(api.GET('/api/v1/me'))).rejects.toBeInstanceOf(ApiError)
    expect(getAccessToken()).toBeNull()
    expect(localStorage.getItem('researchhub.refresh_token')).toBeNull()
  })

  it('stays logged in when the server is down during the refresh', async () => {
    validToken = 'nothing works'
    refresh = () => json({}, 503)
    await expect(unwrap(api.GET('/api/v1/me'))).rejects.toMatchObject({ status: 401 })
    expect(localStorage.getItem('researchhub.refresh_token')).toBe('refresh-1')
  })
})
