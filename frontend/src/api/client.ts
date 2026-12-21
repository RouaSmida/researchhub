/**
 * Typed API client: paths, parameters and answers come from schema.d.ts, which `npm run gen:api`
 * generates from the backend's OpenAPI document. A renamed field is a TypeScript error, not a bug.
 */
import createClient from 'openapi-fetch'
import type { paths } from './schema'
import { API_URL, getAccessToken, hasRefreshToken, refreshSession } from './session'

const API_PREFIX = '/api/v1'

function withToken(request: Request): Request {
  const token = getAccessToken()
  if (token) request.headers.set('Authorization', `Bearer ${token}`)
  return request
}

/** fetch + the access token. On a 401: renew the session once, silently, then repeat the request. */
export async function authFetch(request: Request): Promise<Response> {
  const tokenUsed = getAccessToken()
  const copy = request.clone() // a request body can be read only once
  const response = await fetch(withToken(request))
  const isLogin = new URL(request.url).pathname.includes('/auth/')
  if (response.status !== 401 || isLogin || !hasRefreshToken()) return response

  const alreadyRenewed = getAccessToken() !== null && getAccessToken() !== tokenUsed
  const renewed = alreadyRenewed || (await refreshSession())
  return renewed ? fetch(withToken(copy)) : response
}

// The paths in the schema already start with /api/v1, and VITE_API_URL ends with it.
export const api = createClient<paths>({ baseUrl: API_URL.replace(new RegExp(`${API_PREFIX}/?$`), ''), fetch: authFetch })

/** An API error with a sentence we can show to the user. */
export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

function messageFor(status: number, body: unknown): string {
  if (status === 429) return 'Too many requests in one minute. Wait a moment, then try again.'
  if (status >= 500) return 'The server had a problem. Try again in a moment.'
  const detail = (body as { detail?: unknown } | undefined)?.detail
  if (typeof detail === 'string') return detail.charAt(0).toUpperCase() + detail.slice(1)
  if (Array.isArray(detail) && detail[0]?.msg) return String(detail[0].msg)
  return `The request failed (${status}).`
}

/** Return the data of an openapi-fetch call, or throw an ApiError (what TanStack Query expects). */
export async function unwrap<T>(call: Promise<{ data?: T; error?: unknown; response: Response }>): Promise<T> {
  let result
  try {
    result = await call
  } catch {
    throw new ApiError(0, 'The ResearchHub API is not reachable. Is the backend running?')
  }
  if (!result.response.ok) throw new ApiError(result.response.status, messageFor(result.response.status, result.error))
  return result.data as T
}
