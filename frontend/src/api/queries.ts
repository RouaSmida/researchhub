/** Every read and write of the API as a TanStack Query hook, with the cache rules in one place. */
import { keepPreviousData, useMutation, useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { toApiQuery, type FeedParams } from '@/lib/feed-params'
import { api, ApiError, unwrap } from './client'
import type { InterestProfile, Library, Paper, Recommendations } from './types'

const keys = {
  me: ['me'] as const,
  library: ['library'] as const,
  interests: ['interests'] as const,
  profile: ['interest-profile'] as const,
  recommendations: ['recommendations'] as const,
}

const errorText = (error: unknown) => (error instanceof Error ? error.message : 'Something went wrong.')

/** Retry once for network or server problems; never for a 4xx answer (it would only repeat). */
export const shouldRetry = (failures: number, error: unknown) =>
  failures < 1 && !(error instanceof ApiError && error.status >= 400 && error.status < 500)

/** The model's input changed: every cached list is out of date, but the one on screen stays put. */
function markRecommendationsStale(client: QueryClient) {
  void client.invalidateQueries({ queryKey: keys.recommendations, refetchType: 'none' })
  void client.invalidateQueries({ queryKey: keys.profile })
}

export function useRefreshRecommendations() {
  const client = useQueryClient()
  return () => client.invalidateQueries({ queryKey: keys.recommendations })
}

// ------------------------------------------------------------------------- reads
export const useMe = () => useQuery({ queryKey: keys.me, queryFn: () => unwrap(api.GET('/api/v1/me')) })

export const useLibrary = () =>
  useQuery({ queryKey: keys.library, queryFn: () => unwrap(api.GET('/api/v1/library')) })

export const useInterests = () =>
  useQuery({ queryKey: keys.interests, queryFn: () => unwrap(api.GET('/api/v1/profile/interests')) })

export const useTaxonomy = () =>
  useQuery({ queryKey: ['taxonomy'], queryFn: () => unwrap(api.GET('/api/v1/taxonomy')), staleTime: Infinity })

/** Which filters have data behind them. They switch on by themselves once the enrichment is loaded. */
export const useMetadataStatus = () =>
  useQuery({ queryKey: ['metadata-status'], queryFn: () => unwrap(api.GET('/api/v1/metadata/status')), staleTime: Infinity })

export const useInterestProfile = () =>
  useQuery({
    queryKey: keys.profile,
    queryFn: async () => (await unwrap(api.GET('/api/v1/me/interest-profile'))) as unknown as InterestProfile,
  })

export function useRecommendations(params: FeedParams) {
  const query = toApiQuery(params)
  return useQuery({
    queryKey: [...keys.recommendations, query],
    queryFn: () => unwrap(api.GET('/api/v1/recommendations', { params: { query } })),
    placeholderData: keepPreviousData, // keep the old list on screen, so the cards can slide to their new places
  })
}

export function usePaperSearch(text: string, limit = 8) {
  const q = text.trim()
  return useQuery({
    queryKey: ['paper-search', q, limit],
    queryFn: () => unwrap(api.GET('/api/v1/papers/search', { params: { query: { q, limit } } })),
    enabled: q.length >= 2,
    placeholderData: keepPreviousData,
    staleTime: 5 * 60_000,
  })
}

export const usePaper = (paperId: number | null) =>
  useQuery({
    queryKey: ['paper', paperId],
    queryFn: () => unwrap(api.GET('/api/v1/papers/{paper_id}', { params: { path: { paper_id: paperId! } } })),
    enabled: paperId !== null,
  })

// ------------------------------------------------------------------------ library
/** Save or remove a paper. The library cache is updated at once and rolled back if the API refuses. */
export function useSavePaper() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: async ({ paper, save }: { paper: Paper; save: boolean }) => {
      const params = { path: { paper_id: paper.id } }
      await (save
        ? unwrap(api.POST('/api/v1/library/{paper_id}', { params }))
        : unwrap(api.DELETE('/api/v1/library/{paper_id}', { params })))
    },
    onMutate: async ({ paper, save }) => {
      await client.cancelQueries({ queryKey: keys.library })
      const before = client.getQueryData<Library>(keys.library)
      client.setQueryData<Library>(keys.library, (library) => {
        if (!library) return library
        const others = library.papers.filter((entry) => entry.paper.id !== paper.id)
        const papers = save ? [...others, { paper, source: 'portal' as const }] : others
        return { size: papers.length, papers }
      })
      return { before }
    },
    onSuccess: (_, { save }) => {
      if (save) toast.success('Saved to your library')
      else toast('Removed from your library', { description: 'It will not be recommended to you again.' })
      markRecommendationsStale(client)
    },
    onError: (error, _, context) => {
      if (context?.before) client.setQueryData(keys.library, context.before)
      toast.error('Your library was not changed', { description: errorText(error) })
    },
  })
}

// -------------------------------------------------------------------------- votes
interface VoteInput {
  paperId: number
  /** 1, -1, or null to withdraw the vote */
  vote: 1 | -1 | null
  strategy: Recommendations['strategy']
  mode: Recommendations['mode']
}

/** Thumbs up / down with an optimistic list: a downvoted paper leaves at once, then a new one fills the gap. */
export function useVote() {
  const client = useQueryClient()
  const mutation = useMutation({
    mutationFn: async ({ paperId, vote, strategy, mode }: VoteInput) => {
      if (vote === null) await unwrap(api.DELETE('/api/v1/feedback/{paper_id}', { params: { path: { paper_id: paperId } } }))
      else await unwrap(api.POST('/api/v1/feedback', { body: { paper_id: paperId, vote, strategy, mode } }))
    },
    onMutate: async ({ paperId, vote }) => {
      await client.cancelQueries({ queryKey: keys.recommendations })
      const before = client.getQueriesData<Recommendations>({ queryKey: keys.recommendations })
      client.setQueriesData<Recommendations>({ queryKey: keys.recommendations }, (list) => {
        if (!list) return list
        const items = vote === -1
          ? list.items.filter((item) => item.paper.id !== paperId)
          : list.items.map((item) => (item.paper.id === paperId ? { ...item, my_vote: vote } : item))
        return { ...list, items }
      })
      return { before }
    },
    onSuccess: (_, input) => {
      if (input.vote === -1) {
        toast('Hidden from your recommendations', {
          description: 'A new paper takes its place.',
          action: { label: 'Undo', onClick: () => mutation.mutate({ ...input, vote: null }) },
        })
      } else {
        toast.success(input.vote === 1 ? 'Thumbs up recorded' : 'Vote withdrawn')
      }
      if (input.vote !== 1) void client.invalidateQueries({ queryKey: keys.recommendations })
    },
    onError: (error, _, context) => {
      context?.before.forEach(([key, list]) => client.setQueryData(key, list))
      toast.error('Your vote was not recorded', { description: errorText(error) })
    },
  })
  return mutation
}

// --------------------------------------------------------------- profile and tags
export function useAddTag(paperId: number) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (tag: string) => unwrap(api.POST('/api/v1/tags', { body: { paper_id: paperId, tag } })),
    onSuccess: (_, tag) => {
      toast.success(`Tagged “${tag.trim().toLowerCase()}”`)
      void client.invalidateQueries({ queryKey: ['paper', paperId] })
      const name = tag.trim().toLowerCase()
      client.setQueriesData<Recommendations>({ queryKey: keys.recommendations }, (list) => list && {
        ...list,
        items: list.items.map((item) => item.paper.id !== paperId ? item : {
          ...item,
          paper: { ...item.paper, top_tags: [name, ...item.paper.top_tags.filter((other) => other !== name)].slice(0, 3) },
        }),
      })
    },
    onError: (error) => toast.error('The tag was not added', { description: errorText(error) }),
  })
}

export function useUpdateMe() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: { name?: string | null; institution?: string | null; research_statement?: string | null }) =>
      unwrap(api.PATCH('/api/v1/me', { body })),
    onSuccess: (user) => {
      client.setQueryData(keys.me, user)
      toast.success('Profile saved')
      markRecommendationsStale(client)
    },
    onError: (error) => toast.error('Your profile was not saved', { description: errorText(error) }),
  })
}

/** Boost (weight > 0), mute (weight < 0) or forget (null) one topic. */
export function useSetInterest() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ nodeId, weight }: { nodeId: number; weight: number | null }) => {
      const params = { path: { node_id: nodeId } }
      return weight === null
        ? unwrap(api.DELETE('/api/v1/profile/interests/{node_id}', { params }))
        : unwrap(api.PUT('/api/v1/profile/interests/{node_id}', { params, body: { weight } }))
    },
    onSuccess: (interests) => {
      client.setQueryData(keys.interests, interests)
      toast.success('Topics updated')
      markRecommendationsStale(client)
    },
    onError: (error) => toast.error('Your topics were not changed', { description: errorText(error) }),
  })
}

export interface OnboardingAnswers {
  interests: { node_id: number; weight: number }[]
  papers: Paper[]
  statement: string
}

/** Save the onboarding answers. Every call can be repeated safely, so "try again" after an error is fine. */
export function useCompleteOnboarding() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: async ({ interests, papers, statement }: OnboardingAnswers) => {
      await unwrap(api.PUT('/api/v1/profile/interests', { body: { interests } }))
      await unwrap(api.PATCH('/api/v1/me', { body: { research_statement: statement.trim() || null } }))
      for (const paper of papers) {
        await unwrap(api.POST('/api/v1/library/{paper_id}', { params: { path: { paper_id: paper.id } } }))
      }
    },
    onSuccess: async () => {
      client.removeQueries({ queryKey: keys.recommendations })
      // 'all': the library query is not on this page, but the feed's OnboardingGate reads it next.
      // With an old empty library there, the user would be sent straight back to onboarding.
      await Promise.all([keys.me, keys.library, keys.interests, keys.profile].map((queryKey) =>
        client.invalidateQueries({ queryKey, refetchType: 'all' })))
    },
    onError: (error) => toast.error('Your answers were not saved', { description: errorText(error) }),
  })
}
