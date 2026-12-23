/** Every read and write of the API as a TanStack Query hook, with the cache rules in one place. */
import { keepPreviousData, useMutation, useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { toApiQuery, type FeedParams } from '@/lib/feed-params'
import { api, ApiError, unwrap } from './client'
import { toSearchQuery, type SearchParams } from '@/lib/search-params'
import type { ChatAnswer, ChatMessage, Explanation, InsightName, InterestProfile, Library, Mode, OfflineMetrics, Paper, PaperDetail, Recommendations, Strategy } from './types'

const keys = {
  me: ['me'] as const,
  library: ['library'] as const,
  interests: ['interests'] as const,
  profile: ['interest-profile'] as const,
  recommendations: ['recommendations'] as const,
  explanations: ['explanation'] as const,
  contributions: ['contributions'] as const,
  xai: ['xai'] as const,
  chat: ['chat-history'] as const,
}

const errorText = (error: unknown) => (error instanceof Error ? error.message : 'Something went wrong.')

/** Retry once for network or server problems; never for a 4xx answer (it would only repeat). */
export const shouldRetry = (failures: number, error: unknown) =>
  failures < 1 && !(error instanceof ApiError && error.status >= 400 && error.status < 500)

/** The model's input changed: every cached list is out of date, but the one on screen stays put. */
function markRecommendationsStale(client: QueryClient) {
  void client.invalidateQueries({ queryKey: keys.recommendations, refetchType: 'none' })
  void client.invalidateQueries({ queryKey: keys.explanations })
  void client.invalidateQueries({ queryKey: keys.profile })
  void client.invalidateQueries({ queryKey: keys.xai })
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

/** Quick title/abstract search (onboarding, command palette); `topics` = taxonomy node ids to stay inside. */
export function usePaperSearch(text: string, limit = 8, topics: number[] = []) {
  const q = text.trim()
  const field = topics.length ? topics : undefined
  return useQuery({
    queryKey: ['paper-search', q, limit, field],
    queryFn: () => unwrap(api.GET('/api/v1/papers/search', { params: { query: { q, limit, field } } })),
    enabled: q.length >= 2,
    placeholderData: keepPreviousData,
    staleTime: 5 * 60_000,
  })
}

/** The most saved papers of one topic: the suggestions under a topic chosen at onboarding. */
export const useTopicSuggestions = (nodeId: number, limit = 3) =>
  useQuery({
    queryKey: ['topic-suggestions', nodeId, limit],
    queryFn: () => unwrap(api.GET('/api/v1/papers/search', { params: { query: { field: [nodeId], sort: 'popular', limit } } })),
    staleTime: Infinity,
  })

/** GET /trends (subfields by trend score, or fields by size). */
export const useTrends = (level: 'subfield' | 'field' = 'subfield', top = 10) =>
  useQuery({
    queryKey: ['trends', level, top],
    queryFn: () => unwrap(api.GET('/api/v1/trends', { params: { query: { level, top } } })),
    staleTime: Infinity,
  })

/** One precomputed Insights file (artifacts/insights/{name}.json); they only change when the pipeline reruns. */
export const useInsight = <T,>(name: InsightName) =>
  useQuery({
    queryKey: ['insight', name],
    queryFn: async () => (await unwrap(api.GET('/api/v1/insights/{name}', { params: { path: { name } } }))) as unknown as T,
    staleTime: Infinity,
  })

export const usePaper = (paperId: number | null) =>
  useQuery({
    queryKey: ['paper', paperId],
    queryFn: () => unwrap(api.GET('/api/v1/papers/{paper_id}', { params: { path: { paper_id: paperId! } } })),
    enabled: paperId !== null,
  })

/** The full search page: every filter of the URL, one page of results. */
export const useSearch = (params: SearchParams) =>
  useQuery({
    queryKey: ['search', params],
    queryFn: () => unwrap(api.GET('/api/v1/papers/search', { params: { query: toSearchQuery(params) } })),
    placeholderData: keepPreviousData,
  })

export const useExplanation = (paperId: number, strategy: Strategy, mode: Mode) =>
  useQuery({
    queryKey: [...keys.explanations, paperId, strategy, mode],
    queryFn: () => unwrap(api.GET('/api/v1/explanations/{paper_id}', {
      params: { path: { paper_id: paperId }, query: { strategy, mode } },
    })),
  })

/** Integrated Gradients word attributions; fetched only when the reader turns the view on (heavy on first use). */
export const useAttribution = (paperId: number, enabled: boolean) =>
  useQuery({
    queryKey: [...keys.explanations, 'attribution', paperId],
    queryFn: () => unwrap(api.GET('/api/v1/explanations/{paper_id}/attribution', {
      params: { path: { paper_id: paperId } },
    })),
    enabled,
    staleTime: 10 * 60_000,
  })

export const useSimilarPapers = (paperId: number) =>
  useQuery({
    queryKey: ['similar', paperId],
    queryFn: () => unwrap(api.GET('/api/v1/papers/{paper_id}/similar', { params: { path: { paper_id: paperId }, query: { k: 5 } } })),
    staleTime: Infinity,
  })

export const useCitationLinks = (paperId: number) =>
  useQuery({
    queryKey: ['citations', paperId],
    queryFn: () => unwrap(api.GET('/api/v1/papers/{paper_id}/citations', { params: { path: { paper_id: paperId }, query: { k: 5 } } })),
    staleTime: Infinity,
  })

export const useContributions = () =>
  useQuery({ queryKey: keys.contributions, queryFn: () => unwrap(api.GET('/api/v1/me/contributions')) })

// ------------------------------------------------------------------------ XAI Lab
// userId undefined = the signed-in user. Another user needs an admin account (the API checks it).
export const useComparison = (userId: number | undefined) =>
  useQuery({
    queryKey: [...keys.xai, 'compare', userId],
    queryFn: () => unwrap(api.GET('/api/v1/xai/compare', { params: { query: { user_id: userId, k: 10 } } })),
  })

export const usePaperComparison = (paperId: number | null, userId: number | undefined) =>
  useQuery({
    queryKey: [...keys.xai, 'paper', userId, paperId],
    queryFn: () => unwrap(api.GET('/api/v1/xai/papers/{paper_id}', {
      params: { path: { paper_id: paperId! }, query: { user_id: userId } },
    })),
    enabled: paperId !== null,
  })

/** The hybrid list of one user in one mode, for the mode playground. */
export const useModeList = (userId: number | undefined, mode: Mode) =>
  useQuery({
    queryKey: [...keys.xai, 'mode', userId, mode],
    queryFn: () => unwrap(api.GET('/api/v1/recommendations', { params: { query: { user_id: userId, strategy: 'hybrid', mode, k: 10 } } })),
    // Keep the old cards while the mode changes, so they can slide; never keep another user's cards.
    placeholderData: (previous, query) => (query?.queryKey[2] === userId ? previous : undefined),
  })

export const useOfflineMetrics = () =>
  useQuery({
    queryKey: ['offline-metrics'],
    queryFn: async () => (await unwrap(api.GET('/api/v1/metrics/offline'))) as unknown as OfflineMetrics,
    staleTime: Infinity,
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
        const papers = save ? [...others, { paper, source: 'portal' as const, saved_at: new Date().toISOString() }] : others
        return { size: papers.length, papers }
      })
      return { before }
    },
    onSuccess: (_, { save }) => {
      if (save) toast.success('Saved to your library')
      else toast('Removed from your library', { description: 'It will not be recommended to you again.' })
      markRecommendationsStale(client)
      void client.invalidateQueries({ queryKey: keys.contributions })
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
      const paperBefore = client.getQueryData<PaperDetail>(['paper', paperId])
      client.setQueryData<PaperDetail>(['paper', paperId], (paper) => paper && { ...paper, my_vote: vote })
      client.setQueriesData<Recommendations>({ queryKey: keys.recommendations }, (list) => {
        if (!list) return list
        const items = vote === -1
          ? list.items.filter((item) => item.paper.id !== paperId)
          : list.items.map((item) => (item.paper.id === paperId ? { ...item, my_vote: vote } : item))
        return { ...list, items }
      })
      return { before, paperBefore }
    },
    onSuccess: (_, input) => {
      void client.invalidateQueries({ queryKey: keys.contributions })
      void client.invalidateQueries({ queryKey: keys.explanations }) // a downvoted paper has no score any more
      void client.invalidateQueries({ queryKey: keys.xai })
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
    onError: (error, { paperId }, context) => {
      client.setQueryData(['paper', paperId], context?.paperBefore)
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
      void client.invalidateQueries({ queryKey: keys.contributions })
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

/** "Was this explanation helpful?": the living dataset uses it to measure the quality of explanations. */
export function useRateExplanation(paperId: number) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (helpful: boolean) =>
      unwrap(api.POST('/api/v1/explanations/{paper_id}/rating', { params: { path: { paper_id: paperId } }, body: { helpful } })),
    onSuccess: (_, helpful) => {
      client.setQueriesData<Explanation>({ queryKey: [...keys.explanations, paperId] }, (explanation) =>
        explanation && { ...explanation, my_rating: helpful })
      void client.invalidateQueries({ queryKey: keys.contributions })
      toast.success('Thank you, your answer is recorded')
    },
    onError: (error) => toast.error('Your answer was not recorded', { description: errorText(error) }),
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
    onSuccess: (interests, { nodeId }) => {
      client.setQueryData(keys.interests, interests)
      const interest = interests.find((other) => other.node_id === nodeId)
      toast.success(!interest ? 'Topic back to normal' : interest.weight > 0 ? `Boosted: ${interest.name}` : `Muted: ${interest.name}`, {
        description: interest && interest.weight < 0 ? 'Its papers are gone from your feed.' : 'Your feed is updated.',
      })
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

// ---------------------------------------------------------------------- assistant
export const useChatHistory = (enabled: boolean) =>
  useQuery({
    queryKey: keys.chat,
    queryFn: () => unwrap(api.GET('/api/v1/chat/history', { params: { query: { limit: 60 } } })),
    enabled,
  })

/** Ask the Assistant. The question shows at once; the answer is appended when it arrives. */
export function useAskAssistant() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ message, paperId }: { message: string; paperId: number | null }) =>
      unwrap(api.POST('/api/v1/chat', { body: { message, paper_id: paperId } })),
    onMutate: async ({ message }) => {
      await client.cancelQueries({ queryKey: keys.chat })
      const before = client.getQueryData<ChatMessage[]>(keys.chat)
      const pending: ChatMessage = { id: -Date.now(), role: 'user', content: message, cited: [], steps: [], mode: null,
                                     created_at: new Date().toISOString() }
      client.setQueryData<ChatMessage[]>(keys.chat, (messages) => [...(messages ?? []), pending])
      return { before }
    },
    onSuccess: (answer: ChatAnswer) => {
      client.setQueryData<ChatMessage[]>(keys.chat, (messages) => [...(messages ?? []), {
        id: answer.message_id, role: 'assistant', content: answer.answer, cited: answer.cited, steps: answer.steps,
        mode: answer.mode, created_at: answer.created_at,
      }])
    },
    onError: (error, _, context) => {
      if (context?.before) client.setQueryData(keys.chat, context.before)
      toast.error('The Assistant could not answer', { description: errorText(error) })
    },
  })
}

export function useClearChat() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: () => unwrap(api.DELETE('/api/v1/chat/history')),
    onSuccess: () => {
      client.setQueryData<ChatMessage[]>(keys.chat, [])
      toast('Conversation deleted')
    },
    onError: (error) => toast.error('The conversation was not deleted', { description: errorText(error) }),
  })
}

