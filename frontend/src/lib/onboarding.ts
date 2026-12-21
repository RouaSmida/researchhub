/** Remembers, for this browser tab, that a user chose to skip onboarding (otherwise the feed sends them back). */
const SKIPPED_KEY = 'researchhub.onboarding_skipped_by'

export const skipOnboarding = (userId: number) => sessionStorage.setItem(SKIPPED_KEY, String(userId))
export const hasSkippedOnboarding = (userId: number) => sessionStorage.getItem(SKIPPED_KEY) === String(userId)
