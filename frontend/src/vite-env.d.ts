/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_URL?: string
  /** Development only (.env.development.local): enables the "Try as demo researcher 503" button. */
  readonly VITE_DEMO_PASSWORD?: string
}
