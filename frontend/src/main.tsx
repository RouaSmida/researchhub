import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource/inter/400.css'
import '@fontsource/inter/500.css'
import '@fontsource/inter/600.css'
// Fallbacks for scripts that Inter and EB Garamond lack (Japanese, Chinese, Korean, Thai, Hebrew). Each package
// declares its glyphs in unicode-range subsets, so the browser downloads a subset only when a page shows one of
// its characters: a page in Latin script downloads none of them.
import '@fontsource/noto-sans-jp/400.css'
import '@fontsource/noto-sans-kr/400.css'
import '@fontsource/noto-sans-thai/400.css'
import '@fontsource/noto-sans-hebrew/400.css'
import './fonts.css'
import './index.css'
import App from './App'
import { restoreSession } from './api/session'

restoreSession()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
