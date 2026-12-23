/**
 * Screenshots of the Assistant, one conversation per tool type, on the Docker stack (real Gemini calls).
 * Researcher 503 (the report's running example). Each conversation starts from an empty history.
 *
 *   node e2e/assistant_screenshots.mjs        -> docs/screenshots/assistant_<name>.png
 */
import fs from 'node:fs'
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../../.env'))
const APP = process.env.DEMO_APP_URL ?? 'http://localhost:8080'
const OUT = path.resolve(import.meta.dirname, '../../docs/screenshots')
fs.mkdirSync(OUT, { recursive: true })

const CONVERSATIONS = [
  { name: 'search', question: 'What is known about the degree distribution of scale-free networks?' },
  { name: 'explain', question: 'Why was my top recommendation suggested to me?' },
  { name: 'profile', question: 'What are my main research interests?' },
  { name: 'discovery', question: 'Find recent papers on gene regulation outside my usual topics' },
]

const browser = await chromium.launch()
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2, colorScheme: 'light' })
const page = await context.newPage()
page.setDefaultTimeout(30_000)
await page.goto(`${APP}/login`)
await page.getByLabel('Email').fill('demo503@researchhub.local')
await page.getByLabel('Password').fill(process.env.DEMO_PASSWORD)
await page.getByRole('button', { name: 'Log in', exact: true }).click()
await page.waitForURL(/feed/)

/** Empties the conversation with the drawer's own button (the drawer must be open). */
async function clearHistory(drawer) {
  const button = drawer.getByRole('button', { name: 'Delete this conversation' })
  if (await button.isVisible().catch(() => false)) {
    await button.click()
    await button.waitFor({ state: 'detached' })
  }
}

/** Waits until one more answer is on screen (a turn can take half a minute). */
async function nextAnswer(drawer, before) {
  await drawer.getByTestId('assistant-answer').nth(before).waitFor({ timeout: 180_000 })
  await page.waitForTimeout(400)
}

async function ask(question) {
  const drawer = page.getByRole('dialog')
  const before = await drawer.getByTestId('assistant-answer').count()
  await drawer.getByLabel('Your question').fill(question)
  await drawer.getByLabel('Your question').press('Enter')
  await nextAnswer(drawer, before)
}

for (const { name, question } of CONVERSATIONS) {
  await page.goto(`${APP}/feed`)
  await page.getByRole('button', { name: 'Assistant' }).waitFor()   // the shell is loaded lazily
  await page.keyboard.press('Control+j')
  const drawer = page.getByRole('dialog')
  await drawer.waitFor()
  await page.waitForTimeout(800)          // history loads
  await clearHistory(drawer)
  await ask(question)
  await drawer.screenshot({ path: path.join(OUT, `assistant_${name}.png`) })
  const steps = await drawer.getByTestId('assistant-steps').last().textContent().catch(() => '')
  console.log(`assistant_${name}.png  steps: ${steps}`)
  await page.keyboard.press('Escape')
}

// "Ask about this paper" from a paper page.
await page.goto(`${APP}/papers/2808`)
await page.getByRole('button', { name: 'Ask about this paper' }).click()
const drawer = page.getByRole('dialog')
await drawer.waitFor()
await page.waitForTimeout(800)
await clearHistory(drawer)
await drawer.screenshot({ path: path.join(OUT, 'assistant_paper_suggestions.png') })
await drawer.getByRole('button', { name: 'Summarise this paper' }).click()
await nextAnswer(drawer, 0)
await drawer.screenshot({ path: path.join(OUT, 'assistant_paper.png') })
console.log('assistant_paper.png')
await browser.close()
