/**
 * Screenshots of "Words that drove the semantic match" (token attribution) on the Docker stack.
 * Researcher 503. ATTRIBUTION_PAPERS: the papers to show (the first is saved as attribution_paper.png);
 * LOADING_PAPER: a paper whose attribution is not cached yet, to capture the spinner (attribution_loading.png).
 *
 *   ATTRIBUTION_PAPERS=6648,10428 LOADING_PAPER=5742 node e2e/attribution_screenshots.mjs
 */
import fs from 'node:fs'
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../../.env'))
const APP = process.env.DEMO_APP_URL ?? 'http://localhost:8080'
const OUT = path.resolve(import.meta.dirname, '../../docs/screenshots')
fs.mkdirSync(OUT, { recursive: true })
const PAPERS = (process.env.ATTRIBUTION_PAPERS ?? '10428').split(',')
const LOADING_PAPER = process.env.LOADING_PAPER

const browser = await chromium.launch()
const context = await browser.newContext({ viewport: { width: 1440, height: 2600 }, deviceScaleFactor: 2, colorScheme: 'light' })
const page = await context.newPage()
page.setDefaultTimeout(30_000)
await page.goto(`${APP}/login`)
await page.getByLabel('Email').fill('demo503@researchhub.local')
await page.getByLabel('Password').fill(process.env.DEMO_PASSWORD)
await page.getByRole('button', { name: 'Log in', exact: true }).click()
await page.waitForURL(/feed/)

/** The abstract section of a paper page, once loaded. */
async function abstractSection(paperId) {
  await page.goto(`${APP}/papers/${paperId}`)
  const section = page.locator('section').filter({ has: page.getByRole('heading', { name: 'Abstract' }) })
  await section.waitFor()
  return section
}

if (LOADING_PAPER) {
  const section = await abstractSection(LOADING_PAPER)
  await section.getByRole('switch').click()
  await section.getByRole('status').waitFor()
  await section.screenshot({ path: path.join(OUT, 'attribution_loading.png') })
  await section.getByTestId('attribution-legend').waitFor({ timeout: 180_000 })
  console.log(LOADING_PAPER, 'loading state captured')
}

for (const [index, paperId] of PAPERS.entries()) {
  const section = await abstractSection(paperId)
  await section.screenshot({ path: path.join(OUT, `attribution_${paperId}_off.png`) })
  await section.getByRole('switch').click()
  await section.getByTestId('attribution-legend').waitFor({ timeout: 180_000 })
  await section.screenshot({ path: path.join(OUT, index === 0 ? 'attribution_paper.png' : `attribution_${paperId}.png`) })
  console.log(paperId, 'highlighted words:', await section.locator('[data-attribution-weight]').count())
}
await browser.close()
