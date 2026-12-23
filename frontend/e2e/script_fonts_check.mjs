/**
 * Checks the font fallback for non-Latin scripts: the paper pages whose venue is in Korean, Japanese and
 * Russian. Saves one header screenshot per paper.
 *
 *   node e2e/script_fonts_check.mjs   -> docs/screenshots/fonts_<paper>.png
 */
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../../.env'))
const APP = process.env.DEMO_APP_URL ?? 'http://localhost:8080'
const OUT = path.resolve(import.meta.dirname, '../../docs/screenshots')
const PAPERS = ['6648', '12605', '2858']

const browser = await chromium.launch()
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 })
const page = await context.newPage()
page.setDefaultTimeout(30_000)
await page.goto(`${APP}/login`)
await page.getByLabel('Email').fill('demo503@researchhub.local')
await page.getByLabel('Password').fill(process.env.DEMO_PASSWORD)
await page.getByRole('button', { name: 'Log in', exact: true }).click()
await page.waitForURL(/feed/)
for (const paper of PAPERS) {
  await page.goto(`${APP}/papers/${paper}`)
  await page.locator('article header').waitFor()
  await page.evaluate(() => document.fonts.ready)
  await page.screenshot({ path: path.join(OUT, `fonts_${paper}.png`), clip: { x: 430, y: 160, width: 1010, height: 300 } })
}
await browser.close()
