/**
 * Screenshots of the venue ranks: badges on search results with the "venue rank at least" filter,
 * a paper page header, and the feed's filter panel. Researcher 503, Docker stack.
 *
 *   node e2e/venue_screenshots.mjs   -> docs/screenshots/venue_<name>.png
 */
import fs from 'node:fs'
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../../.env'))
const APP = process.env.DEMO_APP_URL ?? 'http://localhost:8080'
const OUT = path.resolve(import.meta.dirname, '../../docs/screenshots')
const PAPER = process.env.VENUE_PAPER ?? '2808'
fs.mkdirSync(OUT, { recursive: true })

const browser = await chromium.launch()
const context = await browser.newContext({ viewport: { width: 1440, height: 1100 }, deviceScaleFactor: 2, colorScheme: 'light' })
const page = await context.newPage()
page.setDefaultTimeout(30_000)
await page.goto(`${APP}/login`)
await page.getByLabel('Email').fill('demo503@researchhub.local')
await page.getByLabel('Password').fill(process.env.DEMO_PASSWORD)
await page.getByRole('button', { name: 'Log in', exact: true }).click()
await page.waitForURL(/feed/)

await page.goto(`${APP}/search?q=collaborative%20filtering&venue_tier=2`)
await page.getByTestId('venue-badge').first().waitFor()
await page.screenshot({ path: path.join(OUT, 'venue_search.png') })
console.log('search badges:', await page.getByTestId('venue-badge').count())

await page.goto(`${APP}/papers/${PAPER}`)
const header = page.locator('article header')
await header.getByTestId('venue-badge').waitFor()
await header.getByTestId('venue-badge').hover()
await page.getByRole('tooltip').waitFor()
await page.screenshot({ path: path.join(OUT, 'venue_paper.png'), clip: { x: 0, y: 0, width: 1440, height: 620 } })

await page.goto(`${APP}/feed`)
await page.getByRole('button', { name: /Filters/ }).click()
await page.getByLabel('Venue rank at least').waitFor()
await page.screenshot({ path: path.join(OUT, 'venue_feed_filter.png') })
await browser.close()
