/**
 * Stage 6b tour in a real browser: the Insights page, a paper page with OpenAlex metadata, the
 * papers-first onboarding and the feed in Trend mode. Checks behaviour and saves
 * docs/screenshots/stage6b_*.png. Run: npm run screenshots:stage6b (API on :8001, Vite on :5173).
 *
 * Writes one throwaway account (screenshot-<time>@example.org) for the onboarding, like screenshots.mjs.
 */
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../../.env'))
const APP = 'http://localhost:5173'
const OUT = path.resolve(import.meta.dirname, '../../docs/screenshots')
const DEMO = ['demo503@researchhub.local', process.env.DEMO_PASSWORD]
const problems = []

function check(name, passed) {
  console.log(passed ? 'PASS' : 'FAIL', name)
  if (!passed) problems.push(name)
}

const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
async function newPage(options = {}) {
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 }, colorScheme: 'light', ...options })).newPage()
  page.setDefaultTimeout(15_000)
  page.on('pageerror', (error) => problems.push(String(error)))
  page.on('console', (message) => message.type() === 'error' && problems.push(message.text()))
  return page
}
async function logIn(page, [email, password]) {
  await page.goto(`${APP}/login`)
  await page.getByLabel('Email').fill(email)
  await page.getByLabel('Password').fill(password)
  await page.getByRole('button', { name: 'Log in', exact: true }).click()
  await page.waitForURL(/feed|onboarding/)
}
async function shoot(page, name, options = {}) {
  await page.waitForTimeout(700)
  await page.screenshot({ path: path.join(OUT, `stage6b_${name}.png`), ...options })
}
async function scrollTo(page, heading) {
  await page.getByRole('heading', { name: heading }).evaluate((element) => window.scrollTo(0, element.getBoundingClientRect().top + window.scrollY - 90))
}

async function insightsTour() {
  const page = await newPage()
  await logIn(page, DEMO)
  await page.goto(`${APP}/insights`)
  await page.getByText('97.1%').waitFor()
  await page.getByRole('table', { name: /Top 10 subfields by trend score/ }).waitFor()
  await page.getByText(/you are here/).waitFor()
  await page.locator('canvas').waitFor()
  check('the map is drawn with WebGL', await page.getByText('This browser cannot draw the map').count() === 0)
  check('emerging subfields are flagged', await page.getByText('emerging', { exact: true }).count() >= 3)
  check('the TEST table shows intervals', await page.getByText(/^\[0\.\d{4}, 0\.\d{4}\]$/).count() > 5)
  const stars = await page.locator('svg polygon[fill="var(--annotation)"]').count()
  check(`the map shows the recommendations as stars (${stars - 1})`, stars > 1)
  await page.evaluate(() => window.scrollTo(0, 0))
  await shoot(page, '01_insights_top')
  await shoot(page, '02_insights_full', { fullPage: true })

  await scrollTo(page, 'Research Map')
  const box = await page.locator('canvas').boundingBox()
  // Move over the map until a point is under the pointer and its tooltip shows.
  for (let step = 0; step < 40 && await page.getByRole('tooltip').count() === 0; step++) {
    await page.mouse.move(box.x + box.width * (0.2 + (step % 8) * 0.08), box.y + box.height * (0.3 + Math.floor(step / 8) * 0.1))
    await page.waitForTimeout(60)
  }
  check('hovering a point shows its paper', await page.getByRole('tooltip').count() === 1)
  await shoot(page, '03_research_map')

  await scrollTo(page, 'Emerging subfields')
  await shoot(page, '04_emerging_backtest')
  await page.close()
}

async function paperTour() {
  const page = await newPage()
  await logIn(page, DEMO)
  await page.goto(`${APP}/papers/10428`)
  await page.getByText('CHI Conference on Human Factors in Computing Systems').first().waitFor()
  check('the paper page shows the authors', await page.getByText('Frank Vetere').count() > 0)
  check('the paper page shows the OpenAlex topic', await page.getByText('Human-Computer Interaction').count() > 0)
  await shoot(page, '05_paper_metadata')
  const citations = page.getByRole('heading', { name: /Citation/ })
  if (await citations.count()) {
    await citations.first().evaluate((element) => window.scrollTo(0, element.getBoundingClientRect().top + window.scrollY - 90))
    await shoot(page, '06_paper_citations')
  }
  await page.close()
}

async function onboardingTour() {
  const page = await newPage()
  await page.goto(`${APP}/register`)
  await page.getByLabel('Name (optional)').fill('New researcher')
  await page.getByLabel('Email').fill(`screenshot-${Date.now()}@example.org`)
  await page.getByLabel('Password').fill('a-long-password')
  await page.getByRole('button', { name: 'Create account' }).click()
  await page.waitForURL(/onboarding/)
  await page.getByRole('heading', { name: 'Pick 3 papers you like' }).waitFor()
  const headings = await page.getByRole('heading', { level: 2 }).allTextContents()
  check(`onboarding leads with picking papers (${headings.slice(0, 2).join(' | ')})`, headings[0] === 'Pick 3 papers you like')
  check('it says why', await page.getByText(/3 papers give much better first recommendations than topics alone/).count() === 1)
  await page.getByRole('searchbox', { name: 'Search topics' }).fill('Human-Computer')
  await page.getByRole('button', { name: /Human-Computer Interaction/ }).first().click()
  await page.getByText('Popular in Human-Computer Interaction').waitFor()
  await page.getByRole('list', { name: 'Suggestions from your topics' }).getByRole('button', { name: /^Pick / }).first().click()
  await page.getByRole('searchbox', { name: 'Search papers' }).fill('game design')
  await page.getByRole('list', { name: 'Search results' }).getByRole('button', { name: /^Pick / }).first().click()
  check('the count moves towards 3', await page.getByText('2 of 3 picked: 1 more paper to go').count() === 1)
  await page.getByRole('searchbox', { name: 'Search papers' }).fill('')
  await page.evaluate(() => window.scrollTo(0, 0))
  await shoot(page, '07_onboarding')
  await page.close()
}

async function trendTour() {
  const page = await newPage()
  await logIn(page, DEMO)
  await page.goto(`${APP}/feed?mode=trend&trend=0.2`)
  await page.locator('article').nth(9).waitFor()
  check('trend mode explains itself', await page.getByText(/The trend weight is 0\.20/).count() === 1)
  await shoot(page, '08_feed_trend')
  await page.goto(`${APP}/feed?mode=trend&trend=0.2&year_from=2005`)
  await page.locator('article').nth(9).waitFor()
  await shoot(page, '09_feed_trend_year_filter')
  await page.close()
}

const results = await Promise.allSettled([insightsTour(), paperTour(), onboardingTour(), trendTour()])
results.filter((result) => result.status === 'rejected').forEach((result) => problems.push(String(result.reason)))
await browser.close()
console.log(problems.length ? `\n${problems.length} problem(s):\n${problems.join('\n')}` : '\nall checks passed')
process.exit(problems.length ? 1 : 0)
