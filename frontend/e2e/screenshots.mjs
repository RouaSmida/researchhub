/**
 * Screenshots of the main screens, taken in a real browser against the running app.
 *
 * Needs: the API on 8001, `npm run dev` on 5173, and DEMO access (.env.development.local).
 * Run:   npm run screenshots
 * Creates one throw-away account per run (screens of a new user); demo user 503 is only read.
 */
import path from 'node:path'
import { chromium } from 'playwright'

const APP = 'http://localhost:5173'
const OUT = path.resolve(import.meta.dirname, '../../docs/screenshots')
const problems = []

const browser = await chromium.launch()

/** A new browser profile with its own login. */
async function newPage(options = {}) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, colorScheme: 'light', ...options })
  const page = await context.newPage()
  page.on('console', (message) => message.type() === 'error' && problems.push(message.text()))
  page.on('pageerror', (error) => problems.push(String(error)))
  return page
}

async function shoot(page, name, options = {}) {
  await page.waitForTimeout(900) // let the card animation finish
  await page.screenshot({ path: path.join(OUT, `stage8_${name}.png`), ...options })
  console.log(`stage8_${name}.png`)
}

const titles = (page) => page.locator('ol[aria-label="Recommended papers"] h3').allTextContents()
/** Ten cards and no card still leaving: AnimatePresence keeps leaving cards in the page while they move. */
const feedReady = (page) => page.waitForFunction(() => {
  const list = document.querySelector('ol[aria-label="Recommended papers"][aria-busy="false"]')
  return list?.querySelectorAll('article').length === 10
})

async function demoLogin(page) {
  await page.goto(`${APP}/login`)
  await page.getByRole('button', { name: 'Try as demo researcher 503' }).click()
  await feedReady(page)
}

async function demoTour() {
  const page = await newPage()
  await page.goto(APP)
  await shoot(page, '01_landing')
  await page.goto(`${APP}/login`)
  await shoot(page, '02_login')
  await demoLogin(page)
  await shoot(page, '04_feed_interest')
  const before = await titles(page)

  const slider = page.getByRole('slider', { name: 'Explore' })
  await slider.focus()
  for (let step = 0; step < 8; step++) await slider.press('ArrowRight') // 30% -> 70%
  await page.waitForURL(/mode=diversity.*explore=0\.7/)
  await page.locator('ol[aria-busy="false"] article').nth(10).waitFor() // more than ten cards: old ones are still leaving
  await page.waitForTimeout(80)
  await page.screenshot({ path: path.join(OUT, 'stage8_05a_feed_cards_moving.png') }) // in the middle of the animation
  await feedReady(page)
  await shoot(page, '05_feed_explore_70')
  const after = await titles(page)
  console.log(`explore 30% -> 70%: ${after.filter((title) => before.includes(title)).length} of 10 papers stay, order changed: ${after.join() !== before.join()}`)

  await page.getByRole('radio', { name: 'Discovery' }).click()
  await page.waitForURL(/mode=discovery/)
  await feedReady(page)
  await shoot(page, '06_feed_discovery')

  await page.goBack()
  await page.waitForURL(/mode=diversity/)
  await page.waitForTimeout(600)
  await feedReady(page)
  console.log(`back button restores the previous list: ${(await titles(page)).join() === after.join()}`)
}

async function onboardingTour() {
  const page = await newPage()
  await page.goto(`${APP}/register`)
  await page.getByLabel('Name (optional)').fill('New researcher')
  await page.getByLabel('Email').fill(`screenshot-${Date.now()}@example.org`)
  await page.getByLabel('Password').fill('a-long-password')
  await page.getByRole('button', { name: 'Create account' }).click()
  await page.waitForURL(/onboarding/)
  const topics = page.locator('button[aria-pressed]')
  await topics.nth(1).click()
  await topics.nth(4).click()
  await page.getByPlaceholder(/I study how/).fill('I study gene regulatory networks with machine learning')
  await page.evaluate(() => window.scrollTo(0, 0))
  await shoot(page, '03_onboarding')
  await page.getByRole('button', { name: 'Show my recommendations' }).click()
  await page.waitForURL(/feed/)
  await feedReady(page)
  await shoot(page, '03b_feed_cold_start')
  await page.getByRole('button', { name: 'Save', exact: true }).first().click()
  await page.getByRole('button', { name: 'Update my feed' }).click()
  await page.getByText('Your library is empty').waitFor({ state: 'detached' })
  await feedReady(page)
  await shoot(page, '03c_feed_after_first_save')
}

async function darkTour() {
  const page = await newPage({ colorScheme: 'dark' })
  await demoLogin(page)
  await shoot(page, '07_dark_mode')
  await page.goto(`${APP}/profile`)
  await page.getByRole('heading', { name: 'Tune your interests' }).waitFor()
  await shoot(page, '08_profile_dark')
}

async function tabletTour() {
  const page = await newPage({ viewport: { width: 820, height: 1180 } })
  await demoLogin(page)
  await shoot(page, '09_feed_tablet')
  await page.keyboard.press('Control+k')
  await page.getByPlaceholder('Search papers, or jump to a page').fill('collaborative filtering')
  await page.getByText(/^Papers \(/).waitFor()
  await shoot(page, '10_command_palette')
}

const results = await Promise.allSettled([demoTour(), onboardingTour(), darkTour(), tabletTour()])
await browser.close()
results.filter((result) => result.status === 'rejected').forEach((result) => problems.push(String(result.reason)))
console.log(problems.length ? `PROBLEMS:\n${problems.join('\n')}` : 'no browser errors')
process.exit(problems.length ? 1 : 0)
