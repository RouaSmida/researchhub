/**
 * Stage 10 tour in a real browser: the XAI Lab as an admin and as a researcher. Checks behaviour and
 * saves docs/screenshots/stage10_*.png. Run: npm run screenshots:stage10 (same needs as stage9.mjs).
 *
 * Read-only: it signs in with the admin account of the root .env and the demo account, and writes nothing.
 */
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../../.env'))
const APP = 'http://localhost:5173'
const OUT = path.resolve(import.meta.dirname, '../../docs/screenshots')
const ADMIN = [process.env.ADMIN_EMAIL, process.env.ADMIN_PASSWORD]
const DEMO = ['demo503@researchhub.local', process.env.DEMO_PASSWORD]
const problems = []

function check(name, passed) {
  console.log(passed ? 'PASS' : 'FAIL', name)
  if (!passed) problems.push(name)
}

const browser = await chromium.launch()
async function openLab([email, password], query, options = {}) {
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 }, colorScheme: 'light', ...options })).newPage()
  page.setDefaultTimeout(12_000)
  page.on('pageerror', (error) => problems.push(String(error)))
  page.on('console', (message) => message.type() === 'error' && problems.push(message.text()))
  await page.goto(`${APP}/login`)
  await page.getByLabel('Email').fill(email)
  await page.getByLabel('Password').fill(password)
  await page.getByRole('button', { name: 'Log in', exact: true }).click()
  await page.waitForURL(/feed|onboarding/)
  await page.goto(`${APP}/xai${query}`)
  await page.getByRole('list', { name: 'Top 10 of Hybrid' }).waitFor()
  await page.locator('article').nth(9).waitFor()
  return page
}
async function shoot(page, name) {
  await page.waitForTimeout(700)
  await page.screenshot({ path: path.join(OUT, `stage10_${name}.png`) })
}
async function scrollTo(page, heading) {
  await page.getByRole('heading', { name: heading }).evaluate((element) => window.scrollTo(0, element.getBoundingClientRect().top + window.scrollY - 90))
}
const column = (page, name) => page.getByRole('list', { name: `Top 10 of ${name}` })
const ids = (page, name) => column(page, name).locator('[data-paper]').evaluateAll((all) => all.map((element) => element.dataset.paper))
const cards = (page) => page.locator('article h3').allTextContents()

async function compareTour() {
  const page = await openLab(ADMIN, '')
  const lists = await Promise.all(['TF-IDF', 'SPECTER2', 'ItemKNN', 'ALS', 'Hybrid'].map((name) => ids(page, name)))
  check('five columns of ten papers', lists.length === 5 && lists.every((list) => list.length === 10))

  const all = lists.flat()
  const shared = [...new Set(all)].sort((a, b) => all.filter((id) => id === b).length - all.filter((id) => id === a).length)[0]
  const times = all.filter((id) => id === shared).length
  await page.locator(`[data-paper="${shared}"]`).first().hover()
  const marked = await page.locator('[data-marked]').evaluateAll((elements) => elements.map((element) => element.dataset.paper))
  check(`hovering marks the paper in all of its ${times} columns`, times > 1 && marked.length === times && marked.every((id) => id === shared))
  await shoot(page, '01_columns_hover')

  await page.locator(`[data-paper="${shared}"]`).first().click()
  const methods = page.getByRole('list', { name: 'Methods that ranked this paper' })
  await methods.waitFor()
  const text = await methods.innerText()
  const names = ['TF-IDF', 'SPECTER2', 'ItemKNN', 'ALS', 'Hybrid']
  const inTop = names.filter((_, index) => lists[index].includes(shared))
  check('the drawer gives the same ranks as the columns', inTop.every((name) =>
    new RegExp(`${name}\\s+Rank ${lists[names.indexOf(name)].indexOf(shared) + 1}(?!\\d)`).test(text)))
  await shoot(page, '02_paper_drawer')
  await page.keyboard.press('Escape')
  await methods.waitFor({ state: 'detached' })

  await scrollTo(page, 'Overlap of the lists')
  const cell = page.getByRole('button', { name: /^ALS and Hybrid share/ })
  const sharedInCell = Number((await cell.getAttribute('aria-label')).match(/share (\d+)/)[1])
  await cell.hover()
  check('a matrix cell marks its shared papers', new Set(await page.locator('[data-marked]').evaluateAll((elements) => elements.map((element) => element.dataset.paper))).size === sharedInCell)
  await page.mouse.wheel(0, -260)
  await shoot(page, '03_overlap_matrix')

  await scrollTo(page, 'Which method is better?')
  await page.getByRole('table', { name: /Offline results/ }).waitFor()
  check('the reading names the measured winners', (await page.getByRole('list', { name: 'How to read the results' }).innerText()).includes('ALS is the most accurate single method'))
  await shoot(page, '04_offline_metrics')

  await page.getByRole('button', { name: /^Specialist/ }).click()
  await page.getByText('Researcher 2315 has saved').waitFor()
  check('a quick button opens another researcher', (await ids(page, 'Hybrid')).join() !== lists[4].join())
  await page.getByLabel(/Any researcher/).fill('42')
  await page.getByRole('button', { name: 'Show', exact: true }).click()
  await page.getByText('Researcher 42 has saved').waitFor()
  check('any researcher can be opened by number', page.url().includes('user=42'))
  await page.getByRole('button', { name: 'Me', exact: true }).click()
  await page.getByText('There is nothing to compare yet').waitFor()
  check('an empty library gets a way forward', true)
}

async function modeTour() {
  const page = await openLab(ADMIN, '?user=4783')
  await page.getByRole('table', { name: /Offline results/ }).waitFor() // it is above the playground and moves it
  await scrollTo(page, 'Mode playground')
  const interest = await cards(page)
  await shoot(page, '05_playground_interest')
  for (const [mode, shot] of [['Diversity', '06_playground_diversity'], ['Discovery', '07_playground_discovery']]) {
    await page.getByRole('radio', { name: mode }).click()
    await page.locator('article').filter({ hasText: /Interest mode|Interest top 10/ }).nth(9).waitFor()
    await page.waitForTimeout(900) // the leaving cards need to finish their animation
    const list = await cards(page)
    const headingTop = await page.getByRole('heading', { name: 'Mode playground' }).evaluate((element) => element.getBoundingClientRect().top)
    check(`the page stays in place when switching to ${mode}`, Math.abs(headingTop - 90) < 5)
    check(`${mode} re-ranks the hybrid list`, list.length === 10 && list.join() !== interest.join())
    if (mode === 'Discovery') check('the reasons follow the mode', await page.getByText(/Outside your usual topics, but close to/).count() > 0)
    await shoot(page, shot)
  }
}

async function researcherTour() {
  const page = await openLab(DEMO, '?user=2315', { colorScheme: 'dark' })
  check('a researcher sees only their own lists', await page.getByText('Your library has 22 papers').count() === 1
    && await page.getByRole('region', { name: 'Whose recommendations' }).count() === 0)
  await page.locator('[data-paper="6648"]').first().hover()
  await shoot(page, '08_researcher_dark')
  await page.setViewportSize({ width: 390, height: 844 })
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  check('no sideways scrolling of the page on a phone', overflow <= 0)
}

const results = await Promise.allSettled([compareTour(), modeTour(), researcherTour()])
await browser.close()
results.filter((result) => result.status === 'rejected').forEach((result) => problems.push(String(result.reason)))
console.log(problems.length ? `PROBLEMS:\n${problems.join('\n')}` : 'no problems')
process.exit(problems.length ? 1 : 0)
