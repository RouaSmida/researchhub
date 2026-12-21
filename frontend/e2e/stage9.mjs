/**
 * Stage 9 tour in a real browser: paper page, search, profile, library. Checks behaviour and saves
 * docs/screenshots/stage9_*.png. Run: npm run screenshots:stage9 (same needs as screenshots.mjs).
 *
 * Everything that writes happens in a throw-away account with a copy of demo user 503's library.
 */
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../.env.development.local'))
const APP = 'http://localhost:5173'
const API = 'http://localhost:8001/api/v1'
const OUT = path.resolve(import.meta.dirname, '../../docs/screenshots')
const PASSWORD = 'a-long-password'
const problems = []

function check(name, passed) {
  console.log(passed ? 'PASS' : 'FAIL', name)
  if (!passed) problems.push(name)
}

async function call(token, method, route, body) {
  const response = await fetch(API + route, {
    method, body: body && JSON.stringify(body),
    headers: { 'Content-Type': 'application/json', ...(token && { Authorization: `Bearer ${token}` }) },
  })
  if (!response.ok) throw new Error(`${method} ${route}: ${response.status}`)
  return response.json()
}

async function accountLike503() {
  const demo = await call(null, 'POST', '/auth/login', { email: 'demo503@researchhub.local', password: process.env.VITE_DEMO_PASSWORD })
  const library = await call(demo.access_token, 'GET', '/library')
  const email = `screenshot-${Date.now()}@example.org`
  const account = await call(null, 'POST', '/auth/register', { email, password: PASSWORD, name: 'Test researcher' })
  for (const { paper } of library.papers) await call(account.access_token, 'POST', `/library/${paper.id}`)
  return email
}

const browser = await chromium.launch()
async function newPage(options = {}) {
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 }, colorScheme: 'light', ...options })).newPage()
  page.setDefaultTimeout(12_000)
  page.on('pageerror', (error) => problems.push(String(error)))
  page.on('console', (message) => message.type() === 'error' && problems.push(message.text()))
  return page
}
async function shoot(page, name, options = {}) {
  await page.waitForTimeout(700)
  await page.screenshot({ path: path.join(OUT, `stage9_${name}.png`), ...options })
}
async function login(page, email, password) {
  await page.goto(`${APP}/login`)
  await page.getByLabel('Email').fill(email)
  await page.getByLabel('Password').fill(password)
  await page.getByRole('button', { name: 'Log in', exact: true }).click()
  await page.locator('article').nth(9).waitFor()
}

async function paperTour(email) {
  const page = await newPage()
  await login(page, email, PASSWORD)
  await page.goto(`${APP}/feed?mode=discovery`)
  await page.locator('article').nth(9).waitFor()
  const reasons = await page.locator('article').first().locator('li').allTextContents()
  await page.locator('article h3 button').first().click()
  await page.getByRole('link', { name: 'See why, and similar papers' }).click()
  await page.waitForURL(/papers\/\d+\?strategy=hybrid&mode=discovery/)
  await page.getByRole('list', { name: 'Reasons' }).waitFor()
  const pageText = await page.getByRole('list', { name: 'Reasons' }).textContent()
  check('side panel opens the page with the same mode and reasons', pageText.includes('Outside your usual topics') && reasons.length > 0)

  await page.goto(`${APP}/papers/6648`)
  await page.locator('p mark').first().waitFor()
  await page.getByRole('heading', { name: 'Citation links' }).waitFor()
  check('keywords are marked in the abstract', (await page.locator('main section p mark').count()) > 0)
  await shoot(page, '01_paper_why')
  await page.getByRole('button', { name: 'Yes', exact: true }).click()
  await page.getByText('Thank you, your answer is recorded').waitFor()
  await page.getByRole('button', { name: 'Thumbs up' }).click()
  await page.getByText('Thumbs up recorded').waitFor()
  await page.getByLabel('New tag').fill('Game Studies')
  await page.getByRole('button', { name: 'Add', exact: true }).click()
  await page.getByRole('link', { name: '#game studies' }).waitFor()
  await page.reload()
  await page.getByRole('button', { name: 'Yes', exact: true }).waitFor()
  check('vote and rating survive a reload', await page.getByRole('button', { name: 'Thumbs up' }).getAttribute('aria-pressed') === 'true'
    && await page.getByRole('button', { name: 'Yes', exact: true }).getAttribute('aria-pressed') === 'true')
  await page.getByRole('heading', { name: 'Similar papers' }).scrollIntoViewIfNeeded()
  await page.locator('main article').nth(4).waitFor() // the 5 similar papers
  await page.evaluate(() => window.scrollTo(0, 0)) // otherwise the sticky header lands mid-page
  await shoot(page, '02_paper_full', { fullPage: true })
  const evidence = page.getByRole('list', { name: 'Reasons' }).getByRole('link').first()
  await evidence.click()
  await page.getByText('already in your library').waitFor()
  check('evidence links to the library paper, explained as saved', true)
  await page.goto(`${APP}/papers/999999`)
  await page.getByText('This paper does not exist').waitFor()
  problems.splice(0, problems.length, ...problems.filter((text) => !text.includes('404'))) // expected here

  await page.goto(`${APP}/library`)
  await page.locator('main article').first().waitFor()
  const contributions = await page.getByRole('region', { name: 'Your contributions to the dataset' }).locator('dd').allTextContents()
  check(`contributions counted: ${contributions}`, contributions.join() === '22,1,1,1')
  await page.getByLabel('Sort by').click()
  await page.getByRole('option', { name: 'Title' }).click()
  await page.waitForTimeout(500)
  const titles = await page.locator('main article h3').allTextContents()
  check('library sorts by title', titles.join() === [...titles].sort((a, b) => a.localeCompare(b, 'en')).join())
  await shoot(page, '07_library')
  await page.locator('main article').first().getByRole('button', { name: /^Remove/ }).click()
  await page.getByText('Removed from your library').waitFor()
  // The row leaves with an animation of 0.5 to 1 s: wait for the result, not for a fixed time.
  const left = await page.waitForFunction(() => document.querySelectorAll('main article').length === 21, null, { timeout: 5000 })
    .then(() => true, () => false)
  check('a removed paper leaves the list', left)
}

async function searchTour() {
  const page = await newPage()
  await login(page, 'demo503@researchhub.local', process.env.VITE_DEMO_PASSWORD)
  await page.keyboard.press('Control+k')
  await page.getByPlaceholder('Search papers, or jump to a page').fill('social networks')
  await page.getByText('See all results for').click()
  await page.waitForURL(/search\?q=social\+networks/)
  const count = page.locator('h2[role=status]')
  await page.getByText(/papers, best match first/).waitFor()
  const before = await count.textContent()
  await page.getByLabel('Tags or keywords').fill('communities')
  await page.keyboard.press('Enter')
  await page.waitForURL(/keyword=communities/)
  await page.getByLabel('Topic', { exact: true }).click()
  await page.getByRole('option', { name: 'networks, network, social' }).click()
  await page.waitForURL(/topic=/)
  await page.locator('ul[aria-label="Search results"][aria-busy=false]').waitFor()
  await page.waitForTimeout(400)
  console.log(`     ${before} -> ${await count.textContent()}`)
  await shoot(page, '03_search_filters')
  const topics = await page.locator('ul[aria-label="Search results"] article').evaluateAll((cards) => cards.map((card) => card.textContent.includes('networks, network, social')))
  check('every result is in the chosen topic', topics.length > 0 && topics.every(Boolean))
  await page.goBack()
  await page.waitForTimeout(500)
  check('back removes only the last filter', page.url().includes('keyword=communities') && !page.url().includes('topic='))
  await page.goto(`${APP}/search`)
  await page.getByText('16,980 papers').waitFor()
  const first = await page.locator('main article h3').first().textContent()
  await page.getByRole('button', { name: 'Next' }).click()
  await page.getByText('Page 2 of 849').waitFor()
  await page.waitForTimeout(500)
  check('pagination shows other papers', await page.locator('main article h3').first().textContent() !== first)
  await page.getByLabel('Search titles and abstracts').fill('zzzzqqqq')
  await page.getByText('No paper matches').waitFor()
  check('typing resets the page', !page.url().includes('page='))
}

async function profileTour(email) {
  const page = await newPage()
  await login(page, email, PASSWORD)
  const inTopic = () => page.locator('article').evaluateAll((cards) => cards.filter((card) => card.textContent.includes('games, game, virtual')).length)
  const before = await inTopic()
  await page.getByRole('link', { name: 'Profile' }).click()
  await page.getByRole('heading', { name: 'Bubble Meter' }).waitFor()
  await shoot(page, '04_profile_bubble_meter')
  await page.getByRole('button', { name: 'Mute games, game, virtual' }).click()
  await page.getByText('Muted: games, game, virtual').waitFor()
  await page.getByRole('button', { name: 'Boost design, hci, user' }).click()
  await page.getByText('Boosted: design, hci, user').waitFor()
  await page.getByRole('heading', { name: 'Tune your interests' }).evaluate((heading) => heading.scrollIntoView({ block: 'start' }))
  await page.evaluate(() => window.scrollBy(0, -100))
  await shoot(page, '05_profile_topic_muted')
  await page.getByRole('link', { name: 'See the effect on your feed' }).click()
  await page.waitForTimeout(1800)
  const after = await inTopic()
  check(`muting empties the topic from the feed: ${before} -> ${after} papers`, before > 0 && after === 0)
  await shoot(page, '06_feed_after_mute')
  await page.goto(`${APP}/profile`)
  await page.getByRole('link', { name: 'Try Discovery mode' }).click()
  await page.waitForURL(/mode=discovery/)
  check('the Bubble Meter opens Discovery mode', true)
}

async function darkTabletTour() {
  const page = await newPage({ viewport: { width: 820, height: 1180 }, colorScheme: 'dark' })
  await login(page, 'demo503@researchhub.local', process.env.VITE_DEMO_PASSWORD)
  await page.goto(`${APP}/papers/6648`)
  await page.locator('p mark').first().waitFor()
  await shoot(page, '08_paper_dark_tablet')
}

const [first, second] = [await accountLike503(), await accountLike503()]
const results = await Promise.allSettled([paperTour(first), searchTour(), profileTour(second), darkTabletTour()])
await browser.close()
results.filter((result) => result.status === 'rejected').forEach((result) => problems.push(String(result.reason)))
console.log(problems.length ? `PROBLEMS:\n${problems.join('\n')}` : 'no problems')
process.exit(problems.length ? 1 : 0)
