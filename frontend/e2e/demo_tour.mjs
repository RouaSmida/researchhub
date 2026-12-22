/**
 * Rehearses docs/demo/DEMO_SCRIPT.md in a real browser against the Docker stack, checks what each
 * step should show, and saves the slide screenshots (1600 x 1000) to docs/slides_assets/.
 *
 *   make demo-reset                  # personas back to their starting state
 *   npm run demo:tour                # this script (web on http://localhost:8080)
 *   make demo-reset                  # undo the saves, votes, tags and picks the tour made
 *
 * The four parts follow the four recordings of the script. The personas come from
 * pipeline/seed_demo.py; their password is DEMO_PASSWORD from the repository's .env.
 */
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../../.env'))
const APP = process.env.DEMO_APP_URL ?? 'http://localhost:8080'
const OUT = path.resolve(import.meta.dirname, '../../docs/slides_assets')
const PASSWORD = process.env.DEMO_PASSWORD
const AMIRA = 'amira.demo@researchhub.local'
const YOUSSEF = 'youssef.demo@researchhub.local'
const SALMA = 'salma.demo@researchhub.local'
const problems = []

function check(name, passed) {
  console.log(passed ? 'PASS' : 'FAIL', name)
  if (!passed) problems.push(name)
}

const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })

/** A fresh browser tab (own cookies), 1600 x 1000, light theme, that records page errors. */
async function newPage() {
  const context = await browser.newContext({ viewport: { width: 1600, height: 1000 }, colorScheme: 'light' })
  const page = await context.newPage()
  page.setDefaultTimeout(20_000)
  page.on('pageerror', (error) => problems.push(`page error: ${error}`))
  page.on('console', (message) => message.type() === 'error' && problems.push(`console: ${message.text()}`))
  return page
}

async function logIn(page, email) {
  await page.goto(`${APP}/login`)
  await page.getByLabel('Email').fill(email)
  await page.getByLabel('Password').fill(PASSWORD)
  await page.getByRole('button', { name: 'Log in', exact: true }).click()
  await page.waitForURL(/feed|onboarding/)
}

async function shoot(page, name) {
  await page.waitForTimeout(800) // let animations settle
  await page.screenshot({ path: path.join(OUT, `${name}.png`) })
  console.log('     saved', `docs/slides_assets/${name}.png`)
}

/** Scrolls so that a heading sits just under the top bar. */
async function scrollToHeading(page, name) {
  await page.getByRole('heading', { name }).first().evaluate((element) => window.scrollTo(0, element.getBoundingClientRect().top + window.scrollY - 80))
  await page.waitForTimeout(400)
}

const feedText = (page) => page.locator('main p', { hasText: /^Why these\?/ }).first().innerText()
const titleOf = (card) => card.getByRole('heading', { level: 3 }).innerText()
const cards = (page) => page.getByRole('list', { name: 'Recommended papers' }).getByRole('article')

async function chooseRadio(page, group, name) {
  await page.getByRole('radiogroup', { name: group }).getByRole('radio', { name, exact: true }).click()
  await page.waitForTimeout(1500)
}

// ------------------------------------------------------------------ Part 1: how interests are identified
async function part1(page) {
  console.log('\nPart 1 — the landing page and how interests are identified (Amira)')
  await page.goto(`${APP}/`)
  await page.getByRole('heading', { name: 'What a recommendation looks like' }).waitFor()
  check('1.1 the landing page shows a real explained recommendation', await page.getByRole('list', { name: 'Why this paper' }).count() === 1)
  await shoot(page, '01_landing')

  await logIn(page, AMIRA)
  check('1.2 Amira lands on her feed', page.url().endsWith('/feed'))
  await page.goto(`${APP}/profile`)
  await page.getByRole('heading', { name: 'Keywords of your 22 papers' }).waitFor()
  check('1.3 the profile lists the keywords of her 22 papers', await page.getByRole('link', { name: 'game design', exact: true }).count() === 1)
  check('1.3 topics she reads: Human-Computer Interaction first (8 · 36%)', /Human-Computer Interaction\s*8 · 36%/.test(await page.getByRole('listitem').filter({ hasText: '36%' }).first().innerText()))
  check('1.4 Bubble Meter 62 out of 100', await page.getByRole('img', { name: 'Bubble Meter: 62 out of 100' }).count() === 1)
  check('1.4 5 of 24 research areas, 78% read in a tighter bubble', await page.getByText(/covers 5 of 24 research areas\. 78% of CiteULike researchers/).count() === 1)
  await shoot(page, '02_profile')
  await scrollToHeading(page, 'Tune your interests')
  check('1.5 HCI is boosted and Education muted',
    await page.getByRole('button', { name: 'Boost Human-Computer Interaction' }).getAttribute('aria-pressed') === 'true'
    && await page.getByRole('button', { name: 'Mute Education' }).getAttribute('aria-pressed') === 'true')
  check('1.6 two SPECTER2 interest groups', await page.getByRole('heading', { name: 'games, design, game' }).count() === 1
    && await page.getByRole('heading', { name: 'stereotypes, affective, taste' }).count() === 1)
  await page.getByRole('link', { name: 'See the effect on your feed' }).click()
  await cards(page).first().waitFor()
  check('1.7 the match bar has a "Your topics" part from the boost', await page.getByRole('list', { name: 'Colours of the match bar' }).getByText('Your topics').count() === 1)
}

// ------------------------------------------------------------------ Part 2: recommendations and explanations
async function part2(page) {
  console.log('\nPart 2 — how recommendations are generated and explained (Amira)')
  check('2.1 Hybrid and Interest are selected', await page.getByRole('radio', { name: 'Hybrid' }).isChecked() && await page.getByRole('radio', { name: 'Interest' }).isChecked())
  const hybridFirst = await titleOf(cards(page).first())
  await chooseRadio(page, 'Method', 'TF-IDF')
  const tfidfFirst = await titleOf(cards(page).first())
  check(`2.2 TF-IDF re-orders the list (first: ${tfidfFirst})`, tfidfFirst !== hybridFirst && (await feedText(page)).includes('the same distinctive words as your library'))
  await chooseRadio(page, 'Method', 'ALS')
  check('2.2 ALS explains itself: reading patterns of 5,551 researchers', (await feedText(page)).includes('the reading patterns learned from 5,551 researchers'))
  await chooseRadio(page, 'Method', 'Hybrid')
  check('2.3 back to Hybrid, same first paper as before', await titleOf(cards(page).first()) === hybridFirst)

  const first = cards(page).first()
  await first.getByRole('button', { name: /^\+\d more$/ }).click()
  check('2.4 the footnotes expand to all the reasons', await first.getByRole('list', { name: 'Why this paper' }).getByRole('listitem').count() >= 3)
  const bar = first.getByRole('button', { name: /^Match score/ })
  check(`2.5 contribution bar: ${await bar.getAttribute('aria-label')}`, /ALS \d+%, Your topics \d+%/.test(await bar.getAttribute('aria-label')))
  await bar.hover()
  await shoot(page, '03_feed_footnotes')

  await first.getByRole('heading').getByRole('button').click()
  await page.getByRole('dialog').getByRole('link', { name: 'See why, and similar papers' }).click()
  await page.getByRole('list', { name: 'Reasons' }).waitFor()
  check('2.6 the paper page highlights the shared keywords', await page.locator('mark').count() > 3)
  check('2.6 margin notes list the reasons', await page.getByRole('list', { name: 'Reasons' }).getByRole('listitem').count() >= 3)
  await shoot(page, '04_paper_margin_notes')
  await page.getByRole('button', { name: 'Yes', exact: true }).click()
  await page.waitForFunction(() => document.querySelector('button[aria-pressed="true"]')?.textContent?.trim() === 'Yes').catch(() => {})
  check('2.7 the explanation is rated helpful', await page.getByRole('button', { name: 'Yes', exact: true }).getAttribute('aria-pressed') === 'true')
}

// ------------------------------------------------------------------ Part 3: comparison and advanced strategies
async function part3(page) {
  console.log('\nPart 3 — how the approaches compare, and the advanced strategies (Amira)')
  await page.goto(`${APP}/xai`)
  await page.getByRole('list', { name: 'Top 10 of Hybrid' }).waitFor()
  for (const method of ['TF-IDF', 'SPECTER2', 'ItemKNN', 'ALS', 'Hybrid']) {
    check(`3.1 XAI Lab: top 10 of ${method}`, await page.getByRole('list', { name: `Top 10 of ${method}` }).getByRole('listitem').count() === 10)
  }
  const summary = await page.getByText(/^The five lists hold/).innerText()
  check(`3.2 ${summary.split('.')[0]}`, /The five lists hold \d+ different papers, and \d+ of them/.test(summary))
  await shoot(page, '05_xai_lab')
  await scrollToHeading(page, 'Overlap of the lists')
  check('3.3 the overlap matrix is shown', await page.getByRole('table', { name: /Jaccard overlap/ }).count() === 1)

  await page.goto(`${APP}/insights`)
  await scrollToHeading(page, 'Final results on the test split')
  const table = page.getByRole('table', { name: /^TEST: fitted on train \+ val/ })
  check('3.4 test table: Hybrid NDCG@10 0.2628 [0.2552, 0.2706]', await table.getByRole('row', { name: /^Hybrid 0\.2628 \[0\.2552, 0\.2706\]/ }).count() === 1)
  check('3.4 test table: ALS NDCG@10 0.2441 [0.2366, 0.2517]', await table.getByRole('row', { name: /^ALS 0\.2441 \[0\.2366, 0\.2517\]/ }).count() === 1)
  check('3.5 Hybrid vs ALS: +0.0187 [0.0163, 0.0210], +8%', await page.getByText('Hybrid vs ALS: NDCG@10 difference 0.0187 [0.0163, 0.0210], +8% relative', { exact: false }).count() === 1)
  await shoot(page, '09_insights_test_table')

  await scrollToHeading(page, 'Research Map')
  await page.locator('canvas').waitFor()
  check('3.6 the map marks her library (22) and her top 10', await page.getByText('Your library (22) Your current recommendations (10)', { exact: false }).count() >= 1)
  const box = await page.locator('canvas').boundingBox()
  for (let step = 0; step < 48 && await page.getByRole('tooltip').count() === 0; step++) {
    await page.mouse.move(box.x + box.width * (0.2 + (step % 8) * 0.08), box.y + box.height * (0.25 + Math.floor(step / 8) * 0.1))
    await page.waitForTimeout(60)
  }
  check('3.6 pointing at a point names its paper', await page.getByRole('tooltip').count() === 1)
  await shoot(page, '06_insights_research_map')

  await page.goto(`${APP}/feed`)
  await cards(page).first().waitFor()
  await chooseRadio(page, 'Mode', 'Diversity')
  const explore = page.getByRole('slider', { name: 'Explore' })
  await explore.focus()
  for (let press = 0; press < 3; press++) await page.keyboard.press('ArrowRight')
  await page.waitForTimeout(2000)
  check(`3.7 Diversity with Explore raised: "${(await feedText(page)).match(/Variety counts for \d+%/)?.[0]}"`, /Variety counts for [4-9]\d%/.test(await feedText(page)))
  await chooseRadio(page, 'Mode', 'Discovery')
  const newTopic = await page.getByRole('list', { name: 'Why this paper' }).getByRole('listitem').filter({ hasText: 'Outside your usual topics' }).count()
  check(`3.8 Discovery: ${newTopic} of 10 papers are a new topic for her`, newTopic >= 8)
  await shoot(page, '08_discovery')
  await chooseRadio(page, 'Mode', 'Trend')
  check('3.9 Trend mode states its weight 0.20', (await feedText(page)).includes('The trend weight is 0.20'))
}

// ------------------------------------------------------------------ Part 4: living dataset, cold start, Insights
async function part4() {
  console.log('\nPart 4 — the living dataset (Youssef), cold start and onboarding (Salma), Insights')
  const youssef = await newPage()
  await logIn(youssef, YOUSSEF)
  check('4.1 Youssef’s feed starts from his 3 papers', (await feedText(youssef)).includes('It starts from the 3 papers in your library'))
  await youssef.goto(`${APP}/library`)
  const counter = youssef.getByRole('region', { name: 'Your contributions to the dataset' })
  const value = async (term) => Number(await counter.getByRole('term').filter({ hasText: term }).locator('xpath=following-sibling::dd[1]').innerText())
  const before = { saves: await value('Saved papers'), votes: await value('Votes'), tags: await value('Added tags') }
  check(`4.2 counter before: ${JSON.stringify(before)}`, before.saves === 3 && before.votes === 0 && before.tags === 0)

  await youssef.goto(`${APP}/feed`)
  const card = cards(youssef).first()
  const title = await titleOf(card)
  await card.getByRole('button', { name: 'Save', exact: true }).click()
  await card.getByRole('button', { name: 'Thumbs up' }).click()
  await youssef.waitForTimeout(800)
  await card.getByRole('heading').getByRole('button').click()
  await youssef.getByRole('dialog').getByRole('link', { name: 'See why, and similar papers' }).click()
  await youssef.getByLabel('New tag').fill('demo recsys')
  await youssef.getByRole('button', { name: 'Add', exact: true }).click()
  await youssef.getByRole('link', { name: '#demo recsys' }).waitFor()
  check(`4.3 saved, upvoted and tagged “${title}”`, true)
  await youssef.goto(`${APP}/library`)
  await counter.waitFor()
  const after = { saves: await value('Saved papers'), votes: await value('Votes'), tags: await value('Added tags') }
  check(`4.4 counter after: ${JSON.stringify(after)}`, after.saves === 4 && after.votes === 1 && after.tags === 1)
  await youssef.close()

  const salma = await newPage()
  await logIn(salma, SALMA)
  check('4.5 Salma (no saves, 3 topics) goes straight to the feed', salma.url().endsWith('/feed'))
  check('4.5 cold start: papers come from the 3 topics she chose', (await feedText(salma)).includes('Your library is empty, so these papers come from the 3 topics you chose'))
  check('4.5 the method and mode controls are disabled', await salma.getByRole('radio', { name: 'Hybrid' }).isDisabled())
  await salma.goto(`${APP}/onboarding`)
  await salma.getByRole('heading', { name: 'Pick 3 papers you like' }).waitFor()
  check('4.6 her 3 topics are already chosen', await salma.locator('button[aria-pressed="true"]').count() === 3)
  const picks = salma.getByRole('list', { name: /^Suggested papers in / }).getByRole('button', { name: /^Pick / })
  await picks.first().waitFor()
  await shoot(salma, '07_onboarding')
  for (let pick = 0; pick < 3; pick++) {
    await picks.first().click()
    await salma.waitForTimeout(300)
  }
  check('4.7 three papers picked', await salma.getByRole('list', { name: 'Papers you picked' }).getByRole('listitem').count() === 3)
  await salma.getByRole('button', { name: /Show my recommendations/ }).click()
  await salma.waitForURL(/feed/)
  await cards(salma).first().waitFor()
  check('4.8 the feed now starts from her 3 papers, with all methods enabled',
    (await feedText(salma)).includes('It starts from the 3 papers in your library') && !(await salma.getByRole('radio', { name: 'Hybrid' }).isDisabled()))
  await salma.goto(`${APP}/insights`)
  await salma.getByRole('heading', { name: 'Papers per year and field trends' }).waitFor()
  check('4.9 Insights: emerging subfields and the backtest are shown', await salma.getByRole('table', { name: /^Top 10 subfields by trend score/ }).count() === 1
    && await salma.getByText(/The trend signal is weak/).count() === 1)
  await scrollToHeading(salma, 'Research Map')
  check('4.10 the map marks her 3 new papers', await salma.getByText('Your library (3)', { exact: false }).count() >= 1)
  await salma.close()
}

const amira = await newPage()
await part1(amira)
await part2(amira)
await part3(amira)
await amira.close()
await part4()
await browser.close()

console.log(problems.length ? `\n${problems.length} problem(s):\n- ${problems.join('\n- ')}` : '\nall steps passed')
process.exit(problems.length ? 1 : 0)
