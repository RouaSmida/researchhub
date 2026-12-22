/**
 * Takes the screenshots of the technical report: tight crops at 2x resolution, so their text stays
 * readable at print size. Researcher 503 (the report's running example) on the Docker stack.
 *
 *   npm run report:screenshots       # then: python pipeline/report_figures.py xai ; make report
 *
 * Writes docs/figures/report/screens/<name>.png and crops.json, which records for each crop its width in
 * CSS pixels and the smallest font size inside it. docs/report/latex/check_figures.py turns these into
 * the printed font size (smallest px x printed width / crop width) and fails below 7 pt.
 */
import fs from 'node:fs'
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../../.env'))
const APP = process.env.DEMO_APP_URL ?? 'http://localhost:8080'
const OUT = path.resolve(import.meta.dirname, '../../docs/figures/report/screens')
const SCALE = 2
const crops = {}
fs.mkdirSync(OUT, { recursive: true })

const browser = await chromium.launch()

async function logIn(width) {
  const context = await browser.newContext({ viewport: { width, height: 1000 }, deviceScaleFactor: SCALE, colorScheme: 'light' })
  const page = await context.newPage()
  page.setDefaultTimeout(20_000)
  await page.goto(`${APP}/login`)
  await page.getByLabel('Email').fill('demo503@researchhub.local')
  await page.getByLabel('Password').fill(process.env.DEMO_PASSWORD)
  await page.getByRole('button', { name: 'Log in', exact: true }).click()
  await page.waitForURL(/feed/)
  return page
}

/** The smallest computed font size (px) of any visible text that lies inside the clip. */
function smallestFont(page, clip) {
  return page.evaluate((box) => {
    let smallest = { size: Infinity, text: '' }
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    while (walker.nextNode()) {
      const node = walker.currentNode
      if (!node.textContent.trim()) continue
      const range = document.createRange()
      range.selectNodeContents(node)
      for (const rect of range.getClientRects()) {
        const inside = rect.width > 0 && rect.left < box.x + box.width && rect.right > box.x && rect.top < box.y + box.height && rect.bottom > box.y
        if (!inside) continue
        const style = getComputedStyle(node.parentElement)
        if (style.visibility === 'hidden' || Number(style.opacity) === 0) continue
        const size = parseFloat(style.fontSize)
        if (size < smallest.size) smallest = { size, text: node.textContent.trim().slice(0, 50) }
      }
    }
    return smallest
  }, clip)
}

async function crop(page, name, clip) {
  const rounded = { x: Math.floor(clip.x), y: Math.floor(clip.y), width: Math.ceil(clip.width), height: Math.ceil(clip.height) }
  await page.waitForTimeout(500)
  await page.screenshot({ path: path.join(OUT, `${name}.png`), clip: rounded })
  const smallest = await smallestFont(page, rounded)
  crops[name] = { file: `screens/${name}.png`, css_width: rounded.width, css_height: rounded.height, min_font_px: smallest.size, smallest_text: smallest.text, device_scale: SCALE }
  console.log(`${name.padEnd(12)} ${rounded.width} x ${rounded.height} css px, smallest text ${smallest.size} px (“${smallest.text}”)`)
}

/** Scrolls an element to 120 px below the top of the viewport (under the sticky bar). */
async function bringToTop(page, locator) {
  await locator.evaluate((element) => window.scrollTo(0, element.getBoundingClientRect().top + window.scrollY - 120))
  await page.waitForTimeout(300)
}

const pad = (box, by) => ({ x: box.x - by, y: box.y - by, width: box.width + 2 * by, height: box.height + 2 * by })

// 1. One feed card with all its footnotes and the contribution bar (no tooltip: it would hide the footnotes).
{
  const page = await logIn(1100)
  const card = page.getByRole('list', { name: 'Recommended papers' }).getByRole('article').first()
  await card.waitFor()
  await card.getByRole('button', { name: /^\+\d more$/ }).click()
  await bringToTop(page, card)
  await crop(page, 'feed_card', pad(await card.boundingBox(), 6))
  await page.context().close()
}

// 2. The paper page: abstract with highlighted keywords and the margin notes.
{
  const page = await logIn(1100)
  await page.goto(`${APP}/papers/10428?strategy=hybrid&mode=interest`)
  const notes = page.getByRole('list', { name: 'Reasons' })
  await notes.waitFor()
  const abstract = page.getByRole('heading', { name: 'Abstract', exact: true })
  await bringToTop(page, abstract)
  const a = await abstract.boundingBox()
  const n = await notes.boundingBox()
  const third = await notes.getByRole('listitem').nth(2).boundingBox()
  await crop(page, 'paper_page', pad({ x: a.x, y: a.y, width: n.x + n.width - a.x, height: third.y + third.height - a.y }, 8))
  await page.context().close()
}

// 3. The XAI Lab: the top 4 of TF-IDF + SPECTER2 and of ALS + Hybrid (joined by report_figures.py).
{
  const page = await logIn(1280)
  await page.goto(`${APP}/xai`)
  await page.getByRole('list', { name: 'Top 10 of Hybrid' }).waitFor()
  const summary = await page.getByText(/^The five lists hold/).innerText()
  console.log('XAI Lab:', summary.split('.')[0])
  const region = (name) => page.getByRole('region', { name, exact: true })
  await bringToTop(page, region('TF-IDF'))
  let bottom = 0
  for (const name of ['TF-IDF', 'SPECTER2', 'ALS', 'Hybrid']) {
    const fourth = await region(name).getByRole('listitem').nth(3).boundingBox()
    bottom = Math.max(bottom, fourth.y + fourth.height)
  }
  for (const [name, first, second] of [['xai_left', 'TF-IDF', 'SPECTER2'], ['xai_right', 'ALS', 'Hybrid']]) {
    const a = await region(first).boundingBox()
    const b = await region(second).boundingBox()
    await crop(page, name, { x: a.x - 3, y: a.y - 3, width: b.x + b.width - a.x + 8, height: bottom - a.y + 12 })
  }
  await page.context().close()
}

await browser.close()
fs.writeFileSync(path.join(OUT, 'crops.json'), JSON.stringify(crops, null, 2))
console.log('wrote docs/figures/report/screens/crops.json')
