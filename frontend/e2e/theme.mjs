/**
 * The "Annotated preprint" theme in a real browser: saves docs/screenshots/theme_*.png and checks the
 * rules of the theme on every page. Run: npm run screenshots:theme (same needs as stage10.mjs).
 *
 * Read-only: it signs in with the admin and demo accounts of the root .env and writes nothing.
 */
import path from 'node:path'
import { chromium } from 'playwright'

process.loadEnvFile(path.resolve(import.meta.dirname, '../../.env'))
const APP = 'http://localhost:5173'
const OUT = path.resolve(import.meta.dirname, '../../docs/screenshots')
const ADMIN = [process.env.ADMIN_EMAIL, process.env.ADMIN_PASSWORD]
const DEMO = ['demo503@researchhub.local', process.env.DEMO_PASSWORD]
const problems = []

function check(name, failures) {
  console.log(failures.length ? 'FAIL' : 'PASS', name)
  if (failures.length) problems.push(`${name}: ${failures.slice(0, 5).join(' | ')}`)
}

/** Runs in the page: texts with no sheet behind them, and texts with a contrast under 4.5:1 (3:1 when large). */
function auditText() {
  const canvas = document.createElement('canvas').getContext('2d', { willReadFrequently: true })
  const rgba = (colour) => {
    canvas.clearRect(0, 0, 1, 1)
    canvas.fillStyle = colour
    canvas.fillRect(0, 0, 1, 1)
    const [r, g, b, a] = canvas.getImageData(0, 0, 1, 1).data
    return [r, g, b, a / 255]
  }
  const luminance = (rgb) => rgb.slice(0, 3).map((v) => v / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
    .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0)
  const over = (top, under) => [0, 1, 2].map((i) => top[i] * top[3] + under[i] * (1 - top[3])).concat(1)
  const bare = []
  const faint = []
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  while (walker.nextNode()) {
    const element = walker.currentNode.parentElement
    const text = walker.currentNode.textContent.trim()
    if (!text || element.closest('script, style, option, .sr-only, .notebook, [disabled], [data-disabled], [aria-hidden=true]') || !element.checkVisibility()) continue
    const layers = []
    let opaque = false
    for (let node = element; node && node !== document.documentElement; node = node.parentElement) {
      if (parseFloat(getComputedStyle(node).opacity) < 0.6) { opaque = null; break } // a control that is switched off
      if (node === document.body) break
      const colour = rgba(getComputedStyle(node).backgroundColor)
      if (colour[3] > 0) layers.push(colour)
      if (colour[3] > 0.99) { opaque = true; break }
    }
    if (opaque === null) continue
    if (!opaque) { bare.push(text.slice(0, 40)); continue }
    const background = layers.reduceRight((under, top) => (under ? over(top, under) : top), null)
    const style = getComputedStyle(element)
    const [a, b] = [luminance(over(rgba(style.color), background)), luminance(background)].sort((x, y) => y - x)
    const ratio = (a + 0.05) / (b + 0.05)
    if (ratio < (parseFloat(style.fontSize) >= 24 ? 3 : 4.5)) faint.push(`${text.slice(0, 30)} ${ratio.toFixed(2)}`)
  }
  return { bare: [...new Set(bare)], faint: [...new Set(faint)] }
}

const browser = await chromium.launch()
async function newPage(options = {}) {
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 1000 }, colorScheme: 'light', ...options })).newPage()
  page.setDefaultTimeout(12_000)
  page.on('pageerror', (error) => problems.push(String(error)))
  page.on('console', (message) => message.type() === 'error' && problems.push(message.text()))
  return page
}
async function login(page, [email, password]) {
  await page.goto(`${APP}/login`)
  await page.getByLabel('Email').fill(email)
  await page.getByLabel('Password').fill(password)
  await page.getByRole('button', { name: 'Log in', exact: true }).click()
  await page.waitForURL(/feed|onboarding/)
}
async function visit(page, route, ready, name) {
  await page.goto(APP + route)
  await ready(page)
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(700)
  if (name) await page.screenshot({ path: path.join(OUT, `theme_${name}.png`) })
  const { bare, faint } = await page.evaluate(auditText)
  const where = `${route}${name ? ` (${name})` : ''}`
  check(`${where}: every text is on a sheet`, bare)
  check(`${where}: text contrast`, faint)
}
const cards = (page) => page.locator('article').nth(9).waitFor()
const heading = (name) => (page) => page.getByRole('heading', { name }).first().waitFor()
const paperReady = async (page) => {
  await page.locator('p mark').first().waitFor()
  await page.getByRole('list', { name: 'Reasons' }).waitFor()
}

async function publicPages(suffix, options) {
  const page = await newPage(options)
  await visit(page, '/', heading('ResearchHub'), `landing${suffix}`)
  await visit(page, '/login', heading('Welcome back'))
  await visit(page, '/register', heading(/account/i))
}
async function researcherPages(suffix, options) {
  const page = await newPage(options)
  await login(page, DEMO)
  await visit(page, '/feed', cards, `feed${suffix}`)
  await visit(page, '/papers/6648', paperReady, `paper${suffix}`)
  await visit(page, '/search?q=social+networks', cards)
  await visit(page, '/library', cards)
  await visit(page, '/profile', heading('Bubble Meter'))
  await visit(page, '/onboarding', heading('What do you work on?'))
  await visit(page, '/insights', heading('Insights'))
}
async function labPages(suffix, options) {
  const page = await newPage(options)
  await login(page, ADMIN)
  await visit(page, '/xai', cards, `xai_lab${suffix}`)
}
async function smallAndStill() {
  const page = await newPage({ viewport: { width: 390, height: 844 }, reducedMotion: 'reduce' })
  await login(page, DEMO)
  const moving = await page.locator('.ink-square').evaluateAll((all) => all.filter((square) => getComputedStyle(square).animationName !== 'none').length)
  check('reduced motion stops the squares', moving ? [`${moving} still move`] : [])
  await visit(page, '/papers/6648', paperReady, 'paper_phone')
  const [text, notes] = [await page.locator('[data-annotated-text]').boundingBox(), await page.getByRole('list', { name: 'Reasons' }).boundingBox()]
  check('on a phone the notes come after the text', notes.y > text.y + text.height ? [] : ['notes are not below'])
  const wide = []
  for (const route of ['/', '/feed', '/papers/6648', '/search', '/library', '/profile', '/xai']) {
    await page.goto(APP + route)
    await page.locator('h1').first().waitFor()
    await page.waitForTimeout(600)
    if (await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) wide.push(route)
  }
  check('no page scrolls sideways on a phone', wide)
  await page.emulateMedia({ media: 'print' })
  check('the background is not printed', await page.locator('.notebook').isVisible() ? ['visible'] : [])
}

const dark = { colorScheme: 'dark' }
const results = await Promise.allSettled([
  publicPages('', {}), researcherPages('', {}), labPages('', {}), smallAndStill(),
  publicPages('_dark', dark), researcherPages('_dark', dark), labPages('_dark', dark),
])
await browser.close()
results.filter((result) => result.status === 'rejected').forEach((result) => problems.push(String(result.reason)))
console.log(problems.length ? `PROBLEMS:\n${problems.join('\n')}` : 'no problems')
process.exit(problems.length ? 1 : 0)
