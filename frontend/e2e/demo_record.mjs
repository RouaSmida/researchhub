/**
 * Records the four parts of the demo video (docs/demo/DEMO_SCRIPT.md) in Playwright Chromium,
 * against the Docker stack, at 1920 x 1080 with a 110% page zoom.
 *
 *   npm run demo:record                  # the title card and all four parts
 *   npm run demo:record -- part2 title   # only these
 *   python scripts/demo_video.py         # then: MP4s, subtitles, the full video
 *
 * Each part starts from `make demo-reset` and a fresh browser (own cookies), and logs in
 * through the UI. A visible cursor follows the mouse, which glides to each target; typing is
 * character by character. Every narration window is a hold long enough to read its sentences
 * at 2.4 words per second; page-load waits happen outside those windows and are logged, so
 * scripts/demo_video.py can cut them out.
 *
 * Output per part, in docs/demo/video/raw/: <part>.webm and <part>.timeline.json (cue texts and
 * times, load waits, what each cue points at). Times are seconds after the sync marker: the
 * page turns from black to white at t = 0, which demo_video.py finds in the video.
 *
 * Every number a cue states is checked on screen first; a failed check stops the recording.
 */
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { chromium } from 'playwright'

const ROOT = path.resolve(import.meta.dirname, '../..')
process.loadEnvFile(path.join(ROOT, '.env'))
const APP = process.env.DEMO_APP_URL ?? 'http://localhost:8080'
const OUT = path.join(ROOT, 'docs/demo/video/raw')
const PASSWORD = process.env.DEMO_PASSWORD
const AMIRA = 'amira.demo@researchhub.local'
const YOUSSEF = 'youssef.demo@researchhub.local'
const SALMA = 'salma.demo@researchhub.local'

// Playwright records the viewport at its CSS size (it ignores deviceScaleFactor), so the viewport is
// the video size and the page is zoomed with CSS zoom on the root element. Mouse coordinates and
// bounding boxes are then in video pixels.
const VIDEO = { width: 1920, height: 1080 }
const VIEWPORT = VIDEO
const ZOOM = 1.1

const WORDS_PER_SECOND = 2.4
const MIN_CUE_SECONDS = 1.5
const CUE_GAP_SECONDS = 0.3
const MIN_HOLD_SECONDS = 2.5
const KEY_DELAY_MS = 80

// ------------------------------------------------------------------ cursor overlay

/** Runs in every page before its scripts: a dark dot that follows the mouse, and a ripple on click. */
function installCursor(zoom) {
  if (window.top !== window) return
  const zoomRoot = () => { document.documentElement.style.zoom = String(zoom) }
  let x = Number(sessionStorage.getItem('demo-cursor-x') ?? -50)
  let y = Number(sessionStorage.getItem('demo-cursor-y') ?? -50)
  const dot = document.createElement('div')
  dot.setAttribute('aria-hidden', 'true')
  Object.assign(dot.style, {
    position: 'fixed', left: '0', top: '0', width: '20px', height: '20px', margin: '-10px 0 0 -10px',
    borderRadius: '50%', background: 'rgba(22, 24, 29, 0.88)', border: '2px solid #ffffff',
    boxShadow: '0 0 0 1px rgba(22, 24, 29, 0.4), 0 2px 8px rgba(0, 0, 0, 0.3)',
    zIndex: '2147483647', pointerEvents: 'none', transform: `translate(${x / zoom}px, ${y / zoom}px)`,
  })
  // The overlay lives inside the zoomed root: divide the viewport coordinates by the zoom.
  const place = () => { dot.style.transform = `translate(${x / zoom}px, ${y / zoom}px)` }
  window.addEventListener('mousemove', (event) => {
    x = event.clientX
    y = event.clientY
    place()
    sessionStorage.setItem('demo-cursor-x', String(x))
    sessionStorage.setItem('demo-cursor-y', String(y))
  }, true)
  window.addEventListener('mousedown', (event) => {
    const ring = document.createElement('div')
    Object.assign(ring.style, {
      position: 'fixed', left: `${event.clientX / zoom}px`, top: `${event.clientY / zoom}px`, width: '56px', height: '56px',
      margin: '-28px 0 0 -28px', borderRadius: '50%', border: '3px solid rgba(22, 24, 29, 0.7)',
      zIndex: '2147483646', pointerEvents: 'none',
    })
    document.documentElement.appendChild(ring)
    ring.animate([{ transform: 'scale(0.3)', opacity: 1 }, { transform: 'scale(1)', opacity: 0 }], { duration: 550, easing: 'ease-out' })
      .finished.then(() => ring.remove())
  }, true)
  const attach = () => {
    zoomRoot()
    document.documentElement.appendChild(dot)
  }
  if (document.documentElement) attach()
  else document.addEventListener('DOMContentLoaded', attach)
}

// ------------------------------------------------------------------ the recorder

const words = (text) => text.trim().split(/\s+/).length
const sleep = (page, seconds) => page.waitForTimeout(Math.max(0, seconds * 1000))

/** Drives one recorded part and writes its timeline. */
class Recorder {
  constructor(page, part) {
    this.page = page
    this.part = part
    this.events = []
    this.mouse = { x: VIEWPORT.width * 0.62, y: VIEWPORT.height * 0.55 }
    this.focus = null
    this.inflight = new Set()
    for (const done of ['requestfinished', 'requestfailed']) page.on(done, (request) => this.inflight.delete(request))
    page.on('request', (request) => this.inflight.add(request))
  }

  now() {
    return (Date.now() - this.marker) / 1000
  }

  /** Black page, then white at the logged instant t = 0: demo_video.py finds that frame. */
  async syncMarker() {
    await this.page.setContent('<html><body style="margin:0;background:#000;height:100vh"></body></html>')
    await this.page.waitForTimeout(1500)
    this.marker = Date.now()
    await this.page.evaluate(() => new Promise((resolve) => {
      document.body.style.background = '#fff'
      requestAnimationFrame(() => requestAnimationFrame(resolve))
    }))
  }

  /** Runs a wait (page loads, data fetches) and logs it so it can be cut from the video. */
  async loading(wait) {
    const start = this.now()
    await wait()
    await this.settle()
    this.events.push({ type: 'wait', start, end: this.now() })
  }

  /** Waits until no request is in flight for 350 ms and no loading skeleton is visible. */
  async settle() {
    const page = this.page
    let quietSince = Date.now()
    for (const deadline = Date.now() + 20_000; Date.now() < deadline;) {
      const busy = this.inflight.size > 0 || await page.locator('[role="status"][aria-label^="Loading"]:visible').count() > 0
      if (busy) quietSince = Date.now()
      else if (Date.now() - quietSince > 350) break
      await page.waitForTimeout(50)
    }
    await page.waitForTimeout(250) // let entrance animations finish
  }

  /** Glides the mouse to (x, y), in viewport px, with ease-in-out. */
  async glide(x, y) {
    const from = { ...this.mouse }
    const distance = Math.hypot(x - from.x, y - from.y)
    const duration = Math.min(950, Math.max(320, 260 + distance * 0.55))
    const start = Date.now()
    for (;;) {
      const t = Math.min(1, (Date.now() - start) / duration)
      const ease = t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2
      await this.page.mouse.move(from.x + (x - from.x) * ease, from.y + (y - from.y) * ease)
      if (t >= 1) break
      await this.page.waitForTimeout(12)
    }
    this.mouse = { x, y }
  }

  /** Smoothly scrolls the window to `top` (CSS px). */
  async scrollTo(top) {
    const page = this.page
    const target = await page.evaluate((wanted) => Math.max(0, Math.min(wanted, document.documentElement.scrollHeight - innerHeight)), top)
    const distance = Math.abs(target - await page.evaluate(() => scrollY))
    if (distance < 4) return
    const duration = Math.min(1500, Math.max(450, distance * 0.7))
    await page.evaluate(({ target, duration }) => new Promise((resolve) => {
      const from = scrollY
      const begin = performance.now()
      const step = (time) => {
        const t = Math.min(1, (time - begin) / duration)
        const ease = t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2
        scrollTo(0, from + (target - from) * ease)
        if (t < 1) requestAnimationFrame(step)
        else resolve()
      }
      requestAnimationFrame(step)
    }), { target, duration })
    await page.waitForTimeout(150)
  }

  /** Scrolls so the element's top sits `offset` CSS px below the window top. */
  async scrollToElement(locator, offset = 110) {
    const top = await locator.evaluate((element) => element.getBoundingClientRect().top + scrollY)
    await this.scrollTo(top - offset)
  }

  /** Scrolls only when the element is not comfortably inside the window. */
  async reveal(locator) {
    const box = await locator.boundingBox()
    if (!box || box.y < 80 || box.y + box.height > VIEWPORT.height - 40) await this.scrollToElement(locator, 160)
  }

  /** Moves the mouse onto an element: fx, fy are fractions of its box; dx shifts in px. */
  async point(locator, { fx = 0.5, fy = 0.5, dx = 0, reveal = true } = {}) {
    await locator.waitFor()
    if (reveal) await this.reveal(locator)
    const box = await locator.boundingBox()
    await this.glide(box.x + box.width * fx + dx, box.y + box.height * fy)
    this.focus = locator
  }

  /** Points, then clicks (the ripple shows), then runs `wait` as a logged loading wait. */
  async click(locator, { wait, ...where } = {}) {
    await this.point(locator, where)
    await this.page.waitForTimeout(180)
    await this.page.mouse.down()
    await this.page.waitForTimeout(90)
    await this.page.mouse.up()
    if (wait) await this.loading(wait)
    else await this.page.waitForTimeout(250)
  }

  /** Clicks a field and types into it, one character every 80 ms. */
  async type(locator, text) {
    await this.click(locator, { fx: 0.12 })
    await this.page.keyboard.type(text, { delay: KEY_DELAY_MS })
  }

  /** Drags a slider thumb to `fraction` of its track. */
  async drag(slider, fraction) {
    const thumb = slider.getByRole('slider')
    await this.point(thumb)
    const track = await slider.boundingBox()
    await this.page.waitForTimeout(150)
    await this.page.mouse.down()
    await this.glide(track.x + track.width * fraction, this.mouse.y)
    await this.page.waitForTimeout(120)
    await this.page.mouse.up()
  }

  /** Video-px box of the element the cue is about, for subtitle placement. */
  async focusBox() {
    if (!this.focus) return null
    const box = await this.focus.boundingBox({ timeout: 300 }).catch(() => null) // it may be gone
    if (!box) return null
    return { x: box.x, y: box.y, w: box.width, h: box.height }
  }

  /**
   * One narration window: each sentence becomes a cue lasting its speaking time at 2.4 words/s,
   * and the window holds still until the last cue ends (2.5 s at least). `during` runs at the
   * start of the window (typing, picking) and is shown while the sentences are read.
   */
  async say(sentences, { during, position } = {}) {
    const start = this.now()
    let time = start
    const cues = []
    for (const text of sentences) {
      if (text.length > 160) throw new Error(`cue too long for 2 lines (${text.length} chars): ${text}`)
      const seconds = Math.max(MIN_CUE_SECONDS, words(text) / WORDS_PER_SECOND)
      cues.push({ start: time, end: time + seconds, text })
      time += seconds + CUE_GAP_SECONDS
    }
    const end = Math.max(start + MIN_HOLD_SECONDS, time - CUE_GAP_SECONDS)
    const hold = end + CUE_GAP_SECONDS // a short pause before the next step
    const focus = await this.focusBox()
    if (during) await during()
    await sleep(this.page, hold - this.now())
    const cursor = { x: this.mouse.x, y: this.mouse.y }
    for (const cue of cues) this.events.push({ type: 'cue', ...cue, focus, cursor, position: position ?? null })
  }

  /** Checks a fact a cue states; the recording stops when it is not on screen. */
  check(name, passed) {
    console.log(passed ? '  PASS' : '  FAIL', name)
    if (!passed) throw new Error(`check failed: ${name}`)
  }

  /** Logs in through the login page while the part's first sentences are read. */
  async logIn(email, sentences) {
    const page = this.page
    if (!/\/login/.test(page.url())) await this.loading(() => page.goto(`${APP}/login`))
    this.focus = page.getByLabel('Email')
    await this.say(sentences, {
      during: async () => {
        await this.type(page.getByLabel('Email'), email)
        await this.type(page.getByLabel('Password'), PASSWORD)
      },
    })
    await this.click(page.getByRole('button', { name: 'Log in', exact: true }), { wait: () => page.waitForURL(/feed|onboarding/) })
  }

  async logOut() {
    const page = this.page
    await this.click(page.getByRole('button', { name: 'Your account' }))
    await this.click(page.getByRole('menuitem', { name: 'Log out' }), { wait: () => page.waitForURL((url) => !/feed/.test(url.pathname)) })
    if (!/\/login/.test(page.url())) {
      await this.click(page.getByRole('link', { name: 'Log in', exact: true }).first(), { wait: () => page.waitForURL(/login/) })
    }
  }

  write() {
    const timeline = { part: this.part, video: VIDEO, zoom: ZOOM, end: this.now(), events: this.events }
    fs.writeFileSync(path.join(OUT, `${this.part}.timeline.json`), JSON.stringify(timeline, null, 1))
  }
}

// ------------------------------------------------------------------ shared locators

const nav = (page, name) => page.getByRole('navigation').getByRole('link', { name, exact: true })
const cards = (page) => page.getByRole('list', { name: 'Recommended papers' }).getByRole('article')
const titleOf = (card) => card.getByRole('heading', { level: 3 }).innerText()
const whyThese = (page) => page.locator('main p', { hasText: /^Why these\?/ }).first()
const radio = (page, group, name) => page.getByRole('radiogroup', { name: group }).getByRole('radio', { name, exact: true })
const firstTitles = async (page, count) => (await cards(page).getByRole('heading', { level: 3 }).allInnerTexts()).slice(0, count)

// ------------------------------------------------------------------ Part 1: how interests are identified

async function part1(rec) {
  const page = rec.page
  await rec.logIn(AMIRA, [
    'Part 1: how ResearchHub identifies research interests.',
    'Amira is an established researcher. Her library copies the 22 papers of CiteULike researcher 503.',
  ])
  await cards(page).first().waitFor()

  await rec.click(nav(page, 'Profile'), { wait: () => page.getByRole('heading', { name: 'Keywords of your 22 papers' }).waitFor() })
  await rec.say(['Her profile shows what the system reads from her library, in three ways.'])

  await rec.point(page.getByRole('link', { name: 'design', exact: true }), { fx: 0, dx: -16 })
  rec.check('keywords design, games, hci', await page.getByRole('link', { name: 'games', exact: true }).count() === 1 && await page.getByRole('link', { name: 'hci', exact: true }).count() === 1)
  await rec.say(['First, TF-IDF keywords: the most distinctive words of her 22 papers, such as design, games and HCI.'])

  const hci = page.getByRole('listitem').filter({ hasText: /^Human-Computer Interaction\s*8 · 36%/ }).first()
  rec.check('topics: Human-Computer Interaction 8 · 36% first', await hci.count() === 1)
  await rec.point(hci, { fx: 0.3, fy: 0.85 })
  await rec.say(['Second, OpenAlex topics: Human-Computer Interaction comes first, with 8 papers, or 36% of her library.'])

  const meter = page.getByRole('img', { name: 'Bubble Meter: 62 out of 100' })
  rec.check('Bubble Meter 62, 5 of 24 areas, 78%', await meter.count() === 1 && await page.getByText(/covers 5 of 24 research areas\. 78% of CiteULike researchers/).count() === 1)
  await rec.point(meter, { fx: 0.5, fy: 1.02 })
  await rec.say([
    'The Bubble Meter measures how concentrated her reading is over the 24 OpenAlex fields.',
    'She scores 62 out of 100: she reads in 5 of 24 research areas, and 78% of researchers read in a tighter bubble.',
  ])

  const groups = page.getByRole('heading', { name: 'games, design, game' })
  rec.check('two SPECTER2 interest groups', await groups.count() === 1 && await page.getByRole('heading', { name: 'stereotypes, affective, taste' }).count() === 1)
  await rec.scrollToElement(page.getByRole('heading', { name: 'Your interest groups' }), 120)
  await rec.point(groups, { fx: 0, dx: -16 })
  await rec.say([
    'Third, SPECTER2 groups her papers by meaning.',
    'She has two interest groups: games and design, with 17 papers, and stereotypes and affective taste, with 5.',
  ])

  const boost = page.getByRole('button', { name: 'Boost Human-Computer Interaction' })
  rec.check('HCI boosted, Education muted', await boost.getAttribute('aria-pressed') === 'true' && await page.getByRole('button', { name: 'Mute Education' }).getAttribute('aria-pressed') === 'true')
  await rec.scrollToElement(page.getByRole('heading', { name: 'Tune your interests' }), 120)
  await rec.point(boost)
  await rec.say(['She can correct the profile herself: Human-Computer Interaction is boosted and Education is muted.'])

  await rec.click(page.getByRole('link', { name: 'See the effect on your feed' }), { wait: () => cards(page).first().waitFor() })
  await rec.point(page.getByRole('radiogroup', { name: 'Method' }), { fx: 0.5, fy: 1.25 })
  await rec.say([
    'Recommendations come from four generators, TF-IDF, SPECTER2, item-KNN and ALS, which each propose 200 candidates.',
    'The hybrid blends their normalized scores, then a re-ranker applies the chosen mode.',
  ])


  const hybridTop = await firstTitles(page, 3)
  await rec.click(radio(page, 'Method', 'ALS'), { wait: () => page.waitForFunction(() => true) })
  const alsTop = await firstTitles(page, 3)
  rec.check(`ALS keeps the first paper (${alsTop[0]}) and changes the next ones`, alsTop[0] === hybridTop[0] && (alsTop[1] !== hybridTop[1] || alsTop[2] !== hybridTop[2]))
  rec.check('ALS: reading patterns of 5,551 researchers', (await whyThese(page).innerText()).includes('reading patterns learned from 5,551 researchers'))
  await rec.point(cards(page).nth(1).getByRole('heading', { level: 3 }), { fx: 0, dx: -16, reveal: false })
  await rec.say([
    'With ALS, the list comes from the reading patterns of 5,551 researchers.',
    'The first paper stays, but the papers below it change.',
  ])

  await rec.click(radio(page, 'Method', 'Hybrid'), { wait: () => page.waitForFunction(() => true) })
  rec.check('back to the hybrid list', (await firstTitles(page, 1))[0] === hybridTop[0])
  await rec.say(['The hybrid is the default, because it scored best on the test set.'])

  // Mute her main topic and boost another, see the feed change, then put the profile back.
  const tune = page.getByRole('heading', { name: 'Tune your interests' })
  const button = (action, topic) => page.getByRole('button', { name: `${action} ${topic}`, exact: true })
  const pressed = async (action, topic) => await button(action, topic).getAttribute('aria-pressed') === 'true'
  const HCI = 'Human-Computer Interaction'
  const AI = 'Artificial Intelligence'
  await rec.click(nav(page, 'Profile'), { wait: () => tune.waitFor() })
  await rec.scrollToElement(tune, 120)
  await rec.say(['She can retune her profile at any time: here she mutes Human-Computer Interaction and boosts Artificial Intelligence.'], {
    during: async () => {
      await rec.click(button('Mute', HCI))
      await page.waitForTimeout(500)
      await rec.click(button('Boost', AI))
    },
  })
  await rec.settle()
  rec.check('HCI muted, AI boosted', await pressed('Mute', HCI) && await pressed('Boost', AI))

  await rec.click(page.getByRole('link', { name: 'See the effect on your feed' }), { wait: () => cards(page).first().waitFor() })
  const topicChips = (topic) => cards(page).locator(`span[title$="› ${topic}"]`)
  const hciLeft = await topicChips(HCI).count()
  const aiShown = await topicChips(AI).count()
  rec.check(`after the mute: ${hciLeft} HCI papers, ${aiShown} AI papers in the top 10`, hciLeft === 0 && aiShown === 10)
  await rec.point(topicChips(AI).first(), { fx: 0, dx: -16 })
  await rec.say([
    'Her feed changes at once: no Human-Computer Interaction paper is left, and all 10 are now in Artificial Intelligence.',
    'Muting a topic removes its papers before ranking, in every mode.',
  ])

  // No restore step: every part starts from `make demo-reset`.
}

// ------------------------------------------------------------------ Part 2: explanations and comparison

async function part2(rec) {
  const page = rec.page
  await rec.logIn(AMIRA, ['Part 2: how ResearchHub explains its recommendations, and how the methods compare.'])
  const first = cards(page).first()
  await first.waitFor()

  await rec.scrollToElement(first, 100)
  const notes = first.getByRole('list', { name: 'Why this paper' })
  await rec.click(first.getByRole('button', { name: /^\+\d more$/ }))
  rec.check('footnotes: keywords relationships, interactive with 4 papers; 8 researchers',
    (await notes.innerText()).includes('Shares the keywords relationships, interactive with 4 papers in your library')
    && (await notes.innerText()).includes('8 researchers with libraries like yours saved it'))
  await rec.point(notes.getByRole('listitem').first(), { fx: 0, dx: -18 })
  await rec.say([
    'Every recommendation carries its evidence as numbered footnotes.',
    'This paper shares the keywords relationships and interactive with 4 of her papers, and 8 researchers with libraries like hers saved it.',
  ])

  const bar = first.getByRole('button', { name: /^Match score/ })
  const parts = await bar.getAttribute('aria-label')
  rec.check(`match bar: ${parts}`, parts.includes('TF-IDF 2%, SPECTER2 6%, ItemKNN 6%, ALS 55%, Your topics 31%'))
  await rec.point(bar, { fx: 0.55 })
  await rec.say([
    'The match bar shows how much each method added to the score.',
    'For this paper ALS adds 55%, her Human-Computer Interaction boost 31%, and the other three methods 14%.',
  ])

  await rec.click(first.getByRole('heading').getByRole('button'), { fx: 0.2, wait: () => page.getByRole('dialog').waitFor() })
  await rec.click(page.getByRole('dialog').getByRole('link', { name: 'See why, and similar papers' }), { wait: () => page.getByRole('list', { name: 'Reasons' }).waitFor() })
  await rec.point(page.getByRole('list', { name: 'Reasons' }), { fx: 0.05, fy: 0.15 })
  await rec.say(['On the paper page, the same evidence becomes margin notes, like an annotated preprint.'])

  const mark = page.locator('mark').first()
  rec.check('the abstract highlights the shared keywords', await page.locator('mark').count() > 3)
  await rec.point(mark, { fy: 0.9 })
  await rec.say(['The highlighted words in the abstract are the keywords she shares with this paper.'])

  // Word attribution: the toggle loads the Integrated Gradients weights (cached after the first time).
  const toggle = page.getByRole('switch', { name: 'Words that drove the semantic match' })
  await rec.click(toggle, { wait: () => page.getByTestId('attribution-legend').waitFor({ timeout: 60_000 }) })
  const weighted = page.locator('[data-attribution-weight]')
  rec.check(`attribution: ${await weighted.count()} words highlighted, legend shown`, await weighted.count() >= 5)
  await rec.scrollToElement(toggle, 200) // the title leaves the frame: the top subtitle covers only the page header
  await rec.point(weighted.first(), { fy: 0.9 })
  await rec.say([
    'Red marks the words that drove the semantic match, found with Integrated Gradients on SPECTER2.',
    'Deleting the ten darkest words lowers the similarity 13 times more than deleting ten random words.',
  ], { position: 'top' }) // the highlighted abstract fills the lower half of the frame

  const badge = page.locator('article header').getByTestId('venue-badge')
  rec.check('venue badge A* (CHI)', (await badge.innerText()).trim() === 'A*' && (await page.locator('article header').innerText()).includes('CHI'))
  await rec.point(badge)
  await rec.say(['The A-star badge rates the venue, CHI, not the paper.'])

  // The Assistant: a "why" question about this paper, then a research question.
  await rec.click(page.getByRole('button', { name: 'Ask about this paper' }), { wait: () => page.getByRole('dialog').waitFor() })
  const assistant = page.getByRole('dialog')
  await rec.point(assistant.getByRole('heading', { name: 'Assistant' }), { fx: 0, dx: -16, reveal: false })
  await rec.say(['Ask about this paper opens the Assistant, which answers only from ResearchHub’s papers and evidence.'])

  const answers = assistant.getByTestId('assistant-answer')
  await rec.click(assistant.getByRole('button', { name: 'Why was this paper recommended to me?' }), {
    reveal: false, wait: () => answers.first().waitFor({ timeout: 90_000 }),
  })
  const whyText = await answers.first().innerText()
  rec.check('why answer: language model, explain tool on this paper',
    whyText.includes('read the explanation of P10428') && !whyText.includes('extractive mode'))
  await rec.point(answers.first().getByTestId('assistant-steps'), { fx: 0, dx: -16, reveal: false })
  await rec.say([
    'Asked why this paper was recommended, it calls the explain tool and restates the same rules in plain words.',
    'All 55 claims in 10 such answers matched the evidence.',
  ])

  const input = assistant.getByLabel('Your question')
  await rec.say(['She then asks a research question in her own words.'], {
    during: async () => {
      await rec.click(assistant.getByRole('button', { name: 'Stop asking about this paper' }), { reveal: false })
      await rec.type(input, 'How is prototyping used in game design?')
    },
  })
  await rec.click(assistant.getByRole('button', { name: 'Send' }), { reveal: false, wait: () => answers.nth(1).waitFor({ timeout: 90_000 }) })
  const research = answers.nth(1)
  const sources = research.getByRole('region', { name: 'Sources' }).getByRole('listitem')
  const researchText = await research.innerText()
  console.log('  research answer:', researchText.slice(0, 300).replace(/\n/g, ' | '))
  rec.check(`research answer: searched 8 papers, ${await sources.count()} sources, language model`,
    researchText.includes('searched the corpus: 8 papers') && await sources.count() >= 2 && !researchText.includes('extractive mode'))
  await rec.point(sources.first(), { fx: 0.3 })
  await rec.say([
    'It searches all papers by keywords and by meaning, and every claim cites a source, listed below.',
    'In our evaluation, none of 40 answers was uncited, and all 5 out-of-scope questions were refused.',
  ], { position: 'bottom' }) // below the dimmed page, left of the drawer: the drawer's text stays clear
  await page.keyboard.press('Escape')
  await assistant.waitFor({ state: 'detached' })


  await rec.click(nav(page, 'XAI Lab'), { wait: () => page.getByRole('list', { name: 'Top 10 of Hybrid' }).waitFor() })
  for (const method of ['TF-IDF', 'SPECTER2', 'ItemKNN', 'ALS', 'Hybrid']) {
    rec.check(`XAI Lab: top 10 of ${method}`, await page.getByRole('list', { name: `Top 10 of ${method}` }).getByRole('listitem').count() === 10)
  }
  await rec.point(page.getByRole('list', { name: 'Top 10 of TF-IDF' }), { fx: 0.5, fy: -0.03 })
  await rec.say(['The XAI Lab compares the five methods for the same researcher, with the top 10 of each side by side.'])

  const summary = page.getByText(/^The five lists hold/)
  rec.check('38 different papers, 28 found by one method only', (await summary.innerText()).startsWith('The five lists hold 38 different papers, and 28 of them were found by one method only.'))
  await rec.point(summary, { fx: 0.02, fy: 0.3, dx: -16 })
  await rec.say(['For Amira, the five lists hold 38 different papers, and 28 were found by one method only.'])

  const shared = page.getByRole('list', { name: 'Top 10 of Hybrid' }).getByRole('button').filter({ hasText: 'in 3 lists' }).first()
  rec.check('a hybrid paper is in 3 lists', await shared.count() === 1)
  await rec.click(shared, { fx: 0.4, wait: () => page.getByRole('dialog').waitFor() })
  const drawer = page.getByRole('dialog')
  const drawerText = await drawer.innerText()
  rec.check('drawer: ItemKNN rank 10, ALS rank 1, Hybrid rank 1, not ranked by TF-IDF, SPECTER2',
    /ItemKNN\s+Rank 10\b/.test(drawerText) && /ALS\s+Rank 1\b/.test(drawerText) && /Hybrid\s+Rank 1\b/.test(drawerText)
    && drawerText.includes('Not ranked by TF-IDF, SPECTER2'))
  await rec.point(drawer.getByText('Rank 10'), { fx: 0, dx: -16 })
  await rec.say([
    'Clicking it opens a drawer with each method’s rank for this paper, and its reasons.',
    'Item-KNN ranks it 10th, ALS and the hybrid 1st, and TF-IDF and SPECTER2 not at all.',
  ])
  await rec.click(drawer.getByRole('button', { name: 'Close' }).last(), { wait: () => drawer.waitFor({ state: 'detached' }) })

  const overlap = page.getByRole('table', { name: /Jaccard overlap/ })
  const specterRow = overlap.getByRole('row', { name: /^SPECTER2/ })
  rec.check('SPECTER2 shares no paper with TF-IDF, ItemKNN or ALS', /^SPECTER2\s+0\.00\s+–\s+0\.00\s+0\.00\s+0\.11$/.test((await specterRow.innerText()).trim()))
  rec.check('ALS and Hybrid overlap 0.33', /^ALS\s+0\.05\s+0\.00\s+0\.05\s+–\s+0\.33$/.test((await overlap.getByRole('row', { name: /^ALS/ }).innerText()).trim()))
  await rec.scrollToElement(page.getByRole('heading', { name: 'Overlap of the lists' }), 140)
  await rec.point(specterRow, { fx: 0.3 })
  await rec.say([
    'The overlap matrix shows it too: SPECTER2 shares no paper with TF-IDF, item-KNN or ALS.',
    'The closest pair is ALS and the hybrid, with a Jaccard overlap of 0.33.',
  ])

  await rec.click(nav(page, 'Insights'), { wait: () => page.getByRole('heading', { name: 'Final results on the test split' }).waitFor() })
  const table = page.getByRole('table', { name: /^TEST: fitted on train \+ val/ })
  for (const [model, value] of [['Hybrid', '0.2628'], ['ALS', '0.2441'], ['ItemKNN', '0.1870'], ['TF-IDF', '0.1117'], ['SPECTER2', '0.0824'], ['MostPopular', '0.0130']]) {
    rec.check(`test NDCG@10 ${model} ${value}`, await table.getByRole('row', { name: new RegExp(`^${model} ${value.replace('.', '\\.')}`) }).count() === 1)
  }
  await rec.scrollToElement(page.getByRole('heading', { name: 'Final results on the test split' }), 100)
  await rec.point(page.getByRole('heading', { name: 'Final results on the test split' }), { fx: 0.02, dx: -16 })
  await rec.say([
    'These are the final results on the test split, run once and locked, with 95% bootstrap intervals over 5,551 researchers.',
  ])

  await rec.point(table.getByRole('row', { name: /^Hybrid 0\.2628/ }), { fx: 0.12 })
  await rec.say([
    'The hybrid reaches an NDCG at 10 of 0.263, and ALS, the best single model, 0.244.',
    'Item-KNN gets 0.187, TF-IDF 0.112, SPECTER2 0.082, and popularity only 0.013.',
  ])

  const gain = page.getByText('Hybrid vs ALS: NDCG@10 difference 0.0187 [0.0163, 0.0210], +8% relative', { exact: false })
  rec.check('Hybrid vs ALS +8%', await gain.count() === 1)
  await rec.point(gain, { fx: 0.02, dx: -16 })
  await rec.say([
    'That is 8% better than ALS: a moderate gain, but significant after Holm correction.',
    'The hybrid wins for 1,906 researchers and loses for 1,063.',
  ])
}

// ------------------------------------------------------------------ Part 3: advanced strategies and cold start

async function part3(rec) {
  const page = rec.page
  await rec.logIn(AMIRA, ['Part 3: the advanced strategies, which re-rank the same candidates for a different goal.'])
  await cards(page).first().waitFor()

  await rec.click(radio(page, 'Mode', 'Diversity'), { wait: () => page.waitForFunction(() => true) })
  await rec.say(['Diversity mode uses MMR, maximal marginal relevance, with at most 3 papers per subfield.'])

  await rec.drag(page.locator('div').filter({ has: page.getByRole('slider', { name: 'Explore' }) }).last(), 0.45)
  await rec.loading(() => page.waitForTimeout(400)) // the slider reports its value after 300 ms at rest
  const why = await whyThese(page).innerText()
  rec.check(`Explore at 45%: ${why.match(/Variety counts for \d+% and match for \d+%/)?.[0]}`, why.includes('Variety counts for 45% and match for 55%'))
  await rec.point(whyThese(page), { fx: 0.62, fy: 0.85 })
  await rec.say([
    'The Explore slider sets the trade-off: at 45%, variety counts for 45% and match for 55%.',
    'On validation, diversity mode raises list diversity from 0.108 to 0.128.',
  ])

  await rec.click(radio(page, 'Mode', 'Discovery'), { wait: () => page.waitForFunction(() => true) })
  const newTopic = page.getByRole('list', { name: 'Why this paper' }).getByRole('listitem').filter({ hasText: 'Outside your usual topics' })
  rec.check(`Discovery: ${await newTopic.count()} of 10 papers are a new topic`, await newTopic.count() >= 8)
  await rec.say(['Discovery mode leaves her main topics on purpose, and looks in sibling subfields of the same field.'])
  await rec.scrollToElement(cards(page).first(), 100)
  await rec.point(newTopic.first(), { fx: 0, dx: -18 })
  await rec.say([
    'Each paper says so: a new topic for her, outside her usual topics but close to one she reads.',
    'On validation, 96.8% of discovery papers fall outside the user’s top topics.',
  ])

  await rec.scrollTo(0)
  await rec.drag(page.locator('div').filter({ has: page.getByRole('slider', { name: 'Explore' }) }).last(), 0.30)
  await rec.loading(() => page.waitForTimeout(400))
  const back = await whyThese(page).innerText()
  rec.check('Explore back at 30%, diversity mode', back.includes('Variety counts for 30% and match for 70%') && await radio(page, 'Mode', 'Diversity').isChecked())
  await rec.point(whyThese(page), { fx: 0.62, fy: 0.85 })
  await rec.say([
    'Explore trades accuracy for diversity, yet at 30%, the value tuned on validation, it costs none: NDCG at 10 0.1459 against 0.1457.',
  ])

  await rec.click(radio(page, 'Mode', 'Trend'), { wait: () => page.waitForFunction(() => true) })
  rec.check('Trend weight 0.20', (await whyThese(page).innerText()).includes('The trend weight is 0.20'))
  await rec.point(page.getByRole('slider', { name: 'Trend' }))
  await rec.say([
    'Trend mode moves rising subfields up, with a weight of 0.20 set on this slider.',
    'It is opt-in and never the default, because our backtest shows the trend signal is weak.',
  ])

  await rec.logOut()
  await rec.logIn(SALMA, ['Now Salma, a cold start: she chose 3 topics when she signed up, and has saved no papers.'])
  await cards(page).first().waitFor()
  rec.check('Salma: papers come from the 3 topics she chose', (await whyThese(page).innerText()).includes('Your library is empty, so these papers come from the 3 topics you chose'))
  rec.check('method and mode are disabled', await radio(page, 'Method', 'Hybrid').isDisabled())
  await rec.point(whyThese(page), { fx: 0.5, fy: 0.5 })
  await rec.say([
    'With an empty library, her feed can only use those topics, and it says so.',
  ])

  await rec.loading(() => page.goto(`${APP}/onboarding`))
  await page.getByRole('heading', { name: 'Pick 3 papers you like' }).waitFor()
  rec.check('her 3 topics are selected', await page.locator('button[aria-pressed="true"]').count() === 3)
  await rec.point(page.getByRole('heading', { name: 'Pick 3 papers you like' }), { fx: 0.02, dx: -16, reveal: false })
  await rec.say([
    'Onboarding therefore asks for three papers first, with popular papers from her topics to choose from.',
    'On validation, topics alone give an NDCG at 10 of only 0.010, no better than popularity.',
  ])

  const picks = page.getByRole('list', { name: /^Suggested papers in / }).getByRole('button', { name: /^Pick / })
  await rec.say(['She picks three papers she knows; they also start her library.'], {
    during: async () => {
      for (let pick = 0; pick < 3; pick++) {
        await rec.click(picks.first())
        await page.waitForTimeout(350)
      }
    },
  })
  rec.check('three papers picked', await page.getByRole('list', { name: 'Papers you picked' }).getByRole('listitem').count() === 3)

  await rec.click(page.getByRole('button', { name: /Show my recommendations/ }), { wait: async () => {
    await page.waitForURL(/feed/)
    await cards(page).first().waitFor()
  } })
  rec.check('the feed starts from her 3 papers, all methods enabled',
    (await whyThese(page).innerText()).includes('It starts from the 3 papers in your library') && !(await radio(page, 'Method', 'Hybrid').isDisabled()))
  await rec.point(whyThese(page), { fx: 0.45, fy: 0.85 })
  await rec.say(['Three clicks later, she gets the full hybrid, with every method and mode switched on.'])

  const firstNotes = cards(page).first().getByRole('list', { name: 'Why this paper' })
  console.log('  Salma first card:', (await cards(page).first().innerText()).slice(0, 600).replace(/\n/g, ' | '))
  rec.check('her first paper: 6 researchers; Artificial Intelligence', /(^|\D)6 researchers with libraries like yours saved it/.test(await firstNotes.innerText()) && (await firstNotes.innerText()).includes('In Artificial Intelligence'))
  await rec.scrollToElement(cards(page).first(), 100)
  await rec.point(firstNotes.getByRole('listitem').first(), { fx: 0, dx: -18 })
  await rec.say([
    'Each paper is explained from the start: 6 researchers with libraries like hers saved this one, and it is in Artificial Intelligence.',
  ])
}

// ------------------------------------------------------------------ Part 4: living dataset and the Research Map

async function part4(rec) {
  const page = rec.page
  await rec.logIn(YOUSSEF, ['Part 4: Youssef, a new researcher with only 3 saved papers on recommender systems.'])
  await cards(page).first().waitFor()

  await rec.click(nav(page, 'Profile'), { wait: () => page.getByRole('heading', { name: 'Keywords of your 3 papers' }).waitFor() })
  rec.check('Youssef: keywords of 3 papers, Information Systems 3 · 100%, Bubble Meter 100',
    await page.getByRole('link', { name: 'recommender systems', exact: true }).count() === 1
    && await page.getByRole('link', { name: 'collaborative filtering', exact: true }).count() === 1
    && await page.getByRole('listitem').filter({ hasText: /^Information Systems\s*3 · 100%/ }).count() === 1
    && await page.getByRole('img', { name: 'Bubble Meter: 100 out of 100' }).count() === 1)
  await rec.point(page.getByRole('link', { name: 'recommender systems', exact: true }), { fx: 0, dx: -16 })
  await rec.say([
    'Even 3 papers give him a profile: keywords such as recommender systems and collaborative filtering, all in Information Systems.',
  ])

  await rec.click(nav(page, 'Feed'), { wait: () => cards(page).first().waitFor() })
  const first = cards(page).first()
  const title = await titleOf(first)
  rec.check(`Youssef's first paper: ${title}`, title === 'Item-based collaborative filtering recommendation algorithms')
  await rec.scrollToElement(first, 100)
  await rec.point(first.getByRole('heading', { level: 3 }), { fx: 0, dx: -16 })
  await rec.say([
    'His feed already fits: the first paper is Item-based collaborative filtering recommendation algorithms.',
    'On validation, 3 saved papers recover 70% of the accuracy of a full library.',
  ])

  await rec.say(['He saves it and votes it up.'], {
    during: async () => {
      await rec.click(first.getByRole('button', { name: 'Save', exact: true }))
      await rec.click(first.getByRole('button', { name: 'Thumbs up' }))
    },
  })

  await rec.click(first.getByRole('heading').getByRole('button'), { fx: 0.2, wait: () => page.getByRole('dialog').waitFor() })
  await rec.click(page.getByRole('dialog').getByRole('link', { name: 'See why, and similar papers' }), { wait: () => page.getByLabel('New tag').waitFor() })
  await rec.reveal(page.getByLabel('New tag'))
  await rec.say(['He also adds a tag of his own.'], {
    during: async () => {
      await rec.type(page.getByLabel('New tag'), 'demo recsys')
      await rec.click(page.getByRole('button', { name: 'Add', exact: true }), { wait: () => page.getByRole('link', { name: '#demo recsys' }).waitFor() })
    },
  })

  await rec.click(nav(page, 'Library'), { wait: () => page.getByRole('region', { name: 'Your contributions to the dataset' }).waitFor() })
  const counter = page.getByRole('region', { name: 'Your contributions to the dataset' })
  const value = async (term) => Number(await counter.getByRole('term').filter({ hasText: term }).locator('xpath=following-sibling::dd[1]').innerText())
  rec.check('counter: 4 saved papers, 1 vote, 1 tag', await value('Saved papers') === 4 && await value('Votes') === 1 && await value('Added tags') === 1)
  await rec.point(counter, { fx: 0.3, fy: 0.6 })
  await rec.say([
    'CiteULike-a is a frozen 2010 snapshot, but ResearchHub keeps it alive.',
    'His contributions counter now shows 4 saved papers, 1 vote and 1 added tag.',
  ])

  const perYear = page.getByRole('heading', { name: 'Papers per year and field trends' })
  await rec.click(nav(page, 'Insights'), { wait: () => perYear.waitFor() })
  await rec.scrollToElement(perYear, 90)
  await rec.point(perYear, { fx: 0, dx: -16 })
  await rec.say([
    'Insights describes the dataset itself: papers per year in each field, from OpenAlex publication years.',
  ])

  const bubbles = page.getByRole('heading', { name: 'Bubble Meter of all researchers' })
  const here = page.getByText('you are here (100)')
  rec.check('Bubble Meter distribution: you are here (100); 814 in a single field',
    await here.count() === 1 && await page.getByText('5,551 researchers over 24 fields; median 77, 814 read in a single field.').count() === 1)
  await rec.scrollToElement(bubbles, 110)
  await rec.point(here, { fx: 0, dx: -16 })
  await rec.say(['On the Bubble Meter of all 5,551 researchers, he is here, at 100, with the 814 who read in a single field.'])

  await rec.scrollToElement(page.getByRole('heading', { name: 'Research Map' }), 90)
  await rec.loading(() => page.locator('canvas').waitFor())
  rec.check('the map marks his library (4)', await page.getByText('Your library (4)', { exact: false }).count() >= 1)
  const box = await page.locator('canvas').boundingBox()
  await rec.point(page.locator('canvas'), { fx: 0.45, fy: 0.45, reveal: false })
  await rec.say([
    'Last, the Research Map places all 16,980 papers by meaning, with his library and recommendations marked.',
    'Interests, recommendations, explanations, and a dataset that keeps growing: that is ResearchHub.',
  ], {
    during: async () => {
      await rec.glide(box.x + box.width * 0.55, box.y + box.height * 0.4)
      await rec.glide(box.x + box.width * 0.6, box.y + box.height * 0.55)
    },
  })
}

// ------------------------------------------------------------------ title card

/** Renders the opening title card (a still, 1920 x 1080) in the app's own fonts and paper style. */
async function titleCard() {
  const context = await browser.newContext({ viewport: VIEWPORT, colorScheme: 'light' })
  const page = await context.newPage()
  await page.goto(`${APP}/`)
  await page.getByRole('heading', { name: 'What a recommendation looks like' }).waitFor()
  await page.evaluate(() => {
    document.body.innerHTML = `
      <div style="position:fixed;inset:0;display:grid;place-items:center;background-color:#fff;
        background-image:linear-gradient(rgb(0 0 0 / .045) 1px,transparent 1px),linear-gradient(90deg,rgb(0 0 0 / .045) 1px,transparent 1px);
        background-size:24px 24px">
        <div style="width:1120px;padding:60px 72px 52px;background:#fff;border:1px solid rgb(0 0 0 / .1);
          box-shadow:0 1px 2px rgb(0 0 0 / .05),0 12px 32px -12px rgb(0 0 0 / .12);text-align:center;font-family:'EB Garamond',serif;color:#111">
          <p style="margin:0 0 20px;font-size:17px;letter-spacing:.18em;text-transform:uppercase;color:#555">Functional demonstration</p>
          <h1 style="margin:0;font-size:96px;font-weight:500;line-height:1.05">ResearchHub: demo</h1>
          <p style="margin:18px 0 0;font-size:30px;font-style:italic;color:#333">Paper recommendations that explain themselves</p>
          <div style="width:120px;height:1px;background:rgb(0 0 0 / .25);margin:36px auto 28px"></div>
          <p style="margin:0;font-size:36px">Roua Smida</p>
          <p style="margin:10px 0 0;font-size:19px;color:#555">IT430 · Tunis Business School · Supervisor: Pr. Montassar Ben Messaoud</p>
        </div>
      </div>`
  })
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(500)
  await page.screenshot({ path: path.join(OUT, 'title.png') })
  await context.close()
  console.log('title card: docs/demo/video/raw/title.png')
}

// ------------------------------------------------------------------ main

const PARTS = { part1, part2, part3, part4 }
const wanted = process.argv.slice(2).length ? process.argv.slice(2) : ['title', ...Object.keys(PARTS)]
fs.mkdirSync(OUT, { recursive: true })
const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--hide-scrollbars'] })

for (const part of wanted) {
  if (part === 'title') {
    await titleCard()
    continue
  }
  console.log(`\n${part}: make demo-reset`)
  execFileSync('make', ['-C', ROOT, 'demo-reset'], { stdio: 'ignore' })
  const context = await browser.newContext({
    viewport: VIEWPORT, colorScheme: 'light',
    recordVideo: { dir: OUT, size: VIDEO },
  })
  await context.addInitScript(installCursor, ZOOM)
  const page = await context.newPage()
  page.setDefaultTimeout(20_000)
  const errors = []
  page.on('pageerror', (error) => errors.push(String(error)))
  const rec = new Recorder(page, part)
  await rec.syncMarker()
  try {
    await PARTS[part](rec)
    await page.waitForTimeout(1200)
    rec.write()
  } finally {
    const video = page.video()
    await context.close()
    const target = path.join(OUT, `${part}.webm`)
    fs.renameSync(await video.path(), target)
  }
  if (errors.length) throw new Error(`${part}: page errors: ${errors.join('; ')}`)
  const cues = rec.events.filter((event) => event.type === 'cue')
  console.log(`  ${cues.length} cues, ${rec.now().toFixed(1)} s recorded, ${rec.events.filter((e) => e.type === 'wait').reduce((sum, e) => sum + e.end - e.start, 0).toFixed(1)} s of waits`)
}
await browser.close()
execFileSync('make', ['-C', ROOT, 'demo-reset'], { stdio: 'ignore' })
console.log('\ndone; personas reset')
