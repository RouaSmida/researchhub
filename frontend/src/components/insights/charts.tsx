/**
 * Small SVG charts for the Insights page (no chart library): bars over years, sparklines,
 * small multiples, a sunburst and a histogram. Each one has a hover tooltip; text uses the
 * text inks, never a series colour.
 */
import { useId, useState, type ReactNode } from 'react'
import type { BubbleDistribution, SunburstNode } from '@/api/types'

const number = (value: number) => value.toLocaleString('en-US')

/** A bar whose top corners are rounded (4px) and whose base sits flat on the baseline. */
function barPath(x: number, y: number, width: number, height: number, radius = 4) {
  const r = Math.min(radius, width / 2, height)
  return `M${x},${y + height} V${y + r} Q${x},${y} ${x + r},${y} H${x + width - r} Q${x + width},${y} ${x + width},${y + r} V${y + height} Z`
}

/** A tooltip placed over a chart, in percentages of its box so it follows the responsive SVG. */
function Tooltip({ left, top, children }: { left: number; top: number; children: ReactNode }) {
  return (
    <div role="tooltip" className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-full rounded-md border bg-popover px-2.5 py-1.5 font-sans text-xs whitespace-nowrap shadow-sm"
      style={{ left: `${left}%`, top: `${top}%` }}>
      {children}
    </div>
  )
}

interface YearBarsProps {
  years: number[]
  counts: number[]
  /** Years drawn in the primary colour (the trend window); the others are muted. */
  window?: number[]
  label: string
  unit?: string
}

/** Papers per publication year: one thin bar per year, the trend window emphasised. */
export function YearBars({ years, counts, window = [], label, unit = 'papers' }: YearBarsProps) {
  const [hover, setHover] = useState<number | null>(null)
  const width = 640
  const height = 220
  const pad = { left: 44, right: 8, top: 12, bottom: 24 }
  const plotWidth = width - pad.left - pad.right
  const plotHeight = height - pad.top - pad.bottom
  const max = Math.max(...counts, 1)
  const step = plotWidth / years.length
  const barWidth = Math.max(2, step - 2) // 2px surface gap between bars
  const ticks = [0, Math.round(max / 2), max]
  const labelEvery = Math.ceil(years.length / 8)
  return (
    <div className="relative">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label} className="w-full" onMouseLeave={() => setHover(null)}>
        {ticks.map((tick) => {
          const y = pad.top + plotHeight - (tick / max) * plotHeight
          return (
            <g key={tick}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} stroke="var(--border)" strokeWidth={1} />
              <text x={pad.left - 6} y={y + 4} textAnchor="end" className="fill-muted-foreground font-sans text-[11px]">{number(tick)}</text>
            </g>
          )
        })}
        {years.map((year, index) => {
          const barHeight = (counts[index] / max) * plotHeight
          const x = pad.left + index * step + 1
          const inWindow = window.includes(year)
          return (
            <g key={year} onMouseEnter={() => setHover(index)}>
              <rect x={pad.left + index * step} y={pad.top} width={step} height={plotHeight} fill="transparent" />
              {barHeight > 0 && (
                <path d={barPath(x, pad.top + plotHeight - barHeight, barWidth, barHeight)}
                  fill={inWindow ? 'var(--primary)' : 'var(--muted-foreground)'} opacity={hover === null || hover === index ? 1 : 0.55} />
              )}
              {index % labelEvery === 0 && (
                <text x={x + barWidth / 2} y={height - 6} textAnchor="middle" className="fill-muted-foreground font-sans text-[11px]">{year}</text>
              )}
            </g>
          )
        })}
      </svg>
      {hover !== null && (
        <Tooltip left={((pad.left + hover * step + step / 2) / width) * 100} top={(pad.top + plotHeight - (counts[hover] / max) * plotHeight) / height * 100}>
          <span className="font-medium">{years[hover]}</span>: {number(counts[hover])} {unit}
        </Tooltip>
      )}
    </div>
  )
}

/** A 2px line of a short series, with its last point marked. Decorative: the table cell next to it carries the numbers. */
export function Sparkline({ values, width = 96, height = 24 }: { values: number[]; width?: number; height?: number }) {
  const max = Math.max(...values, 1)
  const points = values.map((value, index) => [
    (index / Math.max(1, values.length - 1)) * (width - 4) + 2,
    height - 2 - (value / max) * (height - 4),
  ])
  const last = points[points.length - 1]
  return (
    <svg viewBox={`0 0 ${width} ${height}`} width={width} height={height} aria-hidden className="overflow-visible">
      <polyline points={points.map((point) => point.join(',')).join(' ')} fill="none" stroke="var(--primary)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
      {last && <circle cx={last[0]} cy={last[1]} r={2.5} fill="var(--primary)" />}
    </svg>
  )
}

interface SmallMultipleProps {
  name: string
  years: number[]
  values: number[]
  window: number[]
  note?: string
}

/** One field's papers per year, on its own scale (the peak is labelled), with a hover crosshair. */
export function SmallMultiple({ name, years, values, window, note }: SmallMultipleProps) {
  const [hover, setHover] = useState<number | null>(null)
  const width = 240
  const height = 96
  const pad = { left: 4, right: 4, top: 8, bottom: 16 }
  const max = Math.max(...values, 1)
  const x = (index: number) => pad.left + (index / Math.max(1, years.length - 1)) * (width - pad.left - pad.right)
  const y = (value: number) => pad.top + (1 - value / max) * (height - pad.top - pad.bottom)
  const windowStart = years.indexOf(window[0])
  const windowEnd = years.indexOf(window[window.length - 1])
  const onMove = (event: React.MouseEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    const fraction = (event.clientX - box.left) / box.width
    setHover(Math.min(years.length - 1, Math.max(0, Math.round(fraction * (years.length - 1)))))
  }
  return (
    <figure className="relative">
      <figcaption className="flex items-baseline justify-between gap-2 font-sans text-xs">
        <span className="truncate font-medium" title={name}>{name}</span>
        <span className="shrink-0 text-muted-foreground">{note}</span>
      </figcaption>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full" role="img" aria-label={`${name}: papers per year, peak ${number(max)}`}
        onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        {windowStart >= 0 && windowEnd >= 0 && (
          <rect x={x(windowStart)} y={pad.top} width={x(windowEnd) - x(windowStart)} height={height - pad.top - pad.bottom} fill="var(--accent)" />
        )}
        <line x1={pad.left} x2={width - pad.right} y1={height - pad.bottom} y2={height - pad.bottom} stroke="var(--border)" />
        <polyline points={values.map((value, index) => `${x(index)},${y(value)}`).join(' ')} fill="none" stroke="var(--primary)" strokeWidth={2} strokeLinejoin="round" />
        <text x={pad.left} y={height - 3} className="fill-muted-foreground font-sans text-[10px]">{years[0]}</text>
        <text x={width - pad.right} y={height - 3} textAnchor="end" className="fill-muted-foreground font-sans text-[10px]">{years[years.length - 1]}</text>
        {hover !== null && (
          <g>
            <line x1={x(hover)} x2={x(hover)} y1={pad.top} y2={height - pad.bottom} stroke="var(--muted-foreground)" strokeWidth={1} />
            <circle cx={x(hover)} cy={y(values[hover])} r={4} fill="var(--primary)" stroke="var(--card)" strokeWidth={2} />
          </g>
        )}
      </svg>
      {hover !== null && (
        <Tooltip left={(x(hover) / width) * 100} top={30}>
          <span className="font-medium">{years[hover]}</span>: {number(values[hover])} papers
        </Tooltip>
      )}
    </figure>
  )
}

/** Domain colours of the sunburst: the first four slots of the categorical palette, in fixed order. */
const DOMAIN_COLOURS = ['var(--cat-1)', 'var(--cat-2)', 'var(--cat-3)', 'var(--cat-4)']

interface Arc {
  path: string
  name: string
  value: number
  depth: number
  domain: number
  trail: string[]
}

function arcPath(start: number, end: number, inner: number, outer: number) {
  const point = (angle: number, radius: number) => `${radius * Math.sin(angle)},${-radius * Math.cos(angle)}`
  const large = end - start > Math.PI ? 1 : 0
  return `M${point(start, outer)} A${outer},${outer} 0 ${large} 1 ${point(end, outer)} L${point(end, inner)} A${inner},${inner} 0 ${large} 0 ${point(start, inner)} Z`
}

/** Lays the tree out as rings: domain (inside), field, subfield (outside); angle = number of papers. */
function layoutSunburst(root: SunburstNode, rings: number[]): Arc[] {
  const arcs: Arc[] = []
  const gap = 0.004 // a thin surface gap between neighbouring arcs
  const visit = (node: SunburstNode, start: number, end: number, depth: number, domain: number, trail: string[]) => {
    if (depth > 0) {
      arcs.push({ path: arcPath(start + gap, Math.max(start + gap, end - gap), rings[depth - 1], rings[depth] - 1.5), name: node.name, value: node.value, depth, domain, trail })
    }
    if (!node.children || depth >= rings.length - 1) return
    let angle = start
    node.children.forEach((child, index) => {
      const span = ((end - start) * child.value) / Math.max(1, node.value)
      visit(child, angle, angle + span, depth + 1, depth === 0 ? index : domain, [...trail, child.name])
      angle += span
    })
  }
  visit(root, 0, 2 * Math.PI, 0, 0, [])
  return arcs
}

/** OpenAlex taxonomy as a sunburst, coloured by domain; deeper rings are lighter tints of their domain. */
export function Sunburst({ root }: { root: SunburstNode }) {
  const [hover, setHover] = useState<Arc | null>(null)
  const arcs = layoutSunburst(root, [46, 92, 132, 170])
  const domains = root.children ?? []
  return (
    <div className="grid items-center gap-6 md:grid-cols-[minmax(0,1fr)_14rem]">
      <svg viewBox="-172 -172 344 344" role="img" aria-label="Papers per OpenAlex domain, field and subfield" className="mx-auto w-full max-w-md"
        onMouseLeave={() => setHover(null)}>
        {arcs.map((arc) => (
          <path key={arc.trail.join('/')} d={arc.path} fill={DOMAIN_COLOURS[arc.domain % DOMAIN_COLOURS.length]}
            fillOpacity={[1, 0.72, 0.45][arc.depth - 1]} stroke={hover === arc ? 'var(--foreground)' : 'none'} strokeWidth={1.5}
            onMouseEnter={() => setHover(arc)} />
        ))}
        <text textAnchor="middle" y={-4} className="fill-foreground font-sans text-[15px] font-medium">{number(hover?.value ?? root.value)}</text>
        <text textAnchor="middle" y={12} className="fill-muted-foreground font-sans text-[9px]">{hover ? 'papers' : 'papers in all'}</text>
      </svg>
      <div className="space-y-3 font-sans text-sm">
        <p className="min-h-10 text-muted-foreground" aria-live="polite">
          {hover ? <><span className="text-foreground">{hover.trail.join(' › ')}</span>: {number(hover.value)} papers</> : 'Point at a ring: domain inside, field, then subfield outside.'}
        </p>
        <ul className="space-y-1.5" aria-label="Domains">
          {domains.map((domain, index) => (
            <li key={domain.name} className="flex items-center gap-2">
              <span aria-hidden className="size-3 shrink-0 rounded-sm" style={{ background: DOMAIN_COLOURS[index % DOMAIN_COLOURS.length] }} />
              <span className="flex-1">{domain.name}</span>
              <span className="text-muted-foreground tabular-nums">{number(domain.value)}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

/** How concentrated all researchers' reading is, with the signed-in user's score marked. */
export function BubbleHistogram({ distribution, you }: { distribution: BubbleDistribution; you: number | null }) {
  const [hover, setHover] = useState<number | null>(null)
  const titleId = useId()
  const width = 640
  const height = 200
  const pad = { left: 44, right: 8, top: 22, bottom: 28 }
  const plotWidth = width - pad.left - pad.right
  const plotHeight = height - pad.top - pad.bottom
  const bins = distribution.bins
  const max = Math.max(...bins.map((bin) => bin.users), 1)
  const step = plotWidth / bins.length
  const xOf = (score: number) => pad.left + score * plotWidth
  return (
    <div className="relative">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-labelledby={titleId} className="w-full" onMouseLeave={() => setHover(null)}>
        <title id={titleId}>Bubble Meter of all {number(distribution.users)} researchers{you !== null ? `; yours is ${Math.round(you * 100)}` : ''}</title>
        {[0, Math.round(max / 2), max].map((tick) => {
          const y = pad.top + plotHeight - (tick / max) * plotHeight
          return (
            <g key={tick}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} stroke="var(--border)" />
              <text x={pad.left - 6} y={y + 4} textAnchor="end" className="fill-muted-foreground font-sans text-[11px]">{number(tick)}</text>
            </g>
          )
        })}
        {bins.map((bin, index) => {
          const barHeight = (bin.users / max) * plotHeight
          return (
            <g key={bin.from} onMouseEnter={() => setHover(index)}>
              <rect x={pad.left + index * step} y={pad.top} width={step} height={plotHeight} fill="transparent" />
              {barHeight > 0 && <path d={barPath(pad.left + index * step + 1, pad.top + plotHeight - barHeight, step - 2, barHeight)}
                fill="var(--muted-foreground)" opacity={hover === null || hover === index ? 0.8 : 0.45} />}
            </g>
          )
        })}
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
          <text key={tick} x={xOf(tick)} y={height - 8} textAnchor="middle" className="fill-muted-foreground font-sans text-[11px]">{Math.round(tick * 100)}</text>
        ))}
        {you !== null && (
          <g>
            <line x1={xOf(you)} x2={xOf(you)} y1={pad.top - 4} y2={pad.top + plotHeight} stroke="var(--annotation)" strokeWidth={2} />
            <text x={xOf(you)} y={pad.top - 8} textAnchor={you > 0.85 ? 'end' : 'middle'} className="fill-annotation font-sans text-[12px] font-medium">you are here ({Math.round(you * 100)})</text>
          </g>
        )}
      </svg>
      {hover !== null && (
        <Tooltip left={((pad.left + hover * step + step / 2) / width) * 100} top={(pad.top + plotHeight - (bins[hover].users / max) * plotHeight) / height * 100}>
          Score {Math.round(bins[hover].from * 100)}–{Math.round(bins[hover].to * 100)}: {number(bins[hover].users)} researchers
        </Tooltip>
      )}
    </div>
  )
}
