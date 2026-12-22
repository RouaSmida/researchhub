/**
 * The Research Map: every paper of the dataset as a point of a 2D UMAP of its SPECTER2 vector,
 * coloured by OpenAlex field (6 largest + Other). Drawn with raw WebGL (gl.POINTS), so all
 * 16,980 points stay smooth; the user's library is ringed and their recommendations are stars
 * on an SVG layer above. A legend with counts and a table view make it readable without colour.
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { usePaper } from '@/api/queries'
import type { ResearchMap as ResearchMapData } from '@/api/types'
import { Button } from '@/components/ui/button'

/** CSS variables of the map palette, in legend order (the last one is "Other fields"). */
const PALETTE_VARIABLES = ['--cat-1', '--cat-2', '--cat-3', '--cat-4', '--cat-5', '--cat-6', '--cat-other']
const ASPECT = 4 / 3
const PADDING = 0.03
const HOVER_RADIUS_PX = 8

const VERTEX_SHADER = `
attribute vec2 a_position;
attribute float a_group;
uniform float u_size;
uniform float u_focus;
uniform vec3 u_palette[7];
varying vec3 v_color;
varying float v_alpha;
void main() {
  gl_Position = vec4(a_position, 0.0, 1.0);
  gl_PointSize = u_size;
  v_color = u_palette[int(a_group + 0.5)];
  v_alpha = (u_focus < 0.0 || abs(a_group - u_focus) < 0.5) ? 0.9 : 0.1;
}`

const FRAGMENT_SHADER = `
precision mediump float;
varying vec3 v_color;
varying float v_alpha;
uniform float u_ring;
uniform vec3 u_ring_color;
void main() {
  float distance = length(gl_PointCoord - vec2(0.5));
  if (distance > 0.5) discard;
  vec3 color = (u_ring > 0.5 && distance > 0.3) ? u_ring_color : v_color;
  gl_FragColor = vec4(color, u_ring > 0.5 ? 1.0 : v_alpha);
}`

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.trim().replace('#', '')
  const full = clean.length === 3 ? clean.split('').map((c) => c + c).join('') : clean
  const value = Number.parseInt(full, 16)
  return [((value >> 16) & 255) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255]
}

function readColour(variable: string) {
  return hexToRgb(getComputedStyle(document.documentElement).getPropertyValue(variable) || '#888888')
}

/** Re-renders when the light/dark class of <html> changes, so colours read from CSS stay current. */
function useDarkClass() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'))
  useEffect(() => {
    const observer = new MutationObserver(() => setDark(document.documentElement.classList.contains('dark')))
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
    return () => observer.disconnect()
  }, [])
  return dark
}

/** UMAP coordinates fitted into a 4:3 box, as fractions (u to the right, v downwards). */
function normalise(map: ResearchMapData) {
  const minX = Math.min(...map.x)
  const maxX = Math.max(...map.x)
  const minY = Math.min(...map.y)
  const maxY = Math.max(...map.y)
  // One data unit has the same length on screen in both directions: v fractions are ASPECT times larger than u fractions.
  const scale = Math.min((1 - 2 * PADDING) / (maxX - minX), (1 - 2 * PADDING) / ((maxY - minY) * ASPECT))
  const u = new Float32Array(map.x.length)
  const v = new Float32Array(map.x.length)
  const offsetU = (1 - (maxX - minX) * scale) / 2
  const offsetV = (1 - (maxY - minY) * scale * ASPECT) / 2
  map.x.forEach((x, index) => {
    u[index] = offsetU + (x - minX) * scale
    v[index] = offsetV + (maxY - map.y[index]) * scale * ASPECT
  })
  return { u, v }
}

function compile(gl: WebGLRenderingContext) {
  const shader = (type: number, source: string) => {
    const created = gl.createShader(type)!
    gl.shaderSource(created, source)
    gl.compileShader(created)
    return created
  }
  const program = gl.createProgram()!
  gl.attachShader(program, shader(gl.VERTEX_SHADER, VERTEX_SHADER))
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FRAGMENT_SHADER))
  gl.linkProgram(program)
  return gl.getProgramParameter(program, gl.LINK_STATUS) ? program : null
}

/** Interleaved [x, y, group] in clip space, for the given paper indices. */
function vertexData(indices: number[], u: Float32Array, v: Float32Array, field: number[]) {
  const data = new Float32Array(indices.length * 3)
  indices.forEach((index, i) => {
    data[i * 3] = u[index] * 2 - 1
    data[i * 3 + 1] = 1 - v[index] * 2
    data[i * 3 + 2] = field[index]
  })
  return data
}

interface ResearchMapProps {
  map: ResearchMapData
  library: Set<number>
  recommended: number[]
}

function HoverCard({ paperId, field }: { paperId: number; field: string }) {
  const { data } = usePaper(paperId)
  return (
    <>
      <p className="max-w-72 font-serif text-sm leading-5 text-foreground">{data?.title ?? `Paper #${paperId}`}</p>
      <p className="mt-0.5 text-muted-foreground">{field}</p>
    </>
  )
}

export function ResearchMap({ map, library, recommended }: ResearchMapProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const boxRef = useRef<HTMLDivElement>(null)
  const navigate = useNavigate()
  const dark = useDarkClass()
  const [focus, setFocus] = useState<number | null>(null)
  const [hover, setHover] = useState<{ index: number; left: number; top: number } | null>(null)
  const [asTable, setAsTable] = useState(false)
  const [webglFailed, setWebglFailed] = useState(false)
  const [size, setSize] = useState({ width: 0, height: 0 })

  const { u, v } = useMemo(() => normalise(map), [map])
  const indexOfPaper = useMemo(() => new Map(map.paper_id.map((id, index) => [id, index])), [map])
  const libraryIndices = useMemo(() => [...library].map((id) => indexOfPaper.get(id)).filter((index): index is number => index !== undefined), [library, indexOfPaper])
  const stars = recommended.map((id) => indexOfPaper.get(id)).filter((index): index is number => index !== undefined)
  const otherGroup = map.legend.length - 1
  const libraryPerGroup = map.legend.map((entry) => libraryIndices.filter((index) => map.field[index] === entry.group).length)

  useEffect(() => {
    const box = boxRef.current
    if (!box) return
    const observer = new ResizeObserver(([entry]) => setSize({ width: entry.contentRect.width, height: entry.contentRect.height }))
    observer.observe(box)
    return () => observer.disconnect()
  }, [asTable])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || size.width === 0) return
    const gl = canvas.getContext('webgl', { antialias: true })
    const program = gl && compile(gl)
    if (!gl || !program) {
      setWebglFailed(true)
      return
    }
    const ratio = window.devicePixelRatio || 1
    canvas.width = Math.round(size.width * ratio)
    canvas.height = Math.round(size.height * ratio)
    gl.viewport(0, 0, canvas.width, canvas.height)
    const [r, g, b] = readColour('--card')
    gl.clearColor(r, g, b, 1)
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
    gl.useProgram(program)
    gl.uniform3fv(gl.getUniformLocation(program, 'u_palette'), new Float32Array(PALETTE_VARIABLES.flatMap(readColour)))
    gl.uniform1f(gl.getUniformLocation(program, 'u_focus'), focus ?? -1)
    gl.uniform3fv(gl.getUniformLocation(program, 'u_ring_color'), new Float32Array(readColour('--foreground')))

    const draw = (indices: number[], pointSize: number, ring: boolean) => {
      const buffer = gl.createBuffer()
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer)
      gl.bufferData(gl.ARRAY_BUFFER, vertexData(indices, u, v, map.field), gl.STATIC_DRAW)
      const position = gl.getAttribLocation(program, 'a_position')
      const group = gl.getAttribLocation(program, 'a_group')
      gl.enableVertexAttribArray(position)
      gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 12, 0)
      gl.enableVertexAttribArray(group)
      gl.vertexAttribPointer(group, 1, gl.FLOAT, false, 12, 8)
      gl.uniform1f(gl.getUniformLocation(program, 'u_size'), pointSize * ratio)
      gl.uniform1f(gl.getUniformLocation(program, 'u_ring'), ring ? 1 : 0)
      gl.drawArrays(gl.POINTS, 0, indices.length)
      gl.deleteBuffer(buffer)
    }
    // "Other fields" first, so the named fields are drawn on top of the grey.
    const order = map.field.map((_, index) => index).sort((a, b) => (map.field[b] === otherGroup ? 1 : 0) - (map.field[a] === otherGroup ? 1 : 0))
    draw(order, 3, false)
    draw(libraryIndices, 8, true)
  }, [size, u, v, map, focus, libraryIndices, otherGroup, dark])

  const findNearest = (event: React.MouseEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    const pointerU = (event.clientX - box.left) / box.width
    const pointerV = (event.clientY - box.top) / box.height
    let best = -1
    let bestDistance = (HOVER_RADIUS_PX / box.width) ** 2
    for (let index = 0; index < u.length; index++) {
      if (focus !== null && map.field[index] !== focus) continue
      const du = u[index] - pointerU
      const dv = (v[index] - pointerV) / ASPECT
      const distance = du * du + dv * dv
      if (distance < bestDistance) {
        best = index
        bestDistance = distance
      }
    }
    setHover(best < 0 ? null : { index: best, left: u[best] * 100, top: v[best] * 100 })
  }

  const legendName = (group: number) => map.legend.find((entry) => entry.group === group)?.name ?? 'Other fields'

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <ul className="flex flex-wrap gap-x-4 gap-y-1.5 font-sans text-sm" aria-label="Fields on the map (select one to isolate it)">
          {map.legend.map((entry, index) => (
            <li key={entry.group}>
              <button type="button" aria-pressed={focus === entry.group} onClick={() => setFocus(focus === entry.group ? null : entry.group)}
                className={`inline-flex items-center gap-1.5 rounded-sm px-1 py-0.5 hover:bg-accent ${focus !== null && focus !== entry.group ? 'opacity-50' : ''}`}>
                <span aria-hidden className="size-3 shrink-0 rounded-full" style={{ background: `var(${PALETTE_VARIABLES[index]})` }} />
                {entry.name} <span className="text-muted-foreground tabular-nums">{entry.n_papers.toLocaleString('en-US')}</span>
              </button>
            </li>
          ))}
        </ul>
        <Button variant="outline" size="sm" onClick={() => setAsTable(!asTable)}>{asTable ? 'Show the map' : 'Show as a table'}</Button>
      </div>
      <p className="flex flex-wrap gap-x-5 gap-y-1 font-sans text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-1.5"><span aria-hidden className="inline-block size-3 rounded-full border-2 border-foreground" /> Your library ({libraryIndices.length})</span>
        <span className="inline-flex items-center gap-1.5"><svg aria-hidden viewBox="-6 -6 12 12" className="size-3.5"><polygon points={starPoints(0, 0, 5.5)} fill="var(--annotation)" /></svg> Your current recommendations ({stars.length})</span>
        <span>Nearby points have similar abstracts (SPECTER2). Click a point to open the paper.</span>
      </p>
      {asTable ? (
        <table className="w-full max-w-2xl font-sans text-sm">
          <caption className="sr-only">Papers per field on the map, and how many of them are in your library</caption>
          <thead><tr className="border-b text-left text-muted-foreground"><th className="py-1.5 font-normal">Field</th><th className="py-1.5 text-right font-normal">Papers</th><th className="py-1.5 text-right font-normal">In your library</th></tr></thead>
          <tbody>
            {map.legend.map((entry, index) => (
              <tr key={entry.group} className="border-b">
                <td className="py-1.5">{entry.name}</td>
                <td className="py-1.5 text-right tabular-nums">{entry.n_papers.toLocaleString('en-US')}</td>
                <td className="py-1.5 text-right tabular-nums">{libraryPerGroup[index]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : webglFailed ? (
        <p className="py-10 text-center text-muted-foreground">This browser cannot draw the map (WebGL is off). <button type="button" className="text-primary hover:underline" onClick={() => setAsTable(true)}>Show the table</button></p>
      ) : (
        <div ref={boxRef} className="relative aspect-[4/3] w-full cursor-crosshair overflow-hidden rounded-md border"
          onMouseMove={findNearest} onMouseLeave={() => setHover(null)}
          onClick={() => { if (hover) void navigate(`/papers/${map.paper_id[hover.index]}`) }}>
          <canvas ref={canvasRef} role="img" aria-label={`Research map of ${map.paper_id.length.toLocaleString('en-US')} papers coloured by field; your ${libraryIndices.length} saved papers are ringed and your ${stars.length} recommendations are stars`}
            className="absolute inset-0 size-full" />
          <svg viewBox="0 0 400 300" className="pointer-events-none absolute inset-0 size-full" aria-hidden>
            {stars.map((index) => (
              <polygon key={index} points={starPoints(u[index] * 400, v[index] * 300, 7)} fill="var(--annotation)" stroke="var(--card)" strokeWidth={1.5} />
            ))}
            {hover && <circle cx={hover.left * 4} cy={hover.top * 3} r={5} fill="none" stroke="var(--foreground)" strokeWidth={1.5} />}
          </svg>
          {hover && (
            <div role="tooltip" className={`pointer-events-none absolute z-10 rounded-md border bg-popover px-2.5 py-1.5 font-sans text-xs shadow-sm ${hover.left > 60 ? '-translate-x-full' : ''}`}
              style={{ left: `calc(${hover.left}% + ${hover.left > 60 ? -10 : 10}px)`, top: `calc(${hover.top}% + 10px)` }}>
              <HoverCard paperId={map.paper_id[hover.index]} field={legendName(map.field[hover.index])} />
              {library.has(map.paper_id[hover.index]) && <p className="mt-0.5 font-medium">In your library</p>}
            </div>
          )}
        </div>
      )}
      {stars.length > 0 && (
        <p className="font-sans text-xs text-muted-foreground">
          Stars come from your feed (hybrid, interest mode). <Link to="/feed" className="text-primary hover:underline">Open the feed</Link>
        </p>
      )}
    </div>
  )
}

/** A five-pointed star centred on (cx, cy). */
function starPoints(cx: number, cy: number, outer: number) {
  const inner = outer * 0.45
  return Array.from({ length: 10 }, (_, i) => {
    const radius = i % 2 === 0 ? outer : inner
    const angle = (Math.PI / 5) * i - Math.PI / 2
    return `${(cx + radius * Math.cos(angle)).toFixed(2)},${(cy + radius * Math.sin(angle)).toFixed(2)}`
  }).join(' ')
}
