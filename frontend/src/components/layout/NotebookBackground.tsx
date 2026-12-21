import { useLocation } from 'react-router'

/** Pages full of tables and charts, where the background must step back. */
const DENSE_PAGES = ['/xai', '/insights']

/**
 * The ink squares. Sizes and loop times differ and the delays are negative, so the squares never move
 * together and the page does not start from one fixed picture. Most of them sit near the edges,
 * because the sheets cover the middle.
 */
const SQUARES = [
  { ink: '#1f3a5f', opacity: 0.09, size: 380, seconds: 75, delay: -12, style: { top: '4%', left: '10%' } },
  { ink: '#8a3b2e', opacity: 0.08, size: 300, seconds: 60, delay: -34, style: { top: '10%', right: '2%' } },
  { ink: '#c9a227', opacity: 0.09, size: 320, seconds: 90, delay: -50, style: { bottom: '4%', left: '16%' } },
  { ink: '#5e7d6a', opacity: 0.09, size: 340, seconds: 68, delay: -21, style: { bottom: '8%', right: '6%' } },
  { ink: '#1f3a5f', opacity: 0.06, size: 220, seconds: 48, delay: -8, style: { top: '48%', right: '1%' } },
]

/** The lab notebook under the sheets: faint graph paper and slow ink squares. Decoration only. */
export function NotebookBackground() {
  const { pathname } = useLocation()
  return (
    <div aria-hidden className="notebook" data-quiet={DENSE_PAGES.includes(pathname) || undefined}>
      {SQUARES.map(({ ink, opacity, size, seconds, delay, style }, index) => (
        <div key={index} className="ink-square" style={{
          ...style, width: size, height: size, background: ink, opacity: `calc(${opacity} * var(--ink-square-opacity))`,
          animationDuration: `${seconds}s`, animationDelay: `${delay}s`,
        }} />
      ))}
      <div className="notebook-grid" />
    </div>
  )
}
