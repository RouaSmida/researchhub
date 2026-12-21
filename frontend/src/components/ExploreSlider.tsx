import { SettledSlider, type SettledSliderProps } from '@/components/SettledSlider'

type Props = Pick<SettledSliderProps, 'value' | 'onChange' | 'disabledReason'>

/** Focus to Explore: how strongly each paper must differ from the ones above it (MMR). */
export function ExploreSlider(props: Props) {
  return <SettledSlider label="Explore" lowLabel="Focused" highLabel="Varied" {...props} />
}

/** How much a rising topic lifts its papers. */
export function TrendSlider(props: Props) {
  return <SettledSlider label="Trend" lowLabel="Ignore trends" highLabel="Rising topics first" {...props} />
}
