import type { ReactNode } from 'react'
import type { Rule } from '@/api/types'
import { RULE_ICONS, UNKNOWN_RULE } from '@/lib/engine-labels'

interface WhyChipProps {
  rule: Rule
  /** icon: a line in a panel. footnote: numbered, under a recommendation. note: written in the margin of a paper. */
  look?: 'icon' | 'footnote' | 'note'
  /** The footnote's number, the same as the marker after the title. */
  number?: number
  /** Follows the sentence. */
  children?: ReactNode
  /** Goes below the sentence. */
  evidence?: ReactNode
}

/** One explanation: the rule engine's sentence, dressed as an icon line, a footnote or a margin note. */
export function WhyChip({ rule, look = 'icon', number, children, evidence }: WhyChipProps) {
  const { icon: Icon, label } = RULE_ICONS[rule.rule_id] ?? UNKNOWN_RULE
  const kind = <span className="sr-only">{label}: </span>
  if (look === 'note') {
    return (
      <li className="border-l-2 border-annotation-rule pl-4 text-[1.05rem] leading-6 text-annotation italic" data-rule={rule.rule_id} title={label}>
        {kind}{rule.sentence}{children}
        {evidence}
      </li>
    )
  }
  return (
    <li className="leading-6" data-rule={rule.rule_id}>
      <div className="flex items-start gap-2">
        {look === 'footnote'
          ? <span className="w-2.5 shrink-0 text-right text-xs leading-4 text-annotation" title={label}><span aria-hidden>{number}</span>{kind}</span>
          : <span className="mt-0.5 grid size-5 shrink-0 place-items-center rounded-sm bg-accent text-accent-foreground" title={label}><Icon aria-hidden className="size-3.5" />{kind}</span>}
        <span className="min-w-0">{rule.sentence}{children}</span>
      </div>
      {evidence && <div className="ml-7">{evidence}</div>}
    </li>
  )
}
