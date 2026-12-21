import type { ReactNode } from 'react'
import type { Rule } from '@/api/types'
import { RULE_ICONS, UNKNOWN_RULE } from '@/lib/engine-labels'

/** One explanation: the rule engine's sentence, with an icon for the kind of evidence. children follow the sentence, evidence goes below it. */
export function WhyChip({ rule, children, evidence }: { rule: Rule; children?: ReactNode; evidence?: ReactNode }) {
  const { icon: Icon, label } = RULE_ICONS[rule.rule_id] ?? UNKNOWN_RULE
  return (
    <li className="text-sm leading-6" data-rule={rule.rule_id}>
      <div className="flex items-start gap-2">
        <span className="mt-0.5 grid size-5 shrink-0 place-items-center rounded-sm bg-accent text-accent-foreground" title={label}>
          <Icon aria-hidden className="size-3.5" />
          <span className="sr-only">{label}: </span>
        </span>
        <span>{rule.sentence}{children}</span>
      </div>
      {evidence}
    </li>
  )
}
