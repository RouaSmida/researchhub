import type { ReactNode } from 'react'
import { Link } from 'react-router'
import type { ExplainedRule } from '@/api/types'

const MAX_LINKS = 3
const count = (value: unknown) => Number(value).toLocaleString('en')

/** The numbers behind a sentence, in words. Only for the rules whose sentence does not already say everything. */
function evidenceText({ rule_id, evidence }: ExplainedRule): ReactNode {
  if (!evidence) return null
  if (rule_id === 'community') return `Out of ${count(evidence.n_savers)} researchers who saved this paper.`
  if (rule_id === 'similar_researchers_topic') {
    return `${count(evidence.neighbours_reading_topic)} of the ${count(evidence.neighbours)} researchers closest to you saved papers on it.`
  }
  if (rule_id === 'interest' && evidence.reason === 'boosted') return `Your boost adds ${Number(evidence.bonus).toFixed(2)} to its score.`
  return null
}

/** What a rule found: the matched keywords, the papers of the user's library (as links), or the counts. */
export function RuleEvidence({ rule }: { rule: ExplainedRule }) {
  const keywords = (rule.evidence?.keywords as string[] | undefined) ?? []
  const papers = rule.evidence_papers
  const text = evidenceText(rule)
  if (!keywords.length && !papers.length && !text) return null
  return (
    <div className="mt-1 space-y-1 text-[0.95rem] leading-5 text-muted-foreground">
      {keywords.length > 0 && (
        <p className="flex flex-wrap gap-1.5">
          {keywords.map((keyword) => <mark key={keyword} className="rounded-sm bg-highlight px-1.5 text-foreground">{keyword}</mark>)}
        </p>
      )}
      {papers.length > 0 && (
        <ul className="space-y-1">
          {papers.slice(0, MAX_LINKS).map((paper) => (
            <li key={paper.id}>
              <Link to={`/papers/${paper.id}`} className="text-primary underline-offset-4 hover:underline">{paper.title}</Link>
            </li>
          ))}
          {papers.length > MAX_LINKS && <li>and {papers.length - MAX_LINKS} more</li>}
        </ul>
      )}
      {text && <p>{text}</p>}
    </div>
  )
}
