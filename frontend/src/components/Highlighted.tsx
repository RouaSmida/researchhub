import { splitByKeywords } from '@/lib/highlight'

/** Text with the matched keywords marked. Built from plain strings, so HTML in an abstract stays harmless text. */
export function Highlighted({ text, keywords }: { text: string; keywords: string[] }) {
  return (
    <>
      {splitByKeywords(text, keywords).map((part, index) => part.match
        ? <mark key={index} className="marker">{part.text}</mark>
        : part.text)}
    </>
  )
}
