import { useState } from 'react'
import { FileText, Search } from 'lucide-react'
import { useNavigate } from 'react-router'
import { usePaperSearch } from '@/api/queries'
import { PAGES } from '@/components/layout/navigation'
import { Command, CommandGroup, CommandInput, CommandItem, CommandList } from '@/components/ui/command'
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { useDebouncedValue } from '@/hooks/use-debounced-value'
import { paperMetaText } from '@/lib/paper-meta'

interface CommandPaletteProps {
  open: boolean
  onOpenChange: (open: boolean) => void
}

/** Ctrl+K: search the 16,980 papers (PostgreSQL full text) or jump to a page. */
export function CommandPalette({ open, onOpenChange }: CommandPaletteProps) {
  const [text, setText] = useState('')
  const query = useDebouncedValue(text)
  const search = usePaperSearch(query)
  const navigate = useNavigate()
  const wantsPapers = text.trim().length >= 2
  const pages = PAGES.filter((page) => page.label.toLowerCase().includes(text.trim().toLowerCase()))
  const papers = wantsPapers ? (search.data?.results ?? []) : []

  const close = (then: () => void) => {
    onOpenChange(false)
    setText('')
    then()
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="top-[15%] translate-y-0 overflow-hidden p-0 shadow-none sm:max-w-2xl" showCloseButton={false}>
        <DialogTitle className="sr-only">Search</DialogTitle>
        <DialogDescription className="sr-only">Search papers or jump to a page</DialogDescription>
        {/* The server already ranks the papers, so cmdk must not filter them again. */}
        <Command shouldFilter={false} className="[&_[data-slot=command-input-wrapper]]:h-14">
          <CommandInput placeholder="Search papers, or jump to a page" value={text} onValueChange={setText} className="text-base" />
          <CommandList className="max-h-[60vh] pb-2">
            {pages.length > 0 && (
              <CommandGroup heading="Pages">
                {pages.map(({ to, label, icon: Icon }) => (
                  <CommandItem key={to} value={to} onSelect={() => close(() => void navigate(to))} className="py-2.5">
                    <Icon aria-hidden /> {label}
                  </CommandItem>
                ))}
              </CommandGroup>
            )}
            {wantsPapers && (
              <CommandGroup heading="Search">
                <CommandItem value="search-all" onSelect={() => close(() => void navigate(`/search?${new URLSearchParams({ q: text.trim() })}`))} className="py-2.5">
                  <Search aria-hidden /> See all results for “{text.trim()}”
                </CommandItem>
              </CommandGroup>
            )}
            {papers.length > 0 && (
              <CommandGroup heading={`Papers (${search.data?.total.toLocaleString('en')} found)`}>
                {papers.map((paper) => (
                  <CommandItem key={paper.id} value={`paper-${paper.id}`} onSelect={() => close(() => void navigate(`/papers/${paper.id}`))} className="items-start py-2.5">
                    <FileText aria-hidden className="mt-0.5" />
                    <span className="min-w-0">
                      <span className="block">{paper.title}</span>
                      <span className="block truncate text-xs text-muted-foreground">
                        {[paperMetaText(paper), paper.topic?.name].filter(Boolean).join(' · ')}
                      </span>
                    </span>
                  </CommandItem>
                ))}
              </CommandGroup>
            )}
            {wantsPapers && papers.length === 0 && (
              <p role="status" className="px-4 py-8 text-center text-sm text-muted-foreground">
                {search.isError ? search.error.message
                  : search.isFetching || query !== text ? 'Searching…'
                    : 'No paper matches. Try fewer or more general words.'}
              </p>
            )}
          </CommandList>
        </Command>
      </DialogContent>
    </Dialog>
  )
}
