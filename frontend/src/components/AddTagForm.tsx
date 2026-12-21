import { useState, type FormEvent } from 'react'
import { useAddTag } from '@/api/queries'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'

/** Adds a crowdsourced tag to a paper (the living dataset). */
export function AddTagForm({ paperId }: { paperId: number }) {
  const [tag, setTag] = useState('')
  const addTag = useAddTag(paperId)
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (tag.trim()) addTag.mutate(tag, { onSuccess: () => setTag('') })
  }
  return (
    <form onSubmit={submit} className="flex max-w-sm gap-2">
      <Input aria-label="New tag" placeholder="Add a tag" maxLength={100} value={tag} onChange={(event) => setTag(event.target.value)} />
      <Button type="submit" variant="outline" disabled={!tag.trim() || addTag.isPending}>Add</Button>
    </form>
  )
}
