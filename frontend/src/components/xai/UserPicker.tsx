import { useState, type FormEvent } from 'react'
import { cn } from 'cn'
import { UserRound } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { DEMO_USERS, LAST_DATASET_USER, parseDatasetUser } from '@/lib/xai'

interface UserPickerProps {
  /** undefined = the signed-in user */
  userId: number | undefined
  onPick: (user: number | 'me') => void
}

/** Admin only: my own library, one of three demo researchers, or any CiteULike researcher by number. */
export function UserPicker({ userId, onPick }: UserPickerProps) {
  const [text, setText] = useState('')
  const [invalid, setInvalid] = useState(false)

  const submit = (event: FormEvent) => {
    event.preventDefault()
    const id = parseDatasetUser(text)
    setInvalid(id === null)
    if (id !== null) onPick(id)
  }

  const choice = (selected: boolean) => cn(
    'flex min-h-12 items-center gap-2 rounded-lg border px-4 py-2 text-left text-sm transition-colors',
    selected ? 'border-primary bg-accent text-accent-foreground' : 'bg-card hover:border-input',
  )
  return (
    <section aria-label="Whose recommendations" className="flex flex-wrap items-end gap-x-3 gap-y-4">
      <button type="button" aria-pressed={userId === undefined} className={choice(userId === undefined)} onClick={() => onPick('me')}>
        <UserRound aria-hidden className="size-4" /> <span className="font-medium">Me</span>
      </button>
      {DEMO_USERS.map((demo) => (
        <button key={demo.id} type="button" aria-pressed={userId === demo.id} className={choice(userId === demo.id)} onClick={() => onPick(demo.id)}>
          <span>
            <span className="block font-medium">{demo.name}</span>
            <span className="block text-xs text-muted-foreground">No. {demo.id}, {demo.detail}</span>
          </span>
        </button>
      ))}
      <form onSubmit={submit} noValidate className="ml-auto">
        <Label htmlFor="dataset-user" className="mb-1.5">Any researcher, 0 to {LAST_DATASET_USER.toLocaleString('en')}</Label>
        <div className="flex gap-2">
          <Input id="dataset-user" inputMode="numeric" className="w-32" placeholder="Number" value={text} aria-invalid={invalid}
            aria-describedby={invalid ? 'dataset-user-error' : undefined} onChange={(event) => { setText(event.target.value); setInvalid(false) }} />
          <Button type="submit" variant="outline">Show</Button>
        </div>
        {invalid && <p id="dataset-user-error" role="alert" className="mt-1.5 text-sm text-destructive">Enter a whole number from 0 to {LAST_DATASET_USER.toLocaleString('en')}.</p>}
      </form>
    </section>
  )
}
