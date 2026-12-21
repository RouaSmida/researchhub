import type { FormEvent } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Link } from 'react-router'
import { api, unwrap } from '@/api/client'
import { startSession } from '@/api/session'
import { Button } from '@/components/ui/button'
import { AuthLayout, Field, FormError } from '@/pages/AuthLayout'

export function RegisterPage() {
  const register = useMutation({
    mutationFn: (body: { email: string; password: string; name: string | null; institution: string | null }) =>
      unwrap(api.POST('/api/v1/auth/register', { body })),
    onSuccess: startSession, // a new account has an empty library, so the feed sends it to onboarding
  })
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const text = (name: string) => String(form.get(name) ?? '').trim()
    register.mutate({
      email: text('email'), password: String(form.get('password')),
      name: text('name') || null, institution: text('institution') || null,
    })
  }

  return (
    <AuthLayout
      title="Create your account" intro="Next, you tell us what you work on. Your first papers follow at once."
      footer={<>Already registered? <Link to="/login" className="font-medium text-primary underline-offset-4 hover:underline">Log in</Link></>}
    >
      <form onSubmit={submit} className="space-y-5">
        <Field id="name" label="Name (optional)" autoComplete="name" maxLength={200} autoFocus />
        <Field id="institution" label="Institution (optional)" autoComplete="organization" maxLength={200} />
        <Field id="email" label="Email" type="email" autoComplete="email" required />
        <Field id="password" label="Password" type="password" autoComplete="new-password" required minLength={8} maxLength={72} hint="At least 8 characters." />
        <FormError error={register.error} />
        <Button type="submit" size="lg" className="w-full" disabled={register.isPending}>{register.isPending ? 'Creating…' : 'Create account'}</Button>
      </form>
    </AuthLayout>
  )
}
