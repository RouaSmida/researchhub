import type { FormEvent } from 'react'
import { useMutation } from '@tanstack/react-query'
import { FlaskConical } from 'lucide-react'
import { Link, useLocation } from 'react-router'
import { api, unwrap } from '@/api/client'
import { startSession } from '@/api/session'
import { Button } from '@/components/ui/button'
import { AuthLayout, Field, FormError } from '@/pages/AuthLayout'

/**
 * Demo login, for development only. Vite replaces import.meta.env.DEV with `false` in a production
 * build and removes the dead code; the password itself is in .env.development.local, a file that
 * git ignores and that Vite never reads for a build.
 */
const DEMO_LOGIN = import.meta.env.DEV && import.meta.env.VITE_DEMO_PASSWORD
  ? { email: 'demo503@researchhub.local', password: import.meta.env.VITE_DEMO_PASSWORD }
  : null

export function LoginPage() {
  const location = useLocation()
  const login = useMutation({
    mutationFn: (body: { email: string; password: string }) => unwrap(api.POST('/api/v1/auth/login', { body })),
    onSuccess: startSession, // PublicOnlyRoute then moves on to the page the user asked for
  })
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    login.mutate({ email: String(form.get('email')).trim(), password: String(form.get('password')) })
  }

  return (
    <AuthLayout
      title="Welcome back" intro="Log in to see today’s papers, and why they are there."
      footer={<>New here? <Link to="/register" state={location.state} className="font-medium text-primary underline-offset-4 hover:underline">Create an account</Link></>}
    >
      <form onSubmit={submit} className="space-y-5">
        <Field id="email" label="Email" type="email" autoComplete="email" required autoFocus />
        <Field id="password" label="Password" type="password" autoComplete="current-password" required />
        <FormError error={login.error} />
        <Button type="submit" size="lg" className="w-full" disabled={login.isPending}>{login.isPending ? 'Logging in…' : 'Log in'}</Button>
      </form>
      {DEMO_LOGIN && (
        <Button type="button" variant="outline" size="lg" className="mt-3 w-full" disabled={login.isPending} onClick={() => login.mutate(DEMO_LOGIN)}>
          <FlaskConical aria-hidden /> Try as demo researcher 503
        </Button>
      )}
    </AuthLayout>
  )
}
