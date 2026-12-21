import { useEffect, useState } from 'react'

/** The value, once it has stopped changing for `delay` ms (typing in a search box: one request, not ten). */
export function useDebouncedValue<T>(value: T, delay = 250): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delay)
    return () => clearTimeout(timer)
  }, [value, delay])
  return debounced
}
