import { useOutletContext } from 'react-router'

/** Opens the quick-look panel of a paper; provided by AppShell to every page inside it. */
export const useOpenPaper = () => useOutletContext<{ openPaper: (paperId: number) => void }>().openPaper
