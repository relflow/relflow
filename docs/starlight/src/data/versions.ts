/** Illustrative versions for local previews, separate from hosted version discovery. */
export const versions = [
  {
    id: 'preview',
    label: '0.7.0 preview',
    detail: 'The docs you are reviewing',
    badge: 'PR',
    group: 'Development',
  },
  {
    id: 'latest',
    label: 'latest',
    detail: 'Tracks the main branch',
    badge: 'main',
    group: 'Development',
  },
  {
    id: 'v0.6.0',
    label: '0.6.0',
    detail: 'Latest published release',
    badge: 'Stable',
    group: 'Releases',
  },
  { id: 'v0.5.4', label: '0.5.4', detail: 'Previous release', badge: '', group: 'Releases' },
  { id: 'v0.5.3', label: '0.5.3', detail: 'Previous release', badge: '', group: 'Releases' },
] as const;
