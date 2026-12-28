import { request } from './client';
import { directoryView } from '@contracts/format/directories';
import type { Listing } from '@contracts/format/directories';
export { directoryView } from '@contracts/format/directories';
export async function modelDirectories(
  id?: string | null,
  path?: string | null,
  signal?: AbortSignal,
) {
  const value = id || path;
  return directoryView(
    await request<Listing>(
      `/api/directories${value ? `?${new URLSearchParams({ path: value })}` : ''}`,
      { signal },
    ),
  );
}
export async function modelArtifactDirectory(id: string) {
  return directoryView(await request<Listing>(`/api/models/${encodeURIComponent(id)}/directory`));
}
export function openModelDirectory(path: string): Promise<{ opened: boolean }> {
  return request('/api/directories/open', { method: 'POST', body: JSON.stringify({ path }) });
}
