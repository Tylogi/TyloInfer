import type { Download, DownloadEvent, DownloadRequest } from '@shared/types/contracts/downloads';
import { apiUrl, authorizedHeaders, errorFromResponse, request } from '../client';
import { readEventStream } from '../eventStream';

interface DownloadDirectory {
  path: string;
  availableBytes: number;
  totalBytes?: number;
  freeBytes?: number;
  reservedBytes?: number;
  evictPrefixCache?: boolean;
}
export const downloadsApi = {
  async list(signal?: AbortSignal): Promise<Download[]> {
    return (await request<{ downloads: Download[] }>('/api/downloads', { signal })).downloads;
  },
  get(id: string, signal?: AbortSignal): Promise<Download> {
    return request(`/api/downloads/${encodeURIComponent(id)}`, { signal });
  },
  create(input: DownloadRequest): Promise<Download> {
    return request('/api/downloads', { method: 'POST', body: JSON.stringify(input) });
  },
  cancel(id: string): Promise<Download> {
    return request(`/api/downloads/${encodeURIComponent(id)}/cancel`, { method: 'POST' });
  },
  retry(id: string): Promise<Download> {
    return request(`/api/downloads/${encodeURIComponent(id)}/retry`, { method: 'POST' });
  },
  async remove(id: string): Promise<void> {
    await request(`/api/downloads/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },
  async directory(signal?: AbortSignal): Promise<DownloadDirectory> {
    return (await request<{ directory: DownloadDirectory }>('/api/downloads/directory', { signal }))
      .directory;
  },
  async setDirectory(path: string): Promise<{ path: string; availableBytes: number }> {
    return (
      await request<{ directory: { path: string; availableBytes: number } }>(
        '/api/downloads/directory',
        { method: 'PUT', body: JSON.stringify({ path }) },
      )
    ).directory;
  },
  async events(
    id: string,
    after: number,
    onEvent: (event: DownloadEvent) => void,
    signal: AbortSignal,
  ): Promise<void> {
    const response = await fetch(
      apiUrl(`/api/downloads/${encodeURIComponent(id)}/events?after=${after}`),
      { headers: authorizedHeaders({ Accept: 'text/event-stream' }), signal },
    );
    if (!response.ok) throw await errorFromResponse(response);
    await readEventStream(response, onEvent, signal);
  },
  async reuse(
    input: DownloadRequest,
    signal?: AbortSignal,
  ): Promise<{ path: string; reusable: boolean; bytes: number }[]> {
    return (
      await request<{ files: { path: string; reusable: boolean; bytes: number }[] }>(
        '/api/downloads/reuse',
        { method: 'POST', body: JSON.stringify(input), signal },
      )
    ).files;
  },
};
