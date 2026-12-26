import type {
  HubModel,
  HubProvider,
  HubReference,
  HubSummary,
  OfficialModels,
} from '@shared/types/contracts/hub';
import { request } from '../client';

interface SearchOptions {
  cursor?: string;
  format?: string;
  sort?: string;
  signal?: AbortSignal;
}
export const hubApi = {
  search(
    provider: HubProvider,
    query: string,
    options: SearchOptions = {},
  ): Promise<{ models: HubSummary[]; next: string | null }> {
    const params = new URLSearchParams({ q: query, limit: '40' });
    if (options.cursor) params.set('cursor', options.cursor);
    if (options.format) params.set('format', options.format);
    if (options.sort) params.set('sort', options.sort);
    return request(`/api/hub/${provider}?${params}`, { signal: options.signal });
  },
  get(
    this: void,
    provider: HubProvider,
    repository: string,
    revision?: string,
    signal?: AbortSignal,
  ): Promise<HubModel> {
    return request(
      `/api/hub/${provider}/${encodeURIComponent(repository)}${revision ? `?revision=${encodeURIComponent(revision)}` : ''}`,
      { signal },
    );
  },
  async readme(model: HubReference, signal?: AbortSignal): Promise<string | null> {
    return (
      await request<{ text: string | null }>(
        `/api/hub/${model.provider}/${encodeURIComponent(model.repository)}/readme${model.revision ? `?revision=${encodeURIComponent(model.revision)}` : ''}`,
        { signal },
      )
    ).text;
  },
  resolve(reference: string, provider: HubProvider, signal?: AbortSignal): Promise<HubReference> {
    return request('/api/hub/resolve', {
      method: 'POST',
      body: JSON.stringify({ reference, provider }),
      signal,
    });
  },
  official(refresh = false, signal?: AbortSignal): Promise<OfficialModels> {
    return request(`/api/hub/official${refresh ? '?refresh=true' : ''}`, { signal });
  },
  officialLocal(signal?: AbortSignal): Promise<OfficialModels> {
    return request('/api/hub/official/local', { signal });
  },
  probe(
    model: HubReference,
    paths?: string[],
    signal?: AbortSignal,
  ): Promise<{
    files: {
      path: string;
      reachable: boolean;
      status: number | null;
      size: number | null;
      ranges: boolean;
    }[];
  }> {
    return request('/api/hub/probe', {
      method: 'POST',
      body: JSON.stringify({ ...model, paths }),
      signal,
    });
  },
};
