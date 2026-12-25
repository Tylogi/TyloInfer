import { request } from '../client';
import type {
  LoadOptions,
  ModelDescription,
  ModelStatus,
  NativeRuntimeStatus,
  ModelResources,
  ModelsConfiguration,
  CacheQuery,
  CacheInventory,
  LoadPlan,
  ModelAnalysis,
} from '../../../../shared/inference/models/types';
export type {
  LoadOptions,
  ModelDescription,
  ModelStatus,
  NativeRuntimeStatus,
  ModelResources,
  ModelsConfiguration,
  CacheQuery,
  CacheInventory,
  LoadPlan,
  ModelAnalysis,
} from '../../../../shared/inference/models/types';

export interface ModelFile {
  path: string;
  bytes: number;
  modified: number;
  inode: number;
}
export interface ModelDeletion {
  token: string;
  files: ModelFile[];
  bytes: number;
}
export interface ModelMetric {
  id: number;
  modelId: string;
  createdAt: string;
  usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number } | null;
  metrics: Record<string, unknown> | null;
}
export interface RemoteNode {
  id: string;
  name: string;
  url: string;
  enabled: boolean;
  keyEnvironment?: string;
  models?: Record<string, string>;
  health?: { healthy: boolean; error?: string; checkedAt: string };
}
export interface ModelProfile {
  id: string;
  name: string;
  modelId: string;
  options: LoadOptions;
}
const endpoint = (id: string) => `/api/models/${encodeURIComponent(id)}`;

export const modelObjects = {
  async list(refresh = false, includeComponents = false): Promise<ModelDescription[]> {
    const query = new URLSearchParams();
    if (refresh) query.set('refresh', 'true');
    if (includeComponents) query.set('components', 'true');
    return (
      await request<{ models: ModelDescription[] }>(`/api/models${query.size ? '?' + query : ''}`)
    ).models;
  },
  get(id: string, signal?: AbortSignal): Promise<ModelDescription> {
    return request(endpoint(id), { signal });
  },
  register(path: string): Promise<ModelDescription> {
    return request('/api/models', { method: 'POST', body: JSON.stringify({ path }) });
  },
  async discover(directory: string): Promise<ModelDescription[]> {
    return (
      await request<{ models: ModelDescription[] }>('/api/models/discover', {
        method: 'POST',
        body: JSON.stringify({ directory }),
      })
    ).models;
  },
  configuration(): Promise<ModelsConfiguration> {
    return request('/api/models/configuration');
  },
  configureModels(value: Partial<ModelsConfiguration>): Promise<ModelsConfiguration> {
    return request('/api/models/configuration', { method: 'PUT', body: JSON.stringify(value) });
  },
  loadPlan(id: string, options: LoadOptions = {}, signal?: AbortSignal): Promise<LoadPlan> {
    return request(`${endpoint(id)}/load-plan`, { method: 'POST', body: JSON.stringify(options), signal });
  },
  cacheEntries(id: string, query: CacheQuery = {}, signal?: AbortSignal): Promise<CacheInventory> {
    const params = new URLSearchParams(
      Object.entries(query)
        .filter(([, value]) => value !== undefined)
        .map(([key, value]) => [key, String(value)]),
    );
    return request(`${endpoint(id)}/cache/entries?${params}`, { signal });
  },
  cacheText(
    id: string,
    namespace: string,
    digest: string,
    offset = 0,
    limit = 16384,
    signal?: AbortSignal,
  ): Promise<{ text: string; tokens: number; characters: number; offset: number; limit: number }> {
    return request(
      `${endpoint(id)}/cache/text?${new URLSearchParams({ namespace, id: digest, offset: String(offset), limit: String(limit) })}`,
      { signal },
    );
  },
  purgeCache(
    id: string,
    namespace?: string,
  ): Promise<{ releasedBytes: number; removed: number; failed: number }> {
    return request(
      `${endpoint(id)}/cache/entries${namespace ? `?namespace=${encodeURIComponent(namespace)}` : ''}`,
      { method: 'DELETE' },
    );
  },
  status(id: string, signal?: AbortSignal): Promise<ModelStatus> {
    return request(`${endpoint(id)}/status`, { signal });
  },
  capabilities(id: string, signal?: AbortSignal): Promise<NativeRuntimeStatus> {
    return request(`${endpoint(id)}/capabilities`, { signal });
  },
  load(id: string, options: LoadOptions = {}): Promise<ModelDescription> {
    return request(`${endpoint(id)}/load`, { method: 'POST', body: JSON.stringify(options) });
  },
  unload(id: string, force = false): Promise<ModelDescription> {
    return request(`${endpoint(id)}/unload`, { method: 'POST', body: JSON.stringify({ force }) });
  },
  configure(id: string, options: LoadOptions): Promise<ModelDescription> {
    return request(`${endpoint(id)}/configuration`, {
      method: 'PUT',
      body: JSON.stringify(options),
    });
  },
  async files(id: string): Promise<ModelFile[]> {
    return (await request<{ files: ModelFile[] }>(`${endpoint(id)}/files`)).files;
  },
  deletion(id: string): Promise<ModelDeletion> {
    return request(`${endpoint(id)}/deletion`);
  },
  remove(id: string, token: string): Promise<{ deleted: string }> {
    return request(endpoint(id), { method: 'DELETE', body: JSON.stringify({ token }) });
  },
  analysis(id: string, signal?: AbortSignal): Promise<ModelAnalysis> {
    return request(`${endpoint(id)}/analysis`, { signal });
  },
  cache(
    id: string,
    action: 'clear' | 'trim' | 'budget' | 'refresh',
    parameters: Record<string, unknown> = {},
  ): Promise<Record<string, unknown>> {
    return request(`${endpoint(id)}/cache`, {
      method: 'POST',
      body: JSON.stringify({ action, parameters }),
    });
  },
  async logs(id: string): Promise<Array<{ time: string; message: string }>> {
    return (
      await request<{ logs: Array<{ time: string; message: string }> }>(`${endpoint(id)}/logs`)
    ).logs;
  },
  resources(): Promise<ModelResources> {
    return request('/api/resources');
  },
  async metrics(model?: string): Promise<ModelMetric[]> {
    return (
      await request<{ metrics: ModelMetric[] }>(
        `/api/metrics${model ? `?model=${encodeURIComponent(model)}` : ''}`,
      )
    ).metrics;
  },
  async nodes(refresh = false): Promise<RemoteNode[]> {
    return (await request<{ nodes: RemoteNode[] }>(`/api/nodes${refresh ? '?refresh=true' : ''}`))
      .nodes;
  },
  saveNode(node: RemoteNode): Promise<RemoteNode> {
    const { id, health: _health, ...body } = node;
    return request(`/api/nodes/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(body),
    });
  },
  removeNode(id: string): Promise<unknown> {
    return request(`/api/nodes/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },
  async aliases(): Promise<Array<{ alias: string; modelId: string }>> {
    return (await request<{ aliases: Array<{ alias: string; modelId: string }> }>('/api/aliases'))
      .aliases;
  },
  setAlias(alias: string, model: string): Promise<unknown> {
    return request(`/api/aliases/${encodeURIComponent(alias)}`, {
      method: 'PUT',
      body: JSON.stringify({ model }),
    });
  },
  removeAlias(alias: string): Promise<unknown> {
    return request(`/api/aliases/${encodeURIComponent(alias)}`, { method: 'DELETE' });
  },
  async profiles(): Promise<ModelProfile[]> {
    return (await request<{ profiles: ModelProfile[] }>('/api/profiles')).profiles;
  },
  saveProfile(profile: Omit<ModelProfile, 'id'> & { id?: string }): Promise<{ id: string }> {
    return request('/api/profiles', { method: 'POST', body: JSON.stringify(profile) });
  },
  removeProfile(id: string): Promise<unknown> {
    return request(`/api/profiles/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },
};
