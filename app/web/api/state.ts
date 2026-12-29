import type {
  FileEntry,
  DeletionPlan,
  ModelAliases,
  EngineLogEntry,
  LoadOptions,
  ModelDescription,
  ModelStatus,
  NativeRuntimeStatus,
  ModelsConfiguration,
  CacheQuery,
  CacheInventory,
  LoadPlan,
  ModelAnalysis,
  Hardware,
} from '@contracts/api/native';
import { request, apiConnectionRevision, assertApiConnection } from './client';
import { statusWithCapabilities } from '@contracts/format/runtime';

const endpoint = (id: string) => `/api/models/${encodeURIComponent(id)}`;

export const modelObjects = {
  list: async (
    refresh = false,
    includeComponents = false,
    signal?: AbortSignal,
  ): Promise<ModelDescription[]> => {
    const query = new URLSearchParams();
    if (refresh) query.set('refresh', 'true');
    if (includeComponents) query.set('components', 'true');
    return (
      await request<{ models: ModelDescription[] }>(
        `/api/models${query.size ? '?' + query.toString() : ''}`,
        { signal },
      )
    ).models;
  },
  get: (id: string, signal?: AbortSignal): Promise<ModelDescription> => {
    return request(endpoint(id), { signal });
  },
  discover: async (directory: string): Promise<ModelDescription[]> => {
    return (
      await request<{ models: ModelDescription[] }>('/api/models/discover', {
        method: 'POST',
        body: JSON.stringify({ directory }),
      })
    ).models;
  },
  configuration: (): Promise<ModelsConfiguration> => {
    return request('/api/models/configuration');
  },
  configureModels: (value: Partial<ModelsConfiguration>): Promise<ModelsConfiguration> => {
    return request('/api/models/configuration', { method: 'PUT', body: JSON.stringify(value) });
  },
  loadPlan: (id: string, options: LoadOptions = {}, signal?: AbortSignal): Promise<LoadPlan> => {
    return request(`${endpoint(id)}/load-plan`, {
      method: 'POST',
      body: JSON.stringify(options),
      signal,
    });
  },
  cacheEntries: (
    id: string,
    query: CacheQuery = {},
    signal?: AbortSignal,
  ): Promise<CacheInventory> => {
    const params = new URLSearchParams(
      Object.entries(query)
        .filter(([, value]) => value !== undefined)
        .map(([key, value]) => [key, String(value)]),
    );
    return request(`${endpoint(id)}/cache/entries?${params}`, { signal });
  },
  cacheText: (
    id: string,
    namespace: string,
    digest: string,
    offset = 0,
    limit = 16384,
    signal?: AbortSignal,
  ): Promise<{
    text: string;
    tokens: number;
    characters: number;
    offset: number;
    limit: number;
  }> => {
    return request(
      `${endpoint(id)}/cache/text?${new URLSearchParams({ namespace, id: digest, offset: String(offset), limit: String(limit) })}`,
      { signal },
    );
  },
  purgeCache: (
    id: string,
    namespace?: string,
  ): Promise<{ releasedBytes: number; removed: number; failed: number }> => {
    return request(
      `${endpoint(id)}/cache/entries${namespace ? `?namespace=${encodeURIComponent(namespace)}` : ''}`,
      { method: 'DELETE' },
    );
  },
  status: (id: string, signal?: AbortSignal): Promise<ModelStatus> => {
    return request(`${endpoint(id)}/status`, { signal });
  },
  capabilities: (id: string, signal?: AbortSignal): Promise<NativeRuntimeStatus> => {
    return request(`${endpoint(id)}/capabilities`, { signal });
  },
  load: (id: string, options: LoadOptions = {}): Promise<ModelDescription> => {
    return request(`${endpoint(id)}/load`, { method: 'POST', body: JSON.stringify(options) });
  },
  unload: (id: string, force = false): Promise<ModelDescription> => {
    return request(`${endpoint(id)}/unload`, { method: 'POST', body: JSON.stringify({ force }) });
  },
  configure: (id: string, options: LoadOptions): Promise<ModelDescription> => {
    return request(`${endpoint(id)}/configuration`, {
      method: 'PUT',
      body: JSON.stringify(options),
    });
  },
  files: async (id: string, signal?: AbortSignal) => {
    return (await request<{ files: FileEntry[] }>(`${endpoint(id)}/files`, { signal })).files;
  },
  deletion: (id: string): Promise<DeletionPlan> => {
    return request(`${endpoint(id)}/deletion`);
  },
  remove: (id: string, token: string): Promise<{ deleted: string }> => {
    return request(endpoint(id), { method: 'DELETE', body: JSON.stringify({ token }) });
  },
  analysis: (id: string, signal?: AbortSignal): Promise<ModelAnalysis> => {
    return request(`${endpoint(id)}/analysis`, { signal });
  },
  cache: (
    id: string,
    action: 'clear' | 'trim' | 'budget' | 'refresh',
    parameters: Record<string, unknown> = {},
  ): Promise<Record<string, unknown>> => {
    return request(`${endpoint(id)}/cache`, {
      method: 'POST',
      body: JSON.stringify({ action, parameters }),
    });
  },
  logs: async (id: string, signal?: AbortSignal) => {
    return (await request<{ logs: EngineLogEntry[] }>(`${endpoint(id)}/logs`, { signal })).logs;
  },
  aliases: async () => {
    return (await request<ModelAliases>('/api/aliases')).aliases;
  },
  setAlias: (alias: string, model: string): Promise<unknown> => {
    return request(`/api/aliases/${encodeURIComponent(alias)}`, {
      method: 'PUT',
      body: JSON.stringify({ model }),
    });
  },
  removeAlias: (alias: string): Promise<unknown> => {
    return request(`/api/aliases/${encodeURIComponent(alias)}`, { method: 'DELETE' });
  },
};
let scope = -1;
type Sample = {
  until: number;
  value: Promise<unknown>;
  controller: AbortController;
  readers: number;
  settled: boolean;
  identity?: string;
};
const samples = new Map<string, Sample>();

function start<T>(
  key: string,
  read: (signal: AbortSignal) => Promise<T>,
  until: number,
  identity?: string,
): Sample {
  const controller = new AbortController();
  const value = read(controller.signal);
  const sample: Sample = { until, value, controller, readers: 0, settled: false, identity };
  void value.then(
    () => {
      sample.settled = true;
    },
    () => {
      sample.settled = true;
      if (samples.get(key) === sample) samples.delete(key);
    },
  );
  return sample;
}

async function wait<T>(key: string, sample: Sample, signal?: AbortSignal): Promise<T> {
  signal?.throwIfAborted();
  sample.readers++;
  let cancel: Promise<never> | undefined;
  let abort: (() => void) | undefined;
  if (signal) {
    const pending = Promise.withResolvers<never>();
    cancel = pending.promise;
    abort = () => pending.reject(signal.reason);
    signal.addEventListener('abort', abort, { once: true });
  }
  try {
    if (signal?.aborted) abort?.();
    return (cancel ? await Promise.race([sample.value, cancel]) : await sample.value) as T;
  } finally {
    if (signal && abort) signal.removeEventListener('abort', abort);
    if (--sample.readers === 0 && signal?.aborted && !sample.settled) {
      if (samples.get(key) === sample) samples.delete(key);
      sample.controller.abort(signal.reason);
    }
  }
}

export async function cached<T>(
  key: string,
  read: (signal: AbortSignal) => Promise<T>,
  ttl = 250,
  signal?: AbortSignal,
  identity?: string,
): Promise<T> {
  signal?.throwIfAborted();
  const current = apiConnectionRevision();
  if (current !== scope) {
    invalidateNativeState();
    scope = current;
  }
  const now = Date.now();
  // Analysis includes full tensor tables. Retain only the selected checkpoint.
  for (const [id, sample] of samples)
    if (
      sample.settled &&
      (sample.until <= now ||
        (key.startsWith('analysis:') && id.startsWith('analysis:') && id !== key))
    )
      samples.delete(id);
  let sample = samples.get(key);
  if (!sample || sample.identity !== identity) {
    sample = start(key, read, now + ttl, identity);
    samples.set(key, sample);
  }
  return wait<T>(key, sample, signal);
}
export const nativeModels = (signal?: AbortSignal) =>
  cached('models', (shared) => modelObjects.list(false, false, shared), undefined, signal);
export const hardware = () =>
  cached('hardware', (signal) => request<Hardware>('/api/hardware', { signal }), 1000);
export const nativeStatus = (id: string): Promise<ModelStatus> =>
  cached(`status:${id}`, async (signal) => {
    const revision = apiConnectionRevision();
    const status = await modelObjects.status(id, signal);
    assertApiConnection(revision, signal);
    const instance = status.runtime?.instance_id;
    const key = `capabilities:${id}`;
    // Only a stable worker identity lets capabilities survive a status poll.
    if (status.state !== 'loaded' || typeof instance !== 'string' || !instance) {
      samples.delete(key);
      return status.state === 'loaded'
        ? statusWithCapabilities(status, await modelObjects.capabilities(id, signal))
        : status;
    }
    const capabilities = await cached(
      key,
      (shared) => modelObjects.capabilities(id, shared),
      60_000,
      signal,
      instance,
    );
    return statusWithCapabilities(status, capabilities);
  });
export function invalidateNativeState() {
  for (const sample of samples.values()) if (!sample.settled) sample.controller.abort();
  samples.clear();
}
export async function selectModel(id?: string | null): Promise<ModelDescription> {
  const list = await nativeModels();
  const exact = id && list.find((m) => m.id === id);
  if (exact) return exact;
  const matches = id ? list.filter((m) => m.name === id) : list.filter((m) => m.state === 'loaded');
  if (id && matches.length > 1)
    throw new Error('Select a model by ID. Multiple models have this name.');
  const model = matches[0];
  if (!model) throw new Error('Select a loaded model.');
  return model;
}
