import type { ListenerChange } from '../../shared/types/runtime-api.ts';
import { rpcCall } from './model-api.ts';
import type { coreReads } from '../host/page-reads.ts';
import type { studioReads } from '../host/studio-reads.ts';
import type { PluginService } from '../host/service.ts';
import type { JobProgress } from '../../shared/types/contracts/jobs.ts';
import type { RpcConnection, RpcPayload } from './types.ts';
import { downloadJob, selectDownloadFiles } from '../../shared/catalog/downloadPresentation.ts';

type Handlers = Omit<ReturnType<typeof coreReads>, 'resources'> &
  ReturnType<typeof studioReads> & {
    service: PluginService['snapshot'];
  };
type Resources = { [K in keyof Handlers]: Awaited<ReturnType<Handlers[K]>> };
export type PageApi = ReturnType<typeof createPageApi>;

export const PAGE_REFRESH_MS = 5000;
export const pageResources = {
  overview: ['status', 'instances', 'service'],
  models: ['catalog', 'status', 'instances'],
  service: ['policy', 'status', 'service'],
  resources: ['resources', 'status', 'instances'],
  downloads: ['download_directory', 'downloads'],
  logs: [], // Log history owns its polling and pause control.
  analysis: ['catalog', 'analysis'],
} satisfies Record<string, (keyof Resources)[]>;
export type PageView = keyof typeof pageResources;

type PageResource = (typeof pageResources)[PageView][number];
export type PageValues = { [K in PageResource]?: { value?: Resources[K]; error?: Error } };

interface DraftDownload {
  repo_id: string;
  revision: string;
  include: string[];
}

export function createPageApi(connection: RpcConnection) {
  const call = rpcCall(connection);
  const studioResources = new Set([
    'status',
    'instances',
    'catalog',
    'serving',
    'resources',
    'hardware',
    'directory',
    'analysis',
    'cache_profile',
    'policy',
    'memory_policy',
  ]);
  const read = <K extends keyof Resources>(
    resource: K,
    params?: RpcPayload,
    signal?: AbortSignal,
  ) => {
    const result =
      resource === 'service'
        ? call('service/get', {}, signal)
        : studioResources.has(resource)
          ? call('studio/read', { ...params, resource }, signal)
          : call(
              'core/read',
              { resource, ...(params && Object.keys(params).length ? { params } : {}) },
              signal,
            );
    return result as Promise<Resources[K]>;
  };

  let cache = new Map<
    string,
    { query: string; value: Resources[PageResource]; updatedAt: number }
  >();

  function requests(view: PageView, params: RpcPayload) {
    return pageResources[view]
      .filter((name) => name !== 'analysis' || params.analysis?.model)
      .map((name) => {
        const input = params[name] ?? {};
        // Keep only the last tensor report, and keep global status separate from selected-model status.
        const slot = name === 'status' && input.model ? 'modelStatus' : name;
        const query = JSON.stringify(input);
        const cached = cache.get(slot);
        return { name, input, slot, query, entry: cached?.query === query ? cached : undefined };
      });
  }

  function cachedPage(view: PageView, params: RpcPayload = {}): PageValues {
    return Object.fromEntries(
      requests(view, params).flatMap(({ name, entry }) =>
        entry ? [[name, { value: entry.value }]] : [],
      ),
    );
  }

  async function page(
    view: PageView,
    params: RpcPayload = {},
    signal?: AbortSignal,
  ): Promise<PageValues> {
    const current = cache;
    const entries = await Promise.all(
      requests(view, params).map(async ({ name, input, slot, query, entry }) => {
        if (entry && Date.now() - entry.updatedAt < PAGE_REFRESH_MS) {
          return [name, { value: entry.value }];
        }
        try {
          const value = await read(name, input, signal);
          if (!signal?.aborted) current.set(slot, { query, value, updatedAt: Date.now() });
          return [name, { value }];
        } catch (error) {
          return [name, { value: entry?.value, error }];
        }
      }),
    );
    return Object.fromEntries(entries);
  }

  // Detach pending reads so pre-write responses cannot refill the new cache.
  function invalidate() {
    cache = new Map();
  }

  const jobs = async (signal?: AbortSignal) => {
    const [operations, downloads] = await Promise.all([
      call('operations/list', {}, signal),
      read('downloads', {}, signal),
    ]);
    return [...operations.jobs, ...downloads.downloads.map(downloadJob)];
  };
  const archiveJob = async (job: JobProgress, signal?: AbortSignal) => {
    await call(
      job.kind.startsWith('download.') ? 'downloads/delete' : 'operations/remove',
      { id: job.id, confirmed: true },
      signal,
      true,
    );
    return null;
  };
  return {
    read,
    cachedPage,
    page,
    invalidate,
    jobs,
    archiveJob,
    clearCompletedJobs: async (signal?: AbortSignal) => {
      for (const job of await jobs(signal))
        if (['succeeded', 'failed', 'cancelled', 'interrupted'].includes(job.status))
          await archiveJob(job, signal);
      return null;
    },
    archiveOperations: (id?: string, signal?: AbortSignal) =>
      call('operations/remove', { ...(id ? { id } : {}), confirmed: true }, signal, true),
    downloadDraft: async (draft: DraftDownload, signal?: AbortSignal) => {
      const source = {
        provider: 'huggingface',
        repository: draft.repo_id,
        revision: draft.revision,
      };
      const info = await call('hub/info', source, signal);
      const files = selectDownloadFiles(
        info.files.map((file) => file.path),
        draft.include,
      );
      if (!files.length) throw new Error('No matching draft files in the repository');
      return call(
        'downloads/create',
        { ...source, directory: draft.repo_id.replace('/', '--'), files },
        signal,
        true,
      );
    },
    configureListener: (change: ListenerChange, signal?: AbortSignal) =>
      call('service/listen', typeof change === 'number' ? { port: change } : change, signal, true),
    configureAuthentication: (enabled: boolean, apiKey?: string, signal?: AbortSignal) =>
      call('service/authentication', { enabled, apiKey }, signal, true),
    configurePolicy: (policy: RpcPayload, signal?: AbortSignal) =>
      call('policy/configure', policy, signal, true),
    optimizations: (refresh: boolean, signal?: AbortSignal) =>
      call('optimizations/list', { refresh }, signal),
    optimizationJob: (id: string, signal?: AbortSignal) =>
      call('optimizations/job', { id }, signal),
    configureOptimization: (id: string, enabled: boolean, signal?: AbortSignal) =>
      call('optimizations/configure', { id, enabled }, signal, true),
    installOptimization: (id: string, version: string, signal?: AbortSignal) =>
      call('optimizations/install', { id, version }, signal, true),
    configureModels: (request: RpcPayload, signal?: AbortSignal) =>
      call('models/configuration-set', request, signal, true),
    loadPlan: (id: string, options: RpcPayload, signal?: AbortSignal) =>
      call('models/load-plan', { id, options }, signal),
    discover: (directory: string, signal?: AbortSignal) =>
      call('models/discover', { directory }, signal, true),
    cacheEntries: (id: string, filters: RpcPayload, signal?: AbortSignal) =>
      call('models/cache-entries', { id, filters }, signal),
    cacheText: (id: string, namespace: string, entry: string, offset = 0, signal?: AbortSignal) =>
      call('models/cache-text', { id, namespace, entry, offset, limit: 16384 }, signal),
    purgeCache: (id: string, namespace?: string, signal?: AbortSignal) =>
      call(
        'models/cache-purge',
        { id, ...(namespace ? { namespace } : {}), confirmed: true },
        signal,
        true,
      ),
    cacheProfile: async (id: string, signal?: AbortSignal) =>
      (await read('cache_profile', { model: id }, signal)).profile,
    directory: (path?: string, signal?: AbortSignal) =>
      read('directory', path ? { path } : {}, signal),
    modelDirectory: (id: string, signal?: AbortSignal) => read('directory', { model: id }, signal),
    modelStatus: (id: string, signal?: AbortSignal) => call('models/status', { id }, signal),
    files: (id: string, signal?: AbortSignal) => call('models/files', { id }, signal),
    logs: (id: string, signal?: AbortSignal) => call('models/logs', { id }, signal),
    capabilities: (id: string, signal?: AbortSignal) => call('models/capabilities', { id }, signal),
    register: (path: string, signal?: AbortSignal) =>
      call('models/register', { path }, signal, true),
    deletion: (id: string, signal?: AbortSignal) => call('models/deletion', { id }, signal),
    deleteModel: (id: string, token: string, signal?: AbortSignal) =>
      call('models/delete', { id, token, confirmed: true }, signal, true),
    cache: (id: string, action: string, parameters: RpcPayload, signal?: AbortSignal) =>
      call('models/cache', { id, action, parameters, confirmed: true }, signal, true),
    setAlias: (alias: string, model: string, signal?: AbortSignal) =>
      call('aliases/set', { alias, model }, signal, true),
    deleteAlias: (alias: string, signal?: AbortSignal) =>
      call('aliases/delete', { alias, confirmed: true }, signal, true),
    saveNode: (request: RpcPayload, signal?: AbortSignal) =>
      call('nodes/save', request, signal, true),
    deleteNode: (id: string, signal?: AbortSignal) =>
      call('nodes/delete', { id, confirmed: true }, signal, true),
    saveProfile: (request: RpcPayload, signal?: AbortSignal) =>
      call('profiles/save', request, signal, true),
    deleteProfile: (id: string, signal?: AbortSignal) =>
      call('profiles/delete', { id, confirmed: true }, signal, true),
    search: (request: RpcPayload, signal?: AbortSignal) => call('hub/search', request, signal),
    info: (request: RpcPayload, signal?: AbortSignal) => call('hub/info', request, signal),
    official: (request: RpcPayload, signal?: AbortSignal) => call('hub/official', request, signal),
    officialLocal: (signal?: AbortSignal) => call('hub/official-local', {}, signal),
    readme: (request: RpcPayload, signal?: AbortSignal) => call('hub/readme', request, signal),
    resolve: (request: RpcPayload, signal?: AbortSignal) => call('hub/resolve', request, signal),
    probeSources: (request: RpcPayload, signal?: AbortSignal) =>
      call('hub/probe-sources', request, signal),
    reuse: (request: RpcPayload, signal?: AbortSignal) => call('downloads/reuse', request, signal),
    configureDownloadDirectory: (request: RpcPayload, signal?: AbortSignal) =>
      call('downloads/configure-directory', { ...request, confirmed: true }, signal, true),
    download: (request: RpcPayload, signal?: AbortSignal) =>
      call('downloads/create', request, signal, true),
    downloadRetry: (id: string, signal?: AbortSignal) =>
      call('downloads/retry', { id, confirmed: true }, signal, true),
    downloadDelete: (id: string, signal?: AbortSignal) =>
      call('downloads/delete', { id, confirmed: true }, signal, true),
    downloadGet: (id: string, signal?: AbortSignal) => call('downloads/get', { id }, signal),
    downloadCancel: (id: string, signal?: AbortSignal) =>
      call('downloads/cancel', { id }, signal, true),
  };
}
