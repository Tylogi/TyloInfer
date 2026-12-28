import type { ListenerChange } from '../../contracts/services.ts';
import { rpcCall } from './model-api.ts';
import type { JobProgress } from '../../contracts/api/jobs.ts';
import type { RpcConnection } from './types.ts';
import { downloadJob, selectDownloadFiles } from '../../contracts/catalog/downloads.ts';
import {
  CACHE_TEXT_LIMIT,
  isCoreResource,
  isStudioResource,
  pageResults,
  type Resources,
  type RpcInputs,
  type CoreParams,
  type StudioParams,
} from '../../contracts/rpc/schema.ts';
import type { LoadOptions, CacheQuery } from '../../contracts/api/native.ts';
type PageParams = { status?: StudioParams; analysis?: { model: string }; downloads?: CoreParams };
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

  const read = async <K extends keyof Resources>(
    resource: K,
    params: CoreParams & StudioParams = {},
    signal?: AbortSignal,
  ): Promise<Resources[K]> => {
    const result = isStudioResource(resource)
      ? await call('studio/read', { ...params, resource }, signal)
      : isCoreResource(resource)
        ? await call(
            'core/read',
            { resource, ...(Object.keys(params).length ? { params } : {}) },
            signal,
          )
        : await call('service/get', {}, signal);
    if (!pageResults[resource](result)) throw new Error('Invalid resource');
    return result;
  };

  let cache = new Map<
    string,
    { query: string; value: Resources[PageResource]; updatedAt: number }
  >();

  function requests(view: PageView, params: PageParams) {
    return pageResources[view]
      .filter((name) => name !== 'analysis' || params.analysis?.model)
      .map((name) => {
        const input =
          name === 'analysis' || name === 'status' || name === 'downloads'
            ? (params[name] ?? {})
            : {};
        // Keep only the last tensor report, and keep global status separate from selected-model status.
        const slot = name === 'status' && input.model ? 'modelStatus' : name;
        const query = JSON.stringify(input);
        const cached = cache.get(slot);
        return { name, input, slot, query, entry: cached?.query === query ? cached : undefined };
      });
  }

  function cachedPage(view: PageView, params: PageParams = {}): PageValues {
    return Object.fromEntries(
      requests(view, params).flatMap(({ name, entry }) =>
        entry ? [[name, { value: entry.value }]] : [],
      ),
    );
  }

  async function page(
    view: PageView,
    params: PageParams = {},
    signal?: AbortSignal,
  ): Promise<PageValues> {
    const current = cache;
    const entries = await Promise.all(
      requests(view, params).map(async ({ name, input, slot, query, entry }) => {
        if (entry && Date.now() - entry.updatedAt < PAGE_REFRESH_MS) {
          return [name, { value: entry.value }] as const;
        }
        try {
          const value = await read(name, input, signal);
          if (!signal?.aborted) current.set(slot, { query, value, updatedAt: Date.now() });
          return [name, { value }] as const;
        } catch (error) {
          return [name, { value: entry?.value, error }] as const;
        }
      }),
    );
    return Object.fromEntries<{ value?: Resources[PageResource]; error?: unknown }>(entries);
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
      call('operations/remove', { ...(id ? { id } : {}), confirmed: true }, signal),
    downloadDraft: async (draft: DraftDownload, signal?: AbortSignal) => {
      const source = {
        provider: 'huggingface' as const,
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
      );
    },
    configureListener: (change: ListenerChange, signal?: AbortSignal) =>
      call('service/listen', typeof change === 'number' ? { port: change } : change, signal),
    configureAuthentication: (enabled: boolean, apiKey?: string, signal?: AbortSignal) =>
      call('service/authentication', { enabled, apiKey }, signal),
    configurePolicy: (policy: RpcInputs['policy/configure'], signal?: AbortSignal) =>
      call('policy/configure', policy, signal),
    optimizations: (refresh: boolean, signal?: AbortSignal) =>
      call('optimizations/list', { refresh }, signal),
    optimizationJob: (id: string, signal?: AbortSignal) =>
      call('optimizations/job', { id }, signal),
    configureOptimization: (id: string, enabled: boolean, signal?: AbortSignal) =>
      call('optimizations/configure', { id, enabled }, signal),
    installOptimization: (id: string, version: string, signal?: AbortSignal) =>
      call('optimizations/install', { id, version }, signal),
    configureModels: (request: RpcInputs['models/configuration-set'], signal?: AbortSignal) =>
      call('models/configuration-set', request, signal),
    loadPlan: (id: string, options: LoadOptions, signal?: AbortSignal) =>
      call('models/load-plan', { id, options }, signal),
    discover: (directory: string, signal?: AbortSignal) =>
      call('models/discover', { directory }, signal),
    cacheEntries: (id: string, filters: CacheQuery, signal?: AbortSignal) =>
      call('models/cache-entries', { id, filters }, signal),
    cacheText: (id: string, namespace: string, entry: string, offset = 0, signal?: AbortSignal) =>
      call('models/cache-text', { id, namespace, entry, offset, limit: CACHE_TEXT_LIMIT }, signal),
    purgeCache: (id: string, namespace?: string, signal?: AbortSignal) =>
      call(
        'models/cache-purge',
        { id, ...(namespace ? { namespace } : {}), confirmed: true },
        signal,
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
    register: (path: string, signal?: AbortSignal) => call('models/register', { path }, signal),
    deletion: (id: string, signal?: AbortSignal) => call('models/deletion', { id }, signal),
    deleteModel: (id: string, token: string, signal?: AbortSignal) =>
      call('models/delete', { id, token, confirmed: true }, signal),
    cache: (
      id: string,
      action: RpcInputs['models/cache']['action'],
      parameters: RpcInputs['models/cache']['parameters'],
      signal?: AbortSignal,
    ) => call('models/cache', { id, action, parameters, confirmed: true }, signal),
    setAlias: (alias: string, model: string, signal?: AbortSignal) =>
      call('aliases/set', { alias, model }, signal),
    deleteAlias: (alias: string, signal?: AbortSignal) =>
      call('aliases/delete', { alias, confirmed: true }, signal),
    saveNode: (request: RpcInputs['nodes/save'], signal?: AbortSignal) =>
      call('nodes/save', request, signal),
    deleteNode: (id: string, signal?: AbortSignal) =>
      call('nodes/delete', { id, confirmed: true }, signal),
    saveProfile: (request: RpcInputs['profiles/save'], signal?: AbortSignal) =>
      call('profiles/save', request, signal),
    deleteProfile: (id: string, signal?: AbortSignal) =>
      call('profiles/delete', { id, confirmed: true }, signal),
    search: (request: RpcInputs['hub/search'], signal?: AbortSignal) =>
      call('hub/search', request, signal),
    info: (request: RpcInputs['hub/info'], signal?: AbortSignal) =>
      call('hub/info', request, signal),
    official: (request: RpcInputs['hub/official'], signal?: AbortSignal) =>
      call('hub/official', request, signal),
    officialLocal: (signal?: AbortSignal) => call('hub/official-local', {}, signal),
    readme: (request: RpcInputs['hub/readme'], signal?: AbortSignal) =>
      call('hub/readme', request, signal),
    resolve: (request: RpcInputs['hub/resolve'], signal?: AbortSignal) =>
      call('hub/resolve', request, signal),
    probeSources: (request: RpcInputs['hub/probe-sources'], signal?: AbortSignal) =>
      call('hub/probe-sources', request, signal),
    reuse: (request: RpcInputs['downloads/reuse'], signal?: AbortSignal) =>
      call('downloads/reuse', request, signal),
    configureDownloadDirectory: (request: { path: string }, signal?: AbortSignal) =>
      call('downloads/configure-directory', { ...request, confirmed: true }, signal),
    download: (request: RpcInputs['downloads/create'], signal?: AbortSignal) =>
      call('downloads/create', request, signal),
    downloadRetry: (id: string, signal?: AbortSignal) =>
      call('downloads/retry', { id, confirmed: true }, signal),
    downloadDelete: (id: string, signal?: AbortSignal) =>
      call('downloads/delete', { id, confirmed: true }, signal),
    downloadGet: (id: string, signal?: AbortSignal) => call('downloads/get', { id }, signal),
    downloadCancel: (id: string, signal?: AbortSignal) => call('downloads/cancel', { id }, signal),
  };
}
