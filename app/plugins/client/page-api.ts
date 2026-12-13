import { rpcCall } from './model-api.ts';
import type { RpcConnection, RpcPayload } from './types.ts';
import { downloadJob, selectDownloadFiles } from '../../shared/catalog/downloadPresentation.ts';
export const pageResources = {
  overview: ['status', 'instances'], models: ['catalog', 'status', 'instances'],
  service: ['policy', 'status', 'instances', 'aliases', 'nodes', 'service'],
  resources: ['resources', 'status', 'instances'], downloads: ['download_directory', 'downloads'], logs: ['metrics'], analysis: ['catalog'],
};
export type PageView = keyof typeof pageResources;
export function createPageApi(connection: RpcConnection) {
  const call = rpcCall(connection);
  const studio = (resource: string, params: RpcPayload = {}, signal?: AbortSignal) => call('studio/read', { resource, ...params }, signal);
  const studioResources = new Set(['status', 'instances', 'catalog', 'serving', 'resources', 'hardware', 'directory', 'analysis', 'cache_profile', 'policy', 'memory_policy']);
  const read = (resource: string, params?: RpcPayload, signal?: AbortSignal) => resource === 'service' ? call('service/get', {}, signal) : studioResources.has(resource)
    ? studio(resource, params, signal) : call('core/read', { resource, ...(params && Object.keys(params).length ? { params } : {}) }, signal);
  const jobs = async (signal?: AbortSignal) => {
    const [operations, downloads] = await Promise.all([call('operations/list', {}, signal), read('downloads', {}, signal)]);
    return [...operations.jobs, ...downloads.downloads.map(downloadJob)];
  };
  const archiveJob = async (job: { id: string; kind: string }, signal?: AbortSignal) => {
    await call(job.kind.startsWith('download.') ? 'downloads/delete' : 'operations/remove', { id: job.id, confirmed: true }, signal, true);
    return null;
  };
  return {
    read,
    jobs,
    archiveJob,
    clearCompletedJobs: async (signal?: AbortSignal) => {
      for (const job of await jobs(signal)) if (['succeeded', 'failed', 'cancelled', 'interrupted'].includes(job.status)) await archiveJob(job, signal);
      return null;
    },
    archiveOperations: (id?: string, signal?: AbortSignal) => call('operations/remove', { ...(id ? { id } : {}), confirmed: true }, signal, true),
    downloadDraft: async (draft: { repo_id: string; revision: string; include: string[] }, signal?: AbortSignal) => {
      const source = { provider: 'huggingface', repository: draft.repo_id, revision: draft.revision };
      const info = await call('hub/info', source, signal);
      const files = selectDownloadFiles(info.files.map((file: { path: string }) => file.path), draft.include);
      if (!files.length) throw new Error('No matching draft files in the repository');
      return call('downloads/create', { ...source, directory: draft.repo_id.replace('/', '--'), files }, signal, true);
    },
    connectionInfo: (signal?: AbortSignal) => call('service/get', {}, signal),
    configureListener: (port: number, signal?: AbortSignal) => call('service/listen', { port }, signal, true),
    configureAuthentication: (enabled: boolean, signal?: AbortSignal) => call('service/authentication', { enabled }, signal, true),
    configurePolicy: (policy: RpcPayload, signal?: AbortSignal) => call('policy/configure', policy, signal, true),
    page: async (view: PageView, params: RpcPayload = {}, signal?: AbortSignal) => Object.fromEntries(await Promise.all((pageResources[view] || []).map(async resource => { try { return [resource, { value: await read(resource, params[resource], signal) }]; } catch (error) { return [resource, { error }]; } }))),
    optimizations: (refresh: boolean, signal?: AbortSignal) => call('optimizations/list', { refresh }, signal),
    optimizationJob: (id: string, signal?: AbortSignal) => call('optimizations/job', { id }, signal),
    configureOptimization: (id: string, enabled: boolean, signal?: AbortSignal) => call('optimizations/configure', { id, enabled }, signal, true),
    installOptimization: (id: string, version: string, signal?: AbortSignal) => call('optimizations/install', { id, version }, signal, true),
    configureModels: (request: RpcPayload, signal?: AbortSignal) => call('models/configuration-set', request, signal, true),
    loadPlan: (id: string, options: RpcPayload, signal?: AbortSignal) => call('models/load-plan', { id, options }, signal),
    discover: (directory: string, signal?: AbortSignal) => call('models/discover', { directory }, signal, true),
    cacheEntries: (id: string, filters: RpcPayload, signal?: AbortSignal) => call('models/cache-entries', { id, filters }, signal),
    cacheText: (id: string, namespace: string, entry: string, offset = 0, signal?: AbortSignal) => call('models/cache-text', { id, namespace, entry, offset, limit: 16384 }, signal),
    purgeCache: (id: string, namespace?: string, signal?: AbortSignal) => call('models/cache-purge', { id, ...(namespace ? { namespace } : {}), confirmed: true }, signal, true),
    analysis: (id: string, signal?: AbortSignal) => studio('analysis', { model: id }, signal),
    cacheProfile: async (id: string, signal?: AbortSignal) => (await studio('cache_profile', { model: id }, signal)).profile,
    directory: (path?: string, signal?: AbortSignal) => studio('directory', path ? { path } : {}, signal),
    modelDirectory: (id: string, signal?: AbortSignal) => studio('directory', { model: id }, signal),
    modelStatus: (id: string, signal?: AbortSignal) => call('models/status', { id }, signal),
    files: (id: string, signal?: AbortSignal) => call('models/files', { id }, signal),
    logs: (id: string, signal?: AbortSignal) => call('models/logs', { id }, signal),
    capabilities: (id: string, signal?: AbortSignal) => call('models/capabilities', { id }, signal),
    register: (path: string, signal?: AbortSignal) => call('models/register', { path }, signal, true),
    deletion: (id: string, signal?: AbortSignal) => call('models/deletion', { id }, signal),
    deleteModel: (id: string, token: string, signal?: AbortSignal) => call('models/delete', { id, token, confirmed: true }, signal, true),
    cache: (id: string, action: string, parameters: RpcPayload, signal?: AbortSignal) => call('models/cache', { id, action, parameters, confirmed: true }, signal, true),
    setAlias: (alias: string, model: string, signal?: AbortSignal) => call('aliases/set', { alias, model }, signal, true),
    deleteAlias: (alias: string, signal?: AbortSignal) => call('aliases/delete', { alias, confirmed: true }, signal, true),
    saveNode: (request: RpcPayload, signal?: AbortSignal) => call('nodes/save', request, signal, true),
    deleteNode: (id: string, signal?: AbortSignal) => call('nodes/delete', { id, confirmed: true }, signal, true),
    saveProfile: (request: RpcPayload, signal?: AbortSignal) => call('profiles/save', request, signal, true),
    deleteProfile: (id: string, signal?: AbortSignal) => call('profiles/delete', { id, confirmed: true }, signal, true),
    search: (request: RpcPayload, signal?: AbortSignal) => call('hub/search', request, signal),
    info: (request: RpcPayload, signal?: AbortSignal) => call('hub/info', request, signal),
    official: (request: RpcPayload, signal?: AbortSignal) => call('hub/official', request, signal),
    officialLocal: (signal?: AbortSignal) => call('hub/official-local', {}, signal),
    readme: (request: RpcPayload, signal?: AbortSignal) => call('hub/readme', request, signal),
    resolve: (request: RpcPayload, signal?: AbortSignal) => call('hub/resolve', request, signal),
    probeSources: (request: RpcPayload, signal?: AbortSignal) => call('hub/probe-sources', request, signal),
    reuse: (request: RpcPayload, signal?: AbortSignal) => call('downloads/reuse', request, signal),
    configureDownloadDirectory: (request: RpcPayload, signal?: AbortSignal) => call('downloads/configure-directory', { ...request, confirmed: true }, signal, true),
    download: (request: RpcPayload, signal?: AbortSignal) => call('downloads/create', request, signal, true),
    downloadRetry: (id: string, signal?: AbortSignal) => call('downloads/retry', { id, confirmed: true }, signal, true),
    downloadDelete: (id: string, signal?: AbortSignal) => call('downloads/delete', { id, confirmed: true }, signal, true),
    downloadGet: (id: string, signal?: AbortSignal) => call('downloads/get', { id }, signal),
    downloadCancel: (id: string, signal?: AbortSignal) => call('downloads/cancel', { id }, signal, true),
  };
}
