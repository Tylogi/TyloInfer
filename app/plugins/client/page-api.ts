import { rpcCall } from './model-api.ts';
import type { RpcConnection, RpcPayload } from './types.ts';
export const pageResources = {
  overview: ['engine', 'resources', 'metrics'], models: ['profiles'],
  service: ['configuration', 'aliases', 'nodes', 'profiles'],
  resources: ['resources'], downloads: ['download_directory', 'downloads'], logs: ['metrics'], analysis: [],
};
export type PageView = keyof typeof pageResources;
export function createPageApi(connection: RpcConnection) {
  const call = rpcCall(connection);
  const read = (resource: string, params?: RpcPayload, signal?: AbortSignal) => call('core/read', { resource, ...(params && Object.keys(params).length ? { params } : {}) }, signal);
  return {
    read,
    page: async (view: PageView, params: RpcPayload = {}, signal?: AbortSignal) => Object.fromEntries(await Promise.all((pageResources[view] || []).map(async resource => { try { return [resource, { value: await read(resource, params[resource], signal) }]; } catch (error) { return [resource, { error }]; } }))),
    optimizations: (refresh: boolean, signal?: AbortSignal) => call('optimizations/list', { refresh }, signal),
    optimizationJob: (id: string, signal?: AbortSignal) => call('optimizations/job', { id }, signal),
    configureOptimization: (id: string, enabled: boolean, signal?: AbortSignal) => call('optimizations/configure', { id, enabled }, signal, true),
    installOptimization: (id: string, version: string, signal?: AbortSignal) => call('optimizations/install', { id, version }, signal, true),
    configureModels: (request: RpcPayload, signal?: AbortSignal) => call('models/configuration-set', request, signal, true),
    loadPlan: (id: string, options: RpcPayload, signal?: AbortSignal) => call('models/load-plan', { id, options }, signal),
    discover: (directory: string, signal?: AbortSignal) => call('models/discover', { directory }, signal, true),
    cacheEntries: (id: string, filters: RpcPayload, signal?: AbortSignal) => call('models/cache-entries', { id, filters }, signal),
    cacheText: (id: string, namespace: string, entry: string, offset = 0, signal?: AbortSignal) => call('models/cache-text', { id, namespace, entry, offset, limit: 1024 }, signal),
    purgeCache: (id: string, namespace?: string, signal?: AbortSignal) => call('models/cache-purge', { id, ...(namespace ? { namespace } : {}), confirmed: true }, signal, true),
    analysis: (id: string, signal?: AbortSignal) => call('models/analysis', { id }, signal),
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
