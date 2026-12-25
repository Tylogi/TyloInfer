import { watchLoadProgress } from '../../shared/inference/load-progress.ts';
import { waitWithSignal } from '../../shared/inference/wait.ts';
import { validPayload, fields, id, object } from './validation.js';
import { randomUUID } from 'node:crypto';
import type { InferenceService } from '../../shared/inference/service.ts';
import { ServerError } from '../../shared/inference/errors.ts';
import { resolveCoreRead } from './page-reads.js';
import { resolvePageAction } from './page-actions.js';
import { resolveMaintenanceCall } from './maintenance-routes.js';
import { resolveModelAction } from './model-actions.js';
import { resolveDownloadCall } from './download-routes.js';
import type { RpcHandler } from './types.js';
import { resolveStudioRead, studioReads } from './studio-reads.js';
import { resolveServiceCall, type PluginService } from './service.js';
import { Operations } from './operations.js';

export function createRpcHandler(inference: InferenceService, version: string, timeoutMs = 5000, maintenanceTimeoutMs = 300000, service?: PluginService): RpcHandler {
  const identity = { id: randomUUID(), version };
  const { models, downloads, hub } = inference;
  const studio = studioReads(inference);
  const operations = new Operations(inference);

  async function dispatch(endpoint: string, payload: any, signal: AbortSignal | undefined,
    watch?: { signal: AbortSignal; progress: ReturnType<typeof watchLoadProgress> }) {
    if (endpoint === 'operations/list') return { jobs: await operations.list() };
    if (endpoint === 'operations/remove') return operations.remove(payload.id);
    if (endpoint.startsWith('service/')) {
      if (!service) throw new ServerError(503, 'service_unavailable', 'The HTTP listener is not running');
      if (endpoint === 'service/get') return service.snapshot();
      if (endpoint === 'service/listen') return service.configure(payload.port);
      if (endpoint === 'service/authentication') return service.api.auth.configure(payload.enabled);
    }
    if (endpoint === 'studio/read') return studio(payload, signal);
    if (endpoint === 'core/read') {
      const params = payload.params ?? {};
      switch (payload.resource) {
        case 'engine': return identity;
        case 'models': return { models: await models.list(params, signal) };
        case 'resources': return models.resources();
        case 'aliases': return { aliases: models.aliases() };
        case 'configuration': return models.configuration();
        case 'profiles': return { profiles: models.profiles() };
        case 'nodes': return { nodes: await models.listNodes(params.refresh) };
        case 'metrics': return { metrics: models.metrics(params.model, params.limit) };
        case 'downloads': return { downloads: downloads.list(params) };
        case 'download_directory': return { directory: downloads.directory() };
      }
    }
    switch (endpoint) {
      case 'policy/configure': return models.policy.configure(payload);
      case 'optimizations/list': return models.optimizations.list(payload.refresh);
      case 'optimizations/job': return models.optimizations.status(payload.id);
      case 'optimizations/install': return models.optimizations.install(payload.id, payload.version);
      case 'optimizations/configure': return models.optimizations.configure(payload.id, payload.enabled);
      case 'models/configuration-get': return models.configuration();
      case 'models/configuration-set': return models.configure(payload);
      case 'models/discover': return { models: await models.discover(payload.directory) };
      case 'models/register': return (await models.register(payload.path)).describe();
      case 'aliases/set':
        await models.setAlias(payload.alias, payload.model);
        return { alias: payload.alias, model: payload.model };
      case 'aliases/delete': models.removeAlias(payload.alias); return { deleted: payload.alias };
      case 'nodes/save': return models.saveNode(payload);
      case 'nodes/delete': await models.removeNode(payload.id); return { deleted: payload.id };
      case 'profiles/save': return { id: await models.saveProfile(payload) };
      case 'profiles/delete': models.deleteProfile(payload.id); return { deleted: payload.id };
      case 'downloads/create': return downloads.create(await hub.downloadInput(payload)).snapshot();
      case 'downloads/reuse': return { files: await downloads.reuse(await hub.downloadInput(payload)) };
      case 'downloads/get': return downloads.get(payload.id).snapshot();
      case 'downloads/cancel': return downloads.get(payload.id).cancel();
      case 'downloads/retry': return downloads.get(payload.id).retry();
      case 'downloads/delete': await downloads.remove(payload.id); return { deleted: payload.id };
      case 'downloads/configure-directory':
        await downloads.setDirectory(payload.path); return { directory: downloads.directory() };
      case 'hub/search': return hub.search(payload.provider, payload.query, payload);
      case 'hub/info': return hub.get(payload.provider, payload.repository, payload.revision);
      case 'hub/readme': return { text: await hub.readme(payload.provider, payload.repository, payload.revision) };
      case 'hub/official': return hub.official(payload.refresh);
      case 'hub/official-local': return hub.officialLocal();
      case 'hub/resolve': return hub.resolve(payload.reference, payload.provider);
      case 'hub/probe-sources': return { files: await hub.probe(payload.provider, payload.repository, payload.revision, payload.paths) };
    }
    if (endpoint.startsWith('models/')) {
      const model = await models.get(payload.id, signal);
      if (watch) model.observeLoadProgress(watch.progress, watch.signal);
      switch (endpoint) {
        case 'models/get': return model.describe();
        case 'models/status': return model.status(signal);
        case 'models/load': await model.load(payload.options); return model.describe();
        case 'models/unload': await model.unload({ force: payload.force }); return model.describe();
        case 'models/configure': return model.configure(payload.options);
        case 'models/load-plan': return model.loadPlan(payload.options, undefined, signal);
        case 'models/analysis': return model.analysis(signal);
        case 'models/capabilities': return model.capabilities(signal);
        case 'models/files': return { files: await model.files() };
        case 'models/logs': return { logs: model.logs() };
        case 'models/deletion': return model.deletion();
        case 'models/delete': await model.delete(payload.token); return { deleted: payload.id };
        case 'models/cache': return model.cache(payload.action, payload.parameters ?? {});
        case 'models/cache-entries': return model.cacheEntries(payload.filters ?? {}, signal);
        case 'models/cache-text': return model.cacheText(payload.namespace, payload.entry, payload.offset, payload.limit, signal);
        case 'models/cache-purge': return model.purgeCache(payload.namespace);
      }
    }
    throw new ServerError(400, 'bad-request', 'Choose a supported resource and request');
  }

  return async (endpoint, payload, callerSignal, peer) => {
    if (peer?.principal?.kind !== 'owner') return { ok: false, error: { code: 'tyloinfer/forbidden', message: 'Model access requires the owner', details: {} } };
    let submitted = false;
    const deadline = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const call = typeof endpoint !== 'string' || !validPayload(payload) ? null
        : endpoint === 'operations/list' && fields(payload, []) ? { kind: 'read', validResult: object }
        : endpoint === 'operations/remove' && fields(payload, ['id', 'confirmed'], ['confirmed']) && payload.confirmed === true && (payload.id === undefined || id(payload.id)) ? { kind: 'write', validResult: object }
        : endpoint.startsWith('service/') ? resolveServiceCall(endpoint, payload)
        : endpoint === 'studio/read' ? resolveStudioRead(payload)
        : endpoint === 'core/read' ? resolveCoreRead(payload)
        : endpoint.startsWith('downloads/') || endpoint.startsWith('hub/') ? resolveDownloadCall(endpoint, payload)
        : endpoint.startsWith('models/cache') ? resolveMaintenanceCall(endpoint, payload)
        : endpoint.startsWith('models/') ? resolveModelAction(endpoint, payload)
        : resolvePageAction(endpoint, payload);
      if (!call) return { ok: false, error: { code: 'tyloinfer/bad-request', message: 'Choose a supported resource and request', details: {} } };
      const timeout = 'maintenance' in call && call.maintenance ? maintenanceTimeoutMs : timeoutMs;
      const signal = callerSignal ? AbortSignal.any([callerSignal, deadline.signal]) : deadline.signal;
      timer = setTimeout(() => deadline.abort(), timeout);
      timer.unref();
      const watch = endpoint === 'models/load' || endpoint === 'models/configure'
        ? { signal, progress: watchLoadProgress(timer) } : undefined;
      signal.throwIfAborted();
      inference.models.assertOpen();
      submitted = call.kind === 'write';
      const value = await waitWithSignal(operations.run(endpoint, payload, () => dispatch(endpoint, payload, submitted ? undefined : signal, watch)), signal);
      if (!call.validResult(value)) throw new Error('Invalid local inference result');
      const limit = 'resource' in call && call.resource === 'model_analysis' ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
      if (Buffer.byteLength(JSON.stringify(value)) > limit) throw new Error('Local inference result exceeded its limit');
      return { ok: true, value };
    } catch (error) {
      if (error instanceof ServerError) return { ok: false, error: { code: 'tyloinfer/core-rejected', message: error.message, details: { core_error: { code: error.code, message: error.message }, retryable: false } } };
      return { ok: false, error: {
        code: submitted ? 'tyloinfer/outcome-unknown' : 'tyloinfer/core-unavailable',
        message: submitted ? 'The write may have completed; refresh before retrying' : 'Local inference could not complete the request',
        details: submitted ? { mayHaveBeenApplied: true, retryable: false } : {},
      } };
    } finally {
      clearTimeout(timer);
      deadline.abort();
    }
  };
}
