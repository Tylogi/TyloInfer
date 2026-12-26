import { watchLoadProgress } from '../../shared/inference/load-progress.ts';
import { waitWithSignal } from '../../shared/inference/wait.ts';
import { validPayload, fields, id, object } from './validation.js';
import { randomUUID } from 'node:crypto';
import type { InferenceService } from '../../shared/inference/service.ts';
import { ServerError } from '../../shared/inference/errors.ts';
import { coreReads, resolveCoreRead } from './page-reads.js';
import { resolvePageAction } from './page-actions.js';
import { resolveMaintenanceCall } from './maintenance-routes.js';
import { resolveModelAction } from './model-actions.js';
import { resolveDownloadCall } from './download-routes.js';
import type { RpcHandler } from './types.js';
import { resolveStudioRead, studioReads } from './studio-reads.js';
import { resolveServiceCall, type PluginService } from './service.js';
import { Operations } from './operations.js';
import type { Model } from '../../shared/inference/models/model.ts';

type Payload = Parameters<RpcHandler>[1];

function rpcMethods(
  { models, downloads, hub }: InferenceService,
  operations: Operations,
  service?: PluginService,
) {
  function listener() {
    if (!service)
      throw new ServerError(503, 'service_unavailable', 'The HTTP listener is not running');
    return service;
  }
  return {
    'operations/list': async () => ({ jobs: await operations.list() }),
    'operations/remove': (payload) => operations.remove(payload.id),
    'service/get': () => listener().snapshot(),
    'service/listen': (payload) => listener().configure(payload),
    'service/authentication': (payload) =>
      listener().api.configureAuthentication(payload.enabled, payload.apiKey),
    'policy/configure': (payload) => models.policy.configure(payload),
    'optimizations/list': (payload) => models.optimizations.list(payload.refresh),
    'optimizations/job': (payload) => models.optimizations.status(payload.id),
    'optimizations/install': (payload) => models.optimizations.install(payload.id, payload.version),
    'optimizations/configure': (payload) =>
      models.optimizations.configure(payload.id, payload.enabled),
    'models/configuration-get': () => models.configuration(),
    'models/configuration-set': (payload) => models.configure(payload),
    'models/discover': async (payload) => ({ models: await models.discover(payload.directory) }),
    'models/register': async (payload) => (await models.register(payload.path)).describe(),
    'aliases/set': async (payload) => {
      await models.setAlias(payload.alias, payload.model);
      return { alias: payload.alias, model: payload.model };
    },
    'aliases/delete': (payload) => {
      models.removeAlias(payload.alias);
      return { deleted: payload.alias };
    },
    'nodes/save': (payload) => models.saveNode(payload),
    'nodes/delete': (payload) => {
      models.removeNode(payload.id);
      return { deleted: payload.id };
    },
    'profiles/save': async (payload) => ({ id: await models.saveProfile(payload) }),
    'profiles/delete': (payload) => {
      models.deleteProfile(payload.id);
      return { deleted: payload.id };
    },
    'downloads/create': async (payload) =>
      downloads.create(await hub.downloadInput(payload)).snapshot(),
    'downloads/reuse': async (payload) => ({
      files: await downloads.reuse(await hub.downloadInput(payload)),
    }),
    'downloads/get': (payload) => downloads.get(payload.id).snapshot(),
    'downloads/cancel': (payload) => downloads.get(payload.id).cancel(),
    'downloads/retry': (payload) => downloads.get(payload.id).retry(),
    'downloads/delete': (payload) => {
      downloads.remove(payload.id);
      return { deleted: payload.id };
    },
    'downloads/configure-directory': (payload) => {
      downloads.setDirectory(payload.path);
      return { directory: downloads.directory() };
    },
    'hub/search': (payload) => hub.search(payload.provider, payload.query, payload),
    'hub/info': (payload) => hub.get(payload.provider, payload.repository, payload.revision),
    'hub/readme': async (payload) => ({
      text: await hub.readme(payload.provider, payload.repository, payload.revision),
    }),
    'hub/official': (payload) => hub.official(payload.refresh),
    'hub/official-local': () => hub.officialLocal(),
    'hub/resolve': (payload) => hub.resolve(payload.reference, payload.provider),
    'hub/probe-sources': async (payload) => ({
      files: await hub.probe(payload.provider, payload.repository, payload.revision, payload.paths),
    }),
  } satisfies Record<string, (payload: Payload) => unknown>;
}

const modelMethods = {
  'models/get': (model) => model.describe(),
  'models/status': (model, _payload, signal) => model.status(signal),
  'models/load': async (model, payload) => {
    await model.load(payload.options);
    return model.describe();
  },
  'models/unload': async (model, payload) => {
    await model.unload({ force: payload.force });
    return model.describe();
  },
  'models/configure': (model, payload) => model.configure(payload.options),
  'models/load-plan': (model, payload, signal) =>
    model.loadPlan(payload.options, undefined, signal),
  'models/analysis': (model, _payload, signal) => model.analysis(signal),
  'models/capabilities': (model, _payload, signal) => model.capabilities(signal),
  'models/files': async (model) => ({ files: await model.files() }),
  'models/logs': (model) => ({ logs: model.logs() }),
  'models/deletion': (model) => model.deletion(),
  'models/delete': async (model, payload) => {
    await model.delete(payload.token);
    return { deleted: payload.id };
  },
  'models/cache': (model, payload) => model.cache(payload.action, payload.parameters ?? {}),
  'models/cache-entries': (model, payload, signal) =>
    model.cacheEntries(payload.filters ?? {}, signal),
  'models/cache-text': (model, payload, signal) =>
    model.cacheText(payload.namespace, payload.entry, payload.offset, payload.limit, signal),
  'models/cache-purge': (model, payload) => model.purgeCache(payload.namespace),
} satisfies Record<string, (model: Model, payload: Payload, signal?: AbortSignal) => unknown>;

type Methods = ReturnType<typeof rpcMethods> & typeof modelMethods;
export type RpcValues = { [K in keyof Methods]: Awaited<ReturnType<Methods[K]>> } & {
  'core/read': unknown;
  'studio/read': unknown;
};

function hasMethod<T extends object>(methods: T, key: string): key is keyof T & string {
  return Object.hasOwn(methods, key);
}

interface LoadWatch {
  signal: AbortSignal;
  progress: ReturnType<typeof watchLoadProgress>;
}

export function createRpcHandler(
  inference: InferenceService,
  version: string,
  timeoutMs = 5000,
  maintenanceTimeoutMs = 300000,
  service?: PluginService,
): RpcHandler {
  const core = coreReads(inference, { id: randomUUID(), version });
  const studio = studioReads(inference);
  const operations = new Operations(inference);
  const methods = rpcMethods(inference, operations, service);

  async function dispatch(
    endpoint: string,
    payload: Payload,
    signal: AbortSignal | undefined,
    watch?: LoadWatch,
  ) {
    const resource: string = payload.resource;
    if (endpoint === 'studio/read' && hasMethod(studio, resource))
      return studio[resource](payload, signal);
    if (endpoint === 'core/read' && hasMethod(core, resource))
      return core[resource](payload.params ?? {}, signal);
    if (hasMethod(methods, endpoint)) return methods[endpoint](payload);
    if (hasMethod(modelMethods, endpoint)) {
      const model = await inference.models.get(payload.id, signal);
      if (watch) model.observeLoadProgress(watch.progress, watch.signal);
      return modelMethods[endpoint](model, payload, signal);
    }
    throw new ServerError(400, 'bad-request', 'Choose a supported resource and request');
  }

  return async (endpoint, payload, callerSignal, peer) => {
    if (peer?.principal?.kind !== 'owner')
      return {
        ok: false,
        error: {
          code: 'tyloinfer/forbidden',
          message: 'Model access requires the owner',
          details: {},
        },
      };
    let submitted = false;
    const deadline = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const call =
        typeof endpoint !== 'string' || !validPayload(payload)
          ? null
          : endpoint === 'operations/list' && fields(payload, [])
            ? { kind: 'read', validResult: object }
            : endpoint === 'operations/remove' &&
                fields(payload, ['id', 'confirmed'], ['confirmed']) &&
                payload.confirmed === true &&
                (payload.id === undefined || id(payload.id))
              ? { kind: 'write', validResult: object }
              : endpoint.startsWith('service/')
                ? resolveServiceCall(endpoint, payload)
                : endpoint === 'studio/read'
                  ? resolveStudioRead(payload)
                  : endpoint === 'core/read'
                    ? resolveCoreRead(payload)
                    : endpoint.startsWith('downloads/') || endpoint.startsWith('hub/')
                      ? resolveDownloadCall(endpoint, payload)
                      : endpoint.startsWith('models/cache')
                        ? resolveMaintenanceCall(endpoint, payload)
                        : endpoint.startsWith('models/')
                          ? resolveModelAction(endpoint, payload)
                          : resolvePageAction(endpoint, payload);
      if (!call)
        return {
          ok: false,
          error: {
            code: 'tyloinfer/bad-request',
            message: 'Choose a supported resource and request',
            details: {},
          },
        };
      const timeout = 'maintenance' in call && call.maintenance ? maintenanceTimeoutMs : timeoutMs;
      const signal = callerSignal
        ? AbortSignal.any([callerSignal, deadline.signal])
        : deadline.signal;
      timer = setTimeout(() => {
        deadline.abort();
      }, timeout);
      timer.unref();
      const watch =
        endpoint === 'models/load' || endpoint === 'models/configure'
          ? { signal, progress: watchLoadProgress(timer) }
          : undefined;
      signal.throwIfAborted();
      inference.models.assertOpen();
      submitted = call.kind === 'write';
      const value = await waitWithSignal(
        operations.run(endpoint, payload, () =>
          dispatch(endpoint, payload, submitted ? undefined : signal, watch),
        ),
        signal,
      );
      if (!call.validResult(value)) throw new Error('Invalid local inference result');
      const limit =
        'resource' in call && call.resource === 'model_analysis'
          ? 32 * 1024 * 1024
          : 4 * 1024 * 1024;
      if (Buffer.byteLength(JSON.stringify(value)) > limit)
        throw new Error('Local inference result exceeded its limit');
      return { ok: true, value };
    } catch (error) {
      if (error instanceof ServerError)
        return {
          ok: false,
          error: {
            code: 'tyloinfer/core-rejected',
            message: error.message,
            details: { core_error: { code: error.code, message: error.message }, retryable: false },
          },
        };
      return {
        ok: false,
        error: {
          code: submitted ? 'tyloinfer/outcome-unknown' : 'tyloinfer/core-unavailable',
          message: submitted
            ? 'The write may have completed; refresh before retrying'
            : 'Local inference could not complete the request',
          details: submitted ? { mayHaveBeenApplied: true, retryable: false } : {},
        },
      };
    } finally {
      clearTimeout(timer);
      deadline.abort();
    }
  };
}
