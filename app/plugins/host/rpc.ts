import type { LoadProgress } from '../../shared/contracts/format/load-progress.ts';
import { waitWithSignal } from '../../shared/inference/wait.ts';
import { randomUUID } from 'node:crypto';
import type { InferenceService } from '../../shared/inference/service.ts';
import { ServerError } from '../../shared/inference/errors.ts';
import { coreReads } from './page-reads.ts';
import type { Listener, RpcHandler } from './types.ts';
import { studioReads } from './studio-reads.ts';
import { Operations } from './operations.ts';
import type { Model } from '../../shared/inference/models/model.ts';

import {
  isRpcMethod,
  resolveRpc,
  rpcSchema,
  type RpcInputs,
  type RpcMethod,
  type RpcValues,
} from '../../shared/contracts/rpc/schema.ts';
import { incompleteWrite } from '../../shared/contracts/rpc/outcomes.ts';

type Handlers = {
  [K in RpcMethod]: (
    payload: RpcInputs[K],
    signal?: AbortSignal,
    watch?: LoadWatch,
  ) => RpcValues[K] | Promise<RpcValues[K]>;
};

function validPayload(value: unknown) {
  try {
    const json = JSON.stringify(value, (_key, item: unknown) => {
      if (
        (typeof item === 'number' && !Number.isFinite(item)) ||
        ['function', 'symbol', 'bigint'].includes(typeof item)
      )
        throw new Error();
      return item;
    });
    return Buffer.byteLength(json) <= 65536;
  } catch {
    return false;
  }
}

// A phase can report the same position twice at a layer transition. Only new
// progress extends the maintenance deadline.
function watchLoadProgress(timer: ReturnType<typeof setTimeout>) {
  let layers = 0;
  let experts = 0;
  return (frame: Partial<LoadProgress>): frame is LoadProgress => {
    const { completed, total, phase } = frame;
    if (
      completed === undefined ||
      total === undefined ||
      !Number.isSafeInteger(completed) ||
      !Number.isSafeInteger(total) ||
      completed < 0 ||
      total <= 0 ||
      completed > total ||
      (phase !== undefined && phase !== 'experts')
    )
      return false;
    if (phase === 'experts' ? completed > experts : completed > layers) {
      if (phase === 'experts') experts = completed;
      else layers = completed;
      timer.refresh();
    }
    return true;
  };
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
  service?: Listener,
): RpcHandler {
  const core = coreReads(inference, { id: randomUUID(), version });
  const studio = studioReads(inference);
  const operations = new Operations(inference);

  const { models, downloads, hub } = inference;
  function withModel<P extends { id: string }, R>(
    run: (model: Model, payload: P, signal?: AbortSignal) => R | Promise<R>,
  ) {
    return async (payload: P, signal?: AbortSignal, watch?: LoadWatch) => {
      const model = await models.get(payload.id, signal);
      if (watch) model.observeLoadProgress(watch.progress, watch.signal);
      return await run(model, payload, signal);
    };
  }
  function checked<K extends 'models/cache' | 'models/analysis' | 'models/capabilities'>(
    key: K,
    payload: RpcInputs[K],
    value: unknown,
  ) {
    if (!rpcSchema[key].result(value, payload)) throw new Error('Invalid native result');
    return value;
  }
  function listener() {
    if (!service)
      throw new ServerError(503, 'service_unavailable', 'The HTTP listener is not running');
    return service;
  }
  const methods: Handlers = {
    'core/read': (p, signal) => core[p.resource](p.params ?? {}, signal),
    'studio/read': (p, signal) => studio[p.resource](p, signal),
    'operations/list': async () => ({ jobs: await operations.list() }),
    'operations/remove': (payload) => operations.remove(payload.id),
    'service/get': () => listener().snapshot(),
    'service/listen': (payload) => listener().configure(payload),
    'service/authentication': (payload) =>
      listener().configureAuthentication(payload.enabled, payload.apiKey),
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
    'models/get': withModel((model) => model.describe()),
    'models/status': withModel((model, _payload, signal) => model.status(signal)),
    'models/load': withModel(async (model, payload) => {
      await model.load(payload.options);
      return model.describe();
    }),
    'models/unload': withModel(async (model, payload) => {
      await model.unload({ force: payload.force });
      return model.describe();
    }),
    'models/configure': withModel((model, payload) => model.configure(payload.options)),
    'models/load-plan': withModel((model, payload, signal) =>
      model.loadPlan(payload.options, signal),
    ),
    'models/analysis': withModel(async (model, p, signal) =>
      checked('models/analysis', p, await model.analysis(signal)),
    ),
    'models/capabilities': withModel(async (model, p, signal) =>
      checked('models/capabilities', p, await model.capabilities(signal)),
    ),
    'models/files': withModel(async (model) => ({ files: await model.files() })),
    'models/logs': withModel((model) => ({ logs: model.logs() })),
    'models/deletion': withModel((model) => model.deletion()),
    'models/delete': withModel(async (model, payload) => {
      await model.delete(payload.token);
      return { deleted: payload.id };
    }),
    'models/cache': withModel(async (model, p) =>
      checked('models/cache', p, await model.cache(p.action, p.parameters ?? {})),
    ),
    'models/cache-entries': withModel((model, payload, signal) =>
      model.cacheEntries(payload.filters ?? {}, signal),
    ),
    'models/cache-text': withModel((model, payload, signal) =>
      model.cacheText(payload.namespace, payload.entry, payload.offset, payload.limit, signal),
    ),
    'models/cache-purge': withModel((model, payload) => model.purgeCache(payload.namespace)),
  };

  async function dispatch<K extends RpcMethod>(
    endpoint: K,
    payload: RpcInputs[K],
    signal?: AbortSignal,
    watch?: LoadWatch,
  ) {
    return methods[endpoint](payload, signal, watch);
  }
  return async (name, raw, callerSignal, peer) => {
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
      const call = isRpcMethod(name) && validPayload(raw) ? resolveRpc(name, raw) : null;
      if (!call)
        return {
          ok: false,
          error: {
            code: 'tyloinfer/bad-request',
            message: 'Choose a supported resource and request',
            details: {},
          },
        };

      const { endpoint, payload } = call;
      const timeout = call.maintenance ? maintenanceTimeoutMs : timeoutMs;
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
        operations.run(endpoint, 'id' in payload ? payload.id : undefined, () =>
          dispatch(endpoint, payload, submitted ? undefined : signal, watch),
        ),
        signal,
      );
      if (!call.validResult(value)) throw new Error('Invalid local inference result');
      const limit =
        endpoint === 'models/analysis' || ('resource' in payload && payload.resource === 'analysis')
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
        error: submitted
          ? incompleteWrite()
          : {
              code: 'tyloinfer/core-unavailable',
              message: 'Local inference could not complete the request',
              details: {},
            },
      };
    } finally {
      clearTimeout(timer);
      deadline.abort();
    }
  };
}
