import type { InferenceService } from '../../shared/inference/service.ts';
import type { RpcCall } from './types.js';
import { fields, id, integer, model, object } from './validation.js';
const reads: Record<string, { validResult: (value: any) => boolean }> = {
  engine: {
    validResult: (value) =>
      object(value) && typeof value.id === 'string' && typeof value.version === 'string',
  },
  models: {
    validResult: (value) =>
      object(value) && Array.isArray(value.models) && value.models.every(model),
  },
  resources: { validResult: object },
  aliases: { validResult: (value) => Array.isArray(value?.aliases) },
  configuration: { validResult: object },
  profiles: { validResult: (value) => Array.isArray(value?.profiles) },
  nodes: { validResult: (value) => Array.isArray(value?.nodes) },
  metrics: { validResult: (value) => Array.isArray(value?.metrics) },
  downloads: { validResult: (value) => Array.isArray(value?.downloads) },
  download_directory: {
    validResult: (value) =>
      object(value?.directory) &&
      typeof value.directory.path === 'string' &&
      typeof value.directory.availableBytes === 'number',
  },
};
export function resolveCoreRead(payload: any): RpcCall | null {
  if (
    !fields(payload, ['resource', 'params'], ['resource']) ||
    typeof payload.resource !== 'string' ||
    !Object.hasOwn(reads, payload.resource)
  )
    return null;
  const params = payload.params ?? {};
  const allowed =
    payload.resource === 'metrics'
      ? ['model', 'limit']
      : payload.resource === 'downloads'
        ? ['limit', 'offset']
        : ['nodes', 'models'].includes(payload.resource)
          ? ['refresh']
          : [];
  if (
    !fields(params, allowed) ||
    (params.model !== undefined && !id(params.model)) ||
    (params.limit !== undefined && !integer(params.limit, 1, 1000)) ||
    (params.offset !== undefined && !integer(params.offset)) ||
    (params.refresh !== undefined && typeof params.refresh !== 'boolean')
  )
    return null;
  return { kind: 'read', ...reads[payload.resource]!, resource: payload.resource };
}

type PluginIdentity = { id: string; version: string };

type CoreReadParams = { model?: string; limit?: number; offset?: number; refresh?: boolean };

export function coreReads({ models, downloads }: InferenceService, identity: PluginIdentity) {
  return {
    engine: () => identity,
    models: async (params, signal) => ({ models: await models.list(params, signal) }),
    resources: () => models.resources(),
    aliases: () => ({ aliases: models.aliases() }),
    configuration: () => models.configuration(),
    profiles: () => ({ profiles: models.profiles() }),
    nodes: async (params) => ({ nodes: await models.listNodes(params.refresh) }),
    metrics: (params) => ({ metrics: models.metrics(params.model, params.limit) }),
    downloads: (params) => ({ downloads: downloads.list(params) }),
    download_directory: () => ({ directory: downloads.directory() }),
  } satisfies Record<string, (params: CoreReadParams, signal?: AbortSignal) => unknown>;
}
