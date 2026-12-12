import type { RpcCall } from './types.js';
import { fields, id, integer, model, object } from './validation.js';
const reads: Record<string, { validResult: (value: any) => boolean }> = {
  engine: { validResult: value => object(value) && typeof value.id === 'string' && typeof value.version === 'string' },
  models: { validResult: value => object(value) && Array.isArray(value.models) && value.models.every(model) },
  resources: { validResult: object },
  aliases: { validResult: value => Array.isArray(value?.aliases) },
  configuration: { validResult: object },
  profiles: { validResult: value => Array.isArray(value?.profiles) },
  nodes: { validResult: value => Array.isArray(value?.nodes) },
  metrics: { validResult: value => Array.isArray(value?.metrics) },
  downloads: { validResult: value => Array.isArray(value?.downloads) },
  download_directory: { validResult: value => object(value?.directory) && typeof value.directory.path === 'string' && typeof value.directory.availableBytes === 'number' },
};
export function resolveCoreRead(payload: any): RpcCall | null {
  if (!fields(payload, ['resource', 'params'], ['resource']) || typeof payload.resource !== 'string' || !Object.hasOwn(reads, payload.resource)) return null;
  const params = payload.params ?? {};
  const allowed = payload.resource === 'metrics' ? ['model', 'limit'] : payload.resource === 'downloads' ? ['limit', 'offset'] : ['nodes', 'models'].includes(payload.resource) ? ['refresh'] : [];
  if (!fields(params, allowed) || params.model !== undefined && !id(params.model) || params.limit !== undefined && !integer(params.limit, 1, 1000) || params.offset !== undefined && !integer(params.offset) || params.refresh !== undefined && typeof params.refresh !== 'boolean') return null;
  return { kind: 'read', ...reads[payload.resource]!, resource: payload.resource, };
}
