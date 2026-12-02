import type { BridgeCall } from './types.js';
import { fields, id, integer, model, object, query } from './validation.js';
const reads: Record<string, { path: string; validResult: (value: any) => boolean }> = {
  server: { path: '/api/server', validResult: value => object(value) && typeof value.id === 'string' && typeof value.version === 'string' && object(value.listener) && typeof value.authentication === 'boolean' },
  models: { path: '/api/models', validResult: value => object(value) && Array.isArray(value.models) && value.models.every(model) },
  resources: { path: '/api/resources', validResult: object },
  aliases: { path: '/api/aliases', validResult: value => Array.isArray(value?.aliases) },
  configuration: { path: '/api/models/configuration', validResult: object },
  profiles: { path: '/api/profiles', validResult: value => Array.isArray(value?.profiles) },
  nodes: { path: '/api/nodes', validResult: value => Array.isArray(value?.nodes) },
  keys: { path: '/api/keys', validResult: value => Array.isArray(value?.keys) },
  metrics: { path: '/api/metrics', validResult: value => Array.isArray(value?.metrics) },
  downloads: { path: '/api/downloads', validResult: value => Array.isArray(value?.downloads) },
  download_directory: { path: '/api/downloads/directory', validResult: value => object(value?.directory) && typeof value.directory.path === 'string' && typeof value.directory.availableBytes === 'number' },
};
export function resolveCoreRead(payload: any): BridgeCall | null {
  if (!fields(payload, ['resource', 'params'], ['resource']) || typeof payload.resource !== 'string' || !Object.hasOwn(reads, payload.resource)) return null;
  const params = payload.params ?? {};
  const allowed = payload.resource === 'metrics' ? ['model', 'limit'] : payload.resource === 'downloads' ? ['limit', 'offset'] : ['nodes', 'models'].includes(payload.resource) ? ['refresh'] : [];
  if (!fields(params, allowed) || params.model !== undefined && !id(params.model) || params.limit !== undefined && !integer(params.limit, 1, 1000) || params.offset !== undefined && !integer(params.offset) || params.refresh !== undefined && typeof params.refresh !== 'boolean') return null;
  return { kind: 'read', ...reads[payload.resource]!, resource: payload.resource, query: query(params) };
}
