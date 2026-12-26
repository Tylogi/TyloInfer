import type { RpcCall } from './types.js';
import { validPayload, fields, id, integer, object, text } from './validation.js';
export function resolveMaintenanceCall(endpoint: string, payload: any): RpcCall | null {
  if (endpoint === 'models/cache-entries') {
    if (!fields(payload, ['id', 'filters'], ['id']) || !id(payload.id)) return null;
    const filters = payload.filters ?? {};
    if (
      !fields(filters, [
        'namespace',
        'offset',
        'limit',
        'query',
        'searchIn',
        'text',
        'chain',
        'sort',
      ]) ||
      (filters.namespace !== undefined && !text(filters.namespace, 255)) ||
      (filters.query !== undefined &&
        (typeof filters.query !== 'string' || filters.query.length > 1024)) ||
      (filters.offset !== undefined && !integer(filters.offset)) ||
      (filters.limit !== undefined && !integer(filters.limit, 1, 1000))
    )
      return null;
    for (const [key, allowed] of Object.entries({
      searchIn: ['all', 'id', 'text'],
      text: ['all', 'saved', 'missing'],
      chain: ['all', 'complete', 'incomplete'],
      sort: ['recent', 'oldest', 'size', 'length'],
    }))
      if (filters[key] !== undefined && !allowed.includes(filters[key])) return null;
    return {
      kind: 'read',
      validResult: (value) => Array.isArray(value?.entries) && typeof value.count === 'number',
    };
  }
  if (endpoint === 'models/cache-text') {
    if (
      !fields(
        payload,
        ['id', 'namespace', 'entry', 'offset', 'limit'],
        ['id', 'namespace', 'entry'],
      ) ||
      !id(payload.id) ||
      !text(payload.namespace, 255) ||
      !text(payload.entry, 255) ||
      (payload.offset !== undefined && !integer(payload.offset)) ||
      (payload.limit !== undefined && !integer(payload.limit, 1, 8192))
    )
      return null;
    return { kind: 'read', validResult: object };
  }
  if (endpoint === 'models/cache-purge') {
    if (
      !fields(payload, ['id', 'namespace', 'confirmed'], ['id', 'confirmed']) ||
      !id(payload.id) ||
      payload.confirmed !== true ||
      (payload.namespace !== undefined && !text(payload.namespace, 255))
    )
      return null;
    return { kind: 'write', maintenance: true, validResult: object };
  }
  if (
    endpoint !== 'models/cache' ||
    !fields(payload, ['id', 'action', 'parameters', 'confirmed'], ['id', 'action', 'confirmed']) ||
    !id(payload.id) ||
    payload.confirmed !== true ||
    !['clear', 'trim', 'budget', 'refresh'].includes(payload.action) ||
    (payload.parameters !== undefined && !object(payload.parameters))
  )
    return null;
  const encoded = validPayload({ action: payload.action, parameters: payload.parameters ?? {} });
  if (!encoded) return null;
  return { kind: 'write', maintenance: true, validResult: object };
}
