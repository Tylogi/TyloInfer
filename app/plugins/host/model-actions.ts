import type { RpcCall } from './types.js';
import {
  validPayload,
  fields,
  id,
  integer,
  loadOptions,
  model,
  object,
  text,
} from './validation.js';
export function resolveModelAction(endpoint: string, payload: any): RpcCall | null {
  if (endpoint === 'models/configuration-get' && fields(payload, []))
    return { kind: 'read', validResult: object };
  if (endpoint === 'models/configuration-set') {
    if (
      !fields(payload, [
        'defaults',
        'maxModels',
        'maxRequests',
        'memoryBudgetBytes',
        'preferRemote',
        'localFallback',
      ]) ||
      (payload.defaults !== undefined && !loadOptions(payload.defaults)) ||
      ['maxModels', 'maxRequests'].some(
        (key) =>
          payload[key] !== undefined &&
          !integer(payload[key], 1, key === 'maxRequests' ? 32 : 1024),
      ) ||
      (payload.memoryBudgetBytes !== undefined &&
        payload.memoryBudgetBytes !== null &&
        !integer(payload.memoryBudgetBytes, 1)) ||
      ['preferRemote', 'localFallback'].some(
        (key) => payload[key] !== undefined && typeof payload[key] !== 'boolean',
      )
    )
      return null;
    const encoded = validPayload(payload);
    if (!encoded) return null;
    return { kind: 'write', validResult: object };
  }
  if (endpoint === 'models/discover') {
    if (
      !fields(payload, ['directory'], ['directory']) ||
      !text(payload.directory) ||
      !/^(?:\/(?!\/)|[A-Za-z]:[\\/])/.test(payload.directory)
    )
      return null;
    return {
      kind: 'write',
      maintenance: true,
      validResult: (value) => Array.isArray(value?.models) && value.models.every(model),
    };
  }
  if (endpoint === 'models/register') {
    if (
      !fields(payload, ['path'], ['path']) ||
      !text(payload.path) ||
      !/^(?:\/(?!\/)|[A-Za-z]:[\\/])/.test(payload.path)
    )
      return null;
    return { kind: 'write', validResult: model };
  }
  if (!object(payload) || !id(payload.id)) return null;
  if (
    endpoint === 'models/load' ||
    endpoint === 'models/configure' ||
    endpoint === 'models/load-plan'
  ) {
    if (!fields(payload, ['id', 'options'], ['id', 'options']) || !loadOptions(payload.options))
      return null;
    const encoded = validPayload(payload.options);
    if (!encoded) return null;
    if (endpoint === 'models/load-plan')
      return {
        kind: 'query',
        maintenance: true,
        validResult: (value) => object(value) && typeof value.usable === 'boolean',
      };
    return {
      kind: 'write',
      maintenance: true,
      validResult: (value) => model(value) && value.id === payload.id,
    };
  }
  if (endpoint === 'models/unload') {
    if (
      !fields(payload, ['id', 'force'], ['id']) ||
      (payload.force !== undefined && typeof payload.force !== 'boolean')
    )
      return null;
    return {
      kind: 'write',
      maintenance: true,
      validResult: (value) => model(value) && value.id === payload.id,
    };
  }
  if (endpoint === 'models/delete') {
    if (
      !fields(payload, ['id', 'token', 'confirmed'], ['id', 'token', 'confirmed']) ||
      payload.confirmed !== true ||
      !text(payload.token, 512)
    )
      return null;
    return { kind: 'write', validResult: (value) => value?.deleted === payload.id };
  }
  const reads = new Set(['get', 'status', 'analysis', 'capabilities', 'files', 'logs', 'deletion']);
  const action = endpoint.startsWith('models/') ? endpoint.slice(7) : '';
  if (!reads.has(action) || !fields(payload, ['id'], ['id'])) return null;
  return {
    kind: 'read',
    resource: action === 'analysis' ? 'model_analysis' : undefined,
    maintenance: action === 'analysis',
    validResult:
      action === 'get' || action === 'status'
        ? (value) => model(value) && value.id === payload.id
        : object,
  };
}
