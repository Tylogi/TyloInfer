import type { BridgeCall } from './types.js';
import { body, fields, id, integer, loadOptions, model, object, text } from './validation.js';
export function resolveModelAction(endpoint: string, payload: any): BridgeCall | null {
  if (endpoint === 'models/configuration-get' && fields(payload, [])) return { kind: 'read', path: '/api/models/configuration', validResult: object };
  if (endpoint === 'models/configuration-set') {
    if (!fields(payload, ['defaults', 'maxModels', 'maxRequests', 'memoryBudgetBytes', 'preferRemote', 'localFallback']) || payload.defaults !== undefined && !loadOptions(payload.defaults) || ['maxModels', 'maxRequests'].some(key => payload[key] !== undefined && !integer(payload[key], 1, 1024)) || payload.memoryBudgetBytes !== undefined && payload.memoryBudgetBytes !== null && !integer(payload.memoryBudgetBytes, 1) || ['preferRemote', 'localFallback'].some(key => payload[key] !== undefined && typeof payload[key] !== 'boolean')) return null;
    const encoded = body(payload); if (!encoded) return null;
    return { kind: 'write', path: '/api/models/configuration', method: 'PUT', body: encoded, validResult: object };
  }
  if (endpoint === 'models/discover') {
    if (!fields(payload, ['directory'], ['directory']) || !text(payload.directory) || !/^(?:\/(?!\/)|[A-Za-z]:[\\/])/.test(payload.directory)) return null;
    return { kind: 'write', path: '/api/models/discover', method: 'POST', body: body(payload), maintenance: true, validResult: value => Array.isArray(value?.models) && value.models.every(model) };
  }
  if (endpoint === 'models/register') {
    if (!fields(payload, ['path'], ['path']) || !text(payload.path) || !/^(?:\/(?!\/)|[A-Za-z]:[\\/])/.test(payload.path)) return null;
    return { kind: 'write', path: '/api/models', method: 'POST', body: body(payload), status: 201, validResult: model };
  }
  if (!object(payload) || !id(payload.id)) return null;
  const path = '/api/models/' + encodeURIComponent(payload.id);
  if (endpoint === 'models/load' || endpoint === 'models/configure' || endpoint === 'models/load-plan') {
    if (!fields(payload, ['id', 'options'], ['id', 'options']) || !loadOptions(payload.options)) return null;
    const encoded = body(payload.options); if (!encoded) return null;
    if (endpoint === 'models/load-plan') return { kind: 'query', path: path + '/load-plan', method: 'POST', body: encoded, maintenance: true, validResult: value => object(value) && typeof value.usable === 'boolean' };
    return { kind: 'write', path: path + (endpoint.endsWith('/load') ? '/load' : '/configuration'), method: endpoint.endsWith('/load') ? 'POST' : 'PUT', body: encoded, maintenance: true, validResult: value => model(value) && value.id === payload.id };
  }
  if (endpoint === 'models/unload') {
    if (!fields(payload, ['id', 'force'], ['id']) || payload.force !== undefined && typeof payload.force !== 'boolean') return null;
    return { kind: 'write', path: path + '/unload', method: 'POST', body: body({ force: payload.force === true }), maintenance: true, validResult: value => model(value) && value.id === payload.id };
  }
  if (endpoint === 'models/delete') {
    if (!fields(payload, ['id', 'token', 'confirmed'], ['id', 'token', 'confirmed']) || payload.confirmed !== true || !text(payload.token, 512)) return null;
    return { kind: 'write', path, method: 'DELETE', body: body({ token: payload.token }), validResult: value => value?.deleted === payload.id };
  }
  const reads = new Set(['get', 'status', 'analysis', 'capabilities', 'files', 'logs', 'deletion']);
  const action = endpoint.startsWith('models/') ? endpoint.slice(7) : '';
  if (!reads.has(action) || !fields(payload, ['id'], ['id'])) return null;
  return { kind: 'read', path: path + (action === 'get' ? '' : '/' + action), resource: action === 'analysis' ? 'model_analysis' : undefined, maintenance: action === 'analysis', validResult: action === 'get' || action === 'status' ? value => model(value) && value.id === payload.id : object };
}
