import type { BridgeCall } from './types.js';
import { body, fields, id, integer, loadOptions, object, text } from './validation.js';
export function resolvePageAction(endpoint: string, payload: any): BridgeCall | null {
  if (endpoint === 'connection/info' && fields(payload, [])) return { kind: 'connection-info' };
  if (endpoint === 'server/listener') {
    if (!fields(payload, ['host', 'port', 'confirmed'], ['host', 'port', 'confirmed']) || payload.confirmed !== true || !text(payload.host, 255) || !integer(payload.port, 1, 65535)) return null;
    return { kind: 'write', path: '/api/server/listener', method: 'PUT', body: body({ host: payload.host, port: payload.port }), listenerChange: { host: payload.host, port: payload.port }, validResult: value => object(value) && value.port === payload.port && value.host === payload.host };
  }
  if (endpoint === 'aliases/set' && fields(payload, ['alias', 'model'], ['alias', 'model']) && text(payload.alias, 128) && /^[\w][\w./:-]{0,127}$/.test(payload.alias) && id(payload.model)) return { kind: 'write', path: '/api/aliases/' + encodeURIComponent(payload.alias), method: 'PUT', body: body({ model: payload.model }), validResult: value => value?.alias === payload.alias && value.model === payload.model };
  if (endpoint === 'aliases/delete' && fields(payload, ['alias', 'confirmed'], ['alias', 'confirmed']) && text(payload.alias, 128) && /^[\w][\w./:-]{0,127}$/.test(payload.alias) && payload.confirmed === true) return { kind: 'write', path: '/api/aliases/' + encodeURIComponent(payload.alias), method: 'DELETE', validResult: value => value?.deleted === payload.alias };
  if (endpoint === 'nodes/save') {
    if (!fields(payload, ['id', 'name', 'url', 'enabled', 'keyEnvironment', 'models'], ['id', 'name', 'url', 'enabled']) || !id(payload.id) || !text(payload.name, 128) || !text(payload.url) || typeof payload.enabled !== 'boolean' || payload.keyEnvironment !== undefined && !/^[A-Za-z_][A-Za-z0-9_]*$/.test(payload.keyEnvironment) || payload.models !== undefined && (!object(payload.models) || !Object.entries(payload.models).every(([key, value]) => id(key) && text(value, 255)))) return null;
    let url: URL; try { url = new URL(payload.url); } catch { return null; }
    if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) return null;
    const { id: nodeId, ...value } = payload; const encoded = body(value); if (!encoded) return null;
    return { kind: 'write', path: '/api/nodes/' + encodeURIComponent(nodeId), method: 'PUT', body: encoded, validResult: value => value?.id === nodeId };
  }
  if (endpoint === 'profiles/save') {
    if (!fields(payload, ['id', 'name', 'modelId', 'options'], ['name', 'modelId', 'options']) || payload.id !== undefined && !id(payload.id) || !text(payload.name, 128) || !id(payload.modelId) || !loadOptions(payload.options)) return null;
    const { id: profileId, ...value } = payload; const encoded = body(value); if (!encoded) return null;
    return { kind: 'write', path: '/api/profiles' + (profileId ? '/' + encodeURIComponent(profileId) : ''), method: profileId ? 'PUT' : 'POST', body: encoded, status: profileId ? 200 : 201, validResult: value => object(value) && id(value.id) };
  }
  if (['nodes/delete', 'profiles/delete', 'keys/revoke'].includes(endpoint)) {
    if (!fields(payload, ['id', 'confirmed'], ['id', 'confirmed']) || !id(payload.id) || payload.confirmed !== true) return null;
    return { kind: 'write', path: '/api/' + endpoint.split('/')[0] + '/' + encodeURIComponent(payload.id), method: 'DELETE', validResult: value => value?.deleted === payload.id };
  }
  return null;
}
