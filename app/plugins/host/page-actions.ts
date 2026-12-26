import type { RpcCall } from './types.js';
import { validPayload, fields, id, loadOptions, object, text } from './validation.js';
export function resolvePageAction(endpoint: string, payload: any): RpcCall | null {
  if (
    endpoint === 'policy/configure' &&
    fields(payload, [
      'mtpEnabled',
      'residentBytes',
      'weightBytes',
      'prefixHotBytes',
      'prefixRamBytes',
      'prefixDiskBytes',
      'cacheDirectory',
    ]) &&
    Object.entries(payload).every(([key, value]) =>
      key === 'mtpEnabled'
        ? typeof value === 'boolean'
        : key === 'cacheDirectory'
          ? value === null || text(value)
          : value === null || (Number.isSafeInteger(value) && Number(value) >= 0),
    )
  )
    return { kind: 'write', maintenance: true, validResult: object };
  if (
    endpoint === 'optimizations/list' &&
    fields(payload, ['refresh']) &&
    typeof payload.refresh === 'boolean'
  )
    return { kind: 'query', maintenance: true, validResult: (value) => Array.isArray(value?.data) };
  if (endpoint === 'optimizations/job' && fields(payload, ['id']) && id(payload.id))
    return { kind: 'read', validResult: (value) => value?.id === payload.id && text(value.status) };
  if (
    endpoint === 'optimizations/install' &&
    fields(payload, ['id', 'version']) &&
    id(payload.id) &&
    text(payload.version, 128)
  )
    return { kind: 'write', validResult: (value) => id(value?.id) && text(value.status) };
  if (
    endpoint === 'optimizations/configure' &&
    fields(payload, ['id', 'enabled']) &&
    id(payload.id) &&
    typeof payload.enabled === 'boolean'
  )
    return {
      kind: 'write',
      validResult: (value) => value?.id === payload.id && value.enabled === payload.enabled,
    };
  if (
    endpoint === 'aliases/set' &&
    fields(payload, ['alias', 'model'], ['alias', 'model']) &&
    text(payload.alias, 128) &&
    /^[\w][\w./:-]{0,127}$/.test(payload.alias) &&
    id(payload.model)
  )
    return {
      kind: 'write',
      validResult: (value) => value?.alias === payload.alias && value.model === payload.model,
    };
  if (
    endpoint === 'aliases/delete' &&
    fields(payload, ['alias', 'confirmed'], ['alias', 'confirmed']) &&
    text(payload.alias, 128) &&
    /^[\w][\w./:-]{0,127}$/.test(payload.alias) &&
    payload.confirmed === true
  )
    return { kind: 'write', validResult: (value) => value?.deleted === payload.alias };
  if (endpoint === 'nodes/save') {
    if (
      !fields(
        payload,
        ['id', 'name', 'url', 'enabled', 'keyEnvironment', 'models'],
        ['id', 'name', 'url', 'enabled'],
      ) ||
      !id(payload.id) ||
      !text(payload.name, 128) ||
      !text(payload.url) ||
      typeof payload.enabled !== 'boolean' ||
      (payload.keyEnvironment !== undefined &&
        !/^[A-Za-z_][A-Za-z0-9_]*$/.test(payload.keyEnvironment)) ||
      (payload.models !== undefined &&
        (!object(payload.models) ||
          !Object.entries(payload.models).every(([key, value]) => id(key) && text(value, 255))))
    )
      return null;
    let url: URL;
    try {
      url = new URL(payload.url);
    } catch {
      return null;
    }
    if (
      !['http:', 'https:'].includes(url.protocol) ||
      url.username ||
      url.password ||
      url.search ||
      url.hash
    )
      return null;
    const { id: nodeId, ...value } = payload;
    const encoded = validPayload(value);
    if (!encoded) return null;
    return { kind: 'write', validResult: (value) => value?.id === nodeId };
  }
  if (endpoint === 'profiles/save') {
    if (
      !fields(payload, ['id', 'name', 'modelId', 'options'], ['name', 'modelId', 'options']) ||
      (payload.id !== undefined && !id(payload.id)) ||
      !text(payload.name, 128) ||
      !id(payload.modelId) ||
      !loadOptions(payload.options)
    )
      return null;
    const { id: _id, ...value } = payload;
    const encoded = validPayload(value);
    if (!encoded) return null;
    return { kind: 'write', validResult: (value) => object(value) && id(value.id) };
  }
  if (['nodes/delete', 'profiles/delete'].includes(endpoint)) {
    if (
      !fields(payload, ['id', 'confirmed'], ['id', 'confirmed']) ||
      !id(payload.id) ||
      payload.confirmed !== true
    )
      return null;
    return { kind: 'write', validResult: (value) => value?.deleted === payload.id };
  }
  return null;
}
