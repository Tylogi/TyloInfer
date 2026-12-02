import type { BridgeCall } from './types.js';

const object = (value: any): value is Record<string, any> => value !== null && typeof value === 'object' && !Array.isArray(value);
const fields = (value: any, allowed: string[], required: string[] = []) => object(value) && required.every(key => Object.hasOwn(value, key)) && Object.keys(value).every(key => allowed.includes(key));
const text = (value: any, maximum = 2048) => typeof value === 'string' && value.length > 0 && value.length <= maximum && !/[\x00-\x1f\x7f]/.test(value);
const provider = (value: any) => value === 'huggingface' || value === 'modelscope';
const repository = (value: any) => text(value, 255) && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(value) && value.split('/').every((part: string) => part !== '.' && part !== '..');
const path = (value: any) => text(value) && !/[\\:]/.test(value) && !value.startsWith('/') && value.split('/').every((part: string) => part && part !== '.' && part !== '..');
const id = (value: any) => typeof value === 'string' && /^[a-f\d]{8}(?:-[a-f\d]{4}){3}-[a-f\d]{12}$/i.test(value);
const reference = (value: any) => provider(value.provider) && repository(value.repository) && (value.revision === undefined || text(value.revision, 256));
const downloadInput = (value: any) => fields(value, ['provider', 'repository', 'revision', 'directory', 'files'], ['provider', 'repository', 'directory']) && reference(value) && path(value.directory) && (value.files === undefined || Array.isArray(value.files) && value.files.length > 0 && value.files.length <= 20000 && value.files.every(path));
const download = (value: any) => object(value) && id(value.id) && ['queued', 'downloading', 'completed', 'canceled', 'failed'].includes(value.status) && Array.isArray(value.files) && typeof value.bytesDownloaded === 'number' && typeof value.updatedAt === 'string';
const query = (value: Record<string, unknown>) => new URLSearchParams(Object.entries(value).filter(([, entry]) => entry !== undefined).map(([key, entry]) => [key, String(entry)] as [string, string])).toString();
const body = (value: any) => { const encoded = JSON.stringify(value); return Buffer.byteLength(encoded) <= 65536 ? encoded : null; };

export function resolveDownloadCall(endpoint: string, payload: any): BridgeCall | null {
  if (endpoint === 'downloads/create' || endpoint === 'downloads/reuse') {
    if (!downloadInput(payload)) return null;
    const encoded = body(payload); if (!encoded) return null;
    return { kind: endpoint === 'downloads/reuse' ? 'query' : 'write', path: endpoint === 'downloads/reuse' ? '/api/downloads/reuse' : '/api/downloads', method: 'POST', body: encoded, format: 'value', status: endpoint === 'downloads/reuse' ? 200 : 202, validResult: endpoint === 'downloads/reuse' ? value => object(value) && Array.isArray(value.files) && value.files.every((file: any) => object(file) && path(file.path) && typeof file.reusable === 'boolean' && typeof file.bytes === 'number') : download };
  }
  if (['downloads/get', 'downloads/cancel', 'downloads/retry', 'downloads/delete'].includes(endpoint)) {
    const confirm = endpoint.endsWith('/retry') || endpoint.endsWith('/delete');
    if (!fields(payload, confirm ? ['id', 'confirmed'] : ['id'], confirm ? ['id', 'confirmed'] : ['id']) || !id(payload.id) || confirm && payload.confirmed !== true) return null;
    const action = endpoint.split('/')[1];
    return { kind: action === 'get' ? 'read' : 'write', path: `/api/downloads/${payload.id}${action === 'cancel' || action === 'retry' ? `/${action}` : ''}`, method: action === 'get' ? 'GET' : action === 'delete' ? 'DELETE' : 'POST', format: 'value', validResult: action === 'delete' ? value => value?.deleted === payload.id : value => download(value) && value.id === payload.id };
  }
  if (endpoint === 'downloads/configure-directory') {
    if (!fields(payload, ['path', 'confirmed'], ['path', 'confirmed']) || payload.confirmed !== true || !text(payload.path, 4096) || !/^(?:\/(?!\/)|[A-Za-z]:[\\/])/.test(payload.path)) return null;
    return { kind: 'write', path: '/api/downloads/directory', method: 'PUT', body: body({ path: payload.path }), format: 'value', validResult: value => object(value?.directory) && typeof value.directory.path === 'string' && typeof value.directory.availableBytes === 'number' };
  }
  if (endpoint === 'hub/search') {
    if (!fields(payload, ['provider', 'query', 'format', 'sort', 'cursor', 'limit'], ['provider', 'query']) || !provider(payload.provider) || typeof payload.query !== 'string' || payload.query.length > 512 || (payload.format !== undefined && !['tq', 'gguf', 'hf', 'mlx'].includes(payload.format)) || (payload.sort !== undefined && !['downloads', 'likes', 'updated'].includes(payload.sort)) || (payload.cursor !== undefined && !text(payload.cursor, 4096)) || (payload.limit !== undefined && (!Number.isInteger(payload.limit) || payload.limit < 1 || payload.limit > 100))) return null;
    return { kind: 'read', path: `/api/hub/${payload.provider}`, query: query({ q: payload.query, format: payload.format, sort: payload.sort, cursor: payload.cursor, limit: payload.limit }), validResult: value => object(value) && Array.isArray(value.models) && (value.next === null || typeof value.next === 'string') };
  }
  if (endpoint === 'hub/info' || endpoint === 'hub/readme') {
    if (!fields(payload, ['provider', 'repository', 'revision'], ['provider', 'repository']) || !reference(payload)) return null;
    return { kind: 'read', path: `/api/hub/${payload.provider}/${encodeURIComponent(payload.repository)}${endpoint === 'hub/readme' ? '/readme' : ''}`, query: query({ revision: payload.revision }), validResult: endpoint === 'hub/readme' ? value => object(value) && (value.text === null || typeof value.text === 'string') : value => object(value) && value.provider === payload.provider && value.repository === payload.repository && Array.isArray(value.files) };
  }
  if (endpoint === 'hub/official' || endpoint === 'hub/official-local') {
    if (!fields(payload, endpoint === 'hub/official' ? ['refresh'] : []) || payload.refresh !== undefined && typeof payload.refresh !== 'boolean') return null;
    return { kind: 'read', path: endpoint === 'hub/official-local' ? '/api/hub/official/local' : '/api/hub/official', query: query(payload), validResult: value => object(value) && Array.isArray(value.models) && Array.isArray(value.errors) };
  }
  if (endpoint === 'hub/resolve') {
    if (!fields(payload, ['reference', 'provider'], ['reference', 'provider']) || !text(payload.reference) || !provider(payload.provider)) return null;
    return { kind: 'query', path: '/api/hub/resolve', method: 'POST', body: body(payload), validResult: value => object(value) && reference(value) };
  }
  if (endpoint === 'hub/probe-sources') {
    if (!fields(payload, ['provider', 'repository', 'revision', 'paths'], ['provider', 'repository']) || !reference(payload) || payload.paths !== undefined && (!Array.isArray(payload.paths) || payload.paths.length > 20 || !payload.paths.every(path))) return null;
    return { kind: 'query', path: '/api/hub/probe', method: 'POST', body: body(payload), validResult: value => object(value) && Array.isArray(value.files) && value.files.every((file: any) => object(file) && path(file.path) && typeof file.reachable === 'boolean') };
  }
  return null;
}
