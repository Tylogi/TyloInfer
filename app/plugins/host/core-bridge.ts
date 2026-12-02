import { resolveCoreRead } from './page-reads.js';
import { resolvePageAction } from './page-actions.js';
import { resolveMaintenanceCall } from './maintenance-routes.js';
import { resolveModelAction } from './model-actions.js';
import { resolveDownloadCall } from './download-routes.js';
import { object as record } from './validation.js';
import type { BridgeCall, BridgeOptions, BridgeResult, ProviderUpdate, RpcHandler } from './types.js';
const MAX_RESPONSE_BYTES = 4 * 1024 * 1024;
const MAX_ANALYSIS_RESPONSE_BYTES = 32 * 1024 * 1024;
class BridgeFailure extends Error {
  code: string;
  details: Record<string, any>;
  constructor(code: string, message: string, details: Record<string, any> = {}) { super(message); this.code = code; this.details = details; }
}
const badRequest = () => new BridgeFailure('tyloinfer/bad-request', 'Choose a supported resource and request');
const unknownOutcome = () => new BridgeFailure('tyloinfer/outcome-unknown',
  'The write may have completed; refresh and inspect current state before a manual retry',
  { mayHaveBeenApplied: true, retryable: false });
function parseCall(endpoint: string, payload: any): BridgeCall {
  const call = endpoint === 'core/read' ? resolveCoreRead(payload)
    : endpoint.startsWith('downloads/') || endpoint.startsWith('hub/') ? resolveDownloadCall(endpoint, payload)
    : endpoint.startsWith('models/cache') ? resolveMaintenanceCall(endpoint, payload)
    : endpoint.startsWith('models/') ? resolveModelAction(endpoint, payload)
    : resolvePageAction(endpoint, payload);
  if (!call) throw badRequest();
  return call;
}

export async function readJson(response: Response, credential: string, maxBytes: number): Promise<any> {
  if (!response.body) throw new BridgeFailure('tyloinfer/core-invalid-response', 'The core returned no JSON body');
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let length = 0;
  try {
    while (true) {
      const item = await reader.read();
      if (item.done) break;
      length += item.value.byteLength;
      if (length > maxBytes) {
        await reader.cancel();
        throw new BridgeFailure('tyloinfer/core-invalid-response', 'The core response exceeded the transport limit');
      }
      chunks.push(item.value);
    }
  } finally { reader.releaseLock(); }
  const text = Buffer.concat(chunks).toString('utf8');
  let value: any;
  try { value = JSON.parse(text); }
  catch { throw new BridgeFailure('tyloinfer/core-invalid-response', 'The core returned invalid JSON'); }
  if (credential) {
    const pending = [value];
    while (pending.length) {
      const item = pending.pop();
      if (typeof item === 'string' && item.includes(credential)) throw new BridgeFailure('tyloinfer/core-invalid-response', 'The core response contained protected credential material');
      if (record(item) || Array.isArray(item)) {
        for (const key of Object.keys(item)) {
          if (key.includes(credential)) throw new BridgeFailure('tyloinfer/core-invalid-response', 'The core response contained protected credential material');
          pending.push((item as Record<string, any>)[key]);
        }
      }
    }
  }
  return value;
}

function untilAborted<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const abort = () => reject(signal.reason);
    signal.addEventListener('abort', abort, { once: true });
    Promise.resolve(promise).then(value => {
      signal.removeEventListener('abort', abort);
      resolve(value);
    }, error => {
      signal.removeEventListener('abort', abort);
      reject(error);
    });
  });
}

export function createCoreBridge({ getProvider, resolveCredential, prepareProviderUpdate, fetchImpl = globalThis.fetch,
  timeoutMs = 5000, maintenanceTimeoutMs = 300000, maxResponseBytes }: BridgeOptions): RpcHandler {
  let changingConnection = false;
  return async (endpoint, payload, callerSignal, peer) => {
    const failure = (error: BridgeFailure): BridgeResult => ({ ok: false, error: { code: error.code, message: error.message, details: error.details } });
    if (peer?.principal?.kind !== 'owner') return failure(new BridgeFailure('tyloinfer/forbidden', 'Core access requires the owner'));
    let submitted = false;
    let connectionChange = false;
    let providerUpdate: ProviderUpdate | undefined;
    try {
      const call = parseCall(endpoint, payload);
      if (call.listenerChange) {
        if (changingConnection) throw new BridgeFailure('tyloinfer/connection-busy', 'A core connection change is already in progress');
        connectionChange = changingConnection = true;
      }
      const selected = getProvider();
      if (!selected?.baseURL) throw new BridgeFailure('tyloinfer/core-unavailable', 'TyloInfer provider is not configured');
      const base = new URL(selected.baseURL);
      if (!['http:', 'https:'].includes(base.protocol) || base.username || base.password || base.search || base.hash) throw new BridgeFailure('tyloinfer/core-incompatible', 'The core endpoint must be a credential-free HTTP URL');
      const prefix = base.pathname.replace(/\/v1\/?$/, '').replace(/\/$/, '');
      const signal = AbortSignal.any([callerSignal ?? new AbortController().signal, AbortSignal.timeout(call.maintenance ? maintenanceTimeoutMs : timeoutMs)]);
      signal.throwIfAborted();
      const headers: Record<string, string> = {};
      let credential = '';
      if (selected.apiKeyEnv) {
        const resolved = await untilAborted(resolveCredential(selected.apiKeyEnv), signal);
        if (typeof resolved?.value !== 'string' || !resolved.value) throw new BridgeFailure('tyloinfer/core-unavailable', 'The configured core credential is unavailable');
        credential = resolved.value;
        headers.Authorization = 'Bearer ' + credential;
      }
      const request = async (path: string, method = 'GET', body?: string | null, query = '', readOnly = false) => {
        signal.throwIfAborted();
        const url = new URL(base); url.pathname = prefix + path; url.search = query; url.hash = '';
        const write = !['GET', 'HEAD'].includes(method) && !readOnly;
        if (write) submitted = true;
        const response = await untilAborted(fetchImpl(url, { method, headers: body == null ? headers : { ...headers, 'content-type': 'application/json' },
          ...(body == null ? {} : { body }), signal, redirect: 'error' }), signal);
        if (write && response.status >= 500) throw unknownOutcome();
        let value: any;
        try { value = await untilAborted(readJson(response, credential, maxResponseBytes ?? (call.resource === 'model_analysis' && response.ok ? MAX_ANALYSIS_RESPONSE_BYTES : MAX_RESPONSE_BYTES)), signal); }
        catch (error) { if (write && response.ok) throw unknownOutcome(); throw error; }
        if (!response.ok) throw new BridgeFailure('tyloinfer/core-rejected', 'The core rejected this request', {
          http_status: response.status, ...(record(value?.error) ? { core_error: value.error } : {}), retryable: false,
        });
        return { value, status: response.status };
      };
      const server = (await request('/api/server')).value;
      if (!record(server) || typeof server.id !== 'string' || !server.id || typeof server.version !== 'string' || !record(server.listener) || typeof server.authentication !== 'boolean') throw new BridgeFailure('tyloinfer/core-incompatible', 'The endpoint did not identify a TyloInfer server');
      if (call.kind === 'connection-info') {
        if (credential && base.toString().includes(credential)) throw new BridgeFailure('tyloinfer/core-incompatible', 'Core address cannot expose credential material');
        const openai = new URL(base); openai.pathname = prefix + '/v1';
        const anthropic = new URL(base); anthropic.pathname = prefix + '/v1/messages';
        return { ok: true, value: { serverId: server.id, baseUrl: base.toString(), openaiUrl: openai.toString(), anthropicUrl: anthropic.toString() } };
      }
      if (call.listenerChange) {
        const currentPort = Number(base.port || (base.protocol === 'https:' ? 443 : 80));
        if (prefix || currentPort !== server.listener.port) throw new BridgeFailure('tyloinfer/unsupported', 'Changing the listener requires a direct core connection');
        if (!prepareProviderUpdate) throw new BridgeFailure('tyloinfer/unsupported', 'The Host cannot update its core endpoint');
        const next = new URL(base); next.port = String(call.listenerChange.port);
        if (!['0.0.0.0', '::'].includes(call.listenerChange.host)) next.hostname = call.listenerChange.host;
        providerUpdate = await prepareProviderUpdate(selected, { baseURL: next.toString() });
      }
      const response = call.resource === 'server' ? { value: server, status: 200 }
        : await request(call.path!, call.method ?? 'GET', call.body, call.query, call.kind === 'query');
      if (response.status !== (call.status ?? 200) || call.validResult && !call.validResult(response.value)) {
        if (submitted) throw unknownOutcome();
        throw new BridgeFailure('tyloinfer/core-invalid-response', 'The core returned invalid resource data');
      }
      if (providerUpdate) {
        try { await providerUpdate.commit(); }
        catch { throw new BridgeFailure('tyloinfer/provider-update-failed', 'The server changed its listener, but the Host could not save the new address', { port: call.listenerChange?.port, retryable: false }); }
      }
      return { ok: true, value: response.value };
    } catch (error) {
      if (providerUpdate && (!submitted || error instanceof BridgeFailure && error.code === 'tyloinfer/core-rejected')) {
        try { await providerUpdate.discard?.(); } catch { /* The prepared update remains private to the Host. */ }
      }
      if (error instanceof BridgeFailure) return failure(error);
      if (submitted) return failure(unknownOutcome());
      return failure(new BridgeFailure(callerSignal?.aborted ? 'tyloinfer/cancelled' : 'tyloinfer/core-unavailable', 'Core request did not complete'));
    } finally { if (connectionChange) changingConnection = false; }
  };
}
