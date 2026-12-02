import assert from 'node:assert/strict';
import test from 'node:test';
import { createCoreBridge } from '../../dist/dsh/lib/host/core-bridge.js';
const owner = { principal: { kind: 'owner' } };
const server = { id: 'test-server', version: '0.1.0', listener: { host: '127.0.0.1', port: 8000 }, authentication: false };
const model = { id: 'model-id', name: 'Model', source: 'local', state: 'loaded', bytes: 10, activeRequests: 0, settings: {} };
function harness(route: (url: URL, init: RequestInit) => Promise<Response> | Response, options: any = {}) {
  const calls: Array<{ path: string; init: RequestInit }> = [];
  const bridge = createCoreBridge({ getProvider: () => ({ baseURL: 'http://core.invalid:8000/v1', ...options.provider }), resolveCredential: async () => ({ value: 'host-secret' }),
    fetchImpl: (async (url: URL, init: RequestInit) => { calls.push({ path: url.pathname, init }); return url.pathname === '/api/server' ? Response.json(options.server ?? server) : route(url, init); }) as typeof fetch,
    ...Object.fromEntries(Object.entries(options).filter(([key]) => !['provider', 'server'].includes(key))),
  });
  return { calls, call: (endpoint: string, payload: any = {}, signal?: AbortSignal, peer: any = owner) => bridge(endpoint, payload, signal, peer) };
}
test('model load waits for the final model and never discovers or polls generic work', async () => {
  const scope = harness((_url, init) => { assert.deepEqual(JSON.parse(String(init.body)), { contextSize: 4096 }); return Response.json(model); });
  const result = await scope.call('models/load', { id: model.id, options: { contextSize: 4096 } });
  assert.deepEqual(result, { ok: true, value: model }); assert.deepEqual(scope.calls.map(call => call.path), ['/api/server', '/api/models/model-id/load']);
});
test('only the owner can access the bridge', async () => {
  const scope = harness(() => { throw new Error(); });
  const result = await scope.call('core/read', { resource: 'models' }, undefined, { principal: { kind: 'agent' } });
  assert.equal(result.ok, false); if (!result.ok) assert.equal(result.error.code, 'tyloinfer/forbidden'); assert.equal(scope.calls.length, 0);
});
test('legacy routes and arbitrary URLs fail before any network request', async () => {
  const scope = harness(() => { throw new Error(); });
  for (const [endpoint, payload] of [['operations/get', { operation_id: 'id' }], ['jobs/get', { job_id: 'id' }], ['instances/configure', {}], ['core/read', { resource: 'http://evil.invalid' }], ['models/load', { request: { model: 'id' } }], ['downloads/create', { provider: 'huggingface', request: {} }]]) {
    const result = await scope.call(endpoint as string, payload); assert.equal(result.ok, false);
  }
  assert.equal(scope.calls.length, 0);
});
test('credentials stay in the host header and redirects are disabled', async () => {
  const scope = harness((_url, init) => { assert.equal((init.headers as any).Authorization, 'Bearer host-secret'); assert.equal(init.redirect, 'error'); return Response.json({ models: [] }); }, { provider: { apiKeyEnv: 'CORE_KEY' } });
  assert.deepEqual(await scope.call('core/read', { resource: 'models' }), { ok: true, value: { models: [] } });
});
test('credential material in response keys or values is never returned', async () => {
  for (const leaked of [{ models: [], value: 'host-secret' }, { models: [], 'prefix-host-secret': true }]) {
    const scope = harness(() => Response.json(leaked), { provider: { apiKeyEnv: 'CORE_KEY' } }); const result = await scope.call('core/read', { resource: 'models' });
    assert.equal(result.ok, false); assert.doesNotMatch(JSON.stringify(result), /host-secret/);
  }
});
test('unavailable credentials prevent network access', async () => {
  const scope = harness(() => { throw new Error(); }, { provider: { apiKeyEnv: 'CORE_KEY' }, resolveCredential: async () => undefined });
  assert.equal((await scope.call('core/read', { resource: 'models' })).ok, false); assert.equal(scope.calls.length, 0);
});
test('writes interrupted after dispatch report uncertainty and are never retried', async () => {
  for (const route of [() => { throw new Error('closed'); }, () => new Response('bad json'), () => Response.json({}, { status: 503 }), () => Response.json({ status: 'accepted' }, { status: 202 })]) {
    const scope = harness(route); const result = await scope.call('models/load', { id: model.id, options: {} });
    assert.equal(result.ok, false); if (!result.ok) { assert.equal(result.error.code, 'tyloinfer/outcome-unknown'); assert.equal(result.error.details.retryable, false); } assert.equal(scope.calls.length, 2);
  }
});
test('a definite write rejection remains a rejection', async () => {
  const scope = harness(() => Response.json({ error: { code: 'model_busy', message: 'Busy' } }, { status: 409 }));
  const result = await scope.call('models/unload', { id: model.id }); assert.equal(result.ok, false); if (!result.ok) assert.equal(result.error.code, 'tyloinfer/core-rejected');
});
test('read-only POST probes can fail without producing write uncertainty', async () => {
  const scope = harness(() => { throw new Error(); }); const result = await scope.call('hub/probe-sources', { provider: 'huggingface', repository: 'owner/model' });
  assert.equal(result.ok, false); if (!result.ok) assert.equal(result.error.code, 'tyloinfer/core-unavailable');
});
test('pre-aborted calls do not dispatch requests', async () => {
  const scope = harness(() => { throw new Error(); }); const controller = new AbortController(); controller.abort();
  assert.equal((await scope.call('models/load', { id: model.id, options: {} }, controller.signal)).ok, false); assert.equal(scope.calls.length, 0);
});
test('a timeout after dispatch preserves write uncertainty', async () => {
  const scope = harness(() => new Promise(() => {}), { maintenanceTimeoutMs: 10 }); const keepAlive = setTimeout(() => {}, 200);
  try { const result = await scope.call('models/load', { id: model.id, options: {} }); assert.equal(result.ok, false); if (!result.ok) assert.equal(result.error.code, 'tyloinfer/outcome-unknown'); } finally { clearTimeout(keepAlive); }
});
test('response size limits and malformed model shapes fail closed', async () => {
  const scope = harness(() => Response.json({ models: [], payload: 'x'.repeat(2000) }), { maxResponseBytes: 512 });
  assert.equal((await scope.call('core/read', { resource: 'models' })).ok, false);
  const invalid = harness(() => Response.json({ models: [{ id: 'bad' }] })); assert.equal((await invalid.call('core/read', { resource: 'models' })).ok, false);
});
test('connection metadata has one server and protocol endpoints on the same listener', async () => {
  const scope = harness(() => { throw new Error(); });
  assert.deepEqual(await scope.call('connection/info'), { ok: true, value: { serverId: server.id, baseUrl: 'http://core.invalid:8000/v1', openaiUrl: 'http://core.invalid:8000/v1', anthropicUrl: 'http://core.invalid:8000/v1/messages' } });
});
test('listener changes prepare and commit host routing only after server confirmation', async () => {
  const events: string[] = [];
  const scope = harness((_url, init) => { events.push('write'); return Response.json(JSON.parse(String(init.body))); }, { prepareProviderUpdate: async (_provider: any, update: any) => { assert.equal(update.baseURL, 'http://127.0.0.1:9000/v1'); events.push('prepare'); return { commit: async () => { events.push('commit'); } }; } });
  assert.equal((await scope.call('server/listener', { host: '127.0.0.1', port: 9000, confirmed: true })).ok, true); assert.deepEqual(events, ['prepare', 'write', 'commit']);
});
test('listener writes through an unrelated proxy port are rejected', async () => {
  const scope = harness(() => { throw new Error(); }, { provider: { baseURL: 'https://proxy.invalid/v1' } }); const result = await scope.call('server/listener', { host: '127.0.0.1', port: 9000, confirmed: true }); assert.equal(result.ok, false); assert.equal(scope.calls.length, 1);
});
