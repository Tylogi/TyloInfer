import assert from 'node:assert/strict';
import test from 'node:test';
import { createPageApi, pageResources } from '../page-api.ts';
test('all pages read concrete resources and errors stay attached to the failing resource', async () => {
  const calls: any[] = []; const api = createPageApi({ rpc: { call: async (_channel, endpoint, payload) => { calls.push({ endpoint, payload }); if (payload.resource === 'policy') return { ok: false, error: { code: 'denied', message: 'Denied' } }; return { ok: true, value: {} }; } } });
  const result = await api.page('service'); assert.ok(result.policy.error); assert.ok(result.aliases.value);
  assert.ok(calls.some(call => call.endpoint === 'studio/read' && call.payload.resource === 'policy'));
  calls.length = 0;
  await api.page('models'); await api.page('overview'); await api.page('analysis');
  assert.ok(calls.every(call => call.endpoint === 'studio/read'));
  for (const resource of ['catalog', 'instances', 'status']) assert.ok(calls.some(call => call.payload.resource === resource));
});
test('download actions preserve their dedicated resource identity and delete acknowledgment', async () => {
  const calls: any[] = []; const api = createPageApi({ rpc: { call: async (_channel, endpoint, payload) => { calls.push({ endpoint, payload }); return { ok: true, value: endpoint === 'downloads/delete' ? { deleted: payload.id } : { id: payload.id ?? 'download' } }; } } });
  const input = { provider: 'huggingface', repository: 'owner/model', directory: 'model', files: ['model.gguf'] }; await api.download(input); await api.downloadCancel('download'); await api.downloadRetry('download'); assert.deepEqual(await api.downloadDelete('download'), { deleted: 'download' });
  assert.deepEqual(calls[0], { endpoint: 'downloads/create', payload: input }); assert.deepEqual(calls[1], { endpoint: 'downloads/cancel', payload: { id: 'download' } }); assert.deepEqual(calls[2], { endpoint: 'downloads/retry', payload: { id: 'download', confirmed: true } });
});
test('transport failure does not retry writes', async () => {
  let calls = 0; const api = createPageApi({ rpc: { call: async () => { calls++; throw new Error(); } } }); await assert.rejects(api.register('/models/model.gguf'), { code: 'tyloinfer/outcome-unknown' }); assert.equal(calls, 1);
});
