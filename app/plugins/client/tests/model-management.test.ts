import assert from 'node:assert/strict';
import test from 'node:test';
import { createModelManager } from '../model-manager.ts';
import { createModelApi } from '../model-api.ts';
const model = { id: 'model', name: 'Model', source: 'local', state: 'unloaded', bytes: 100, activeRequests: 0, settings: {} };
const loaded = { ...model, state: 'loaded' };
test('model loading returns its final descriptor without polling another resource', async () => {
  const calls: any[] = []; let finish: (value: any) => void = () => {};
  const manager = createModelManager({ rpc: { call: async (_channel, endpoint, payload) => { calls.push({ endpoint, payload }); return endpoint === 'core/read' ? { ok: true, value: { models: [model] } } : await new Promise(resolve => { finish = resolve; }); } } });
  try { await manager.refresh(); const pending = manager.load('model', { contextSize: 4096 }); assert.equal(manager.getSnapshot().pending, 'model'); assert.equal(manager.getSnapshot().models[0]!.state, 'unloaded'); finish({ ok: true, value: loaded }); assert.deepEqual(await pending, loaded); assert.equal(manager.getSnapshot().pending, null); assert.equal(manager.getSnapshot().models[0]!.state, 'loaded'); assert.deepEqual(calls.map(call => call.endpoint), ['core/read', 'models/load']); assert.deepEqual(calls[1]!.payload, { id: 'model', options: { contextSize: 4096 } }); } finally { manager.dispose(); }
});
test('simultaneous writes and unknown model identities do not dispatch', async () => {
  let writes = 0; let finish: (value: any) => void = () => {};
  const manager = createModelManager({ rpc: { call: async (_channel, endpoint) => endpoint === 'core/read' ? { ok: true, value: { models: [model] } } : (++writes, new Promise(resolve => { finish = resolve; })) } });
  try { await manager.refresh(); assert.equal(await manager.load('missing'), null); const pending = manager.load('model'); assert.equal(await manager.load('model'), null); finish({ ok: true, value: loaded }); await pending; assert.equal(writes, 1); } finally { manager.dispose(); }
});
test('unknown write outcomes require successful refresh and explicit review before another write', async () => {
  let writes = 0; const saved = new Map<string, string>();
  const connection = { rpc: { call: async (_channel: string, endpoint: string) => { if (endpoint === 'core/read') return { ok: true, value: { models: [model] } }; writes++; throw new Error('Disconnected'); } } };
  const storage = { getItem: (key: string) => saved.get(key) ?? null, setItem: (key: string, value: string) => { saved.set(key, value); }, removeItem: (key: string) => { saved.delete(key); } };
  const manager = createModelManager(connection, storage);
  try { await manager.refresh(); await manager.load('model'); assert.equal(manager.getSnapshot().uncertainty?.reviewed, false); manager.acknowledge(); assert.ok(manager.getSnapshot().uncertainty); await manager.load('model'); assert.equal(writes, 1); await manager.refresh(); assert.equal(manager.getSnapshot().uncertainty?.reviewed, true); await manager.load('model'); assert.equal(writes, 1); manager.acknowledge(); assert.equal(manager.getSnapshot().uncertainty, null); assert.equal(saved.size, 0); } finally { manager.dispose(); }
});
test('an interrupted write review survives reopening the plugin', async () => {
  const manager = createModelManager({ rpc: { call: async () => ({ ok: true, value: { models: [model] } }) } }, { getItem: () => 'true' });
  try { assert.equal(manager.getSnapshot().uncertainty?.reviewed, false); assert.equal(await manager.load('model'), null); } finally { manager.dispose(); }
});
test('invalid write replies and mismatched identities are uncertain, not successful', async () => {
  for (const value of [{ operation_id: 'old', status: 'accepted' }, { ...loaded, id: 'other' }]) { const api = createModelApi({ rpc: { call: async () => ({ ok: true, value }) } }); await assert.rejects(api.load('model'), { code: 'tyloinfer/outcome-unknown' }); }
});
test('model unload and configuration use the same model identity', async () => {
  const calls: any[] = []; const api = createModelApi({ rpc: { call: async (_channel, endpoint, payload) => { calls.push({ endpoint, payload }); return { ok: true, value: model }; } } });
  await api.unload('model', true); await api.configure('model', { pinned: true });
  assert.deepEqual(calls, [{ endpoint: 'models/unload', payload: { id: 'model', force: true } }, { endpoint: 'models/configure', payload: { id: 'model', options: { pinned: true } } }]);
});
