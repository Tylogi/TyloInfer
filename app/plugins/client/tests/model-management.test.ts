import assert from 'node:assert/strict';
import test from 'node:test';
import { createModelManager } from '../model-manager.ts';
import { createModelApi } from '../model-api.ts';
import type { RpcConnection } from '../types.ts';
const model = {
  id: 'model',
  name: 'Model',
  source: 'local',
  state: 'unloaded',
  bytes: 100,
  activeRequests: 0,
  settings: {},
};
const loaded = { ...model, state: 'loaded' };
test('model loading returns its final descriptor without polling another resource', async (t) => {
  const record = t.mock.fn();
  const ready = Promise.withResolvers<void>();
  const manager = createModelManager({
    rpc: {
      call: async (_channel, endpoint, payload) => {
        record(endpoint, payload);
        if (endpoint === 'core/read') return { ok: true, value: { models: [model] } };
        await ready.promise;
        return { ok: true, value: loaded };
      },
    },
  });
  t.after(() => {
    manager.dispose();
  });
  await manager.refresh();
  const pending = manager.load('model', { contextSize: 4096 });
  assert.equal(manager.getSnapshot().pending, 'model');
  assert.equal(manager.getSnapshot().models[0]?.state, 'unloaded');
  ready.resolve();
  assert.deepEqual(await pending, loaded);
  assert.equal(manager.getSnapshot().pending, null);
  assert.equal(manager.getSnapshot().models[0]?.state, 'loaded');
  assert.deepEqual(
    record.mock.calls.map((call) => call.arguments),
    [
      ['core/read', { resource: 'models' }],
      ['models/load', { id: 'model', options: { contextSize: 4096 } }],
    ],
  );
});

test('simultaneous writes and unknown model identities do not dispatch', async (t) => {
  const ready = Promise.withResolvers<void>();
  let writes = 0;
  const manager = createModelManager({
    rpc: {
      call: async (_channel, endpoint) => {
        if (endpoint === 'core/read') return { ok: true, value: { models: [model] } };
        writes++;
        await ready.promise;
        return { ok: true, value: loaded };
      },
    },
  });
  t.after(() => {
    manager.dispose();
  });
  await manager.refresh();
  assert.equal(await manager.load('missing'), null);
  const pending = manager.load('model');
  assert.equal(await manager.load('model'), null);
  ready.resolve();
  await pending;
  assert.equal(writes, 1);
});

test('unknown write outcomes require successful refresh and explicit review before another write', async () => {
  let writes = 0;
  const saved = new Map<string, string>();
  const storage = {
    getItem: (key: string) => saved.get(key) ?? null,
    setItem: saved.set.bind(saved),
    removeItem: saved.delete.bind(saved),
  };
  const manager = createModelManager(
    {
      rpc: {
        call: async (_channel, endpoint) => {
          if (endpoint === 'core/read') return { ok: true, value: { models: [model] } };
          writes++;
          throw new Error('Disconnected');
        },
      },
    },
    storage,
  );
  try {
    await manager.refresh();
    await manager.load('model');
    assert.equal(manager.getSnapshot().uncertainty?.reviewed, false);
    manager.acknowledge();
    assert.ok(manager.getSnapshot().uncertainty);
    await manager.load('model');
    assert.equal(writes, 1);
    await manager.refresh();
    assert.equal(manager.getSnapshot().uncertainty?.reviewed, true);
    await manager.load('model');
    assert.equal(writes, 1);
    manager.acknowledge();
    assert.equal(manager.getSnapshot().uncertainty, null);
    assert.equal(saved.size, 0);
  } finally {
    manager.dispose();
  }
});
test('an interrupted write review survives reopening the plugin', async () => {
  const manager = createModelManager(
    { rpc: { call: async () => ({ ok: true, value: { models: [model] } }) } },
    { getItem: () => 'true' },
  );
  try {
    assert.equal(manager.getSnapshot().uncertainty?.reviewed, false);
    assert.equal(await manager.load('model'), null);
  } finally {
    manager.dispose();
  }
});
test('invalid write replies and mismatched identities are uncertain, not successful', async () => {
  for (const value of [
    { operation_id: 'old', status: 'accepted' },
    { ...loaded, id: 'other' },
  ]) {
    const api = createModelApi({ rpc: { call: async () => ({ ok: true, value }) } });
    await assert.rejects(api.load('model'), { code: 'tyloinfer/outcome-unknown' });
  }
});
await test('malformed RPC replies reject reads and leave write outcomes uncertain', async (t) => {
  for (const reply of [null, { ok: 'yes', value: loaded }]) {
    const rpc: RpcConnection['rpc'] = { call: () => Promise.resolve({ ok: true, value: model }) };
    const api = createModelApi({ rpc });
    t.mock.method(rpc, 'call', () => Promise.resolve(reply));
    await assert.rejects(api.get('model'), { code: 'tyloinfer/core-invalid-response' });
    await assert.rejects(api.load('model'), { code: 'tyloinfer/outcome-unknown' });
  }
});
test('model unload and configuration use the same model identity', async (t) => {
  const record = t.mock.fn();
  const api = createModelApi({
    rpc: {
      call: async (_channel, endpoint, payload) => {
        record(endpoint, payload);
        return { ok: true, value: model };
      },
    },
  });
  await api.unload('model', true);
  await api.configure('model', { pinned: true });
  assert.deepEqual(
    record.mock.calls.map((call) => call.arguments),
    [
      ['models/unload', { id: 'model', force: true }],
      ['models/configure', { id: 'model', options: { pinned: true } }],
    ],
  );
});
