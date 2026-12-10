import test from 'node:test';
import assert from 'node:assert/strict';
import { describeCoreRuntime, loadedRuntimeModels } from '../src/core-runtime.js';

test('reads inventory through the native Connection with the caller signal', async () => {
  const controller = new AbortController();
  const calls = [];
  const connection = { rpc: { call: async (...args) => { calls.push(args); return { ok: true, value: { data: args[2].resource === 'models' ? [{ id: 'example' }] : [] } }; } } };
  assert.deepEqual(await describeCoreRuntime(connection, controller.signal), { models: [{ id: 'example' }], loadedModels: [], instances: [] });
  assert.deepEqual(calls.map(call => call.slice(0, 3)), [['/tyloinfer', 'core/read', { resource: 'models', params: { include_components: true } }], ['/tyloinfer', 'core/read', { resource: 'instances' }]]);
  assert.ok(calls.every(call => call[3] === controller.signal));
});
test('uses runtime identities for management instead of model selector names', async () => {
  const instance = { id: '22222222-2222-4222-8222-222222222222', model: 'Example', state: 'ready', artifact_id: 'artifact' };
  const calls = [];
  const connection = { rpc: { call: async (_channel, _method, { resource }) => {
    calls.push(resource);
    return { ok: true, value: { data: resource === 'instances' ? [instance] : resource === 'loaded_models' ? [{ id: 'Example' }] : [] } };
  } } };
  const inventory = await describeCoreRuntime(connection);
  assert.deepEqual(inventory.loadedModels, [{ ...instance, instance_id: instance.id }]);
  assert.deepEqual(calls, ['models', 'instances']);
});
test('only exposes active instances as loaded models', () => {
  const states = ['loading', 'ready', 'busy', 'unloading', 'unloaded', 'failed'];
  assert.deepEqual(loadedRuntimeModels(states.map(state => ({ id: state, model: 'Example', state }))).map(item => item.state), ['ready', 'busy', 'unloading']);
});
test('rejects missing runtime identities before showing management controls', async () => {
  for (const instance of [null, { id: 'Example' }, { model: 'Example' }]) {
    await assert.rejects(describeCoreRuntime({ rpc: { call: async (_channel, _method, { resource }) => ({ ok: true, value: { data: resource === 'instances' ? [instance] : [] } }) } }), /Invalid runtime instance identity/);
  }
});
test('does not fabricate empty inventories after a core rejection', async () => {
  await assert.rejects(describeCoreRuntime({ rpc: { call: async () => ({ ok: false, error: { code: 'tyloinfer/core-unavailable', message: 'Core unavailable' } }) } }), /Core unavailable/);
});
test('rejects malformed successful inventory payloads', async () => {
  for (const data of [null, {}, 'invalid']) await assert.rejects(describeCoreRuntime({ rpc: { call: async () => ({ ok: true, value: { data } }) } }), /Invalid inference inventory/);
});
test('preserves native request cancellation instead of returning a successful empty list', async () => {
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(describeCoreRuntime({ rpc: { call: async (_prefix, _method, _payload, signal) => { signal.throwIfAborted(); } } }, controller.signal), { name: 'AbortError' });
});
