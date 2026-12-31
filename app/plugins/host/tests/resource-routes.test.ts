import assert from 'node:assert/strict';
import test from 'node:test';
import { isRpcMethod, resolveRpc } from '../../../shared/contracts/rpc/schema.ts';
const resolve = (method: string, payload: unknown) =>
  isRpcMethod(method) ? resolveRpc(method, payload) : null;

await test('model requests require one model and supported settings', () => {
  for (const action of ['status', 'files', 'logs', 'capabilities', 'analysis', 'deletion'])
    assert.equal(resolve('models/' + action, { id: 'model' })?.kind, 'read');
  assert.equal(
    resolve('models/configure', { id: 'model', options: { prefixCache: true } })?.kind,
    'write',
  );
  for (const payload of [
    { id: '../escape', options: {} },
    { id: 'model', options: { instance_id: 'other' } },
    { id: 'model', options: { contextSize: NaN } },
    { id: 'model', options: {}, url: 'http://evil.invalid' },
  ])
    assert.equal(resolve('models/load', payload), null);
});
await test('load and preview share native chunk and companion limits', () => {
  for (const action of ['load', 'load-plan']) {
    const request = (options: object) => resolve('models/' + action, { id: 'model', options });
    assert.ok(
      request({ prefillChunkSize: 8192, companionPaths: Array(64).fill('/models/head.gguf') }),
    );
    for (const options of [
      { prefillChunkSize: 0 },
      { prefillChunkSize: 8193 },
      { companionPaths: ['relative'] },
      { companionPaths: Array(65).fill('/models/head.gguf') },
    ])
      assert.equal(request(options), null);
  }
});
await test('resource reads reject server controls and bound query parameters', () => {
  for (const resource of [
    'engine',
    'models',
    'resources',
    'aliases',
    'profiles',
    'nodes',
    'metrics',
    'downloads',
    'download_directory',
  ])
    assert.ok(resolve('core/read', { resource }));
  for (const resource of ['server', 'keys', 'jobs', 'instances', '__proto__', '/api/models'])
    assert.equal(resolve('core/read', { resource }), null);
  for (const endpoint of ['server/listener', 'keys/revoke', 'connection/info'])
    assert.equal(resolve(endpoint, {}), null);
  assert.equal(resolve('core/read', { resource: 'metrics', params: { limit: 1001 } }), null);
});
await test('cache writes require a model and explicit confirmation', () => {
  assert.equal(
    resolve('models/cache', { id: 'model', action: 'clear', confirmed: true })?.kind,
    'write',
  );
  assert.equal(resolve('models/cache', { id: 'model', action: 'clear' }), null);
  assert.equal(resolve('cache/clear', { instance_id: 'model', confirmed: true }), null);
  assert.equal(resolve('models/cache-purge', { namespace: 'a'.repeat(64), confirmed: true }), null);
  assert.equal(resolve('models/cache-purge', { id: 'model', confirmed: true })?.kind, 'write');
  assert.equal(resolve('models/cache-entries', { id: 'model', filters: { limit: 1001 } }), null);
  assert.equal(
    resolve('models/cache-text', {
      id: 'model',
      namespace: 'a',
      entry: 'b',
      offset: -1,
    }),
    null,
  );
});
await test('aliases nodes and profiles validate identity and results', () => {
  const alias = resolve('aliases/set', { alias: 'fast', model: 'model' })!;
  assert.equal(alias.validResult({ alias: 'fast', model: 'other' }), false);
  assert.equal(alias.validResult({ alias: 'fast', model: 'model' }), true);
  assert.equal(
    resolve('profiles/save', { name: 'profile', modelId: 'model', options: {} })?.kind,
    'write',
  );
  assert.equal(
    resolve('nodes/save', {
      id: 'node',
      name: 'node',
      url: 'http://remote.invalid/v1',
      enabled: true,
    })?.kind,
    'write',
  );
  assert.equal(
    resolve('nodes/save', {
      id: 'node',
      name: 'node',
      url: 'http://secret@remote.invalid',
      enabled: true,
    }),
    null,
  );
  assert.equal(resolve('nodes/delete', { id: 'node' }), null);
});
await test('global configuration and memory plans validate settings directly', () => {
  assert.equal(
    resolve('models/load', {
      id: 'model',
      options: {
        draftEnabled: true,
        streamLayerWeights: true,
        jevModelId: 'paired',
        jevPriority: 'primary',
      },
    })?.kind,
    'write',
  );
  const config = resolve('models/configuration-set', {
    defaults: { kvQuantizationBits: 2.5, automaticContext: true, kvAllocation: 'preallocated' },
    maxModels: 2,
  });
  assert.equal(config?.kind, 'write');
  assert.equal(resolve('models/configuration-set', { defaults: { context_size: 2048 } }), null);
  const plan = resolve('models/load-plan', {
    id: 'model',
    options: { reservePercent: 10 },
  });
  assert.equal(plan?.kind, 'query');
  assert.equal(plan?.maintenance, true);
});
