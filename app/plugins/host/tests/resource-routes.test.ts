import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveCoreRead } from '#plugin-host/page-reads';
import { resolveModelAction } from '#plugin-host/model-actions';
import { resolveMaintenanceCall } from '#plugin-host/maintenance-routes';
import { resolvePageAction } from '#plugin-host/page-actions';

test('model requests require one model and supported settings', () => {
  for (const action of ['status', 'files', 'logs', 'capabilities', 'analysis', 'deletion'])
    assert.equal(resolveModelAction('models/' + action, { id: 'model' })?.kind, 'read');
  assert.equal(
    resolveModelAction('models/configure', { id: 'model', options: { prefixCache: true } })?.kind,
    'write',
  );
  for (const payload of [
    { id: '../escape', options: {} },
    { id: 'model', options: { instance_id: 'other' } },
    { id: 'model', options: { contextSize: NaN } },
    { id: 'model', options: {}, url: 'http://evil.invalid' },
  ])
    assert.equal(resolveModelAction('models/load', payload), null);
});
test('load and preview share native chunk and companion limits', () => {
  for (const action of ['load', 'load-plan']) {
    const request = (options: object) =>
      resolveModelAction('models/' + action, { id: 'model', options });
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
test('resource reads reject server controls and bound query parameters', () => {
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
    assert.ok(resolveCoreRead({ resource }));
  for (const resource of ['server', 'keys', 'jobs', 'instances', '__proto__', '/api/models'])
    assert.equal(resolveCoreRead({ resource }), null);
  for (const endpoint of ['server/listener', 'keys/revoke', 'connection/info'])
    assert.equal(resolvePageAction(endpoint, {}), null);
  assert.equal(resolveCoreRead({ resource: 'metrics', params: { limit: 1001 } }), null);
});
test('cache writes require a model and explicit confirmation', () => {
  assert.equal(
    resolveMaintenanceCall('models/cache', { id: 'model', action: 'clear', confirmed: true })?.kind,
    'write',
  );
  assert.equal(resolveMaintenanceCall('models/cache', { id: 'model', action: 'clear' }), null);
  assert.equal(
    resolveMaintenanceCall('cache/clear', { instance_id: 'model', confirmed: true }),
    null,
  );
  assert.equal(
    resolveMaintenanceCall('models/cache-purge', { namespace: 'a'.repeat(64), confirmed: true }),
    null,
  );
  assert.equal(
    resolveMaintenanceCall('models/cache-purge', { id: 'model', confirmed: true })?.kind,
    'write',
  );
  assert.equal(
    resolveMaintenanceCall('models/cache-entries', { id: 'model', filters: { limit: 1001 } }),
    null,
  );
  assert.equal(
    resolveMaintenanceCall('models/cache-text', {
      id: 'model',
      namespace: 'a',
      entry: 'b',
      offset: -1,
    }),
    null,
  );
});
test('aliases nodes and profiles validate identity and results', () => {
  const alias = resolvePageAction('aliases/set', { alias: 'fast', model: 'model' })!;
  assert.equal(alias.validResult({ alias: 'fast', model: 'other' }), false);
  assert.equal(alias.validResult({ alias: 'fast', model: 'model' }), true);
  assert.equal(
    resolvePageAction('profiles/save', { name: 'profile', modelId: 'model', options: {} })?.kind,
    'write',
  );
  assert.equal(
    resolvePageAction('nodes/save', {
      id: 'node',
      name: 'node',
      url: 'http://remote.invalid/v1',
      enabled: true,
    })?.kind,
    'write',
  );
  assert.equal(
    resolvePageAction('nodes/save', {
      id: 'node',
      name: 'node',
      url: 'http://secret@remote.invalid',
      enabled: true,
    }),
    null,
  );
  assert.equal(resolvePageAction('nodes/delete', { id: 'node' }), null);
});
test('global configuration and memory plans validate settings directly', () => {
  assert.equal(
    resolveModelAction('models/load', {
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
  const config = resolveModelAction('models/configuration-set', {
    defaults: { kvQuantizationBits: 2.5, automaticContext: true, kvAllocation: 'preallocated' },
    maxModels: 2,
  });
  assert.equal(config?.kind, 'write');
  assert.equal(
    resolveModelAction('models/configuration-set', { defaults: { context_size: 2048 } }),
    null,
  );
  const plan = resolveModelAction('models/load-plan', {
    id: 'model',
    options: { reservePercent: 10 },
  });
  assert.equal(plan?.kind, 'query');
  assert.equal(plan?.maintenance, true);
});
