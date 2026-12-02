import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveCoreRead } from '../../dist/dsh/lib/host/page-reads.js';
import { resolveModelAction } from '../../dist/dsh/lib/host/model-actions.js';
import { resolveMaintenanceCall } from '../../dist/dsh/lib/host/maintenance-routes.js';
import { resolvePageAction } from '../../dist/dsh/lib/host/page-actions.js';
test('each model capability resolves under the identified model', () => {
  for (const action of ['status', 'files', 'logs', 'capabilities', 'analysis', 'deletion']) assert.equal(resolveModelAction('models/' + action, { id: 'model' })?.path, '/api/models/model/' + action);
  assert.equal(resolveModelAction('models/configure', { id: 'model', options: { prefixCache: true } })?.path, '/api/models/model/configuration');
  for (const payload of [{ id: '../escape', options: {} }, { id: 'model', options: { instance_id: 'other' } }, { id: 'model', options: { contextSize: NaN } }, { id: 'model', options: {}, url: 'http://evil.invalid' }]) assert.equal(resolveModelAction('models/load', payload), null);
});
test('resource reads have a finite whitelist and bounded query parameters', () => {
  for (const resource of ['server', 'models', 'resources', 'aliases', 'profiles', 'nodes', 'keys', 'metrics', 'downloads', 'download_directory']) assert.ok(resolveCoreRead({ resource }));
  for (const resource of ['jobs', 'instances', 'job_kinds', '__proto__', '/api/models']) assert.equal(resolveCoreRead({ resource }), null);
  assert.equal(resolveCoreRead({ resource: 'metrics', params: { limit: 1001 } }), null);
});
test('cache writes target one model and require explicit confirmation', () => {
  assert.equal(resolveMaintenanceCall('models/cache', { id: 'model', action: 'clear', confirmed: true })?.path, '/api/models/model/cache');
  assert.equal(resolveMaintenanceCall('models/cache', { id: 'model', action: 'clear' }), null);
  assert.equal(resolveMaintenanceCall('cache/clear', { instance_id: 'model', confirmed: true }), null);
});
test('aliases nodes and profiles use bounded specific routes', () => {
  assert.equal(resolvePageAction('aliases/set', { alias: 'fast', model: 'model' })?.path, '/api/aliases/fast');
  assert.equal(resolvePageAction('profiles/save', { name: 'profile', modelId: 'model', options: {} })?.status, 201);
  assert.equal(resolvePageAction('nodes/save', { id: 'node', name: 'node', url: 'http://remote.invalid/v1', enabled: true, models: { model: 'remote-model' } })?.path, '/api/nodes/node');
  assert.equal(resolvePageAction('nodes/save', { id: 'node', name: 'node', url: 'http://secret@remote.invalid', enabled: true }), null);
  assert.equal(resolvePageAction('nodes/delete', { id: 'node' }), null);
});


test('global configuration and memory plans validate the new settings directly', () => {
  const config = resolveModelAction('models/configuration-set', { defaults: { kvQuantizationBits: 2.5, automaticContext: true, kvAllocation: 'preallocated' }, maxModels: 2 });
  assert.equal(config?.path, '/api/models/configuration');
  assert.equal(resolveModelAction('models/configuration-set', { defaults: { context_size: 2048 } }), null);
  const plan = resolveModelAction('models/load-plan', { id: 'model', options: { reservePercent: 10 } }); assert.equal(plan?.kind, 'query'); assert.equal(plan?.path, '/api/models/model/load-plan');
});
test('disk cache paths are fixed and purge requires explicit model scope', () => {
  const listing = resolveMaintenanceCall('models/cache-entries', { id: 'model', filters: { query: 'needle', text: 'saved', chain: 'complete', sort: 'length' } });
  assert.equal(listing?.path, '/api/models/model/cache/entries'); assert.equal(new URLSearchParams(listing?.query).get('query'), 'needle');
  const text = resolveMaintenanceCall('models/cache-text', { id: 'model', namespace: 'a'.repeat(64), entry: 'b'.repeat(64), offset: 1024 });
  assert.equal(text?.path, '/api/models/model/cache/text'); assert.equal(new URLSearchParams(text?.query).get('offset'), '1024');
  assert.equal(resolveMaintenanceCall('models/cache-purge', { namespace: 'a'.repeat(64), confirmed: true }), null);
  assert.equal(resolveMaintenanceCall('models/cache-purge', { id: 'model', confirmed: true })?.path, '/api/models/model/cache/entries');
});
