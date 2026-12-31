import { describe, expect, it } from 'vitest';
import { CACHE_TEXT_LIMIT, isRpcMethod, resolveRpc, rpcSchema } from '../rpc/schema.ts';
import { incompleteWrite, OUTCOME_UNKNOWN } from '../rpc/outcomes.ts';

const model = {
  id: 'm',
  name: 'fixture',
  state: 'loaded',
  source: 'local',
  settings: {},
  bytes: 1,
  activeRequests: 0,
};

describe('DSH RPC contract', () => {
  it('rejects unknown names, extra keys and unsafe settings', () => {
    for (const name of ['__proto__', 'constructor', 'models/future'])
      expect(isRpcMethod(name)).toBe(false);
    const load = rpcSchema['models/load'];
    expect(load.input({ id: 'm', options: { contextSize: 4096 } })).toBe(true);
    for (const options of [
      { contextSize: NaN },
      { prefillChunkSize: 8193 },
      { deviceIds: ['a', 'a'] },
      { draftModelId: '../file' },
      { unknown: true },
    ])
      expect(load.input({ id: 'm', options })).toBe(false);
    expect(load.input({ id: 'm', options: {}, url: 'https://invalid.example' })).toBe(false);
    expect(load.input({ id: 'm' })).toBe(false);
    expect(load.input(null)).toBe(false);
  });
  it('checks paired model IDs against the model, including when saving a named profile', () => {
    const profile = { id: 'profile-1', modelId: 'm', name: 'Preset' };
    for (const key of ['draftModelId', 'mtpModelId', 'jevModelId']) {
      const options = { [key]: 'm' };
      for (const name of ['models/load', 'models/configure', 'models/load-plan'] as const) {
        expect(resolveRpc(name, { id: 'm', options })).toBeNull();
        expect(resolveRpc(name, { id: 'other', options })).not.toBeNull();
      }
      expect(resolveRpc('profiles/save', { ...profile, options })).toBeNull();
      expect(
        resolveRpc('profiles/save', { ...profile, options: { [key]: 'other' } }),
      ).not.toBeNull();
      expect(
        resolveRpc('models/get', { id: 'm' })?.validResult({ ...model, settings: options }),
      ).toBe(false);
    }
  });
  it('matches responses to the requested resource and identity', () => {
    const load = resolveRpc('models/load', { id: 'm', options: {} });
    expect(load?.kind).toBe('write');
    expect(load?.maintenance).toBe(true);
    expect(load?.validResult(model)).toBe(true);
    expect(load?.validResult({ ...model, id: 'other' })).toBe(false);
    const list = resolveRpc('core/read', { resource: 'models' });
    expect(list?.validResult({ models: [model] })).toBe(true);
    expect(list?.validResult({ models: [{ ...model, state: 'other' }] })).toBe(false);
    expect(list?.validResult({ jobs: [] })).toBe(false);
    expect(resolveRpc('core/read', { resource: 'constructor' })).toBeNull();
    expect(resolveRpc('core/read', { resource: 'aliases', params: { limit: 1 } })).toBeNull();
    expect(resolveRpc('studio/read', { resource: 'analysis' })).toBeNull();
    const analysis = resolveRpc('studio/read', { resource: 'analysis', model: 'm' });
    expect(analysis?.validResult({ model_id: 'm', tensors: [] })).toBe(true);
    expect(analysis?.validResult({ data: [] })).toBe(false);
  });
  it('keeps destructive operations explicit and bounds cache reads', () => {
    expect(resolveRpc('models/delete', { id: 'm', token: 'token' })).toBeNull();
    expect(
      resolveRpc('models/delete', { id: 'm', token: 'token', confirmed: true })?.validResult({
        deleted: 'other',
      }),
    ).toBe(false);
    expect(resolveRpc('service/authentication', { enabled: true, apiKey: 42 })).toBeNull();
    const query = { id: 'm', namespace: 'n', entry: 'k' };
    expect(resolveRpc('models/cache-text', { ...query, limit: CACHE_TEXT_LIMIT })?.kind).toBe(
      'read',
    );
    expect(resolveRpc('models/cache-text', { ...query, limit: CACHE_TEXT_LIMIT + 1 })).toBeNull();
    expect(incompleteWrite()).toMatchObject({
      code: OUTCOME_UNKNOWN,
      details: { mayHaveBeenApplied: true, retryable: false },
    });
  });
});

it('validates listener credentials, budgets, node identity and page-specific parameters', () => {
  for (const apiKey of ['', 'with space', 'a'.repeat(513)])
    expect(resolveRpc('service/authentication', { enabled: true, apiKey })).toBeNull();
  expect(resolveRpc('service/authentication', { enabled: false, apiKey: 'secret' })).toBeNull();
  expect(
    resolveRpc('service/authentication', { enabled: true, apiKey: 'secret' })?.validResult({
      enabled: false,
    }),
  ).toBe(false);
  for (const policy of [{ residentBytes: 0 }, { weightBytes: 0 }, { cacheDirectory: 'relative' }])
    expect(resolveRpc('policy/configure', policy)).toBeNull();
  const node = { name: 'Remote', id: 'a-1', url: 'http://localhost', enabled: true };
  for (const update of [{ name: '  ' }, { id: 'a b' }, { url: 'https://example.com?query' }])
    expect(resolveRpc('nodes/save', { ...node, ...update })).toBeNull();
  expect(resolveRpc('studio/read', { resource: 'hardware', model: 'm' })).toBeNull();
  for (const resource of ['directory', 'instances'])
    expect(resolveRpc('studio/read', { resource, model: 'm' })).not.toBeNull();
  expect(
    resolveRpc('studio/read', { resource: 'analysis', model: 'm' })?.validResult({
      model_id: 'n',
      tensors: [],
    }),
  ).toBe(false);
});

it('accepts branch names but rejects unsafe Hub revisions across reads and downloads', () => {
  const ref = { provider: 'huggingface', repository: 'owner/model' };
  expect(resolveRpc('hub/info', { ...ref, revision: 'release/v1.0' })).not.toBeNull();
  for (const revision of ['', 'a?b', 'a#b', 'v1..v2', '../main', 'a b', 'main\n', ' main']) {
    expect(resolveRpc('hub/info', { ...ref, revision })).toBeNull();
    expect(resolveRpc('downloads/create', { ...ref, revision, directory: 'local' })).toBeNull();
  }
});

it('rejects incomplete Hub and download records before the client uses them', () => {
  const ref = { provider: 'huggingface', repository: 'owner/model' };
  const summary = { ...ref, description: '', tags: [], downloads: 0, likes: 0 };
  const search = resolveRpc('hub/search', { provider: ref.provider, query: 'm' });
  expect(search?.validResult({ models: [ref], next: null })).toBe(false);
  expect(search?.validResult({ models: [summary], next: null })).toBe(true);
  const info = resolveRpc('hub/info', ref);
  expect(info?.validResult({ ...summary, revision: 'main', files: [{}] })).toBe(false);
  const id = '8f164f16-1a21-4ea8-88ae-1dd6e2c324d2';
  const read = resolveRpc('downloads/get', { id });
  const record = { id, status: 'queued', files: [], bytesDownloaded: 0, updatedAt: 'now' };
  expect(read?.validResult(record)).toBe(false);
  const full = {
    ...record,
    directory: 'm',
    createdAt: 'now',
    totalBytes: null,
    error: null,
    bytesPerSecond: 0,
  };
  expect(read?.validResult(full)).toBe(true);
  expect(read?.validResult({ ...full, files: [{ path: 'weights' }] })).toBe(false);
});
