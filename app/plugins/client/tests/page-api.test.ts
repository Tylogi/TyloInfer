import { model, pageValue } from './page-fixtures';
import { assert, expect, it, vi } from 'vitest';
import { isRecord as object } from '../../../shared/contracts/api/protocol.ts';
import { createPageApi, PAGE_REFRESH_MS } from '../page-api.ts';

it('navigation shares fresh resources by model and keeps failed reads retryable', async () => {
  const calls: string[] = [];
  const api = createPageApi({
    rpc: {
      call: (_channel, endpoint, payload) => {
        assert.ok(object(payload));
        const resource = payload.resource ?? endpoint;
        assert.ok(typeof resource === 'string');
        calls.push(resource);
        if (resource === 'policy')
          return Promise.resolve({
            ok: false,
            error: { code: 'denied', message: 'Denied', details: {} },
          } as const);
        return Promise.resolve({ ok: true, value: pageValue(resource, 0, payload.model) } as const);
      },
    },
  });
  const params = { status: { model: 'a' } };
  const overview = await api.page('overview', params);
  const cached = api.cachedPage('resources', params);
  assert.equal(cached.status?.value, overview.status?.value);
  assert.equal(cached.instances?.value, overview.instances?.value);
  assert.equal(cached.resources, undefined);
  await api.page('resources', params);
  const service = await api.page('service', params);
  assert.ok(service.policy?.error);
  assert.equal(service.service?.value, overview.service?.value);
  await api.page('service', params);
  assert.deepEqual(calls, ['status', 'instances', 'service/get', 'resources', 'policy', 'policy']);

  assert.equal(api.cachedPage('overview', { status: { model: 'b' } }).status, undefined);
  const models = await api.page('models');
  assert.equal(models.status?.value?.model, undefined);
  assert.equal(api.cachedPage('analysis').catalog?.value, models.catalog?.value);
  await api.page('analysis', { analysis: { model: 'a' } });
  assert.equal(api.cachedPage('analysis', { analysis: { model: 'b' } }).analysis, undefined);
  assert.deepEqual(calls.slice(6), ['catalog', 'status', 'analysis']);
});

it('expired data stays visible through revalidation, including a partial failure', async ({
  onTestFinished,
}) => {
  onTestFinished(() => {
    vi.useRealTimers();
  });
  vi.useFakeTimers({ toFake: ['Date'], now: 1000 });
  let revision = 1;
  const api = createPageApi({
    rpc: {
      call: (_channel, _endpoint, payload) => {
        assert.ok(object(payload));
        if (revision === 2 && payload.resource === 'status') throw new Error('Offline');
        return Promise.resolve({ ok: true, value: pageValue(payload.resource, revision) } as const);
      },
    },
  });
  await api.page('models');
  vi.setSystemTime(1000 + PAGE_REFRESH_MS);
  revision++;
  const pending = api.page('models');
  assert.equal(api.cachedPage('models').catalog?.value?.directory, '1');
  const result = await pending;
  assert.equal(result.catalog?.value?.directory, '2');
  assert.equal(result.status?.value?.active_requests, 1);
  assert.ok(result.status?.error);
  revision++;
  assert.equal((await api.page('models')).status?.value?.active_requests, 3);
});

it('late cancelled or invalidated reads cannot overwrite newer data', async () => {
  for (const cancel of [true, false]) {
    const slow = Promise.withResolvers<number>();
    let value: number | Promise<number> = slow.promise;
    const api = createPageApi({
      rpc: {
        call: async (_channel, _endpoint, payload) => {
          assert.ok(object(payload));
          return { ok: true, value: pageValue(payload.resource, await value) };
        },
      },
    });
    const controller = new AbortController();
    const first = api.page('models', {}, controller.signal);
    if (cancel) controller.abort();
    else api.invalidate();
    value = 2;
    await api.page('models');
    slow.resolve(1);
    await first;
    assert.equal(api.cachedPage('models').catalog?.value?.directory, '2');
    api.invalidate();
    assert.deepEqual(api.cachedPage('models'), {});
  }
});

it('download actions preserve their dedicated resource identity and delete acknowledgment', async () => {
  const downloadId = '8f164f16-1a21-4ea8-88ae-1dd6e2c324d2';
  const record = vi.fn((_endpoint: string, _payload: unknown) => undefined);
  const api = createPageApi({
    rpc: {
      call: (_channel, endpoint, payload) => {
        assert.ok(object(payload));
        record(endpoint, payload);
        return Promise.resolve({
          ok: true,
          value:
            endpoint === 'downloads/delete'
              ? { deleted: payload.id }
              : {
                  id: payload.id ?? downloadId,
                  status: 'queued',
                  directory: 'model',
                  files: [],
                  bytesDownloaded: 0,
                  bytesPerSecond: 0,
                  totalBytes: null,
                  error: null,
                  createdAt: 'now',
                  updatedAt: 'now',
                },
        } as const);
      },
    },
  });
  const input = {
    provider: 'huggingface' as const,
    repository: 'owner/model',
    directory: 'model',
    files: ['model.gguf'],
  };
  await api.download(input);
  await api.downloadCancel(downloadId);
  await api.downloadRetry(downloadId);
  assert.deepEqual(await api.downloadDelete(downloadId), { deleted: downloadId });
  assert.deepEqual(record.mock.calls, [
    ['downloads/create', input],
    ['downloads/cancel', { id: downloadId }],
    ['downloads/retry', { id: downloadId, confirmed: true }],
    ['downloads/delete', { id: downloadId, confirmed: true }],
  ]);
});
it('transport failure does not retry writes', async () => {
  let calls = 0;
  const api = createPageApi({
    rpc: {
      call: () => {
        calls++;
        return Promise.reject(new Error());
      },
    },
  });
  await expect(api.register('/models/model.gguf')).rejects.toMatchObject({
    code: 'tyloinfer/outcome-unknown',
  });
  assert.equal(calls, 1);
});

it('reviews every page, including cached resources, log history, service settings and optimizations', async () => {
  const reads = new Set<unknown>();
  let fail = false;
  const api = createPageApi({
    rpc: {
      call: (_channel, endpoint, payload) => {
        assert.ok(object(payload));
        const name = payload.resource ?? endpoint;
        reads.add(name);
        if (fail && name === 'policy') return Promise.reject(new Error('Offline'));
        return Promise.resolve({ ok: true, value: pageValue(name, 0, payload.model) } as const);
      },
    },
  });
  await api.page('service');
  reads.clear();
  const signal = new AbortController().signal;
  await api.review([model], model.id, signal);
  expect(reads).toEqual(
    new Set([
      'catalog',
      'analysis',
      'directory',
      'cache_profile',
      'status',
      'instances',
      'resources',
      'service/get',
      'policy',
      'download_directory',
      'downloads',
      'aliases',
      'nodes',
      'memory_policy',
      'hardware',
      'serving',
      'metrics',
      'models/logs',
      'models/cache-entries',
      'operations/list',
      'optimizations/list',
    ]),
  );
  fail = true;
  await expect(api.review([], '', signal)).rejects.toMatchObject({
    code: 'tyloinfer/core-unavailable',
  });
});
