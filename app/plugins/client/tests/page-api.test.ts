import assert from 'node:assert/strict';
import test from 'node:test';
import { object } from '../../host/validation.ts';
import { createPageApi, PAGE_REFRESH_MS } from '../page-api.ts';

test('navigation shares fresh resources by model and keeps failed reads retryable', async () => {
  const calls: string[] = [];
  const api = createPageApi({
    rpc: {
      call: async (_channel, endpoint, payload) => {
        assert.ok(object(payload));
        const resource = payload.resource ?? endpoint;
        calls.push(resource);
        if (resource === 'policy')
          return { ok: false, error: { code: 'denied', message: 'Denied', details: {} } };
        return { ok: true, value: { resource, model: payload.model } };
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

test('expired data stays visible through revalidation, including a partial failure', async (t) => {
  t.mock.timers.enable({ apis: ['Date'], now: 1000 });
  let revision = 1;
  const api = createPageApi({
    rpc: {
      call: async (_channel, _endpoint, payload) => {
        assert.ok(object(payload));
        if (revision === 2 && payload.resource === 'status') throw new Error('Offline');
        return { ok: true, value: revision };
      },
    },
  });
  await api.page('models');
  t.mock.timers.tick(PAGE_REFRESH_MS);
  revision++;
  const pending = api.page('models');
  assert.equal(api.cachedPage('models').catalog?.value, 1);
  const result = await pending;
  assert.equal(result.catalog?.value, 2);
  assert.equal(result.status?.value, 1);
  assert.ok(result.status?.error);
  revision++;
  assert.equal((await api.page('models')).status?.value, 3);
});

test('late cancelled or invalidated reads cannot overwrite newer data', async () => {
  for (const cancel of [true, false]) {
    const slow = Promise.withResolvers<number>();
    let value: number | Promise<number> = slow.promise;
    const api = createPageApi({ rpc: { call: async () => ({ ok: true, value: await value }) } });
    const controller = new AbortController();
    const first = api.page('models', {}, controller.signal);
    if (cancel) controller.abort();
    else api.invalidate();
    value = 2;
    await api.page('models');
    slow.resolve(1);
    await first;
    assert.equal(api.cachedPage('models').catalog?.value, 2);
    api.invalidate();
    assert.deepEqual(api.cachedPage('models'), {});
  }
});

test('download actions preserve their dedicated resource identity and delete acknowledgment', async (t) => {
  const record = t.mock.fn();
  const api = createPageApi({
    rpc: {
      call: async (_channel, endpoint, payload) => {
        assert.ok(object(payload));
        record(endpoint, payload);
        return {
          ok: true,
          value:
            endpoint === 'downloads/delete'
              ? { deleted: payload.id }
              : { id: payload.id ?? 'download' },
        };
      },
    },
  });
  const input = {
    provider: 'huggingface',
    repository: 'owner/model',
    directory: 'model',
    files: ['model.gguf'],
  };
  await api.download(input);
  await api.downloadCancel('download');
  await api.downloadRetry('download');
  assert.deepEqual(await api.downloadDelete('download'), { deleted: 'download' });
  assert.deepEqual(
    record.mock.calls.map((call) => call.arguments),
    [
      ['downloads/create', input],
      ['downloads/cancel', { id: 'download' }],
      ['downloads/retry', { id: 'download', confirmed: true }],
      ['downloads/delete', { id: 'download', confirmed: true }],
    ],
  );
});
test('transport failure does not retry writes', async () => {
  let calls = 0;
  const api = createPageApi({
    rpc: {
      call: async () => {
        calls++;
        throw new Error();
      },
    },
  });
  await assert.rejects(api.register('/models/model.gguf'), { code: 'tyloinfer/outcome-unknown' });
  assert.equal(calls, 1);
});
