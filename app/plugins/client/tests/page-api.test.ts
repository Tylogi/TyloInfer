import assert from 'node:assert/strict';
import test from 'node:test';
import { isRecord as object } from '../../../contracts/api/protocol.ts';
import { createPageApi, PAGE_REFRESH_MS } from '../page-api.ts';

function pageValue(resource: unknown, revision = 0, model?: unknown) {
  switch (resource) {
    case 'status':
      return {
        source: 'native-instances',
        active_requests: revision,
        mtp_service_enabled: false,
        model,
      };
    case 'catalog':
      return { directory: String(revision), data: [] };
    case 'instances':
      return { data: [] };
    case 'resources':
      return { sampled_at: revision, gpus: [] };
    case 'analysis':
      return { model_id: model, tensors: [] };
    case 'service/get':
      return {
        host: 'localhost',
        port: 80,
        configuredHost: 'localhost',
        configuredPort: 80,
        configurable: true,
        openai_base_url: '',
        anthropic_base_url: '',
        authentication: { enabled: false, has_key: false, environment: false },
      };
    default:
      throw new Error('Unexpected resource');
  }
}

await test('navigation shares fresh resources by model and keeps failed reads retryable', async () => {
  const calls: string[] = [];
  const api = createPageApi({
    rpc: {
      call: (_channel, endpoint, payload) => {
        assert.ok(object(payload));
        const resource = payload.resource ?? endpoint;
        assert.equal(typeof resource, 'string');
        if (typeof resource !== 'string') throw new Error();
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

await test('expired data stays visible through revalidation, including a partial failure', async (t) => {
  t.mock.timers.enable({ apis: ['Date'], now: 1000 });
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
  t.mock.timers.tick(PAGE_REFRESH_MS);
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

await test('late cancelled or invalidated reads cannot overwrite newer data', async () => {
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

await test('download actions preserve their dedicated resource identity and delete acknowledgment', async (t) => {
  const downloadId = '8f164f16-1a21-4ea8-88ae-1dd6e2c324d2';
  const record = t.mock.fn((_endpoint: string, _payload: unknown) => undefined);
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
  assert.deepEqual(
    record.mock.calls.map((call) => call.arguments),
    [
      ['downloads/create', input],
      ['downloads/cancel', { id: downloadId }],
      ['downloads/retry', { id: downloadId, confirmed: true }],
      ['downloads/delete', { id: downloadId, confirmed: true }],
    ],
  );
});
await test('transport failure does not retry writes', async () => {
  let calls = 0;
  const api = createPageApi({
    rpc: {
      call: () => {
        calls++;
        return Promise.reject(new Error());
      },
    },
  });
  await assert.rejects(api.register('/models/model.gguf'), { code: 'tyloinfer/outcome-unknown' });
  assert.equal(calls, 1);
});
