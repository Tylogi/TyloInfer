import assert from 'node:assert/strict';
import test, { type TestContext } from 'node:test';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { InferenceService } from '#plugin-inference/service';
import type { LoadPlan, ModelPlanInput } from '#plugin-contracts/api/native';
import { HttpListener } from '#plugin-server/listener';
import { createRpcHandler } from '#plugin-host/rpc';
import {
  rpcSchema,
  type RpcMethod,
  type RpcInputs,
  type RpcValues,
} from '#plugin-contracts/rpc/schema';
const owner = { principal: { kind: 'owner' } };
const fixturePlan = (input: ModelPlanInput): Promise<LoadPlan> =>
  Promise.resolve({
    contextSize: input.settings.contextSize ?? input.settings.maxContextSize ?? 4096,
    maxContext: input.settings.maxContextSize ?? input.settings.contextSize ?? 4096,
    precision: input.settings.kvQuantizationBits || 16,
    weightsBytes: null,
    expertRamBytes: null,
    expertSsdBytes: null,
    kvBytes: null,
    gpuBudgetBytes: null,
    ramRequiredBytes: null,
    ramWorkingSetBytes: null,
    ramBudgetBytes: null,
    ssdCapacityBytes: null,
    ssdRequiredBytes: null,
    ssdAvailableBytes: input.diskAvailableBytes,
    cacheMode: 'legacy',
    residentBytes: null,
    availableBytes: null,
    usable: true,
    components: [],
    settings: input.settings,
  });
async function fixture(t: TestContext) {
  const directory = await mkdtemp(join(tmpdir(), 'dsh-listener-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const runtime = await InferenceService.open({
    directory,
    executable: process.execPath,
    rpc: {
      inspectModel: () =>
        Promise.resolve({
          config: { model_type: 'fixture' },
          tensors: { 'model.block.0.attention.q.weight': { nbytes: 32768, dtype: 'Q4_K' } },
        }),
      getHardware: () => Promise.resolve({ backend: 'metal', pluginAbi: 1, cudaRuntimeMajor: 0 }),
      decodeTokens: () => Promise.reject(new Error('Unexpected fixture token decoding')),
      planModel: fixturePlan,
    },
    runtimeArguments: [
      fileURLToPath(new URL('../../app/server/tests/fixtures/engine.mjs', import.meta.url)),
    ],
    hardware: () =>
      Promise.resolve({
        backend: 'cuda',
        cpuName: 'fixture',
        cpuCores: 1,
        memoryArchitecture: 'unknown',
        host: { totalBytes: 2 ** 30, availableBytes: 2 ** 30 },
        devices: [],
      }),
  });
  t.after(() => runtime.close());
  const path = join(directory, 'fixture.tq');
  await writeFile(path, 'weights');
  return { runtime, model: await runtime.models.register(path) };
}
void test('plugin HTTP API shares models, listener changes, and authentication with the owner controls', async (t) => {
  const f = await fixture(t);
  const service = new HttpListener(f.runtime);
  await service.api.listen('127.0.0.1', 0);
  t.after(async () => {
    await service.close();
  });
  const rpc = createRpcHandler(f.runtime, 'test', 5000, 300000, service);
  async function call<K extends RpcMethod>(
    method: K,
    input: RpcInputs[K],
    signal?: AbortSignal,
    peer = owner,
  ) {
    const result = await rpc(method, input, signal, peer);
    if (!result.ok) return result;
    const valid = (v: unknown): v is RpcValues[K] => rpcSchema[method].result(v, input);
    assert.ok(valid(result.value), method);
    return { ok: true as const, value: result.value };
  }
  const info = await call('service/get', {});
  assert.equal(info.ok, true);
  if (!info.ok) return;
  const base = info.value.openai_base_url;
  await f.model.load({ contextSize: 512 });
  const list: unknown = await (await fetch(base + '/models')).json();
  assert.ok(
    typeof list === 'object' && list !== null && 'data' in list && Array.isArray(list.data),
  );
  assert.ok(
    list.data.some(
      (model: unknown) =>
        typeof model === 'object' && model !== null && 'id' in model && model.id === f.model.name,
    ),
  );
  const enabled = await call('service/authentication', { enabled: true });
  assert.equal(enabled.ok, true);
  if (!enabled.ok) return;
  assert.ok(enabled.value.token);
  assert.equal((await fetch(base + '/models')).status, 401);
  assert.equal(
    (await fetch(base + '/models', { headers: { Authorization: 'Bearer ' + enabled.value.token } }))
      .status,
    200,
  );
  const changed = await call('service/authentication', {
    enabled: true,
    apiKey: 'test-custom-key',
  });
  assert.equal(changed.ok, true);
  assert.equal(
    (await fetch(base + '/models', { headers: { Authorization: 'Bearer ' + enabled.value.token } }))
      .status,
    401,
  );
  assert.equal(
    (await fetch(base + '/models', { headers: { 'x-api-key': 'test-custom-key' } })).status,
    200,
  );
  assert.equal(
    (
      await call('service/authentication', { enabled: false }, undefined, {
        principal: { kind: 'guest' },
      })
    ).ok,
    false,
  );
  assert.equal((await call('service/authentication', { enabled: false })).ok, true);
  assert.equal((await fetch(base + '/models')).status, 200);
  const occupied = new HttpListener(f.runtime);
  await occupied.api.listen('127.0.0.1', 0);
  t.after(async () => {
    await occupied.close();
  });
  assert.equal((await call('service/listen', { host: '0.0.0.0' })).ok, false);
  assert.equal((await call('service/listen', { port: 70000 })).ok, false);
  const nextPort = occupied.api.address.port;
  const saved = await call('service/listen', { port: nextPort });
  assert.ok(saved.ok);
  assert.equal(saved.value.port, info.value.port);
  assert.equal(saved.value.configuredPort, nextPort);
  assert.equal((await call('service/authentication', { enabled: true })).ok, true);
  const network = await call('service/listen', { host: '0.0.0.0' });
  assert.ok(network.ok);
  assert.equal(network.value.host, '127.0.0.1');
  assert.equal(network.value.configuredHost, '0.0.0.0');
  assert.equal(network.value.configuredPort, nextPort);
  assert.equal((await call('service/authentication', { enabled: false })).ok, false);
  assert.equal((await call('service/listen', { host: '127.0.0.1' })).ok, true);
  assert.equal((await call('service/authentication', { enabled: false })).ok, true);
  assert.equal((await fetch(base + '/models')).status, 200);
  await f.model.unload();
  await call('models/load', { id: f.model.id, options: { contextSize: 512 } });
  const jobs = await call('operations/list', {});
  assert.equal(jobs.ok, true);
  if (!jobs.ok) return;
  assert.equal(jobs.value.jobs.length, 1);
  assert.equal(jobs.value.jobs[0]!.status, 'succeeded');
  assert.equal(JSON.stringify(jobs.value).includes(enabled.value.token), false);
  await call('operations/remove', { id: jobs.value.jobs[0]!.id, confirmed: true });
  assert.equal(f.model.describe().state, 'loaded');
});

void test('plugin startup uses an available port when the saved port is occupied', async (t) => {
  const f = await fixture(t);
  const occupied = new HttpListener(f.runtime);
  const service = new HttpListener(f.runtime);
  t.after(async () => {
    await service.close();
    await occupied.close();
  });
  const saved = await occupied.api.listen('127.0.0.1', 0, true);
  await service.start();
  assert.notEqual(service.api.address.port, saved.port);
  assert.equal((await fetch(service.snapshot().openai_base_url + '/models')).status, 200);
  assert.deepEqual(f.runtime.database.getSetting('listener', null), saved);
});
