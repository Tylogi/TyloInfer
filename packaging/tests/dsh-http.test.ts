import assert from 'node:assert/strict';
import test, { type TestContext } from 'node:test';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { InferenceService } from '../../app/shared/inference/service.ts';
import { HostRpcClient } from '../../app/shared/inference/rpc/client.ts';
import type { ModelInspection, PlanResult } from '../../app/shared/contracts/generated/plan.ts';
import type {
  InstanceSnapshot,
  LoadEvent,
  LoadSpec,
} from '../../app/shared/contracts/generated/spec.ts';
import type { ReloadInstanceRequest } from '../../app/shared/contracts/generated/host.ts';
import { HttpListener } from '../../app/server/listener.ts';
import { createRpcHandler } from '../../app/plugins/host/rpc.ts';
import {
  rpcSchema,
  type RpcMethod,
  type RpcInputs,
  type RpcValues,
} from '../../app/shared/contracts/rpc/schema.ts';
const owner = { principal: { kind: 'owner' } };
const fixtureInspection = (modelPath: string): ModelInspection => ({
  architecture: 'fixture',
  format: 'tq',
  totalWeightBytes: 32768n,
  numLayers: 1,
  hiddenSize: 256,
  vocabSize: 32000,
  nativeContextLength: 4096,
  graphJson: '{}',
  tensors: [
    {
      name: 'model.block.0.attention.q.weight',
      dtype: 'Q4_K',
      shape: [],
      nbytes: 32768n,
      expertBytes: [],
      granularity: '',
    },
  ],
  nextPageToken: '',
  metadata: {},
  paths: [modelPath],
  warnings: [],
  tensorCount: 1n,
  configJson: JSON.stringify({ model_type: 'fixture' }),
  defaultContextSize: 4096,
  sparseAttention: false,
  qsaCacheLayout: {},
});

const fixturePlan = (request: Parameters<HostRpcClient['planModel']>[0]): PlanResult => {
  const contextSize = Number(request.loadSpec?.context?.maxTokens) || 4096;
  return {
    feasible: true,
    blockingReasons: [],
    warnings: [],
    perDevice: [],
    requiredRamBytes: 0n,
    bytesPerKvToken: 0,
    contextSize,
    maxFeasibleContext: contextSize,
    precision: 16,
    cacheMode: 2,
    weightsBytes: 32768n,
    components: [],
    relative: false,
  };
};

const fixtureInstance = (spec: LoadSpec): InstanceSnapshot => ({
  instanceId: spec.instanceId ?? 'fixture',
  state: 'ready',
  modelPath: spec.source?.modelPath ?? 'fixture.tq',
  loadedAtUnixMs: BigInt(Date.now()),
  reservedVramBytes: 0n,
  reservedRamBytes: 0n,
  runtime: {
    modelType: 'fixture',
    maxContext: BigInt(Number(spec.context?.maxTokens) || 4096),
    maxRequests: 1,
    vocabSize: 32000,
    capabilities: {
      family: 'fixture',
      text: true,
      imageInput: false,
      videoInput: false,
      audioInput: false,
      audioOutput: false,
      fullDuplex: false,
      mtp: false,
      source: 'fixture',
      interleavedVision: false,
      mediaProcessor: '',
    },
    thinkingLevels: [],
    defaultThinkingLevel: '',
    mtpAvailable: false,
    duplex: false,
    probability: false,
    metrics: {},
  },
});

const fixtureLoad = (spec: LoadSpec) =>
  (async function* (): AsyncGenerator<LoadEvent> {
    await new Promise((resolve) => setImmediate(resolve));
    yield {
      event: {
        $case: 'ready',
        value: fixtureInstance(spec),
      },
    };
  })();

HostRpcClient.prototype.start = () => Promise.resolve();
HostRpcClient.prototype.close = () => Promise.resolve();
HostRpcClient.prototype.inspectModel = (modelPath) => Promise.resolve(fixtureInspection(modelPath));
HostRpcClient.prototype.planModel = (request) => Promise.resolve(fixturePlan(request));
HostRpcClient.prototype.loadInstance = fixtureLoad;
HostRpcClient.prototype.reloadInstance = (request: ReloadInstanceRequest) =>
  fixtureLoad({ ...(request.replacement ?? { labels: {} }), instanceId: request.instanceId });
HostRpcClient.prototype.unloadInstance = () => Promise.resolve({});
HostRpcClient.prototype.listInstances = () => Promise.resolve({ instances: [], nextPageToken: '' });

async function fixture(t: TestContext) {
  const directory = await mkdtemp(join(tmpdir(), 'dsh-listener-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const runtime = await InferenceService.open({
    directory,
    executable: process.execPath,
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
