import {
  ReasoningEffortId,
  type ContentBlock,
  type RequestMessage,
  type StreamChunk,
} from '@deepseek-ai/dsh-llm';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import test, { type MockFunctionContext, type TestContext } from 'node:test';
import { mkdtemp, rm, writeFile, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ServerError } from '../../../shared/inference/errors.ts';
import { InferenceService, type InferenceOptions } from '../../../shared/inference/service.ts';
import type { Model } from '../../../shared/inference/models/model.ts';
import { HostRpcClient } from '../../../shared/inference/rpc/client.ts';
import type {
  GenerateEvent,
  GenerateRequest,
  MessageDelta,
  PrepareMediaChunk,
  PrepareMediaResponse,
} from '../../../shared/contracts/generated/inference.ts';
import { ErrorCode } from '../../../shared/contracts/generated/common.ts';
import type { ModelInspection, PlanResult } from '../../../shared/contracts/generated/plan.ts';
import type {
  InstanceSnapshot,
  LoadEvent,
  LoadSpec,
} from '../../../shared/contracts/generated/spec.ts';
import type { ReloadInstanceRequest } from '../../../shared/contracts/generated/host.ts';
import { EngineAdapter, PROVIDER } from '../engine.ts';
import { createRpcHandler } from '../rpc.ts';
import { installLoopNotice } from '../loop-notice.ts';
import type { Message } from '../../../shared/inference/types.ts';
import type { Hardware, LoadPlan, ModelPlanInput } from '../../../shared/contracts/api/native.ts';
import {
  rpcSchema,
  studioResources,
  type StudioValues,
  type RpcInputs,
  type RpcMethod,
  type RpcValues,
} from '../../../shared/contracts/rpc/schema.ts';
import type { RpcPeer } from '../types.ts';
import type { RpcResult } from '../../../shared/contracts/rpc/outcomes.ts';
import type { RuntimePolicy } from '../../../shared/contracts/api/native.ts';

type SessionId = NonNullable<Parameters<EngineAdapter['stream']>[0]['sessionId']>;
type Hook = (...args: unknown[]) => unknown;
type ImageAttachment = Extract<ContentBlock, { type: 'image' }>['attachment'];
type ProgressData = {
  phase: string;
  total: number;
  completed: number;
  completed_layers?: number;
};
type ToolCallBlock = Extract<ContentBlock, { type: 'tool-call' }>;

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

function hookStore() {
  const hooks = new Map<string, Hook>();
  const on = (key: string, handler: unknown) => {
    if (typeof handler !== 'function') throw new Error('Expected a hook function');
    hooks.set(key, (...args) => Reflect.apply(handler, undefined, args));
  };
  const emit = (key: string, ...args: unknown[]) => {
    const handler = hooks.get(key);
    assert.ok(handler);
    return handler(...args);
  };
  return { on, emit };
}

type CheckedRpcCall = <K extends RpcMethod>(
  endpoint: K,
  payload: RpcInputs[K],
  signal?: AbortSignal,
  peer?: RpcPeer,
) => Promise<RpcResult<RpcValues[K]>>;
type GenerateMock = MockFunctionContext<Model['generate']>;

function checkedCall(
  rpc: ReturnType<typeof createRpcHandler>,
  defaultPeer: RpcPeer,
): CheckedRpcCall {
  return async (endpoint, payload, signal, peer = defaultPeer) => {
    const result = await rpc(endpoint, payload, signal, peer);
    if (!result.ok) return result;
    return narrowRpcResult(
      result,
      (value): value is RpcValues[typeof endpoint] => rpcSchema[endpoint].result(value, payload),
      endpoint,
    );
  };
}

function narrowRpcResult<T>(
  result: RpcResult<RpcValues[RpcMethod]>,
  guard: (value: unknown) => value is T,
  endpoint: string,
): RpcResult<T> {
  if (!result.ok) return result;
  if (!guard(result.value)) throw new Error(`Invalid result for ${endpoint}`);
  return { ok: true, value: result.value };
}

function generationCall(generate: GenerateMock, index = -1) {
  const call = generate.calls.at(index);
  assert.ok(call);
  const [messages, options = {}] = call.arguments;
  assert.ok(messages);
  return { messages, options };
}

function textContent(message: Message | undefined): string {
  assert.ok(message);
  if (typeof message.content !== 'string') throw new Error('Expected text content');
  return message.content;
}

function imageUrl(message: Message | undefined): string {
  assert.ok(message);
  if (!Array.isArray(message.content)) throw new Error('Expected image content');
  const part = message.content[0];
  if (!part?.image_url) throw new Error('Expected an image URL');
  return part.image_url.url;
}

function isImageAttachment(value: unknown): value is ImageAttachment {
  return typeof value === 'object' && value !== null;
}

function imageAttachment(value: unknown): ImageAttachment {
  if (!isImageAttachment(value)) throw new Error('Invalid image attachment');
  return value;
}

function toolFunctionName(tool: Record<string, unknown> | undefined): string {
  assert.ok(tool);
  const fn = tool.function;
  if (typeof fn !== 'object' || fn === null || !('name' in fn) || typeof fn.name !== 'string')
    throw new Error('Expected a function tool');
  return fn.name;
}

function isProgressData(value: unknown): value is ProgressData {
  return (
    typeof value === 'object' &&
    value !== null &&
    'phase' in value &&
    typeof value.phase === 'string' &&
    'total' in value &&
    typeof value.total === 'number' &&
    'completed' in value &&
    typeof value.completed === 'number'
  );
}

function isRequestMessage(value: unknown): value is RequestMessage {
  if (typeof value !== 'object' || value === null || !('role' in value) || !('content' in value))
    return false;
  return true;
}

function requestMessage(value: unknown): RequestMessage {
  if (!isRequestMessage(value)) throw new Error('Invalid test request message');
  return value;
}

function toolCallPart(argumentsText: string): number {
  const value: unknown = JSON.parse(argumentsText);
  if (
    typeof value !== 'object' ||
    value === null ||
    !('part' in value) ||
    typeof value.part !== 'number'
  )
    throw new Error('Invalid tool arguments');
  return value.part;
}

function firstBlockEnd(chunks: readonly StreamChunk[]) {
  const chunk = chunks.find(
    (item): item is Extract<StreamChunk, { type: 'block-end' }> => item.type === 'block-end',
  );
  assert.ok(chunk);
  return chunk;
}

function finishReason(chunks: readonly StreamChunk[]) {
  const chunk = chunks.at(-1);
  assert.ok(chunk);
  if (chunk.type !== 'finish') throw new Error('Expected a finish chunk');
  return chunk.reason;
}

type StudioReadParams = Omit<RpcInputs['studio/read'], 'resource'>;

async function studioRead<K extends keyof StudioValues>(
  call: CheckedRpcCall,
  resource: K,
  params: StudioReadParams = {},
  signal?: AbortSignal,
  peer?: RpcPeer,
): Promise<RpcResult<StudioValues[K]>> {
  const result = await call('studio/read', { ...params, resource }, signal, peer);
  return narrowRpcResult(
    result,
    (value): value is StudioValues[K] => studioResources[resource](value),
    `studio/read:${resource}`,
  );
}

type CapabilitiesStatus = StudioValues['status'] & {
  mtp_available: boolean;
  vision_available: boolean;
};

function isCapabilitiesStatus(value: unknown): value is CapabilitiesStatus {
  return (
    typeof value === 'object' &&
    value !== null &&
    'mtp_available' in value &&
    typeof value.mtp_available === 'boolean' &&
    'vision_available' in value &&
    typeof value.vision_available === 'boolean'
  );
}

async function statusRead(
  call: CheckedRpcCall,
  model?: string,
): Promise<RpcResult<CapabilitiesStatus>> {
  const result = await call('studio/read', { resource: 'status', ...(model ? { model } : {}) });
  return narrowRpcResult(result, isCapabilitiesStatus, 'studio/read:status');
}

function isRuntimePolicy(value: unknown): value is RuntimePolicy {
  return (
    typeof value === 'object' &&
    value !== null &&
    'mtpEnabled' in value &&
    typeof value.mtpEnabled === 'boolean'
  );
}

async function configurePolicy(
  call: CheckedRpcCall,
  payload: RpcInputs['policy/configure'],
  peer?: RpcPeer,
): Promise<RpcResult<RuntimePolicy>> {
  const result = await call('policy/configure', payload, undefined, peer);
  return narrowRpcResult(result, isRuntimePolicy, 'policy/configure');
}

const owner = { principal: { kind: 'owner' } };
const hardware = (): Promise<Hardware> =>
  Promise.resolve({
    backend: 'cuda' as const,
    cpuName: 'fixture',
    cpuCores: 1,
    memoryArchitecture: 'unknown' as const,
    host: { totalBytes: 2 ** 30, availableBytes: 2 ** 30 },
    devices: [],
  });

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

const fixturePlanResult = (request: Parameters<HostRpcClient['planModel']>[0]): PlanResult => {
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
      imageInput: true,
      videoInput: false,
      audioInput: false,
      audioOutput: false,
      fullDuplex: false,
      mtp: false,
      source: 'fixture',
      interleavedVision: false,
      mediaProcessor: 'fixture',
    },
    thinking: false,
    reasoningEffortValues: [],
    mtpAvailable: false,
    duplex: false,
    probability: false,
    metrics: {},
  },
});

const fixtureCompleted = (finishReason: string, tools = false): GenerateEvent => ({
  event: {
    $case: 'completed',
    value: {
      finishReason,
      metrics: {
        promptTokens: 2,
        cachedTokens: tools ? 1 : 0,
        completionTokens: 3,
        prefillMs: 0,
        decodeMs: 0,
        tokensPerSecond: 0,
        mtpAcceptedTokens: 0,
        mtpProposedTokens: 0,
      },
      gridPixelHashes: [],
    },
  },
});

const fixtureDelta = (input: Partial<MessageDelta> = {}): GenerateEvent => ({
  event: {
    $case: 'delta',
    value: {
      contentDelta: '',
      reasoningDelta: '',
      toolCallDeltas: [],
      ...input,
    },
  },
});

async function* fixtureGeneration(
  request: GenerateRequest,
  signal?: AbortSignal,
): AsyncGenerator<GenerateEvent> {
  const chat = request.input?.$case === 'chat' ? request.input.value : undefined;
  const text = chat?.messages.at(-1)?.content ?? '';
  if (text === 'wait' || text === 'fixture:flood') {
    yield fixtureDelta({ contentDelta: 'pending' });
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, 100);
      signal?.addEventListener(
        'abort',
        () => {
          clearTimeout(timer);
          resolve();
        },
        { once: true },
      );
    });
    signal?.throwIfAborted();
  }
  if (text === 'fixture:failed-finish') {
    yield {
      event: {
        $case: 'error',
        value: {
          code: ErrorCode.ERROR_CODE_WORKER_CRASHED,
          message: 'fixture failed',
          metadata: {},
        },
      },
    };
    return;
  }
  if (text === 'fixture:tools' || text === 'fixture:truncated-tool') {
    yield fixtureDelta({ reasoningDelta: 'Thinking' });
    yield fixtureDelta({
      toolCallDeltas: [{ index: 0, id: 'call-1', name: 'weather', argumentsDelta: '{"city":' }],
    });
    if (text === 'fixture:tools')
      yield fixtureDelta({
        toolCallDeltas: [{ index: 0, argumentsDelta: '"上海"}' }],
      });
  } else if (
    ['fixture:missing-tool-id', 'fixture:invalid-tool-args', 'fixture:missing-tool'].includes(text)
  ) {
    if (text !== 'fixture:missing-tool')
      yield fixtureDelta({
        toolCallDeltas: [
          { index: 0, id: 'ok', name: 'read', argumentsDelta: '{}' },
          {
            index: 1,
            ...(text === 'fixture:missing-tool-id' ? {} : { id: 'bad' }),
            name: 'read',
            argumentsDelta: text === 'fixture:invalid-tool-args' ? '{"key":' : '{}',
          },
        ],
      });
  } else if (text === 'fixture:parallel-tools' || text === 'fixture:duplicate-id') {
    yield fixtureDelta({
      toolCallDeltas: [
        { index: 0, id: 'read-1', name: 'read', argumentsDelta: '{"part":' },
        {
          index: 1,
          id: text === 'fixture:duplicate-id' ? 'read-1' : 'read-2',
          name: 'read',
          argumentsDelta: '{"part":',
        },
      ],
    });
    yield fixtureDelta({
      toolCallDeltas: [
        { index: 1, argumentsDelta: '2}' },
        { index: 0, argumentsDelta: '1}' },
      ],
    });
  } else if (text !== 'fixture:canceled') {
    yield fixtureDelta({ contentDelta: text || 'answer' });
  }
  if (text !== 'wait' && text !== 'fixture:flood')
    yield fixtureCompleted(
      text === 'fixture:tools'
        ? 'tool_calls'
        : text === 'fixture:canceled'
          ? 'cancelled'
          : ['fixture:length', 'fixture:truncated-tool'].includes(text)
            ? 'length'
            : [
                  'fixture:missing-tool-id',
                  'fixture:invalid-tool-args',
                  'fixture:missing-tool',
                ].includes(text)
              ? 'tool_calls'
              : 'stop',
      text === 'fixture:tools',
    );
}

HostRpcClient.prototype.start = () => Promise.resolve();
HostRpcClient.prototype.close = () => Promise.resolve();
HostRpcClient.prototype.inspectModel = (modelPath) => Promise.resolve(fixtureInspection(modelPath));
HostRpcClient.prototype.planModel = (request) => Promise.resolve(fixturePlanResult(request));
const fixtureLoad = (spec: LoadSpec) =>
  (async function* (): AsyncGenerator<LoadEvent> {
    yield {
      event: {
        $case: 'progress',
        value: { completed: 2500, total: 5000, stage: 'experts', message: '' },
      },
    };
    await new Promise((resolve) => setTimeout(resolve, 100));
    yield { event: { $case: 'ready', value: fixtureInstance(spec) } };
  })();
HostRpcClient.prototype.loadInstance = fixtureLoad;
HostRpcClient.prototype.reloadInstance = (request: ReloadInstanceRequest) => {
  const replacement = request.replacement ?? { labels: {} };
  return fixtureLoad({ ...replacement, instanceId: request.instanceId });
};
HostRpcClient.prototype.unloadInstance = () => Promise.resolve({});
HostRpcClient.prototype.listInstances = () => Promise.resolve({ instances: [], nextPageToken: '' });
HostRpcClient.prototype.generate = (request, signal) => fixtureGeneration(request, signal);
HostRpcClient.prototype.prepareMedia = async (
  chunks: AsyncIterable<PrepareMediaChunk>,
  signal?: AbortSignal,
): Promise<PrepareMediaResponse> => {
  let input: PrepareMediaChunk['input'];
  for await (const chunk of chunks) {
    signal?.throwIfAborted();
    input ??= chunk.input;
  }
  if (!input) throw new Error('Fixture media request is missing its description');
  return {
    mediaHandle: 'fixture-media',
    sha256: createHash('sha256').update('fixture-media').digest('hex'),
    separator: '\n',
    indices: input.times.map((_time, index) => index),
    placeholders: input.items.map((_item, index) => `<fixture-media-${index}>`),
    videoHashes: [],
  };
};

async function fixture(t: TestContext) {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-plugin-'));
  const options: InferenceOptions = {
    directory,
    executable: process.execPath,
    hardware,
  };
  const runtime = await InferenceService.open(options);
  t.after(async () => {
    try {
      await runtime.close();
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
  const path = join(directory, 'fixture.tq');
  await writeFile(path, 'weights');
  const rpc = createRpcHandler(runtime, 'test');
  const call = checkedCall(rpc, owner);
  const rawCall = (
    endpoint: string,
    payload: unknown,
    signal?: AbortSignal,
    peer: RpcPeer = owner,
  ) => rpc(endpoint, payload, signal, peer);
  const model = await runtime.models.register(path);
  const generate: MockFunctionContext<Model['generate']> = t.mock.method(model, 'generate').mock;
  return { runtime, options, path, model, call, rawCall, generate };
}
const request = (model: string, text: string) => ({
  provider: PROVIDER,
  model,
  messages: [{ role: 'user' as const, content: [{ type: 'text' as const, text }] }],
});
async function collect<T>(stream: AsyncIterable<T>): Promise<T[]> {
  const result: T[] = [];
  for await (const item of stream) result.push(item);
  return result;
}

void test(
  'the plugin tracks expert bytes and waits while loading advances',
  { timeout: 10000 },
  async (t) => {
    const f = await fixture(t);
    const rpc = createRpcHandler(f.runtime, 'test', 5000, 600);
    const call = checkedCall(rpc, owner);
    const loading = call('models/load', { id: f.model.id, options: {} });
    for (let i = 0; i < 80 && !f.model.describe().loadProgress; i++)
      await new Promise((resolve) => setTimeout(resolve, 10));
    const jobs = await call('operations/list', {});
    const loaded = await loading;
    assert.ok(jobs.ok);
    const job = jobs.value.jobs[0];
    assert.ok(job);
    const data = job.progress_data;
    assert.ok(isProgressData(data));
    assert.equal(data.phase, 'experts');
    assert.equal(data.total, 5000);
    assert.equal(data.completed_layers, undefined);
    assert.equal(job.progress, data.completed / data.total);
    assert.ok(loaded.ok);
    assert.equal(loaded.value.state, 'loaded');
  },
);

void test('aborting Studio analysis cancels the model inspection', async (t) => {
  const f = await fixture(t);
  const controller = new AbortController();
  const started = Promise.withResolvers<AbortSignal>();
  t.mock.method(f.model, 'analysis', async (signal?: AbortSignal) => {
    assert.ok(signal);
    started.resolve(signal);
    await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
    signal.throwIfAborted();
  });
  const read = f.call(
    'studio/read',
    { resource: 'analysis', model: f.model.id },
    controller.signal,
  );
  const signal = await started.promise;
  controller.abort();
  assert.equal((await read).ok, false);
  assert.ok(signal.aborted);
});

for (const [first, second, method] of [
  ['analysis', 'cache_profile', 'analysis'],
  ['cache_profile', 'analysis', 'analysis'],
] as const)
  for (const cancelBoth of [false, true]) {
    void test(
      'Studio shares ' +
        first +
        ' and ' +
        second +
        ' when cancelling ' +
        (cancelBoth ? 'both' : 'one'),
      { timeout: 5000 },
      async (t) => {
        const f = await fixture(t);
        const entered = Promise.withResolvers<AbortSignal>();
        const result = Promise.withResolvers<Record<string, unknown>>();
        const probe = t.mock.method(f.model, method, async (signal: AbortSignal) => {
          entered.resolve(signal);
          signal.addEventListener('abort', () => result.reject(signal.reason), { once: true });
          return result.promise;
        });
        const a = new AbortController(),
          b = new AbortController();
        const read = (resource: keyof StudioValues, signal: AbortSignal) =>
          studioRead(f.call, resource, { model: f.model.id }, signal);
        const one = read(first, a.signal);
        const shared = await entered.promise;
        const two = read(second, b.signal);
        await new Promise((resolve) => setImmediate(resolve));
        a.abort();
        assert.equal((await one).ok, false);
        assert.equal(shared.aborted, false);
        if (cancelBoth) b.abort();
        else result.resolve({ backend: 'cuda', config: {}, tensors: {} });
        assert.equal((await two).ok, !cancelBoth);
        assert.equal(shared.aborted, cancelBoth);
        assert.equal(probe.mock.callCount(), 1);
      },
    );
  }

void test('Studio reads provide complete page data through the owner RPC', async (t) => {
  const f = await fixture(t);
  let inspections = 0;
  t.mock.method(f.model, 'analysis', () => {
    inspections++;
    return Promise.resolve({
      config: {
        model_type: 'qwen3',
        num_hidden_layers: 2,
        hidden_size: 256,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        max_position_embeddings: 32768,
      },
      paths: [f.path],
      tensors: {
        'layers.0.q_proj.weight': {
          shape: [256, 256],
          nbytes: 32768,
          dtype: 'Q4_K',
          category: 'attention',
          projection: 'q',
          layer: 0,
        },
      },
      cache_profile: {
        max_context: 32768,
        fixed_bytes: 0,
        fixed_components: [],
        components: [],
      },
    });
  });
  t.mock.method(f.model, 'capabilities', () =>
    Promise.resolve({ backend: 'cuda', mtp_available: true }),
  );
  const idle = await studioRead(f.call, 'status');
  assert.equal(idle.ok && idle.value.backend, 'cuda');
  const catalog = await studioRead(f.call, 'catalog');
  assert.equal(catalog.ok, true);
  if (!catalog.ok) return;
  const catalogModel = catalog.value.data[0];
  assert.ok(catalogModel);
  assert.equal(catalogModel.id, f.model.id);
  assert.equal(catalogModel.tensor_count, 1);
  assert.equal(catalogModel.estimated_resident_weight_bytes, 32768);
  await studioRead(f.call, 'catalog');
  assert.equal(inspections, 0);
  await f.model.load({ contextSize: 512 });
  const status = await studioRead(f.call, 'status', { model: f.model.id });
  assert.equal(status.ok, true);
  if (status.ok) {
    assert.equal(status.value.backend, 'cuda');
    assert.equal(status.value.instance_id, f.model.id);
  }
  const instances = await studioRead(f.call, 'instances', { model: f.model.id });
  assert.equal(instances.ok, true);
  if (instances.ok) {
    assert.equal(instances.value.data[0]!.state, 'ready');
    assert.equal(instances.value.data[0]!.model, f.model.describe().name);
  }
  const serving = await studioRead(f.call, 'serving', { model: f.model.id });
  assert.equal(serving.ok, true);
  if (serving.ok) assert.equal(serving.value.activity[0]!.model, f.model.describe().name);
  const analysis = await studioRead(f.call, 'analysis', { model: f.model.id });
  assert.equal(analysis.ok, true);
  if (analysis.ok) {
    assert.ok(analysis.value.cache_profile);
    assert.equal(analysis.value.cache_profile.max_context, 32768);
    assert.equal(analysis.value.layer_count, 2);
    assert.equal(analysis.value.tensors[0]!.format, 'Q4_K');
  }
  await studioRead(f.call, 'cache_profile', { model: f.model.id });
  const folder = await studioRead(f.call, 'directory', { path: f.options.directory });
  assert.partialDeepStrictEqual(folder, { ok: true, value: { files: [{ name: 'fixture.tq' }] } });
  assert.equal(
    (
      await studioRead(f.call, 'catalog', {}, undefined, {
        principal: { kind: 'guest' },
      })
    ).ok,
    false,
  );
  assert.equal((await studioRead(f.call, 'analysis', { model: '../escape' })).ok, false);
  const changed = await configurePolicy(f.call, { mtpEnabled: false });
  assert.equal(changed.ok, true);
  assert.equal(f.runtime.models.policy.mtpEnabled, false);
  const policy = await studioRead(f.call, 'policy');
  if (policy.ok) assert.equal(policy.value.mtpEnabled, false);
  assert.equal((await f.rawCall('policy/configure', { arbitrary: 1 })).ok, false);
  assert.equal(
    (
      await configurePolicy(
        f.call,
        { mtpEnabled: true },
        {
          principal: { kind: 'guest' },
        },
      )
    ).ok,
    false,
  );
});

void test('Studio refreshes capabilities when the same model gets a new worker between polls', async (t) => {
  const f = await fixture(t);
  await f.model.load({ contextSize: 256 });
  let instance = 'one',
    probes = 0;
  t.mock.method(f.model, 'capabilities', () => {
    ++probes;
    return Promise.resolve({
      mtp_available: instance === 'one',
      vision_available: instance === 'two',
    });
  });
  t.mock.method(f.model, 'status', async () => ({
    ...f.model.describe(),
    runtime: { instance_id: instance, ...(await f.model.capabilities()) },
  }));
  const read = async () => {
    const result = await statusRead(f.call, f.model.id);
    assert.ok(result.ok);
    return [result.value.mtp_available, result.value.vision_available];
  };
  assert.deepEqual(await read(), [true, false]);
  assert.deepEqual(await read(), [true, false]);
  assert.equal(probes, 2);
  await f.model.configure({ contextSize: 512 });
  instance = 'two';
  assert.deepEqual(await read(), [false, true]);
  assert.equal(probes, 3);
});

void test('plugin manages models and generates through the host with HTTP unavailable', async (t) => {
  t.mock.method(globalThis, 'fetch', () => {
    throw new Error('HTTP must not be used');
  });
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  assert.deepEqual(await adapter.listModels(PROVIDER), []);
  assert.equal(
    (await f.call('models/load', { id: f.model.id, options: { contextSize: 4096 } })).ok,
    true,
  );
  assert.equal((await adapter.listModels(PROVIDER))[0]?.id, f.model.id);
  const info = await adapter.resolveModel(PROVIDER, f.model.id);
  assert.equal(info.context?.contextWindow, 4096);
  assert.equal(info.inputModalities, undefined);
  const chunks = await collect<StreamChunk>(
    adapter.stream({
      ...request(f.model.id, '你好'),
      maxTokens: 17,
      temperature: 0.25,
      system: 'Be concise',
      sessionId: 'conversation-1' as SessionId,
    }),
  );
  assert.deepEqual(firstBlockEnd(chunks).block, {
    type: 'text',
    text: '你好',
  });
  assert.deepEqual(finishReason(chunks), { kind: 'stop' });
  const { messages, options } = generationCall(f.generate, 0);
  assert.deepEqual(messages[0], { role: 'system', content: 'Be concise' });
  assert.equal(options.maxTokens, 17);
  assert.equal(options.temperature, 0.25);
  assert.equal(options.template, undefined);
  assert.equal(options.sessionId, 'conversation-1');
  assert.equal((await f.call('models/unload', { id: f.model.id })).ok, true);
  assert.equal(f.model.describe().state, 'unloaded');
});

void test('background title requests do not claim the conversation session', async (t) => {
  const f = await fixture(t);
  await f.model.load({ contextSize: 4096 });
  const idle = Promise.withResolvers<void>();
  const adapter = new EngineAdapter(f.runtime.models, undefined, undefined, (id) =>
    id === 'conversation-1' ? idle.promise : undefined,
  );
  const conversation = {
    ...request(f.model.id, 'Hello'),
    sessionId: 'conversation-1' as SessionId,
  };
  const title = {
    ...request(f.model.id, 'Title'),
    sessionId: conversation.sessionId,
    purpose: 'session-title',
  };
  const controller = new AbortController();
  const cancelled = collect(adapter.stream({ ...title, signal: controller.signal }));
  controller.abort();
  await assert.rejects(cancelled, { name: 'AbortError' });
  const pending = collect(adapter.stream(title));
  await collect(adapter.stream(conversation));
  assert.equal(f.generate.calls.length, 1);
  idle.resolve();
  await pending;
  const sessions = Object.fromEntries(
    f.generate.calls.map((call) => {
      const [messages, options] = call.arguments;
      return [textContent(messages[0]), options?.sessionId] as const;
    }),
  );
  assert.deepEqual(sessions, { Hello: 'conversation-1', Title: undefined });
  assert.equal(title.sessionId, 'conversation-1');
  assert.equal(generationCall(f.generate, 0).options.prefixCache, undefined);
  assert.equal(generationCall(f.generate, 1).options.prefixCache, false);
});

void test('a tool reminder is delivered once and never leaks into the next prompt', async (t) => {
  const f = await fixture(t);
  await f.model.load({ contextSize: 4096 });
  const local = { model: { current: () => ({ provider: PROVIDER }) } };
  const { on, emit } = hookStore();
  const take = installLoopNotice({
    on,
    get: () => new Map([['local', local]]),
  });
  const repeat = () => {
    for (let i = 0; i < 3; ++i)
      emit(
        'tools/result',
        {
          agent: local,
          toolStep: {},
          name: 'read',
          arguments: {},
          signal: new AbortController().signal,
          callId: 'result',
          rootCallId: 'result',
        },
        { isError: false, content: [] },
      );
  };
  const adapter = new EngineAdapter(f.runtime.models, undefined, undefined, undefined, take);
  const sessionId = 'local' as SessionId;
  const initial = request(f.model.id, 'Inspect');
  const history: RequestMessage[] = [
    ...initial.messages,
    requestMessage({
      role: 'tool',
      toolCallId: 'result',
      content: [{ type: 'text', text: 'Done' }],
    }),
  ];
  repeat();
  assert.equal(take('unrelated', 'result'), undefined);
  await collect(adapter.stream({ ...initial, sessionId, messages: history }));
  assert.match(textContent(generationCall(f.generate, 0).messages.at(-1)), /unchanged results/);
  assert.equal(history.length, 2);
  await collect(adapter.stream({ ...request(f.model.id, 'Read it again'), sessionId }));
  assert.equal(textContent(generationCall(f.generate, 1).messages.at(-1)), 'Read it again');
  repeat();
  assert.equal(take(sessionId, 'different'), undefined);
  assert.equal(take(sessionId, 'result'), undefined);
  repeat();
  emit('agent/status', { agent: local, status: 'idle' });
  assert.equal(take(sessionId, 'result'), undefined);
});

void test('DSH reminders stay on their tool step and do not duplicate local notices', async (t) => {
  const f = await fixture(t);
  await f.model.load({ contextSize: 4096 });
  const adapter = new EngineAdapter(
    f.runtime.models,
    undefined,
    undefined,
    undefined,
    (_, id) => id && 'Local reminder',
  );
  const original = request(f.model.id, 'Read');
  const reminder = requestMessage({
    role: 'user',
    source: { kind: 'repeat-tool-reminder', form: 'notice' },
    content: [{ type: 'text', text: 'DSH reminder' }],
  });
  const history: RequestMessage[] = [
    ...original.messages,
    requestMessage({
      role: 'tool',
      toolCallId: 'result',
      content: [{ type: 'text', text: 'Data' }],
    }),
    reminder,
  ];
  const send = (messages: RequestMessage[]) =>
    collect(adapter.stream({ ...original, sessionId: 'local' as SessionId, messages }));
  await send(history);
  assert.deepEqual(
    generationCall(f.generate, 0).messages.map((message) => message.content),
    ['Read', 'Data', 'DSH reminder'],
  );
  const context = requestMessage({
    ...reminder,
    source: { kind: 'context', form: 'notice' },
    content: [{ type: 'text', text: 'Context' }],
  });
  await send([...history, ...request(f.model.id, 'Read again').messages, context]);
  assert.deepEqual(
    generationCall(f.generate, 1).messages.map((message) => message.content),
    ['Read', 'Data', 'Read again', 'Context'],
  );
});

void test('only unchanged tool cycles notify the local agent, with bounded reminders', () => {
  const { on, emit } = hookStore();
  const notices: string[] = [];
  const local = { model: { current: () => ({ provider: PROVIDER }) } };
  const other = { model: { current: () => ({ provider: 'other' }) } };
  const take = installLoopNotice({
    on,
    get: () =>
      new Map([
        ['local', local],
        ['other', other],
      ]),
  });
  const call = (name: string, result: number, agent = local, toolStep = {}, file = 'a') => {
    emit(
      'tools/result',
      {
        agent,
        toolStep,
        name,
        arguments: { file },
        signal: new AbortController().signal,
        callId: 'call',
        rootCallId: 'call',
      },
      { isError: false, content: [{ type: 'text', text: String(result) }] },
    );
    const notice = take(agent === local ? 'local' : 'other', 'call');
    if (notice) notices.push(notice);
  };
  const parallel = {};
  for (let i = 0; i < 6; i++) call('read', i);
  for (let i = 0; i < 6; i++) call('read', 0, local, {}, String(i));
  for (let i = 0; i < 6; i++) call('read', 0, other);
  for (let i = 0; i < 6; i++) call('read', 0, local, parallel);
  for (let i = 0; i < 2; i++) {
    call('edit', 1);
    call('test', 2);
  }
  assert.equal(notices.length, 0);
  call('edit', 1);
  call('test', 2);
  assert.equal(notices.length, 1);
  assert.match(notices[0]!, /unchanged results/);
  assert.equal(take('local', 'call'), undefined);
  emit('agent/status', { agent: local, status: 'idle' });
  call('test', 2);
  call('test', 2);
  assert.equal(notices.length, 1);
  call('test', 2);
  assert.equal(notices.length, 2);
  emit('agent/status', { agent: local, status: 'idle' });
  for (let i = 0; i < 3; i++) {
    call('edit', 1, local, {}, String(i));
    call('test', 2);
  }
  assert.equal(notices.length, 2);
  emit('agent/status', { agent: local, status: 'idle' });
  for (let i = 0; i < 5; i++) {
    call('edit', 1);
    call('test', i);
  }
  assert.equal(notices.length, 2);
  emit('agent/status', { agent: local, status: 'idle' });
  for (let i = 0; i < 3; i++) {
    if (i === 1) call('read', i);
    call('edit', 1);
    call('test', 2);
  }
  assert.equal(notices.length, 3);
  for (let i = 0; i < 2; i++) call('test', 2);
  assert.equal(notices.length, 3);
  call('test', 2);
  assert.equal(notices.length, 4);
  for (let i = 0; i < 30; i++) call('test', 2);
  assert.equal(notices.length, 4);
  emit('agent/status', { agent: local, status: 'idle' });
  call('test', 2);
  call('test', 2);
  call('read', 3);
  call('test', 2);
  assert.equal(notices.length, 4);
  call('test', 2);
  assert.equal(notices.length, 5);
  emit('agent/status', { agent: local, status: 'idle' });
  call('edit', 1);
  call('test', 2);
  call('edit', 1);
  call('read', 3);
  call('test', 2);
  assert.equal(notices.length, 5);
  call('edit', 1);
  call('test', 2);
  assert.equal(notices.length, 6);
});

void test('DSH selects an advertised effort instead of inserting another default row', async (t) => {
  const f = await fixture(t);
  const runtime = {
    sampling_defaults: { enable_thinking: true },
    chat_template_capabilities: {
      thinking: { supported: true },
      reasoning_effort: { values: ['high'] },
    },
  };
  t.mock.method(f.model, 'status', () => Promise.resolve({ runtime }));
  const adapter = new EngineAdapter(f.runtime.models);
  const info = await adapter.resolveModel(PROVIDER, f.model.id);
  assert.equal(info.reasoning?.defaultEffort, 'on');
  assert.deepEqual(
    info.reasoning?.efforts.map((e) => e.name),
    ['off', 'default', 'high'],
  );
  runtime.sampling_defaults.enable_thinking = false;
  assert.equal((await adapter.resolveModel(PROVIDER, f.model.id)).reasoning?.defaultEffort, 'off');
});

void test('DSH exposes only supported Thinking controls and passes per-model generation settings to the engine', async (t) => {
  const f = await fixture(t);
  const defaults = {
    reasoningEffort: 'high',
    temperature: 0.6,
    maxTokens: 128,
    topK: 12,
    topP: 0.9,
    seed: 0,
  };
  const adapter = new EngineAdapter(f.runtime.models, undefined, (id) =>
    id === f.model.id ? defaults : {},
  );
  assert.equal((await adapter.resolveModel(PROVIDER, f.model.id)).reasoning, undefined);
  t.mock.method(f.model, 'status', () =>
    Promise.resolve({
      runtime: {
        chat_template_capabilities: {
          thinking: { supported: true },
          reasoning_effort: { values: ['high', 'max'] },
        },
      },
    }),
  );
  const info = await adapter.resolveModel(PROVIDER, f.model.id);
  assert.deepEqual(
    info.reasoning?.efforts.map((e) => e.id),
    ['off', 'on', 'high', 'max'],
  );
  assert.deepEqual(
    info.reasoning?.efforts.map((e) => e.name),
    ['off', 'default', 'high', 'max'],
  );
  assert.equal(info.reasoning?.defaultEffort, 'high');
  assert.equal(info.defaultMaxTokens, 128);
  await collect(
    adapter.stream({
      ...request(f.model.id, 'hello'),
      reasoningEffort: info.reasoning?.defaultEffort,
    }),
  );
  const { options } = generationCall(f.generate, 0);
  assert.deepEqual(options.template, { enable_thinking: true, reasoning_effort: 'high' });
  assert.equal(options.temperature, 0.6);
  assert.equal(options.maxTokens, 128);
  for (const effort of ['off', 'on', 'max']) {
    await collect(
      adapter.stream({
        ...request(f.model.id, 'hello'),
        reasoningEffort: ReasoningEffortId(effort),
        temperature: 0,
        maxTokens: 16,
      }),
    );
    const { options } = generationCall(f.generate);
    assert.deepEqual(
      options.template,
      effort === 'max'
        ? { enable_thinking: true, reasoning_effort: 'max' }
        : { enable_thinking: effort === 'on' },
    );
    assert.equal(options.temperature, 0);
    assert.equal(options.maxTokens, 16);
    assert.equal(options.topK, 12);
    assert.equal(options.topP, 0.9);
    assert.equal(options.seed, 0);
  }
});

void test('engine adapter preserves reasoning, tool fragments, token usage and tool history', async (t) => {
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  const chunks = await collect(
    adapter.stream({
      ...request(f.model.id, 'fixture:tools'),
      tools: [
        {
          name: 'weather',
          description: 'Get weather',
          parameters: { type: 'object', properties: { city: { type: 'string' } } },
        },
      ],
    }),
  );
  const blocks = chunks.filter((chunk) => chunk.type === 'block-end').map((chunk) => chunk.block);
  assert.deepEqual(blocks, [
    { type: 'reasoning', text: 'Thinking' },
    { type: 'tool-call', id: 'call-1', name: 'weather', arguments: '{"city":"上海"}' },
  ]);
  const usage = chunks.find(
    (chunk): chunk is Extract<StreamChunk, { type: 'usage' }> => chunk.type === 'usage',
  );
  assert.ok(usage);
  assert.deepEqual(usage.usage, {
    inputTokens: 1,
    outputTokens: 3,
    totalTokens: 5,
    cacheReadTokens: 1,
  });
  assert.deepEqual(finishReason(chunks), { kind: 'tool-calls' });
  assert.equal(toolFunctionName(generationCall(f.generate, 0).options.tools?.[0]), 'weather');
  const history: RequestMessage[] = [
    requestMessage({ role: 'assistant', content: blocks }),
    requestMessage({
      role: 'tool',
      toolCallId: 'call-1',
      content: [{ type: 'text', text: '晴天' }],
    }),
  ];
  await collect(adapter.stream({ provider: PROVIDER, model: f.model.id, messages: history }));
  const { messages } = generationCall(f.generate, 1);
  const assistant = messages[0];
  assert.ok(assistant);
  assert.equal(assistant.reasoning_content, 'Thinking');
  assert.ok(assistant.tool_calls?.[0]);
  assert.equal(assistant.tool_calls[0].function.arguments, '{"city":"上海"}');
  assert.equal(messages[1]?.tool_call_id, 'call-1');
  const limited = await collect(adapter.stream(request(f.model.id, 'fixture:length')));
  assert.deepEqual(finishReason(limited), { kind: 'max-tokens' });
  const truncated = await collect(adapter.stream(request(f.model.id, 'fixture:truncated-tool')));
  assert.deepEqual(finishReason(truncated), { kind: 'max-tokens' });
  await assert.rejects(collect(adapter.stream(request(f.model.id, 'fixture:canceled'))), {
    name: 'AbortError',
  });
  f.generate.mockImplementationOnce(async function* () {
    yield Promise.reject(
      new ServerError(499, 'generation_cancelled', 'Remote generation was cancelled'),
    );
  });
  await assert.rejects(collect(adapter.stream(request(f.model.id, 'remote'))), {
    name: 'AbortError',
  });
});

void test('tool calls reach the agent only after the whole batch validates', async (t) => {
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  for (const kind of [
    'truncated-tool',
    'invalid-tool-args',
    'missing-tool',
    'missing-tool-id',
    'duplicate-id',
    'failed-finish',
  ]) {
    const chunks: StreamChunk[] = [];
    const consume = async () => {
      for await (const chunk of adapter.stream(request(f.model.id, 'fixture:' + kind)))
        chunks.push(chunk);
    };
    if (kind === 'truncated-tool') {
      await consume();
      assert.equal(finishReason(chunks).kind, 'max-tokens');
    } else await assert.rejects(consume());
    assert.ok(
      !chunks.some(
        (c) =>
          (c.type === 'block-start' && c.blockType === 'tool-call') ||
          c.type === 'tool-call-delta' ||
          (c.type === 'block-end' && c.block.type === 'tool-call'),
      ),
      kind,
    );
    assert.equal(f.model.describe().activeRequests, 0);
  }
  const retry = await collect<StreamChunk>(
    adapter.stream(request(f.model.id, 'fixture:parallel-tools')),
  );
  const calls = retry
    .filter(
      (chunk): chunk is Extract<StreamChunk, { type: 'block-end' }> & { block: ToolCallBlock } =>
        chunk.type === 'block-end' && chunk.block.type === 'tool-call',
    )
    .map((chunk) => chunk.block);
  assert.deepEqual(
    calls.map((c) => [c.id, toolCallPart(c.arguments)]),
    [
      ['read-1', 1],
      ['read-2', 2],
    ],
  );
  assert.equal(finishReason(retry).kind, 'tool-calls');
});

for (const action of ['cancel', 'forced unload']) {
  void test(`${action} between chunks stops buffered text and tool calls`, async (t) => {
    const f = await fixture(t);
    const adapter = new EngineAdapter(f.runtime.models);
    for (const [input, blockType] of [
      ['wait', 'text'],
      ['fixture:tools', 'tool-call'],
    ] as const) {
      const controller = new AbortController();
      const stream = adapter.stream({ ...request(f.model.id, input), signal: controller.signal });
      try {
        let found = false;
        while (!found) {
          const item = await stream.next();
          assert.ok(!item.done);
          found = item.value.type === 'block-start' && item.value.blockType === blockType;
        }
        if (action === 'cancel') controller.abort();
        else await f.model.unload({ force: true });
        await assert.rejects(stream.next(), { name: 'AbortError' });
        assert.equal(f.model.describe().activeRequests, 0);
      } finally {
        await stream.return(undefined);
      }
    }
  });
}

void test('cancelling after a tool block closes suppresses the buffered finish', async (t) => {
  const f = await fixture(t);
  const adapter = new EngineAdapter(f.runtime.models);
  const controller = new AbortController();
  const stream = adapter.stream({
    ...request(f.model.id, 'fixture:tools'),
    signal: controller.signal,
  });
  try {
    for (;;) {
      const item = await stream.next();
      assert.ok(!item.done);
      if (item.value.type === 'block-end' && item.value.block.type === 'tool-call') break;
    }
    controller.abort();
    await assert.rejects(stream.next(), { name: 'AbortError' });
    assert.equal(f.model.describe().activeRequests, 0);
  } finally {
    await stream.return(undefined);
  }
});

void test('cancelling a pending model lookup or attachment read does not wait for the provider', async (t) => {
  const f = await fixture(t);
  for (const step of ['status', 'image']) {
    const started = Promise.withResolvers<void>();
    const resume = Promise.withResolvers<void>();
    const stall = async () => {
      started.resolve();
      await resume.promise;
    };
    const adapter = new EngineAdapter(f.runtime.models, async (ref) => {
      await stall();
      return { ref, data: Buffer.alloc(0) };
    });
    const controller = new AbortController();
    if (step === 'status') t.mock.method(f.model, 'status', stall);
    const pending =
      step === 'status'
        ? adapter.resolveModel(PROVIDER, f.model.id, controller.signal)
        : adapter
            .stream({
              provider: PROVIDER,
              model: f.model.id,
              signal: controller.signal,
              messages: [
                {
                  role: 'user',
                  content: [
                    {
                      type: 'image',
                      attachment: imageAttachment({ mediaType: 'image/png' }),
                    },
                  ],
                },
              ],
            })
            .next();
    await started.promise;
    controller.abort();
    try {
      await assert.rejects(
        Promise.race([pending, new Promise((resolve) => setTimeout(resolve, 500).unref())]),
        { name: 'AbortError' },
      );
    } finally {
      resume.resolve();
      await pending.catch(() => {});
    }
    assert.equal(f.generate.calls.length, 0);
  }
});

void test('image input reads the DSH attachment and cancellation releases the model', async (t) => {
  const f = await fixture(t);
  const attachment = imageAttachment({ id: 'image', mediaType: 'image/png' });
  const imageData = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
    'base64',
  );
  const adapter = new EngineAdapter(f.runtime.models, (ref) => {
    assert.equal(ref, attachment);
    return Promise.resolve({ ref, data: imageData });
  });
  await collect(
    adapter.stream({
      provider: PROVIDER,
      model: f.model.id,
      messages: [{ role: 'user', content: [{ type: 'image', attachment }] }],
    }),
  );
  assert.equal(
    imageUrl(generationCall(f.generate, 0).messages[0]),
    'data:image/png;base64,' + imageData.toString('base64'),
  );
  const controller = new AbortController();
  const stream = adapter.stream({ ...request(f.model.id, 'wait'), signal: controller.signal });
  await stream.next();
  controller.abort();
  await assert.rejects(collect(stream));
  assert.equal(f.model.describe().activeRequests, 0);
  const abandoned = adapter.stream(request(f.model.id, 'wait'));
  await abandoned.next();
  await abandoned.return(undefined);
  assert.equal(f.model.describe().activeRequests, 0);
});

void test(
  'cancelling a plugin load preview stops the pending planner',
  { timeout: 5000 },
  async (t) => {
    const f = await fixture(t);
    const entered = Promise.withResolvers<void>();
    const drained = Promise.withResolvers<void>();
    const rpc = f.runtime.models.options.rpc!;
    t.mock.method(rpc, 'planModel', async (...args: Parameters<typeof rpc.planModel>) => {
      const [input, signal] = args;
      assert.ok(signal);
      entered.resolve();
      if (!signal.aborted)
        await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
      drained.resolve();
      signal.throwIfAborted();
      return fixturePlan(input);
    });
    const ctrl = new AbortController();
    const preview = f.call('models/load-plan', { id: f.model.id, options: {} }, ctrl.signal);
    await entered.promise;
    ctrl.abort();
    assert.equal((await preview).ok, false);
    await drained.promise;
    assert.equal(f.model.describe().state, 'unloaded');
  },
);

void test('RPC rejects untrusted, invalid and canceled requests without writes', async (t) => {
  const f = await fixture(t);
  for (const peer of [undefined, {}, { principal: { kind: 'guest' } }]) {
    const result = await createRpcHandler(f.runtime, 'test')(
      'models/load',
      { id: f.model.id, options: {} },
      undefined,
      peer,
    );
    assert.equal(result.ok, false);
    if (!result.ok) assert.equal(result.error.code, 'tyloinfer/forbidden');
  }
  const invalidCalls: readonly [string, unknown][] = [
    ['models/load', { id: f.model.id, options: { unsupported: true } }],
    ['models/register', { path: '../escape' }],
    ['server/listener', { host: '127.0.0.1', port: 8090, confirmed: true }],
    ['core/read', { resource: '__proto__' }],
  ];
  for (const [endpoint, payload] of invalidCalls) {
    const result = await f.rawCall(endpoint, payload);
    assert.equal(result.ok, false);
    if (!result.ok) assert.equal(result.error.code, 'tyloinfer/bad-request');
  }
  const result = await f.call('models/load', { id: f.model.id, options: {} }, AbortSignal.abort());
  assert.equal(result.ok, false);
  assert.equal(f.model.describe().state, 'unloaded');
  assert.equal(f.generate.callCount(), 0);
});

void test('RPC preserves uncertain writes and runtime locks survive until cleanup', async (t) => {
  const f = await fixture(t);
  await assert.rejects(InferenceService.open(f.options), { code: 'data_directory_locked' });
  const original = f.runtime.models.discover.bind(f.runtime.models);
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const method = t.mock.method(f.runtime.models, 'discover', async (path: string) => {
    await gate;
    return original(path);
  });
  const rpc = createRpcHandler(f.runtime, 'test', 5, 5);
  const keepAlive = setTimeout(() => {}, 1000);
  try {
    const result = await rpc(
      'models/discover',
      { directory: f.options.directory },
      undefined,
      owner,
    );
    assert.equal(result.ok, false);
    if (!result.ok)
      assert.deepEqual(result.error.details, { mayHaveBeenApplied: true, retryable: false });
    assert.equal(method.mock.callCount(), 1);
  } finally {
    clearTimeout(keepAlive);
    release();
  }
  await method.mock.calls[0]!.result;
  await f.runtime.close();
  await f.runtime.close();
  const reopened = await InferenceService.open(f.options);
  try {
    assert.equal((await reopened.models.get(f.model.id)).describe().state, 'unloaded');
  } finally {
    await reopened.close();
  }
});

void test('download RPC resolves selected Hub files before checking reuse or downloading', async (t) => {
  const f = await fixture(t);
  const data = Buffer.from('fixture weights');
  t.mock.method(f.runtime.hub, 'files', () =>
    Promise.resolve([
      {
        path: 'weights.tq',
        size: data.length,
        sha256: createHash('sha256').update(data).digest('hex'),
        url: 'https://huggingface.co/fixture/model/resolve/main/weights.tq',
      },
    ]),
  );
  t.mock.method(globalThis, 'fetch', () =>
    Promise.resolve(new Response(data, { headers: { 'content-length': String(data.length) } })),
  );
  const input = {
    provider: 'huggingface',
    repository: 'fixture/model',
    directory: 'selected',
    files: ['weights.tq'],
  } satisfies RpcInputs['downloads/create'];
  const invalid = await f.call('downloads/create', { ...input, files: ['missing.tq'] });
  assert.equal(invalid.ok, false);
  if (!invalid.ok) {
    assert.ok(invalid.error.details.core_error);
    assert.equal(invalid.error.details.core_error.code, 'file_not_found');
  }
  assert.equal(f.runtime.downloads.list().length, 0);
  const created = await f.call('downloads/create', input);
  assert.equal(created.ok, true);
  if (!created.ok) return;
  const download = f.runtime.downloads.get(created.value.id);
  assert.equal((await download.wait()).status, 'completed');
  assert.deepEqual(
    await readFile(join(f.runtime.downloads.directory().path, 'selected/weights.tq')),
    data,
  );
  const reused = await f.call('downloads/reuse', input);
  assert.equal(reused.ok, true);
  if (reused.ok)
    assert.deepEqual(reused.value.files, [
      { path: 'weights.tq', reusable: true, bytes: data.length },
    ]);
});
