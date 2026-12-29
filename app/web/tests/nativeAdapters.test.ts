import { itemAt } from './itemAt.ts';
import { applyModelAliases } from '@contracts/services/applyModelAliases';
import { selectRuntime } from '@contracts/format/runtime';
import { beforeEach, expect, it, vi } from 'vitest';
import { setApiBaseUrl, setApiToken, setApiServerInstance } from '../api/client';
import { cached, invalidateNativeState, nativeStatus, modelObjects } from '../api/state';
import { canonicalJson, inspect, modelsApi } from '../api/models';
import { getOperation, operationList, startOperation } from '../api/operations';
import { resolveRuntimeHero } from '@ui/features/runtime/runtimeHeroState';
import { runtimeApi } from '../api/runtime';
import { selectDownloadFiles } from '@contracts/catalog/downloads';
import { jobsApi } from '../api/jobs';
import * as client from '../api/client';
import { mediaApi } from '../api/media';
import { sessionsApi } from '../api/sessions';
import { repositoryLabel } from '@contracts/catalog/recommended';
import { recommendedCatalog, groupRecommendations } from '@ui/features/models/recommendedModels';
import { analysisView, artifactView } from '@contracts/format/native';
import type {
  ModelSummary,
  LoadOptions,
  LoadPlan,
  ModelAnalysis,
  ModelDescription,
} from '@contracts/api/native';
import type { HubModel, OfficialModels } from '@contracts/api/hub';

type JsonObject = Record<string, unknown>;

function isRecord(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function field(value: unknown, key: string): unknown {
  return isRecord(value) ? value[key] : undefined;
}

function objectField(value: unknown, key: string): JsonObject {
  const result = field(value, key);
  if (!isRecord(result)) throw new Error(`Expected object field ${key}`);
  return result;
}

function messageBodyFromRequest(value: unknown): JsonObject {
  const messages = field(value, 'messages');
  if (!Array.isArray(messages) || !isRecord(messages[0]))
    throw new Error('Expected a message request body');
  return messages[0];
}

function messageBody(call: number): JsonObject {
  const messages = field(itemAt(calls, call).body, 'messages');
  if (!Array.isArray(messages) || !isRecord(messages[0]))
    throw new Error(`Expected message body for call ${call}`);
  return messages[0];
}

const model: ModelDescription = {
  id: 'model-a',
  name: 'Sample',
  format: 'gguf',
  source: 'local',
  bytes: 1000,
  state: 'unloaded',
  activeRequests: 0,
  settings: {},
};
const inspection = {
  architecture: 'example',
  config: { model_type: 'qwen4_exp', num_hidden_layers: 1 },
  qsa_cache_layout: { tokens_per_block: 4 },
  sparse_attention: true,
  tensors: {},
  experts: [],
  graph: {},
};
const calls: { path: string; method: string; body: unknown }[] = [];
let handler: (path: string, method: string, body: unknown) => unknown;
beforeEach(() => {
  vi.restoreAllMocks();
  calls.length = 0;
  setApiBaseUrl('');
  setApiToken('');
  setApiServerInstance('');
  invalidateNativeState();
  handler = (path) => {
    if (path === '/api/hardware') return { backend: 'cuda', host: {}, devices: [] };
    if (path === '/api/models' || path === '/api/models?refresh=true') return { models: [model] };
    if (path === '/api/models/model-a') return model;
    if (path === '/api/models/model-a/analysis') return inspection;
    if (path === '/api/server/policy') return { mtpEnabled: true };
    throw new Error(`Unexpected API route: ${path}`);
  };
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init: RequestInit = {}) => {
      if (init.body != null && typeof init.body !== 'string')
        throw new Error('Expected a JSON request');
      const body: unknown = init.body ? (JSON.parse(init.body) as unknown) : undefined;
      calls.push({ path: url, method: init.method ?? 'GET', body });
      const result = await handler(url, init.method ?? 'GET', body);
      return result instanceof Response
        ? result
        : new Response(JSON.stringify(result), { headers: { 'Content-Type': 'application/json' } });
    }),
  );
});

it('cancels only the submitted request without looking up a replacement turn', async () => {
  handler = () => ({ requestId: 'old/turn', state: 'cancelled', outputMessageIds: [] });
  const result = await sessionsApi.cancelResponse('session-a', 'old/turn');
  expect(result.status).toBe('cancelled');
  expect(calls.map(({ method, path }) => [method, path])).toEqual([
    ['POST', '/api/sessions/session-a/requests/old%2Fturn/cancel'],
  ]);
});

it('does not label failed, unloading or absent workers as ready', async () => {
  let state: ModelDescription['state'] = 'unloaded';
  handler = (path) => {
    if (path === '/api/models') return { models: [{ ...model, state }] };
    if (path === '/api/hardware') return { host: {}, devices: [] };
    if (path === '/api/server/policy') return { mtpEnabled: true };
    if (path.endsWith('/status')) return { ...model, state };
    throw new Error('Unexpected request ' + path);
  };
  for (const current of ['unloaded', 'loading', 'failed', 'unloading', 'deleted'] as const) {
    state = current;
    invalidateNativeState();
    const status = await runtimeApi.runtimeStatus();
    const expected = ['unloaded', 'deleted'].includes(current) ? 'idle' : current;
    expect(status.runtime_state).toBe(expected);
    expect(resolveRuntimeHero(status, [], []).state).toBe(expected);
    if (expected === 'idle') expect(status.instance_id).toBeUndefined();
  }
});

it('keeps a pending inspection shared when another checkpoint opens', async () => {
  const pending = Promise.withResolvers<typeof inspection>();
  const read = vi
    .spyOn(modelObjects, 'analysis')
    .mockImplementation((id) => (id === 'a' ? pending.promise : Promise.resolve(inspection)));
  const first = inspect('a');
  await inspect('b');
  const second = inspect('a');
  pending.resolve(inspection);
  await Promise.all([first, second]);
  expect(read).toHaveBeenCalledTimes(2);
});

it('drops stale tensor listings on checkpoint switch or server restart', async () => {
  let reads = 0;
  handler = () => ({ serial: ++reads });
  setApiServerInstance('first');
  expect(await inspect('a')).toEqual({ serial: 1 });
  setApiServerInstance('first');
  expect(await inspect('a')).toEqual({ serial: 1 });
  setApiServerInstance('second');
  expect(await inspect('a')).toEqual({ serial: 2 });
  await inspect('b');
  expect(await inspect('a')).toEqual({ serial: 4 });
});

it('refreshes capabilities when a model reloads without an intervening offline poll', async () => {
  let worker = 'first';
  const now = vi.spyOn(Date, 'now');
  const start = Date.now();
  try {
    now.mockReturnValue(start);
    handler = (path) =>
      path.endsWith('/capabilities')
        ? { vision_available: worker === 'first' }
        : { ...model, state: 'loaded', runtime: { instance_id: worker } };
    expect((await nativeStatus(model.id)).runtime?.vision_available).toBe(true);
    now.mockReturnValue(start + 500);
    expect((await nativeStatus(model.id)).runtime?.vision_available).toBe(true);
    worker = 'second';
    now.mockReturnValue(start + 1000);
    expect((await nativeStatus(model.id)).runtime?.vision_available).toBe(false);
    expect(calls.filter((call) => call.path.endsWith('/capabilities'))).toHaveLength(2);
  } finally {
    now.mockRestore();
  }
});

it('discards worker capabilities across a missing instance id or an unload', async () => {
  const now = vi.spyOn(Date, 'now');
  let reads = 0;
  for (const [step, instance] of ['a', '', '', 'a', null, 'a'].entries()) {
    now.mockReturnValue(1000 * step);
    handler = (path) => {
      if (path.endsWith('/capabilities')) {
        reads++;
        return { vision_available: step === 0 };
      }
      return {
        ...model,
        state: instance === null ? 'unloaded' : 'loaded',
        runtime: { instance_id: instance },
      };
    };
    const status = await nativeStatus(model.id);
    if (instance !== null) expect(status.runtime?.vision_available).toBe(step === 0);
  }
  expect(reads).toBe(5);
});

it('rejects synchronous read errors without poisoning the next read', async () => {
  const result = cached('failure', () => {
    throw new Error('read failed');
  });
  await expect(result).rejects.toThrow('read failed');
  await expect(cached('failure', () => Promise.resolve(42))).resolves.toBe(42);
});

it('reuses the message snapshot for the response list and preserves tool result identity', async () => {
  handler = (path) =>
    path.endsWith('/messages')
      ? {
          messages: [
            {
              id: 'first',
              role: 'assistant',
              content: '',
              tool_calls: [
                { id: 'left', type: 'function', function: { name: 'one', arguments: '{}' } },
                { id: 'right', type: 'function', function: { name: 'two', arguments: '{}' } },
              ],
            },
            { id: 'second', role: 'tool', tool_call_id: 'right', content: 'ok' },
          ],
        }
      : { requests: [{ requestId: 'r', state: 'completed', outputMessageIds: ['first'] }] };
  const messages = sessionsApi.listMessages('session-a');
  const responses = await sessionsApi.listResponses('session-a', undefined, messages);
  expect(calls.map((c) => c.path).sort()).toEqual([
    '/api/sessions/session-a/messages',
    '/api/sessions/session-a/requests',
  ]);
  expect(itemAt(responses, 0).output_message_id).toBe('first');
  expect(itemAt(await messages, 1).parts).toEqual([
    { type: 'tool_result', call_id: 'right', result: 'ok', is_error: false },
  ]);
});

it('restores inline attachments and exact tool arguments without requesting empty media IDs', async () => {
  const content = [
    { type: 'image_url', image_url: { url: 'data:image/png;base64,YQ==', detail: 'high' } },
    { type: 'video_url', video_url: { url: 'data:video/mp4;base64,YWI=' } },
    { type: 'input_audio', input_audio: { format: 'wav', data: 'YWJj' } },
  ];
  const args = '{"id":9007199254740993}';
  handler = (path, method, body) => {
    if (path.endsWith('/messages') && method === 'GET')
      return {
        messages: [
          { id: 'm', role: 'user', content },
          {
            id: 't',
            role: 'assistant',
            content: '',
            tool_calls: [
              { id: 'read', type: 'function', function: { name: 'lookup', arguments: args } },
            ],
          },
          { id: 'r', role: 'tool', tool_call_id: 'read', content: 'done' },
        ],
      };
    if (path.endsWith('/messages'))
      return {
        session: { id: 's', metadata: {} },
        messages: [{ id: 'new', ...messageBodyFromRequest(body) }],
      };
    throw new Error('Unexpected metadata request');
  };
  const messages = await sessionsApi.listMessages('s');
  expect(itemAt(messages, 0).parts.map((p) => p.type)).toEqual(['image', 'video', 'audio']);
  expect(itemAt(messages, 0).parts.map((p) => 'media' in p && p.media.byte_size)).toEqual([
    1, 2, 3,
  ]);
  for (const m of messages) await sessionsApi.appendMessage('s', 1, m.role, m.parts);
  expect(field(messageBody(1), 'content')).toEqual(content);
  const toolCalls = field(messageBody(2), 'tool_calls');
  if (!Array.isArray(toolCalls) || !isRecord(toolCalls[0])) throw new Error('Expected tool call');
  expect(field(objectField(toolCalls[0], 'function'), 'arguments')).toBe(args);
  expect(field(messageBody(3), 'tool_call_id')).toBe('read');
});

it('renders the registered summaries without scanning the directory or requesting analysis', async () => {
  const summary: ModelSummary = {
    architecture: 'qwen4_exp',
    contextCapacity: 262144,
    defaultContextSize: 32768,
    yarn: { supported: false, native: null, maximum: null, factor: 1 },
    sparseAttention: true,
    qsaCacheSupported: true,
    structuredDecisions: false,
    companionRequired: false,
    shards: 1,
    tensorCount: 2,
    dtypes: ['Q8_0'],
    pleBytes: 32,
    weights: { dense: 0, experts: 64, embedding: 0 },
  };
  handler = () => ({ models: ['a', 'b', 'c'].map((id) => ({ ...model, id, summary })) });
  const artifacts = await modelsApi.modelArtifacts(false, true);
  expect(calls.map((call) => call.path)).toEqual(['/api/models?components=true']);
  expect(artifacts.filter((m) => m.loadable).map((m) => m.id)).toEqual(['a', 'b', 'c']);
  expect(artifacts[0]).toMatchObject({
    architecture: 'qwen4_exp',
    sparse_attention: true,
    qsa_cache_supported: true,
    estimated_resident_weight_bytes: 64,
    ssd_ple_bytes: 32,
    dtypes: ['Q8_0'],
  });
});

it.each(['metal', 'cuda'])('normalizes relative KV on %s for preview and load', async (backend) => {
  const base = handler;
  handler = (path, method, body) => {
    if (path.endsWith('/hardware'))
      return { backend, memoryArchitecture: 'unified', host: {}, devices: [] };
    if (path.endsWith('/analysis'))
      return { config: { text_config: { model_type: 'inkling2_loop' } } };
    if (path.endsWith('/load-plan'))
      return { contextSize: 32768, cacheMode: 'legacy', usable: true };
    if (path.endsWith('/load')) return { ...model, state: 'loaded' };
    return base(path, method, body);
  };
  expect(await runtimeApi.runtimeStatus()).toMatchObject({ backend, runtime_state: 'idle' });
  const plan = await modelsApi.modelLoadPlan(model.id, {
    precision: 8,
    preallocate: false,
    reserve: 10,
    streamed_jev: false,
  });
  expect(plan.precisions).toEqual(backend === 'cuda' ? [8] : []);
  const accepted = await modelsApi.loadModel(model.name);
  await vi.waitFor(async () =>
    expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded'),
  );
  const writes = calls.filter((c) => c.path.endsWith('/load') || c.path.endsWith('/load-plan'));
  expect(writes).toHaveLength(2);
  for (const { body } of writes)
    expect(field(body, 'kvQuantizationBits')).toBe(backend === 'cuda' ? 8 : 0);
});

it('does not request a persistent KV format for a D1 decision worker', async () => {
  const base = handler;
  handler = (path, method, body) => {
    if (path.endsWith('/analysis'))
      return {
        config: { text_config: { model_type: 'lfm3' } },
        structured_decisions: true,
        default_context_size: 32768,
      };
    if (path.endsWith('/load-plan'))
      return { contextSize: 32768, maxContext: 128000, cacheMode: 'legacy', usable: true };
    if (path.endsWith('/load')) return { ...model, state: 'loaded' };
    return base(path, method, body);
  };
  const preview = await modelsApi.modelLoadPlan('model-a', {
    precision: 8,
    preallocate: true,
    reserve: 10,
    streamed_jev: false,
  });
  expect(preview.precisions).toEqual([]);
  const accepted = await modelsApi.loadModel('Sample');
  await vi.waitFor(async () =>
    expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded'),
  );
  const writes = calls.filter((c) => c.path.endsWith('/load') || c.path.endsWith('/load-plan'));
  expect(writes).toHaveLength(2);
  for (const { body } of writes)
    expect(body).toMatchObject({ kvQuantizationBits: 0, kvPlacement: 'auto' });
});

it('shares one load operation for simultaneous requests for the same model', async () => {
  const load = vi.spyOn(modelObjects, 'load').mockResolvedValue({ ...model, state: 'loaded' });
  const [first, second] = await Promise.all([
    modelsApi.loadModel(model.id),
    modelsApi.loadModel(model.name),
  ]);
  expect(second.operation_id).toBe(first.operation_id);
  await vi.waitFor(async () => {
    expect((await jobsApi.getJob(first.operation_id)).status).toBe('succeeded');
  });
  expect(load).toHaveBeenCalledTimes(1);
});

it('separates equal display names and rejects conflicting options on the same model ID', async () => {
  const other = { ...model, id: 'model-b' };
  vi.spyOn(modelObjects, 'list').mockResolvedValue([model, other]);
  const base = handler;
  handler = (path, method, body) =>
    path.endsWith('/analysis') ? inspection : base(path, method, body);
  const pending = Promise.withResolvers<ModelDescription>();
  const load = vi.spyOn(modelObjects, 'load').mockReturnValue(pending.promise);
  try {
    const first = await modelsApi.loadModel(model.id, 4096);
    expect(await modelsApi.loadModel(model.id, 4096)).toEqual(first);
    await expect(modelsApi.loadModel(model.id, 8192)).rejects.toMatchObject({
      status: 409,
      code: 'load_conflict',
    });
    const second = await modelsApi.loadModel(other.id, 4096);
    expect(first.operation_id).not.toBe(second.operation_id);
    expect(load.mock.calls.map(([id]) => id)).toEqual([model.id, other.id]);
  } finally {
    pending.resolve(model);
  }
});

it('round trips model name to alias and deletes the old alias by its public key', async () => {
  const aliases = new Map<string, string>();
  handler = (path, method, body) => {
    if (path === '/api/models') return { models: [model] };
    if (path === '/api/aliases')
      return { aliases: [...aliases].map(([alias, modelId]) => ({ alias, modelId })) };
    if (!path.startsWith('/api/aliases/')) throw new Error(path);
    const alias = decodeURIComponent(path.slice('/api/aliases/'.length));
    if (method === 'PUT') {
      const value = field(body, 'model');
      if (typeof value !== 'string') throw new Error('Expected a model alias');
      aliases.set(alias, value);
    }
    if (method === 'DELETE') aliases.delete(alias);
    return {};
  };
  for (const alias of ['chat', 'new/name', '']) {
    await runtimeApi.configureModelAliases({ Sample: alias });
    expect([...aliases]).toEqual(alias ? [[alias, model.id]] : []);
    expect(await runtimeApi.modelAliases()).toEqual({ aliases: alias ? { Sample: alias } : {} });
  }
});

it('uses the same encoded QSA precision for the load preview and actual loading', async () => {
  const base = handler;
  handler = (path, method, body) => {
    if (path.endsWith('/load-plan'))
      return {
        contextSize: 262144,
        maxContext: 1048576,
        precision: 8,
        usable: true,
        cacheMode: 'affine8',
      };
    if (path.endsWith('/load')) return { ...model, state: 'loaded' };
    return base(path, method, body);
  };
  const preview = await modelsApi.modelLoadPlan('model-a', {
    context_size: 262144,
    precision: 8,
    preallocate: true,
    reserve: 10,
    streamed_jev: false,
  });
  expect(preview).toMatchObject({ context_size: 262144, precision: 8 });
  const accepted = await modelsApi.loadModel('Sample', 262144, 'auto', {
    context_management: { precision: 8, vram_preallocated: false },
  });
  await vi.waitFor(async () => {
    expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded');
  });
  const writes = calls.filter((c) => c.path.endsWith('/load') || c.path.endsWith('/load-plan'));
  expect(writes).toHaveLength(2);
  for (const { body } of writes) {
    expect(body).toMatchObject({ contextSize: 262144, qsaMode: 'affine8' });
    expect(body).not.toHaveProperty('kvQuantizationBits');
  }
});

it.each(['head-a', null])(
  'loads a selected native MTP head (%s) and clears the external draft',
  async (headId) => {
    const base = handler;
    handler = (path, method, body) => {
      if (path === '/api/models')
        return {
          models: [{ ...model, settings: { draftModelId: 'old-draft', draftEnabled: false } }],
        };
      if (path.endsWith('/load')) return { ...model, state: 'loaded' };
      return base(path, method, body);
    };
    const accepted = await modelsApi.loadModel('Sample', 32768, 'auto', {
      mtp_artifact_id: headId,
      dflash2_artifact_id: null,
    });
    await vi.waitFor(async () => {
      expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded');
    });
    expect(calls.find((c) => c.path.endsWith('/load'))?.body).toMatchObject({
      mtpModelId: headId,
      draftModelId: null,
      draftEnabled: true,
    });
    const artifact = artifactView({
      ...model,
      settings: { mtpModelId: headId },
      gguf: { shards: 1, hasNativeMtp: true },
    });
    expect(artifact.native_mtp_draft).toBe(headId);
    expect(artifact.has_native_mtp).toBe(headId === null);
  },
);

it.each(['save', 'load'])(
  'preserves no-head selection for %s without restoring an old draft',
  async (action) => {
    const saved = {
      ...model,
      settings: { mtpModelId: 'old-head', draftEnabled: true, loadNativeMtp: true },
    };
    const base = handler;
    handler = (path, method, body) => {
      if (path === '/api/models') return { models: [saved] };
      if (path.endsWith('/load') || path.endsWith('/configuration'))
        return { ...saved, settings: body as LoadOptions };
      return base(path, method, body);
    };
    const policy = {
      mtp_artifact_id: null,
      dflash2_artifact_id: null,
      mtp_enabled: false,
      load_native_mtp: false,
    };
    if (action === 'save') await modelsApi.saveModelSettings('Sample', 32768, policy);
    else {
      const accepted = await modelsApi.loadModel('Sample', 32768, 'auto', policy);
      await vi.waitFor(async () => {
        expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded');
      });
    }
    const writes = calls.filter((c) => c.method !== 'GET');
    expect(writes).toHaveLength(1);
    expect(itemAt(writes, 0).path).toBe(
      `/api/models/model-a/${action === 'save' ? 'configuration' : 'load'}`,
    );
    expect(itemAt(writes, 0).body).toMatchObject({
      mtpModelId: null,
      draftModelId: null,
      draftEnabled: false,
      loadNativeMtp: false,
    });
  },
);

it('shows native loading progress and preserves a rejected load without retrying it', async () => {
  let rejectLoad!: (response: Response) => void;
  const base = handler;
  handler = (path, method, body) => {
    if (path.endsWith('/load'))
      return new Promise((resolve) => {
        rejectLoad = resolve;
      });
    if (path === '/api/models/model-a')
      return { ...model, state: 'loading', loadProgress: { completed: 3, total: 8 } };
    return base(path, method, body);
  };
  const accepted = await modelsApi.loadModel('Sample');
  await vi.waitFor(() => {
    expect(rejectLoad).toBeTypeOf('function');
  });
  expect((await jobsApi.getJob(accepted.operation_id)).progress).toBe(3 / 8);
  rejectLoad(
    new Response(
      JSON.stringify({ error: { code: 'capacity', message: 'Insufficient capacity' } }),
      { status: 422 },
    ),
  );
  await vi.waitFor(async () => {
    expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('failed');
  });
  expect((await jobsApi.getJob(accepted.operation_id)).error?.message).toBe(
    'Insufficient capacity',
  );
  expect(calls.filter((c) => c.path.endsWith('/load'))).toHaveLength(1);
});

it('clears an explicit null context and uses INT8 when no precision is selected', async () => {
  const saved = { ...model, settings: { contextSize: 4096, kvQuantizationBits: 4 } };
  const base = handler;
  handler = (path, method, body) => {
    if (path === '/api/models') return { models: [saved] };
    if (path.endsWith('/load-plan'))
      return { contextSize: 65536, precision: 8, usable: true, cacheMode: 'affine8' };
    if (path.endsWith('/load')) return { ...saved, state: 'loaded' };
    return base(path, method, body);
  };
  await modelsApi.modelLoadPlan('model-a', { reserve: 10, preallocate: true, streamed_jev: true });
  const accepted = await modelsApi.loadModel('Sample', null, 'auto', {
    jev_weights: 'stream',
    context_management: { precision: null, reserve_percent: 10, vram_preallocated: true },
  });
  await vi.waitFor(async () => {
    expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded');
  });
  const writes = calls.filter((c) => c.path.endsWith('/load') || c.path.endsWith('/load-plan'));
  expect(writes).toHaveLength(2);
  for (const { body } of writes) {
    expect(body).toMatchObject({
      automaticContext: true,
      qsaMode: 'affine8',
      streamLayerWeights: true,
    });
    expect(body).not.toHaveProperty('contextSize');
    expect(body).not.toHaveProperty('kvQuantizationBits');
  }
});

it.each([true, false])(
  'preserves quick load but clears manual context and KV on save for sparse=%s',
  async (sparse) => {
    const settings = {
      contextSize: 4096,
      kvPlacement: 'vram',
      kvRamPreallocated: true,
      kvVramPreallocated: true,
      reservePercent: 20,
      kvAllocation: 'safe',
      kvQuantizationBits: 4,
    };
    const saved = { ...model, settings };
    const base = handler;
    handler = (path, method, body) => {
      if (path === '/api/models') return { models: [saved] };
      if (path.endsWith('/analysis'))
        return { config: { model_type: 'llama' }, sparse_attention: sparse };
      if (path.endsWith('/load') || path.endsWith('/configuration')) return saved;
      return base(path, method, body);
    };
    const job = await modelsApi.loadModel(model.id);
    await vi.waitFor(async () =>
      expect((await jobsApi.getJob(job.operation_id)).status).toBe('succeeded'),
    );
    expect(calls.find((c) => c.path.endsWith('/load'))?.body).toMatchObject(settings);
    await modelsApi.saveModelSettings(model.id, null, {});
    const body = calls.find((c) => c.path.endsWith('/configuration'))?.body;
    expect(body).toMatchObject({ automaticContext: true, kvQuantizationBits: 8 });
    expect(field(body, 'kvPlacement')).toBe(sparse ? 'auto_ssd' : undefined);
    for (const key of [
      'contextSize',
      'kvRamPreallocated',
      'kvVramPreallocated',
      'kvAllocation',
      'reservePercent',
    ])
      expect(body).not.toHaveProperty(key);
  },
);

it('keeps ordinary KV quantization on the ordinary native option', async () => {
  const analysisWithoutQsa: ModelAnalysis = {
    architecture: inspection.architecture,
    config: inspection.config,
    tensors: {},
    graph: {},
  };
  const loadPlan: LoadPlan = {
    contextSize: 32768,
    maxContext: 32768,
    precision: 8,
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
    ssdAvailableBytes: null,
    cacheMode: 'legacy',
    residentBytes: null,
    availableBytes: null,
    usable: true,
    components: [],
    settings: {},
  };
  vi.spyOn(modelObjects, 'analysis').mockResolvedValue(analysisWithoutQsa);
  const plan = vi.spyOn(modelObjects, 'loadPlan').mockResolvedValue(loadPlan);
  const { signal } = new AbortController();
  await modelsApi.modelLoadPlan(
    'model-a',
    { precision: 8, preallocate: false, reserve: 10, streamed_jev: false },
    signal,
  );
  expect(plan).toHaveBeenCalledWith(
    'model-a',
    expect.objectContaining({ kvQuantizationBits: 8 }),
    signal,
  );
  expect(itemAt(plan.mock.calls, 0)[1]).not.toHaveProperty('qsaMode');
});

it.each([
  [true, 262144],
  [false, 32768],
])('uses the displayed default context for sparse=%s', async (sparse, contextSize) => {
  const base = handler;
  handler = (path, method, body) => {
    if (path === '/api/models/model-a/analysis')
      return {
        ...inspection,
        sparse_attention: sparse,
        qsa_cache_layout: sparse ? { tokens_per_block: 4 } : undefined,
      };
    if (path.endsWith('/load')) return { ...model, state: 'loaded' };
    return base(path, method, body);
  };
  const accepted = await modelsApi.loadModel('Sample');
  await vi.waitFor(async () => {
    expect((await jobsApi.getJob(accepted.operation_id)).status).toBe('succeeded');
  });
  expect(calls.find((c) => c.path.endsWith('/load'))?.body).toMatchObject({
    contextSize,
    ...(sparse ? { qsaMode: 'affine8', kvPlacement: 'auto_ssd' } : { kvQuantizationBits: 8 }),
  });
});

it('keeps every recommended repository and its mirrors selectable through the native adapter', async () => {
  const officialModels: OfficialModels = { models: [], fetchedAt: null, errors: [] };
  const hubModel: HubModel = {
    provider: 'huggingface',
    repository: 'example/model',
    revision: 'main',
    description: '',
    downloads: 0,
    likes: 0,
    tags: [],
    files: [],
  };
  handler = (path) => {
    if (path === '/api/hub/official/local') return officialModels;
    if (path.startsWith('/api/hub/')) return hubModel;
    expect(path).toBe('/api/hardware');
    return { host: { totalBytes: 64 * 2 ** 30 }, devices: [], memoryArchitecture: 'discrete' };
  };
  const catalog = await modelsApi.officialHubModels();
  const groups = groupRecommendations(recommendedCatalog(catalog.data));
  const flash = groups.find((g) => g.name === 'Qwen3.8-Flash-Next')!;
  expect(flash.gguf.map(repositoryLabel)).toEqual(['GSQ-RCO', 'Gyro', 'Unsloth']);
  expect(flash.tq).toHaveLength(1);
  for (const repository of [...flash.gguf, ...flash.tq]) {
    expect(new Set(repository.sources.map((s) => s.repo_id)).size).toBe(1);
    expect(repository.sources.map((s) => s.provider)).toEqual(['huggingface', 'modelscope']);
  }
});

it('expands only the selected weight files and matching support files', async () => {
  const files = [
    'Q4/part-1.gguf',
    'Q4/part-2.gguf',
    'Q8/model.gguf',
    'config.json',
    'tokenizer.model',
  ];
  handler = (path) =>
    path.startsWith('/api/hub/')
      ? { files: files.map((path) => ({ path })) }
      : {
          id: 'download',
          source: { provider: 'modelscope', repository: 'example/model' },
          files: [],
          status: 'queued',
        };
  await jobsApi.createJob('download.modelscope', {
    repo_id: 'example/model',
    destination: 'model',
    include: ['Q4/*.gguf', '*.json', '*.model'],
  });
  expect(field(calls.find((c) => c.path === '/api/downloads')?.body, 'files')).toEqual([
    'Q4/part-1.gguf',
    'Q4/part-2.gguf',
    'config.json',
    'tokenizer.model',
  ]);
  expect(selectDownloadFiles(['model[1].gguf', 'model1.gguf'], ['model[1].gguf'])).toEqual([
    'model[1].gguf',
  ]);
});

it('uses real native cache actions with the selected model', async () => {
  const base = handler;
  handler = (path, method, body) => {
    if (path === '/api/models/model-a/cache') return { released_bytes: 12 };
    if (path === '/api/models/model-a/status')
      return { ...model, state: 'loaded', runtime: { backend: 'cuda' } };
    if (path === '/api/models/model-a/capabilities') return { backend: 'cuda' };
    if (path === '/api/hardware') return { host: {}, devices: [], memoryArchitecture: 'discrete' };
    return base(path, method, body);
  };
  expect(await runtimeApi.trimRuntimeCache(64, 'model-a')).toMatchObject({
    released_bytes: 12,
    target_bytes: 64,
  });
  expect(calls.find((c) => c.method === 'POST')?.body).toEqual({
    action: 'trim',
    parameters: { target_bytes: 64 },
  });
});

it('does not count packed expert tensors and their virtual members twice', () => {
  const tensor = {
    shape: [4, 8],
    nbytes: 16,
    category: 'routed_experts',
    layer: 0,
    projection: 'down',
  };
  const result = analysisView(model, {
    ...inspection,
    tensors: {
      'model.block.0.mlp.experts.down.weight': tensor,
      'model.block.0.mlp.experts.0.down.weight': tensor,
    },
  });
  expect(result.stored_bytes).toBe(16);
  expect(result.tensors).toHaveLength(1);
});

it('keeps malformed optional model data out of analysis views', () => {
  const result = analysisView(model, {
    config: {
      hidden_size: 'unknown',
      num_attention_heads: 16,
      max_position_embeddings: {},
      ple_layer_ids: [1, '2', 3],
    },
  });
  expect(result.hidden_size).toBeNull();
  expect(result.attention_heads).toBe(16);
  expect(result.advanced?.max_context).toBeUndefined();
  expect(result.advanced?.ple_layer_ids).toEqual([1, 3]);
});

it('keeps draft checkpoints and companion tables out of standalone model loading', () => {
  const draft = artifactView({ ...model, name: 'Sample-DFlash2' });
  expect(draft).toMatchObject({ asset_kind: 'dflash2', dflash2_target: 'Sample', loadable: false });
  expect(artifactView({ ...model, name: 'engram-table' })).toMatchObject({
    asset_kind: 'engram',
    loadable: false,
  });
});

it('preserves session model selection and multimodal references in the native schema', async () => {
  handler = (_path, _method, body) => ({
    id: 'session',
    title: 'Chat',
    revision: 0,
    metadata: field(body, 'metadata'),
    createdAt: '',
    updatedAt: '',
  });
  const session = await sessionsApi.createSession('Sample', 'text', 'Chat');
  expect(session.model).toBe('Sample');
  expect(itemAt(calls, 0).body).toEqual({
    title: 'Chat',
    metadata: { model: 'Sample', mode: 'text' },
  });
});

it('does not load a replacement on a different instance if the service restarts during unload', async () => {
  setApiServerInstance('first');
  const original = handler;
  handler = (path, method, body) => {
    if (path.endsWith('/unload')) {
      setApiServerInstance('second');
      return model;
    }
    if (path.endsWith('/load')) return model;
    return original(path, method, body);
  };
  const { operation_id } = await modelsApi.loadModel('Sample', null, 'auto', {
    replace_instance_id: 'old',
  });
  await vi.waitFor(() => expect(calls.some((c) => c.path.endsWith('/unload'))).toBe(true));
  await vi.waitFor(() =>
    expect(operationList().some((j) => j.id === operation_id && j.status === 'running')).toBe(
      false,
    ),
  );
  expect(calls.filter((c) => c.path.endsWith('/load'))).toHaveLength(0);
  expect(await getOperation(operation_id)).toBeUndefined();
});

it('discards delayed job progress when reconnecting to the same address', async () => {
  setApiServerInstance('first');
  const job = startOperation(
    'model.load',
    {},
    () => Promise.resolve({}),
    () => {
      setApiServerInstance('second');
      setApiServerInstance('first');
      return Promise.resolve(undefined);
    },
  );
  expect(await getOperation(job.id)).toBeUndefined();
  expect(operationList()).toHaveLength(0);
});

it('keeps shared analysis alive until the last caller leaves and allows an immediate retry', async () => {
  const observers: AbortSignal[] = [];
  const spy = vi.spyOn(modelObjects, 'analysis').mockImplementation(
    (_id, signal) =>
      new Promise((_resolve, reject) => {
        if (!signal) throw new Error('Expected a cancellation signal');
        observers.push(signal);
        signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), {
          once: true,
        });
      }),
  );
  const first = new AbortController();
  const last = new AbortController();
  const readers = [inspect(model.id, first.signal), inspect(model.id, last.signal)];
  expect(observers).toHaveLength(1);
  first.abort();
  await expect(readers[0]).rejects.toMatchObject({ name: 'AbortError' });
  expect(itemAt(observers, 0).aborted).toBe(false);
  last.abort();
  await expect(readers[1]).rejects.toMatchObject({ name: 'AbortError' });
  expect(itemAt(observers, 0).aborted).toBe(true);
  spy.mockRestore();
  expect(await inspect(model.id)).toEqual(inspection);
});

it('keeps the current model if replacement inspection fails', async () => {
  const original = handler;
  handler = (path, method, body) => {
    if (path.endsWith('/analysis')) throw new Error('Invalid checkpoint');
    return original(path, method, body);
  };
  await expect(
    modelsApi.loadModel('Sample', null, 'auto', { replace_instance_id: 'old' }),
  ).rejects.toThrow('Invalid checkpoint');
  expect(calls.filter((c) => c.path.endsWith('/unload'))).toHaveLength(0);
});

it('removes obsolete aliases before swaps, transfers and duplicate-name clears', async () => {
  const models = [
    { id: 'a', name: 'A' },
    { id: 'b', name: 'B' },
  ];
  const entries = new Map([
    ['old', 'a'],
    ['chat', 'a'],
    ['write', 'b'],
  ]);
  const writes: string[] = [];
  const sync = (aliases: Record<string, string>) =>
    applyModelAliases(models, aliases, {
      aliases: () => Promise.resolve([...entries].map(([alias, modelId]) => ({ alias, modelId }))),
      removeAlias: (alias) => {
        writes.push('-' + alias);
        entries.delete(alias);
        return Promise.resolve();
      },
      setAlias: (alias, id) => {
        expect(entries.has(alias)).toBe(false);
        writes.push('+' + alias);
        entries.set(alias, id);
        return Promise.resolve();
      },
    });
  expect(await sync({ A: 'chat', B: 'write' })).toEqual({ aliases: { A: 'chat', B: 'write' } });
  expect(writes).toEqual([]);
  expect(await sync({ A: ' write ', B: 'chat' })).toEqual({ aliases: { A: 'write', B: 'chat' } });
  expect(writes).toEqual(['-old', '-chat', '-write', '+write', '+chat']);
  expect(await sync({ A: '', B: 'write' })).toEqual({ aliases: { B: 'write' } });
  models.push({ id: 'c', name: 'B' });
  entries.set('extra', 'c');
  await expect(sync({ B: 'ambiguous' })).rejects.toThrow('unique');
  expect(await sync({ B: ' B ' })).toEqual({ aliases: {} });
  expect(entries.size).toBe(0);
  expect(await sync({ B: '' })).toEqual({ aliases: {} });
});

it('canonicalizes nested options and companion sets while retaining device order', () => {
  const a = { nested: { x: 1, y: true }, companionPaths: ['b', 'a'], deviceIds: ['1', '0'] };
  expect(canonicalJson(a)).toBe(
    canonicalJson({ ...a, nested: { y: true, x: 1 }, companionPaths: ['a', 'b'] }),
  );
  expect(canonicalJson(a)).not.toBe(canonicalJson({ ...a, nested: { x: 2, y: true } }));
  expect(canonicalJson(a)).not.toBe(canonicalJson({ ...a, deviceIds: ['0', '1'] }));
  expect(a.companionPaths).toEqual(['b', 'a']);
});

it('keeps slow companion preparation first and shares its reads across concurrent loads', async () => {
  const base = handler;
  const files = Promise.withResolvers<{ files: { path: string }[] }>();
  const pending = Promise.withResolvers<ModelDescription>();
  const load = vi.spyOn(modelObjects, 'load').mockReturnValue(pending.promise);
  handler = (path, method, body) => {
    if (path.startsWith('/api/models?')) return { models: [{ ...model, id: 'head' }] };
    if (path === '/api/models/head/files') return files.promise;
    return base(path, method, body);
  };
  const start = (paths: string[]) =>
    modelsApi.loadModel(model.id, 4096, 'auto', { gguf_companions: paths });
  try {
    const first = start(['head', '/other']),
      second = start(['/other', 'head']);
    const conflict = expect(modelsApi.loadModel(model.id, 8192)).rejects.toMatchObject({
      code: 'load_conflict',
    });
    await vi.waitFor(() => expect(calls.some((c) => c.path.endsWith('/files'))).toBe(true));
    expect(load).not.toHaveBeenCalled();
    files.resolve({ files: [{ path: '/head' }] });
    expect(await first).toEqual(await second);
    await conflict;
    expect(calls.filter((c) => c.path.endsWith('/files'))).toHaveLength(1);
    expect(calls.filter((c) => c.path.startsWith('/api/models?'))).toHaveLength(1);
    expect(load).toHaveBeenCalledTimes(1);
  } finally {
    pending.resolve(model);
  }
});

it('prefers exact runtime IDs even when another loaded model uses the ID as a name', async () => {
  const exact = { ...model, state: 'loaded' as const };
  const collision = { ...exact, name: model.id, id: 'other' };
  const list = [collision, exact];
  vi.spyOn(modelObjects, 'list').mockResolvedValue(list);
  const capabilities = vi.spyOn(modelObjects, 'capabilities').mockResolvedValue({});
  expect((await runtimeApi.runtimeCapabilities(model.id)).model).toBe(model.name);
  expect(capabilities).toHaveBeenCalledWith(model.id);
  expect(selectRuntime(list, model.id)).toBe(exact);
  expect(selectRuntime([collision, model], model.id)).toBeUndefined();
});

it('rejects an append response without a stored message', async () => {
  handler = () => ({ messages: [] });
  await expect(
    sessionsApi.appendMessage('s', 1, 'user', [{ type: 'text', text: 'hi' }]),
  ).rejects.toThrow('omitted the appended message');
});

it('rejects invalid download targets before contacting a repository', async () => {
  await expect(jobsApi.createJob('download.modelscope', {})).rejects.toThrow(
    'Missing download repository',
  );
  await expect(
    jobsApi.createJob('download.modelscope', { repo_id: 'owner/model', destination: {} }),
  ).rejects.toThrow('Invalid download directory');
  expect(calls).toHaveLength(0);
});

it('decodes HTTP metrics and separate usage into request snapshots even when telemetry is missing', async () => {
  const createdAt = '2026-01-01T00:00:00Z';
  const usage = { prompt_tokens: 60, completion_tokens: 21, total_tokens: 81 };
  handler = (path) => {
    if (path === '/api/models') return { models: [{ ...model, id: 'b' }] };
    expect(path).toBe('/api/metrics?limit=3');
    return {
      metrics: [
        {
          id: 1,
          modelId: 'a',
          createdAt: '2025-01-01T00:00:00Z',
          usage: null,
          metrics: { decode_ms: 100, prefill_ms: 200 },
        },
        { id: 2, modelId: 'a', createdAt, usage, metrics: null },
        {
          id: 3,
          modelId: 'b',
          createdAt,
          usage,
          metrics: {
            prefill_ms: 300,
            decode_ms: 1000,
            first_step_tokens: 1,
            finish_reason: 'stop',
          },
        },
      ],
    };
  };
  const all = await runtimeApi.runtimeMetrics(3);
  expect((await runtimeApi.runtimeMetrics(3, undefined, 2)).map((row) => row.sequence)).toEqual([
    3,
  ]);
  expect(all).toHaveLength(3);
  const first = itemAt(all, 0).values.last_request;
  expect(first?.id).toBe('1');
  expect(first?.decode_tps).toBeUndefined();
  expect(first?.prefill_tps).toBeUndefined();
  const rows = await runtimeApi.runtimeMetrics(3, undefined, 1);
  expect(rows).toMatchObject([
    {
      sequence: 2,
      instance_id: 'a',
      values: { last_request: { id: '2', ...usage, completed_at: Date.parse(createdAt) / 1000 } },
    },
    {
      sequence: 3,
      instance_id: 'b',
      model: model.name,
      values: {
        last_request: {
          id: '3',
          ...usage,
          decode_tps: 20,
          prefill_tps: 200,
          finish_reason: 'stop',
        },
      },
    },
  ]);
});

it('separates repository metadata for different server instances on the same address', async () => {
  let source = 'first';
  handler = () => ({
    provider: 'huggingface',
    repository: 'org/model',
    revision: 'main',
    files: [],
    description: source,
    tags: [],
    likes: 0,
    downloads: 0,
  });
  const read = () => modelsApi.hubModelInfo('huggingface', 'org/model', 'main');
  setApiServerInstance(source);
  expect((await read()).description).toBe(source);
  source = 'second';
  expect((await read()).description).toBe('first');
  setApiServerInstance(source);
  expect((await read()).description).toBe('second');
  expect(calls).toHaveLength(2);
});

it.each([
  [undefined, null],
  ['model_context_limit', 'model_limit'],
  ['device_memory_unavailable', 'memory_unavailable'],
  ['kv_memory_insufficient', 'memory_limit'],
  ['unknown', null],
])('maps native plan reason %s to %s', async (reason, expected) => {
  const base = handler;
  handler = (path, method, body) =>
    path.endsWith('/load-plan')
      ? { contextSize: 512, cacheMode: 'legacy', usable: !reason, reason }
      : base(path, method, body);
  const result = await modelsApi.modelLoadPlan(model.id, {
    reserve: 10,
    preallocate: false,
    streamed_jev: false,
  });
  expect(result.reason).toBe(expected);
});

it.each([false, true])(
  'replaces old context and QSA overrides in serialized settings (enabled=%s)',
  async (enabled) => {
    const base = handler;
    let settings: unknown = {
      pinned: true,
      contextSize: 4096,
      qsaKvBudgetBytes: 32,
      qsaKvRamBudgetBytes: 16,
    };
    handler = (path, method, body) => {
      if (path === '/api/models') return { models: [{ ...model, settings }] };
      if (path === '/api/models/configuration') return { defaults: {} };
      if (path.endsWith('/configuration')) {
        settings = body;
        return { ...model, settings };
      }
      return base(path, method, body);
    };
    const job = await runtimeApi.configureContext(null, model.id, undefined, {
      enabled,
      budget_bytes: 64,
      ram_budget_bytes: null,
    });
    await vi.waitFor(() =>
      expect(operationList().find((item) => item.id === job.id)?.status).toBe('succeeded'),
    );
    expect(settings).toMatchObject({ pinned: true, automaticContext: true });
    expect(settings).not.toHaveProperty('contextSize');
    expect(settings).not.toHaveProperty('qsaKvRamBudgetBytes');
    const policy = await runtimeApi.contextPolicy();
    expect(policy.model_overrides).toEqual({});
    if (enabled) {
      expect(settings).toHaveProperty('qsaKvBudgetBytes', 64);
      expect(policy.model_qsa_kv_offload?.[model.name]).toMatchObject({
        enabled: true,
        budget_bytes: 64,
      });
    } else {
      expect(settings).not.toHaveProperty('qsaKvBudgetBytes');
      expect(policy.model_qsa_kv_offload).toEqual({});
    }
  },
);

it('keeps simultaneous events from both models in a single snapshot', async () => {
  const time = '2026-01-01T00:00:00.000Z';
  handler = (path) => {
    if (path === '/api/models') return { models: [model, { ...model, id: 'model-b' }] };
    if (path === '/api/models/model-a/logs')
      return {
        logs: [
          { time, message: 'first' },
          { time, message: 'second' },
        ],
      };
    if (path === '/api/models/model-b/logs') return { logs: [{ time, message: 'new' }] };
    throw new Error(path);
  };
  const events = await runtimeApi.runtimeLogs(500);
  expect(events).toHaveLength(3);
  expect(events).toContainEqual(
    expect.objectContaining({ instance_id: 'model-b', message: 'new' }),
  );
});

it('does not query another server for model status when serving totals arrive late', async () => {
  handler = (path) => {
    if (path !== '/api/metrics/summary?scope=session') throw new Error(path);
    setApiServerInstance('next');
    return {};
  };
  await expect(runtimeApi.servingStatistics('session')).rejects.toMatchObject({
    name: 'AbortError',
  });
  expect(calls).toHaveLength(1);
});

it.each([true, false])(
  'replaces a saved QSA mode when configuring quantization (enabled=%s)',
  async (enabled) => {
    const base = handler;
    let settings: unknown;
    handler = (path, method, body) => {
      if (path === '/api/models')
        return { models: [{ ...model, settings: { qsaMode: 'affine8', pinned: true } }] };
      if (path.endsWith('/configuration')) {
        settings = body;
        return { ...model, settings };
      }
      return base(path, method, body);
    };
    const job = await runtimeApi.configureContext(4096, model.id, undefined, undefined, {
      enabled,
      bits: 4,
      algorithm: 'turboquant',
    });
    await vi.waitFor(() =>
      expect(operationList().find((item) => item.id === job.id)?.status).toBe('succeeded'),
    );
    expect(settings).toMatchObject({ pinned: true, contextSize: 4096 });
    if (enabled) {
      expect(settings).toHaveProperty('qsaMode', 'tq4');
      expect(settings).not.toHaveProperty('kvQuantizationBits');
    } else {
      expect(settings).toHaveProperty('kvQuantizationBits', 0);
      expect(settings).not.toHaveProperty('qsaMode');
    }
  },
);

it('aborts all readers of pending shared requests when the connection changes', async () => {
  const read = vi.fn(
    (signal: AbortSignal) =>
      new Promise<never>((_, reject) => {
        signal.addEventListener('abort', () => reject(new DOMException('Cancelled', 'AbortError')));
      }),
  );
  const readers = [cached('old', read), cached('old', read)];
  expect(read).toHaveBeenCalledTimes(1);
  setApiServerInstance('other');
  await expect(cached('old', () => Promise.resolve(42))).resolves.toBe(42);
  expect(read.mock.calls[0]?.[0].aborted).toBe(true);
  for (const reader of readers) await expect(reader).rejects.toMatchObject({ name: 'AbortError' });
});

it.each(['update', 'rewind', 'fork'])('stops %s before writing to a new server', async (action) => {
  vi.spyOn(sessionsApi, 'getSession').mockImplementation(async () => {
    await Promise.resolve();
    setApiServerInstance('new');
    return {
      id: 'a',
      model: 'm',
      mode: 'text',
      state: 'idle',
      revision: 1,
      runtime_instance_id: null,
      title: 'old',
      metadata: {},
      created_at: '',
      updated_at: '',
    };
  });
  vi.spyOn(sessionsApi, 'listMessages').mockImplementation(async () => {
    await Promise.resolve();
    setApiServerInstance('new');
    return [];
  });
  const pending =
    action === 'update'
      ? sessionsApi.updateSession('a', { title: 'new' })
      : action === 'rewind'
        ? sessionsApi.rewindSession('a', 1, 'm', false)
        : sessionsApi.forkSession('a', 'm');
  await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
  expect(calls).toHaveLength(0);
});

it('stops document metadata lookup when the document server changes', async () => {
  const request = vi.spyOn(client, 'request').mockImplementationOnce(() => {
    setApiServerInstance('new');
    return Promise.resolve({ text: 'old', createdAt: '' });
  });
  await expect(mediaApi.createDocument('a', 'doc')).rejects.toMatchObject({ name: 'AbortError' });
  expect(request).toHaveBeenCalledTimes(1);
});

it('retains native request_metrics_json in saved responses and normalizes MTP flags', async () => {
  const usage = { prompt_tokens: 48, completion_tokens: 10, total_tokens: 58 };
  const metrics = {
    prefill_tokens: 40,
    cached_tokens: 8,
    ttft_ms: 200,
    first_step_ms: 50,
    first_step_tokens: 1,
    prefill_ms: 100,
    prefill_tps: 400,
    multimodal_ms: 50,
    model_prefill_ms: 150,
    decode_ms: 1000,
    decode_tps: 10,
    generation_ms: 1200,
    generation_tps: 8.33,
    sampling: {
      max_tokens: 4096,
      temperature: 0.7,
      top_k: 20,
      top_p: 0.8,
      presence_penalty: 0,
      frequency_penalty: 0,
      repetition_penalty: 1,
      seed: -1,
      enable_thinking: true,
      enable_mtp: false,
      mtp_max_draft_tokens: 3,
    },
  };
  handler = () => ({
    requests: [
      { mtp_available: 1, mtp_used: 0, mtp_cycles: 0 },
      { mtp_available: 0 },
      { mtp_available: true, mtp_used: false, processor_ms: 42 },
      { mtp_available: 2 },
    ].map((flags, index) => ({
      requestId: String(index),
      state: 'completed',
      outputMessageIds: [],
      metrics: { ...metrics, ...flags, usage },
    })),
  });
  expect(await sessionsApi.listResponses('a', undefined, Promise.resolve([]))).toMatchObject([
    { usage, performance: { ...metrics, mtp_available: true, mtp_used: false, mtp_cycles: 0 } },
    { performance: { mtp_available: false } },
    { performance: { mtp_available: true, mtp_used: false, processor_ms: 42 } },
    { performance: null },
  ]);
});

it('rejects malformed session modes and performance data from stored history', async () => {
  handler = (path) =>
    path.endsWith('/requests')
      ? {
          requests: [
            {
              requestId: 'r',
              state: 'completed',
              outputMessageIds: [],
              metrics: { usage: { prompt_tokens: 'bad' }, sampling: 'bad' },
            },
          ],
        }
      : { metadata: { mode: 'bad' } };
  expect((await sessionsApi.getSession('a')).mode).toBe('text');
  expect(await sessionsApi.listResponses('a', undefined, Promise.resolve([]))).toMatchObject([
    { usage: null, performance: null },
  ]);
});
