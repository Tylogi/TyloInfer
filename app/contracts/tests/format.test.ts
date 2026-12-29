import { remoteNodeView, remoteNodeInput } from '../format/connections.ts';
import { expect, it } from 'vitest';
import { ApiError } from '../api/error.ts';
import { errorMessage } from '../format/numbers.ts';
import { formatBytes, formatDuration, formatNumber } from '../format/numbers.ts';
import { directoryView } from '../format/directories.ts';
import { loadJobProgress } from '../format/load-progress.ts';
import { modelAliasMap, modelAliasPattern } from '../format/model-aliases.ts';
import {
  analysisView,
  artifactView,
  loadOptions,
  nativeCacheOptions,
  nativeLoadPolicy,
  nativeLoadSettings,
} from '../format/native.ts';
import { memoryPolicyPatch, memoryPolicyView } from '../format/policy.ts';
import {
  hasRuntime,
  instanceView,
  memoryView,
  selectRuntime,
  statusView,
  statusWithCapabilities,
} from '../format/runtime.ts';
import { metricSnapshot, resourceView, servingView } from '../format/telemetry.ts';
import { visionInputs } from '../rules/capabilities.ts';
import { prefixInventory, prefixText, updatePrefixOwners } from '../format/cache.ts';
import type { Hardware, ModelStatus } from '../api/native.ts';

const apiError = (
  code: string,
  message = '[Errno 48] address already in use',
  details: Record<string, unknown> = {},
) => new ApiError(409, { error: { code, message, details, retryable: false } });

it.each([
  'listener_port_conflict',
  'listener_port_in_use',
  'invalid_download_directory',
  'invalid_gguf_companion',
  'gguf_companion_required',
  'invalid_model_alias',
  'model_alias_conflict',
  'resident_budget_exhausted',
  'resident_budget_unsupported',
  'authentication_required',
  'qsa_kv_configuration_invalid',
])('localizes expected input errors without exposing %s or system diagnostics', (code) => {
  const error = apiError(code);
  for (const tr of [(zh: string, _en: string) => zh, (_zh: string, en: string) => en]) {
    const message = errorMessage(error, tr);
    expect(message).not.toContain(code);
    expect(message).not.toContain('Errno');
    expect(message.length).toBeGreaterThan(10);
  }
});

it('recognizes the legacy port collision and explains port range errors', () => {
  const tr = (_zh: string, en: string) => en;
  expect(errorMessage(apiError('listener_change_failed'), tr)).toBe(
    'Port is already in use. Choose another port.',
  );
  expect(
    errorMessage(
      apiError('invalid_request', 'request validation failed', {
        errors: [{ loc: ['body', 'port'] }],
      }),
      tr,
    ),
  ).toBe('Port must be an integer between 1 and 65535.');
});

it('preserves diagnostic codes for unexpected failures', () => {
  expect(
    errorMessage(apiError('unexpected_kernel_error', 'allocation failed'), (_zh, en) => en),
  ).toBe('unexpected_kernel_error: allocation failed');
  expect(errorMessage(new Error('unexpected problem'))).toBe('unexpected problem');
});

it('preserves native desktop string and message-object rejections', () => {
  const message = 'The Anthropic API port 8091 is already in use.';
  expect(errorMessage(message)).toBe(message);
  expect(errorMessage({ message })).toBe(message);
  for (const value of [null, undefined, '', '  ', {}, { message: 1 }]) {
    expect(errorMessage(value)).toBe('Unknown error');
  }
});

it('explains automatic KV capacity failure with the requested SSD alternative', () => {
  expect(errorMessage(apiError('kv_memory_insufficient'), (zh) => zh)).toBe(
    '可用显存和内存不足，请选择自动（启用SSD KV），这可能会拖慢长上下文时的速度并造成磁盘占用，或者降低上下文长度。',
  );
});

it('formats numbers, bytes, and durations without platform state', () => {
  expect(formatNumber(1234.5, 1)).toBe('1,234.5');
  expect(formatNumber('not a number')).toBe('--');
  expect(formatBytes(2 ** 30)).toBe('1 GB');
  expect(formatBytes(0)).toBe('--');
  expect(formatDuration(3661)).toBe('1h 1m');
  expect(formatDuration(0)).toBe('0m 0s');
});

it('projects directory and load progress data', () => {
  expect(
    directoryView({
      path: '/models/family',
      parent: '/models',
      modelCount: 2,
      files: [{ name: 'weights.gguf', bytes: 12 }],
      directories: [{ path: '/models/family/a', name: 'a' }],
      shortcuts: [{ path: '/models/family/b', name: 'b' }],
    }),
  ).toEqual({
    current_id: '/models/family',
    current_path: '/models/family',
    current_name: 'family',
    parent_id: '/models',
    model_file_count: 2,
    can_open_directory: true,
    data: [{ id: '/models/family/a', name: 'a', model_file_count: 0 }],
    shortcuts: [{ id: '/models/family/b', name: 'b', model_file_count: 0 }],
    files: [{ name: 'weights.gguf', byte_size: 12 }],
  });
  expect(loadJobProgress({ completed: 2, total: 4 })).toEqual({
    progress: 0.5,
    progress_data: { completed: 2, total: 4, completed_layers: 2, total_layers: 4 },
  });
  expect(loadJobProgress({ completed: 1, total: 2, phase: 'experts' })).toEqual({
    progress: 0.5,
    progress_data: { completed: 1, total: 2, phase: 'experts' },
  });
});

it('reports the same alias length limit that the validator enforces', () => {
  expect(modelAliasPattern.test('a'.repeat(128))).toBe(true);
  expect(modelAliasPattern.test('a'.repeat(129))).toBe(false);
  const error = apiError('invalid_model_alias');
  expect(errorMessage(error, (zh) => zh)).toContain('128');
  expect(errorMessage(error, (_zh, en) => en)).toContain('128');
});

it('maps model aliases without coupling to a store', () => {
  const models = [
    { id: 'one', name: 'Model One' },
    { id: 'two', name: 'Model Two' },
  ];
  expect(
    modelAliasMap(models, [
      { alias: 'first', modelId: 'one' },
      { alias: 'Model Two', modelId: 'two' },
    ]),
  ).toEqual({ 'Model One': 'first' });
});

const model: ModelStatus = {
  id: 'model-1',
  name: 'Model One',
  source: 'local',
  format: 'gguf',
  bytes: 128,
  state: 'loaded',
  activeRequests: 1,
  settings: { contextSize: 1024, deviceIds: ['0'], pinned: true },
  runtime: {
    instance_id: 'instance-1',
    backend: 'cuda',
    max_context: 1024,
    context_capacity: 2048,
    resident_bytes: 512,
    qsa_kv_offload_supported: true,
    kv_quantization_supported: true,
    kv_memory_supported: true,
    kv_cache_bytes: 64,
    gpu_0_resident_bytes: 256,
  },
};

it('normalizes native load settings and projects analysis metadata', () => {
  expect(
    loadOptions({
      context_size: 2048,
      pin: true,
      kv_memory: { placement: 'ram' },
      kv_quantization: { bits: 4 },
      qsa_kv_offload: { budget_bytes: 64 },
    }),
  ).toMatchObject({
    contextSize: 2048,
    pinned: true,
    kvPlacement: 'ram',
    kvQuantizationBits: 4,
    qsaKvBudgetBytes: 64,
  });
  expect(
    nativeCacheOptions({ kvQuantizationBits: 4, kvPlacement: 'auto' }, false, 'llama'),
  ).toMatchObject({ kvQuantizationBits: 4, kvPlacement: 'auto' });
  expect(
    nativeLoadPolicy(
      {
        automatic: false,
        context_size: 2048,
        ssd_kv: false,
        ram_preallocated: true,
        vram_preallocated: false,
        kv_quantization: { enabled: true, bits: 4, algorithm: 'turboquant' },
        deterministic: true,
      },
      true,
    ),
  ).toMatchObject({ context_management: { context_size: 2048 }, deterministic: true });
  expect(
    nativeLoadSettings(
      {},
      { context_size: null, mtp_artifact_id: 'draft' },
      { default_context_size: 4096, context_capacity: 8192 },
    ),
  ).toMatchObject({ contextSize: 4096, automaticContext: true, draftEnabled: true });

  const analysis = analysisView(
    {
      ...model,
      summary: undefined,
    },
    {
      architecture: 'llama',
      config: {
        model_type: 'llama',
        max_position_embeddings: 128,
        num_hidden_layers: 1,
        hidden_size: 2,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        head_dim: 2,
      },
      tensors: {
        'model.block.0.attention.q.weight': {
          shape: [1, 2],
          parameters: 2,
          nbytes: 4,
          category: 'attention',
          projection: 'q',
          dtype: 'F16',
          layer: 0,
        },
      },
    },
  );
  expect(analysis.model_id).toBe('model-1');
  expect(analysis.tensors[0]?.stored_bytes).toBe(4);
  expect(artifactView({ ...model, summary: undefined }).asset_kind).toBe('model');
});

it('keeps clear operations but drops malformed native options and tensor dimensions', () => {
  expect(
    loadOptions({
      context_size: 'auto',
      pin: 'false',
      device_ids: ['0', 1],
      dflash2_artifact_id: 2,
      mtp_artifact_id: null,
      idle_ttl_seconds: null,
      gguf_companions: ['projector-id'],
      kv_memory: { allocation: 'invalid', placement: 'remote' },
      context_management: { precision: 5, qsa_mode: 'bad', reserve_percent: NaN },
    }),
  ).toEqual({ mtpModelId: null, idleTimeoutSeconds: 0, companionPaths: ['projector-id'] });
  const analysis = analysisView(model, { tensors: { invalid: { shape: [1, '2'] } } });
  expect(analysis.tensors[0]?.shape).toEqual([]);
});

it('uses only typed capability fields and keeps legacy image availability', () => {
  const health = { vision_available: true, model_type: 'legacy' };
  expect(visionInputs(health).image_input).toBe(true);
  const profile = {
    architecture_family: [],
    media_processor: 1,
    features: { image_input: 'false', video_input: true },
  };
  expect(visionInputs({ ...health, video_available: true, model_capabilities: profile })).toEqual({
    image_input: false,
    video_input: true,
    interleaved_vision: false,
    architecture: 'legacy',
  });
});

it('keeps valid native activity when other telemetry rows are malformed', () => {
  const request = {
    id: 'a',
    phase: 'generating',
    processed_tokens: 1,
    generated_tokens: 2,
    prefill_tps: 3,
    decode_tps: 4,
    elapsed_seconds: 1,
    updated_at: 5,
  };
  const expert = { id: 'e', device: 0, layer: 1, sampled: true, heat: [0.8], resident: [1] };
  const activity = {
    instance_id: model.id,
    model: model.name,
    state: 'loaded',
    active_requests: 1,
    queued_requests: 0,
    sample_age_seconds: 0,
    requests: [request, { ...request, decode_tps: NaN }],
    experts: [expert, { ...expert, heat: [Infinity] }],
  };
  const sample = { ...model, runtime: { activity, last_request: { id: 'incomplete' } } };
  expect(servingView({}, [sample], 'session', '2026-01-01').activity[0]).toMatchObject({
    requests: [request],
    experts: [expert],
    last_request: null,
  });
});

it('projects runtime, policy, telemetry, and cache data', () => {
  const hardware: Hardware = {
    backend: 'cuda',
    cpuName: 'cpu',
    cpuCores: 8,
    memoryArchitecture: 'discrete',
    host: { totalBytes: 1000, availableBytes: 400 },
    devices: [{ id: '0', name: 'gpu', totalBytes: 2000, availableBytes: 1000, unified: false }],
  };
  expect(hasRuntime(model)).toBe(true);
  expect(() => instanceView({ ...model, state: 'unloaded' })).toThrow('no runtime instance');
  expect(statusView({ ...model, state: 'deleted' }, hardware).runtime_state).toBe('idle');
  const partial = statusWithCapabilities(model, { model_capabilities: { features: {} } });
  expect(statusView(partial, hardware).model_capabilities).toBeUndefined();
  expect(selectRuntime([model], 'model-1')).toBe(model);
  expect(memoryView({ kv_cache_bytes: 8, gpu_0_resident_bytes: 16 })).toMatchObject({
    kv_bytes: 8,
    devices: [{ device_id: '0', resident_bytes: 16 }],
  });
  expect(instanceView(model)).toMatchObject({ state: 'busy', backend: 'cuda', devices: ['0'] });
  expect(statusWithCapabilities(model, { vision_available: true }).runtime).toMatchObject({
    vision_available: true,
  });
  expect(statusView(model, hardware)).toMatchObject({
    runtime_state: 'busy',
    backend: 'cuda',
    device_memory_total_bytes: 2000,
  });
  expect(
    memoryPolicyPatch({
      model_limit_bytes: 100,
      prefix_directory: '/cache',
      total_limit_bytes: null,
    }),
  ).toEqual({ weightBytes: 100, cacheDirectory: '/cache', residentBytes: null });
  expect(
    memoryPolicyView(
      {
        mtpEnabled: true,
        residentBytes: null,
        weightBytes: 100,
        prefixHotBytes: null,
        prefixRamBytes: null,
        prefixDiskBytes: null,
        cacheDirectory: null,
      },
      hardware,
      [model],
    ),
  ).toMatchObject({ model_limit_bytes: 100, automatic_total_limit_bytes: 1512 });
  expect(
    resourceView(hardware, {
      sampledAt: 1000,
      intervalMs: 500,
      cpuPercent: 25,
      gpuPercent: { '0': 50 },
    }),
  ).toMatchObject({ sampled_at: 1, interval_seconds: 0.5, gpus: [{ utilization_percent: 50 }] });
  expect(
    servingView(
      { requests: 1, promptTokens: 10, completionTokens: 4, prefillMs: 5, decodeMs: 10 },
      [model],
      'session',
      '1970-01-01T00:00:01.000Z',
    ),
  ).toMatchObject({ started_at: 1, totals: { completed_requests: 1, prompt_tokens: 10 } });

  const page = {
    bytes: 8,
    count: 1,
    namespaces: ['ns'],
    entries: [
      {
        namespace: 'ns',
        id: 'entry',
        parent: '',
        tokens: 2,
        prefixTokens: 2,
        completeChain: true,
        payloadBytes: 8,
        bytes: 8,
        textAvailable: true,
        lastUsedAt: '2026-01-01',
      },
    ],
    matched: 1,
    offset: 0,
    limit: 500,
    textSearchUnavailable: false,
  };
  const owners = new Map([['stale', 'other']]);
  updatePrefixOwners(owners, [{ model, page, entries: [] }]);
  expect([...owners]).toEqual([['ns', model.id]]);
  owners.set('untouched', 'other');
  updatePrefixOwners(owners, [], 'ns');
  expect([...owners]).toEqual([['untouched', 'other']]);
  const text = { text: 'abc', tokens: 8, characters: 10 };
  expect(prefixText(text, 2)).toMatchObject({
    available: true,
    total_tokens: 8,
    offset: 2,
    next_offset: 5,
  });
  expect(prefixText(text, 7).next_offset).toBeNull();
  const pages = [{ model, page, entries: page.entries }];
  expect(prefixInventory(pages)).toMatchObject({
    total_bytes: 8,
    matched_blocks: 1,
    data: [{ id: 'ns', prefixes: 1 }],
  });
});

it('maps remote model names, health and key environment consistently', () => {
  const input = { name: 'test', url: 'http://localhost', enabled: true, api_key_env: 'NODE_KEY' };
  const node = remoteNodeInput(input, 'node');
  expect(node).toEqual({
    id: 'node',
    name: 'test',
    url: input.url,
    enabled: true,
    keyEnvironment: 'NODE_KEY',
  });
  expect(
    remoteNodeView({
      ...node,
      models: { local: 'remote' },
      health: { healthy: true, checkedAt: 'today' },
    }),
  ).toMatchObject({ ...input, models: ['local'], healthy: true, last_checked_at: 'today' });
});

it('clears inherited QSA on explicit precision and preserves explicit modes', () => {
  const saved = { qsaMode: 'affine8' } as const;
  expect(
    { ...saved, ...loadOptions({ context_management: { precision: 4 } }) }.qsaMode,
  ).toBeUndefined();
  expect(
    { ...saved, ...loadOptions({ context_management: { precision: 4, qsa_mode: 'adaptive' } }) }
      .qsaMode,
  ).toBe('auto');
  expect({ ...saved, ...loadOptions({ context_size: 1024 }) }.qsaMode).toBe('affine8');
});
it.each([
  [30, undefined, 70],
  [110, undefined, 0],
  [30, 45, 45],
] as const)(
  'excludes %s cached tokens unless prefill is explicit (%s)',
  (cached, processed, expected) => {
    const row = {
      id: 1,
      modelId: 'a',
      createdAt: '',
      usage: {
        prompt_tokens: 100,
        total_tokens: 100,
        completion_tokens: 0,
        prompt_tokens_details: { cached_tokens: cached },
      },
      metrics: { prefill_ms: 1000, prefill_tokens: processed, cached_tokens: 1 },
    };
    expect(metricSnapshot(row, []).values.last_request?.prefill_tps).toBe(expected);
  },
);
