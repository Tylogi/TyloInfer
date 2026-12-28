import { ServerError } from '../api/error.ts';
import { isKvBits, KV_ALLOCATIONS, KV_PLACEMENTS, QSA_MODES } from './kv.ts';
import { isRecord, record } from '../api/protocol.ts';
import type { KvQuantizationSettings } from '../api/runtime-settings.ts';
import type { ModelLoadContextSettings, QsaCacheMode } from '../api/load.ts';
import type { LoadOptions } from '../api/native.ts';

export const MAX_CONCURRENT_REQUESTS = 32;
export const MAX_PREFILL_CHUNK = 8192;
export const MAX_CONTEXT = 2147483647;
export const MIN_MANUAL_CONTEXT = 512;
export const defaultContextSize = (sparse?: boolean) => (sparse ? 262144 : 32768);
export function validateLoadOptions(options: LoadOptions, modelId?: string): void {
  const failure = loadOptionsIssue(options, modelId);
  if (failure) throw new ServerError(failure.status, failure.code, failure.message);
}
export function isQsaChoice(value: unknown): value is QsaCacheMode {
  return value === 'automatic' || value === 'affine8' || value === 'tq4' || value === 'adaptive';
}
export interface LoadContextDefaults extends ModelLoadContextSettings {
  context_size: number | null;
  automatic: boolean;
  jev_weights?: 'stream' | 'vram';
  jev_priority?: 'primary' | 'jev';
  continuous_batching?: number;
  deterministic?: boolean;
  kv_allocation?: 'safe' | 'streaming';
  yarn_enabled?: boolean;
  ssd_kv: boolean;
  ram_preallocated: boolean;
  vram_preallocated: boolean;
  kv_quantization: KvQuantizationSettings;
}

export interface LoadOptionsIssue {
  status: 400;
  code: 'unknown_model_setting' | 'invalid_model_setting' | 'conflicting_drafts';
  message: string;
}

const allowed = new Set([
  'contextSize',
  'maxConcurrentRequests',
  'prefillChunkSize',
  'yarn',
  'deviceIds',
  'moeGpuCacheGb',
  'kvQuantizationBits',
  'kvPlacement',
  'kvGpuBudgetBytes',
  'kvRamBudgetBytes',
  'prefixCache',
  'prefixCacheRamBytes',
  'prefixCacheDiskBytes',
  'qsaKvBudgetBytes',
  'qsaKvRamBudgetBytes',
  'draftModelId',
  'mtpModelId',
  'draftEnabled',
  'loadNativeMtp',
  'deterministic',
  'jevModelId',
  'jevPriority',
  'pinned',
  'idleTimeoutSeconds',
  'residentMemoryBytes',
  'kvAllocation',
  'kvRamPreallocated',
  'qsaMode',
  'automaticContext',
  'resetKv',
  'maxContextSize',
  'reservePercent',
  'kvVramPreallocated',
  'companionPaths',
  'streamLayerWeights',
]);

const positiveIntegers = new Set([
  'contextSize',
  'prefillChunkSize',
  'maxContextSize',
  'residentMemoryBytes',
]);
const booleans = new Set([
  'yarn',
  'prefixCache',
  'pinned',
  'kvRamPreallocated',
  'kvVramPreallocated',
  'automaticContext',
  'resetKv',
  'draftEnabled',
  'loadNativeMtp',
  'deterministic',
  'streamLayerWeights',
]);

function issue(
  message: string,
  code: LoadOptionsIssue['code'] = 'invalid_model_setting',
): LoadOptionsIssue {
  return { status: 400, code, message };
}

export function isAbsolutePath(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    value.length <= 4096 &&
    !/[\p{ASCII}&&\p{Cc}]/v.test(value) &&
    /^(?:\/(?!\/)|[A-Za-z]:[\\/])/.test(value)
  );
}

export function loadOptionsIssue(value: unknown, modelId?: string): LoadOptionsIssue | null {
  if (!isRecord(value)) return issue('Load options must be an object');
  for (const [key, item] of Object.entries(value)) {
    if (!allowed.has(key)) return issue(`Unknown model setting: ${key}`, 'unknown_model_setting');
    if (item === undefined) continue;
    if (
      positiveIntegers.has(key) &&
      (typeof item !== 'number' || !Number.isSafeInteger(item) || item < 1)
    )
      return issue(`${key} must be a positive integer`);
    if (
      (key === 'contextSize' || key === 'maxContextSize') &&
      typeof item === 'number' &&
      item > MAX_CONTEXT
    )
      return issue(`${key} exceeds the supported context limit`);
    if (key === 'prefillChunkSize' && typeof item === 'number' && item > MAX_PREFILL_CHUNK)
      return issue('Prefill chunk size must be 1-8192');
    if (
      key === 'reservePercent' &&
      (typeof item !== 'number' || !Number.isSafeInteger(item) || item < 0 || item > 90)
    )
      return issue('Memory reserve must be 0–90 percent');
    if (
      (key.endsWith('Bytes') || key === 'idleTimeoutSeconds') &&
      (typeof item !== 'number' || !Number.isSafeInteger(item) || item < 0)
    )
      return issue(`${key} must be a non-negative integer`);
    if (booleans.has(key) && typeof item !== 'boolean') return issue(`${key} must be boolean`);
    if (key === 'moeGpuCacheGb' && (typeof item !== 'number' || !Number.isFinite(item) || item < 0))
      return issue('moeGpuCacheGb must be non-negative');
    if (key === 'kvQuantizationBits' && item !== 0 && !isKvBits(item))
      return issue('Unsupported KV quantization precision');
    if (
      key === 'maxConcurrentRequests' &&
      (typeof item !== 'number' ||
        !Number.isSafeInteger(item) ||
        item < 1 ||
        item > MAX_CONCURRENT_REQUESTS)
    )
      return issue('Concurrent request limit must be 1–32');
    if (key === 'kvAllocation' && !KV_ALLOCATIONS.some((value) => item === value))
      return issue('Invalid KV allocation');
    if (key === 'qsaMode' && !QSA_MODES.some((value) => item === value))
      return issue('Invalid QSA mode');
    if (key === 'kvPlacement' && !KV_PLACEMENTS.some((value) => item === value))
      return issue('Invalid KV placement');
    if (
      key === 'deviceIds' &&
      (!Array.isArray(item) ||
        new Set(item).size !== item.length ||
        !item.every((id) => typeof id === 'string' && /^[A-Za-z0-9_-]+$/.test(id)))
    )
      return issue('deviceIds must contain distinct device identifiers');
    if (key === 'jevModelId' && (typeof item !== 'string' || !item || item === modelId))
      return issue('Jev requires another local model');
    if (
      key === 'jevPriority' &&
      ((item !== 'primary' && item !== 'jev') || value.jevModelId === undefined)
    )
      return issue('Jev priority requires a paired model and primary or jev');
    if (
      ['draftModelId', 'mtpModelId'].includes(key) &&
      item !== null &&
      (typeof item !== 'string' || !item || item === modelId)
    )
      return issue(`${key} requires another registered model`);
    if (
      key === 'companionPaths' &&
      (!Array.isArray(item) || item.length > 64 || !item.every(isAbsolutePath))
    )
      return issue('Companions must be at most 64 absolute server paths');
  }
  if (value.mtpModelId && value.draftModelId)
    return issue('Select either native MTP or an external draft model', 'conflicting_drafts');
  if (value.mtpModelId && value.loadNativeMtp === false)
    return issue('A native MTP head requires native MTP loading', 'conflicting_drafts');
  return null;
}

export function isLoadOptions(value: unknown, modelId?: string): value is LoadOptions {
  return loadOptionsIssue(value, modelId) === null;
}

export function withoutManualKv(saved: LoadOptions): LoadOptions {
  const rest = { ...saved };
  for (const field of [
    'kvPlacement',
    'kvRamPreallocated',
    'kvVramPreallocated',
    'reservePercent',
    'kvAllocation',
    'qsaMode',
    'kvQuantizationBits',
  ] as const)
    delete rest[field];
  return rest;
}

export const DEFAULT_LOAD_CONTEXT: LoadContextDefaults = {
  context_size: null,
  automatic: true,
  jev_weights: 'stream',
  ssd_kv: false,
  ram_preallocated: true,
  vram_preallocated: true,
  kv_quantization: { enabled: true, bits: 8, algorithm: 'turboquant' },
};

export function loadContextDefaults(value: unknown): LoadContextDefaults {
  const result = {
    ...DEFAULT_LOAD_CONTEXT,
    kv_quantization: { ...DEFAULT_LOAD_CONTEXT.kv_quantization },
  };
  if (!isRecord(value)) return result;
  if (
    typeof value.context_size === 'number' &&
    Number.isSafeInteger(value.context_size) &&
    value.context_size >= MIN_MANUAL_CONTEXT &&
    value.context_size <= MAX_CONTEXT
  )
    result.context_size = value.context_size;
  for (const field of [
    'automatic',
    'ssd_kv',
    'ram_preallocated',
    'vram_preallocated',
    'deterministic',
    'yarn_enabled',
  ] as const)
    if (typeof value[field] === 'boolean') result[field] = value[field];
  const kv = value.kv_quantization;
  if (isRecord(kv) && kv.enabled === true && isKvBits(kv.bits))
    result.kv_quantization.bits = kv.bits;
  if (value.jev_weights === 'stream' || value.jev_weights === 'vram')
    result.jev_weights = value.jev_weights;
  if (value.jev_priority === 'primary' || value.jev_priority === 'jev')
    result.jev_priority = value.jev_priority;
  if (value.kv_allocation === 'safe' || value.kv_allocation === 'streaming')
    result.kv_allocation = value.kv_allocation;
  const slots = value.continuous_batching;
  if (
    typeof slots === 'number' &&
    Number.isInteger(slots) &&
    slots >= 0 &&
    slots <= MAX_CONCURRENT_REQUESTS
  )
    result.continuous_batching = Math.max(1, slots);
  if (isQsaChoice(value.qsa_mode)) result.qsa_mode = value.qsa_mode;
  if (!result.ssd_kv) result.ram_preallocated = true;
  return result;
}

export function supportsYarnArchitecture(kind: unknown): boolean {
  return (
    typeof kind === 'string' && /^(?:qwen3_5(?:_moe)?|qwen4(?:_exp|_moe)?)(?:_text)?$/.test(kind)
  );
}

// Match configure_yarn in the native loader, including nested multimodal RoPE.
export function yarnLimits(config: Record<string, unknown>, architecture?: unknown) {
  const text = record(config.text_config ?? config.language_config ?? config);
  const kind = text.model_type ?? architecture ?? config.model_type;
  const params = record(text.rope_parameters ?? text.rope_scaling);
  const rope = record(params.full_attention ?? params);
  const type = rope.rope_type ?? rope.type ?? 'default';
  const context =
    type === 'yarn'
      ? (rope.original_max_position_embeddings ?? text.max_position_embeddings)
      : text.max_position_embeddings;
  const native =
    typeof context === 'number' && Number.isSafeInteger(context) && context > 0 ? context : null;
  const factor = rope.factor ?? 4;
  const maximum = native && typeof factor === 'number' ? Math.floor(native * factor) : 0;
  const supported =
    supportsYarnArchitecture(kind) &&
    (type === 'default' || type === 'yarn') &&
    native !== null &&
    maximum > native &&
    maximum <= MAX_CONTEXT;
  return {
    supported,
    native,
    maximum: supported ? maximum : native,
    factor: supported && typeof factor === 'number' ? factor : 1,
  };
}
