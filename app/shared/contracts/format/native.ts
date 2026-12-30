import type { CacheProfile, ModelDescription, LoadOptions } from '../api/native.ts';
import {
  isKvBits,
  KV_ALLOCATIONS,
  KV_PLACEMENTS,
  QSA_MODES,
  nativeKvPrecisions,
  supportsKvPlacement,
  supportsKvAllocation,
  supportsQsa,
  type KvBackend,
} from '../rules/kv.ts';
import { withoutManualKv, type LoadContextDefaults } from '../rules/load-context.ts';
import type { CheckpointAnalysis, ModelArtifact } from '../api/models.ts';
import { isRecord, record } from '../api/protocol.ts';

export type ObjectValue = Record<string, unknown>;
export { record };
export const isFiniteNumber = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);
export const isNumberArray = (value: unknown): value is number[] =>
  Array.isArray(value) && value.every(isFiniteNumber);
const isStringArray = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((item) => typeof item === 'string');
export const numeric = (value: unknown, fallback = 0): number =>
  isFiniteNumber(value) ? value : fallback;
export const text = (value: unknown, fallback = ''): string =>
  typeof value === 'string' ? value : fallback;

export function storedTensors(inspection: ObjectValue): [string, ObjectValue][] {
  const storage = record(inspection.tensors);
  return Object.entries(storage)
    .filter(([name]) => {
      const member = /^(.*\.mlp\.experts\.)\d+\.(.+)$/.exec(name);
      return !member?.[1] || !member[2] || !Object.hasOwn(storage, member[1] + member[2]);
    })
    .map(([name, tensor]) => [name, record(tensor)]);
}

export function loadOptions(body: ObjectValue): LoadOptions {
  const context = record(body.context_management),
    memory = record(body.kv_memory);
  const quant = record(body.kv_quantization ?? context.kv_quantization),
    qsa = record(body.qsa_kv_offload);
  const result: LoadOptions = {};
  if (body.context_size === null) result.contextSize = undefined;
  else if (isFiniteNumber(body.context_size)) result.contextSize = body.context_size;
  if (body.context_size === null || result.contextSize !== undefined)
    result.automaticContext = body.context_size === null;
  if (isFiniteNumber(body.prefill_chunk_size)) result.prefillChunkSize = body.prefill_chunk_size;
  const pinned = body.pin ?? body.pinned;
  if (typeof pinned === 'boolean') result.pinned = pinned;
  if (body.idle_ttl_seconds === null || isFiniteNumber(body.idle_ttl_seconds))
    result.idleTimeoutSeconds = body.idle_ttl_seconds ?? 0;
  if (isStringArray(body.device_ids)) result.deviceIds = body.device_ids;
  if (typeof body.dflash2_artifact_id === 'string' || body.dflash2_artifact_id === null)
    result.draftModelId = body.dflash2_artifact_id;
  if (typeof body.mtp_artifact_id === 'string' || body.mtp_artifact_id === null)
    result.mtpModelId = body.mtp_artifact_id;
  const enabled = body.mtp_enabled ?? body.dflash2_enabled;
  if (typeof enabled === 'boolean') result.draftEnabled = enabled;
  if (typeof body.load_native_mtp === 'boolean') result.loadNativeMtp = body.load_native_mtp;
  if (typeof body.deterministic === 'boolean') result.deterministic = body.deterministic;
  if (isStringArray(body.gguf_companions)) result.companionPaths = body.gguf_companions;
  if (typeof body.yarn_enabled === 'boolean') result.yarn = body.yarn_enabled;
  if (isFiniteNumber(body.continuous_batching))
    result.maxConcurrentRequests = body.continuous_batching;
  if (body.jev_priority === 'primary' || body.jev_priority === 'jev')
    result.jevPriority = body.jev_priority;
  if (body.jev_weights === 'stream' || body.jev_weights === 'vram')
    result.streamLayerWeights = body.jev_weights === 'stream';
  if (isFiniteNumber(context.reserve_percent)) result.reservePercent = context.reserve_percent;
  const ram = context.ram_preallocated ?? memory.ram_preallocated;
  if (typeof ram === 'boolean') result.kvRamPreallocated = ram;
  if (typeof context.vram_preallocated === 'boolean')
    result.kvVramPreallocated = context.vram_preallocated;
  const allocation = KV_ALLOCATIONS.find(
    (item) => item === (body.kv_allocation ?? memory.allocation),
  );
  if (allocation) result.kvAllocation = allocation;
  const placement = KV_PLACEMENTS.find((item) => item === memory.placement);
  if (placement) result.kvPlacement = placement;
  else if (typeof context.ssd_kv === 'boolean')
    result.kvPlacement = context.ssd_kv ? 'auto_ssd' : 'auto';
  const bits = context.precision ?? (quant.enabled === false ? 0 : quant.bits);
  if (bits === 0 || isKvBits(bits)) {
    result.kvQuantizationBits = bits;
    result.qsaMode = undefined;
  }
  if (context.qsa_mode === 'adaptive') result.qsaMode = 'auto';
  else if (context.qsa_mode === 'automatic') result.qsaMode = 'affine8';
  else {
    const mode = QSA_MODES.find((item) => item === context.qsa_mode);
    if (mode) result.qsaMode = mode;
  }
  // Explicit undefined clears a saved override when the merged settings are serialized.
  if (qsa.enabled === false) {
    result.qsaKvBudgetBytes = undefined;
    result.qsaKvRamBudgetBytes = undefined;
  } else {
    if (isFiniteNumber(qsa.budget_bytes)) result.qsaKvBudgetBytes = qsa.budget_bytes;
    if (qsa.ram_budget_bytes === null) result.qsaKvRamBudgetBytes = undefined;
    else if (isFiniteNumber(qsa.ram_budget_bytes))
      result.qsaKvRamBudgetBytes = qsa.ram_budget_bytes;
  }
  return result;
}

export function nativeCacheOptions(
  options: LoadOptions,
  qsa: boolean,
  architecture: unknown,
  decision = false,
  backend: KvBackend = 'metal',
): LoadOptions {
  const result = { ...options };

  if (result.kvPlacement && !supportsKvPlacement(backend, result.kvPlacement))
    result.kvPlacement = 'auto';
  if (result.kvAllocation && !supportsKvAllocation(backend, result.kvAllocation))
    delete result.kvAllocation;
  if (
    !qsa ||
    !supportsQsa(backend) ||
    result.kvPlacement === 'vram' ||
    result.kvAllocation === 'dynamic'
  ) {
    delete result.qsaMode;
    const precisions = nativeKvPrecisions(architecture, decision, backend);
    if (!precisions.length) {
      result.kvQuantizationBits = 0;
      result.kvPlacement = 'auto';
      result.kvRamPreallocated = true;
    } else if (result.kvQuantizationBits && !precisions.includes(result.kvQuantizationBits)) {
      result.kvQuantizationBits = precisions[0];
    }
    return result;
  }
  if (result.qsaMode && result.qsaMode !== 'legacy') delete result.kvQuantizationBits;
  if (result.kvQuantizationBits === 8 || result.kvQuantizationBits === 4) {
    result.qsaMode = result.kvQuantizationBits === 8 ? 'affine8' : 'tq4';
    delete result.kvQuantizationBits;
  }
  return result;
}

export function nativeLoadPolicy(context: LoadContextDefaults, decision = false) {
  return {
    ...(decision ? { jev_weights: context.jev_weights, jev_priority: context.jev_priority } : {}),
    ...(!context.automatic ? { context_management: context } : {}),
    ...(context.deterministic !== undefined ? { deterministic: context.deterministic } : {}),
    ...(context.continuous_batching !== undefined
      ? { continuous_batching: context.continuous_batching }
      : {}),
    ...(context.kv_allocation ? { kv_allocation: context.kv_allocation } : {}),
    ...(context.yarn_enabled !== undefined ? { yarn_enabled: context.yarn_enabled } : {}),
  };
}

export function nativeLoadSettings(
  saved: LoadOptions,
  body: ObjectValue,
  model: { sparse_attention?: boolean },
): LoadOptions {
  const quick = body.context_size === undefined && !body.context_management;
  const resetKv = !quick && !body.context_management;
  const defaults: LoadOptions = quick
    ? { ...saved }
    : { ...(resetKv ? withoutManualKv(saved) : saved), qsaMode: undefined, kvQuantizationBits: 8 };
  if (resetKv) defaults.resetKv = true;
  if (!defaults.qsaMode) defaults.kvQuantizationBits ??= 8;
  const overrides = loadOptions(body);
  const options = { ...defaults, ...overrides };
  if (
    body.mtp_enabled === undefined &&
    (overrides.draftModelId || overrides.mtpModelId !== undefined)
  )
    options.draftEnabled = true;
  if (body.context_size === null) delete options.contextSize;
  if (model.sparse_attention && !body.context_management) options.kvPlacement ??= 'auto_ssd';
  return options;
}

export function nativeCacheProfile(value: ObjectValue): CacheProfile | null {
  const profile = value.cache_profile;
  return isCacheProfile(profile) ? profile : null;
}

function isCacheProfile(value: unknown): value is CacheProfile {
  return (
    isRecord(value) &&
    isFiniteNumber(value.max_context) &&
    isFiniteNumber(value.fixed_bytes) &&
    Array.isArray(value.components) &&
    value.components.every(
      (row: unknown) =>
        isRecord(row) && isFiniteNumber(row.bytes_per_row) && isFiniteNumber(row.tokens_per_row),
    ) &&
    Array.isArray(value.fixed_components) &&
    value.fixed_components.every(
      (row: unknown) => isRecord(row) && typeof row.name === 'string' && isFiniteNumber(row.bytes),
    )
  );
}

export function analysisView(model: ModelDescription, value: ObjectValue): CheckpointAnalysis {
  const optionalNumber = (v: unknown) => (isFiniteNumber(v) ? v : undefined);
  const config = record(value.config),
    c = record(config.text_config ?? config);
  const tensors = storedTensors(value).map(([name, raw]) => {
    const t = record(raw),
      shape = isNumberArray(t.shape) ? t.shape : [];
    const parameters = numeric(
      t.parameters,
      shape.reduce((a, b) => a * b, 1),
    );
    const bytes = numeric(t.nbytes);
    return {
      name,
      shape,
      category: text(t.category, 'other'),
      projection: text(t.projection, name),
      layer: typeof t.layer === 'number' ? t.layer : null,
      parameters,
      stored_bytes: bytes,
      bpw: parameters ? (8 * bytes) / parameters : null,
      format: text(t.dtype ?? t.encoding, model.format),
    };
  });
  const parameters = tensors.reduce((n, t) => n + t.parameters, 0),
    bytes = tensors.reduce((n, t) => n + t.stored_bytes, 0);
  const projections = new Map<
    string,
    {
      name: string;
      category: string;
      parameters: number;
      stored_bytes: number;
      average_bpw: number | null;
      tensor_count: number;
      formats: string[];
    }
  >();
  const layers = new Map<
    number,
    {
      layer: number;
      attention_type: string;
      parameters: number;
      stored_bytes: number;
      average_bpw: number | null;
    }
  >();
  for (const t of tensors) {
    const key = `${t.category}:${t.projection}`;
    const p = projections.get(key) ?? {
      name: t.projection,
      category: t.category,
      parameters: 0,
      stored_bytes: 0,
      average_bpw: null,
      tensor_count: 0,
      formats: [],
    };
    p.parameters += t.parameters;
    p.stored_bytes += t.stored_bytes;
    p.tensor_count++;
    p.average_bpw = p.parameters ? (p.stored_bytes * 8) / p.parameters : null;
    if (!p.formats.includes(t.format)) p.formats.push(t.format);
    projections.set(key, p);
    if (t.layer !== null) {
      const l = layers.get(t.layer) ?? {
        layer: t.layer,
        attention_type: '',
        parameters: 0,
        stored_bytes: 0,
        average_bpw: null,
      };
      l.parameters += t.parameters;
      l.stored_bytes += t.stored_bytes;
      if (t.category === 'gdn') l.attention_type = 'GDN';
      if (t.category === 'attention')
        l.attention_type = value.sparse_attention
          ? 'QSA'
          : c.num_key_value_heads === 1
            ? 'MQA'
            : c.num_key_value_heads === c.num_attention_heads
              ? 'MHA'
              : 'GQA';
      l.average_bpw = l.parameters ? (l.stored_bytes * 8) / l.parameters : null;
      layers.set(t.layer, l);
    }
  }
  const experts = (Array.isArray(value.experts) ? value.experts : []).map((raw) => {
    const e = record(raw);
    return {
      layer: numeric(e.layer),
      expert: numeric(e.expert),
      projection: text(e.projection),
      parameters: numeric(e.parameters),
      granularity: text(e.granularity),
      stored_bytes: numeric(e.storedBytes),
      bpw: numeric(e.bitsPerWeight),
      format: text(record(record(value.tensors)[text(e.tensor)]).dtype),
    };
  });
  return {
    cache_profile: nativeCacheProfile(value),
    model_id: model.id,
    name: model.name,
    architecture: text(c.model_type ?? value.architecture),
    format: model.format ?? '',
    complete: true,
    layer_count: numeric(c.num_hidden_layers, layers.size),
    hidden_size: optionalNumber(c.hidden_size) ?? null,
    attention_heads: optionalNumber(c.num_attention_heads) ?? null,
    kv_heads: optionalNumber(c.num_key_value_heads) ?? null,
    head_dim: optionalNumber(c.head_dim) ?? null,
    linear_key_heads: optionalNumber(c.linear_num_key_heads) ?? null,
    linear_value_heads: optionalNumber(c.linear_num_value_heads) ?? null,
    expert_count: numeric(c.num_experts ?? c.n_routed_experts),
    experts_per_token: optionalNumber(c.num_experts_per_tok) ?? null,
    parameters,
    stored_bytes: bytes || model.bytes,
    average_bpw: parameters ? (bytes * 8) / parameters : null,
    attention_distribution: Object.fromEntries(
      [...new Set([...layers.values()].map((l) => l.attention_type).filter(Boolean))].map(
        (kind) => [
          kind,
          [...layers.values()].filter((l) => l.attention_type === kind).map((l) => l.layer),
        ],
      ),
    ),
    projections: [...projections.values()],
    layers: [...layers.values()].sort((a, b) => a.layer - b.layer),
    experts,
    tensors,
    graph: {
      ...record(value.graph),
      hc_count: c.hc_count,
      has_ple: tensors.some((t) => t.category === 'ple'),
      has_shared_expert: tensors.some((t) => t.category === 'shared_expert'),
    },
    advanced: {
      max_context: optionalNumber(c.max_position_embeddings),
      vocab_size: optionalNumber(c.vocab_size),
      ffn_hidden_size: optionalNumber(c.intermediate_size),
      rope_theta: optionalNumber(c.rope_theta),
      expert_hidden_size: optionalNumber(c.moe_intermediate_size),
      shared_expert_hidden_size: optionalNumber(c.shared_expert_intermediate_size),
      hc_count: optionalNumber(c.hc_count),
      hc_lowrank: optionalNumber(c.hc_lowrank),
      ffn_activation: typeof c.hidden_act === 'string' ? c.hidden_act : undefined,
      indexer_query_heads: optionalNumber(c.indexer_n_heads),
      indexer_kv_heads: optionalNumber(c.indexer_kv_heads),
      indexer_head_dim: optionalNumber(c.indexer_head_dim ?? c.index_head_dim),
      compression_stride: optionalNumber(c.indexer_compress_ratio),
      active_tokens: optionalNumber(c.indexer_budget),
      linear_key_head_dim: optionalNumber(c.linear_key_head_dim),
      linear_value_head_dim: optionalNumber(c.linear_value_head_dim),
      linear_conv_kernel: optionalNumber(c.linear_conv_kernel_dim),
      ple_layer_ids: Array.isArray(c.ple_layer_ids)
        ? c.ple_layer_ids.filter(Number.isInteger)
        : undefined,
      rms_norm_eps: optionalNumber(c.rms_norm_eps),
      rope_partial_factor: optionalNumber(c.partial_rotary_factor),
    },
    warnings: Array.isArray(value.warnings) ? value.warnings.map(String) : [],
  };
}

export function artifactView(model: ModelDescription): ModelArtifact {
  const { summary, gguf, settings } = model;
  const draft = /(?:^|[-_])(dflash2?|dspark|dfly2)(?:[-_]|$)/i.exec(model.name);
  const kind = summary?.assetKind;
  const assetKind =
    gguf?.component ??
    (kind === 'model' ||
    kind === 'ple' ||
    kind === 'engram' ||
    kind === 'dflash2' ||
    kind === 'mtp' ||
    kind === 'mmproj'
      ? kind
      : draft
        ? 'dflash2'
        : /(?:^|[-_])engram(?:[-_]|$)/i.test(model.name)
          ? 'engram'
          : /^(?:ngram|ple)(?:[-_]|$)/i.test(model.name)
            ? 'ple'
            : 'model');
  const weights = summary?.weights;
  const complete = !model.inspectionError;
  return {
    id: model.id,
    name: model.name,
    architecture: summary?.architecture ?? '',
    format: model.format === 'safetensors' ? 'hf' : model.format === 'gguf' ? 'gguf' : 'tq',
    asset_kind: assetKind,
    dflash2_target: summary?.draftTarget || (draft ? model.name.slice(0, draft.index) : null),
    native_mtp_draft: settings.mtpModelId,
    dflash2_draft: settings.draftModelId,
    native_mtp_loading: settings.loadNativeMtp,
    deterministic: settings.deterministic,
    has_native_mtp:
      assetKind === 'model' &&
      !settings.mtpModelId &&
      !!(gguf?.hasNativeMtp ?? summary?.hasNativeMtp),
    projector_id: gguf?.projectorId,
    mtp_ids: gguf?.mtpIds,
    gguf_companion_required: summary?.companionRequired,
    total_bytes: model.bytes,
    shard_count: gguf?.shards ?? summary?.shards ?? 1,
    tensor_count: summary?.tensorCount ?? 0,
    record_count: summary?.tensorCount ?? 0,
    dtypes: summary?.dtypes ?? [],
    complete,
    loadable: complete && model.source === 'local' && assetKind === 'model',
    modified_at: '',
    context_capacity: summary?.contextCapacity,
    ssd_ple_bytes: summary?.pleBytes,
    yarn_context_capacity: summary?.yarn?.supported ? summary.yarn.maximum : null,
    sparse_attention: summary?.sparseAttention,
    qsa_cache_supported: summary?.qsaCacheSupported,
    default_context_size: summary?.defaultContextSize,
    manual_kv_settings: true,
    structured_decisions: summary?.structuredDecisions,
    jev_weight_policy: summary?.structuredDecisions,
    jev_weight_memory: summary?.decisionMemory,
    estimated_resident_weight_bytes: weights
      ? weights.dense + weights.experts + weights.embedding
      : null,
    estimated_weight_bytes_by_role: weights,
    error: model.inspectionError ?? model.error ?? null,
  };
}
