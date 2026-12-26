import type { ModelDescription, LoadOptions } from '../inference/models/types';

import { withoutManualKv } from '../inference/models/load-options.ts';
import { cacheProfile, nativeKvPrecisions } from '../inference/models/cache-profile.ts';
import { storedTensors } from '../inference/models/analysis.ts';
import type { LoadContextDefaults } from '../types/load-context.ts';
import type { CheckpointAnalysis, ModelArtifact } from '../types/contracts/models.ts';

export type ObjectValue = Record<string, unknown>;
export const record = (value: unknown): ObjectValue =>
  value && typeof value === 'object' && !Array.isArray(value) ? (value as ObjectValue) : {};
export const numeric = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
export const text = (value: unknown, fallback = ''): string =>
  typeof value === 'string' ? value : fallback;

export function loadOptions(body: ObjectValue): LoadOptions {
  const context = record(body.context_management),
    memory = record(body.kv_memory);
  const quant = record(body.kv_quantization ?? context.kv_quantization),
    qsa = record(body.qsa_kv_offload);
  const result: LoadOptions = {};
  const assign = (key: keyof LoadOptions, value: unknown) => {
    if (value !== undefined && value !== null) Object.assign(result, { [key]: value });
  };
  assign('contextSize', body.context_size);
  if (body.prefill_chunk_size !== 'auto') assign('prefillChunkSize', body.prefill_chunk_size);
  assign('pinned', body.pin ?? body.pinned);
  assign('idleTimeoutSeconds', body.idle_ttl_seconds === null ? 0 : body.idle_ttl_seconds);
  assign('deviceIds', body.device_ids);
  if (Object.hasOwn(body, 'dflash2_artifact_id'))
    result.draftModelId = body.dflash2_artifact_id as string | null;
  if (Object.hasOwn(body, 'mtp_artifact_id'))
    result.mtpModelId = body.mtp_artifact_id as string | null;
  assign('draftEnabled', body.mtp_enabled ?? body.dflash2_enabled);
  assign('loadNativeMtp', body.load_native_mtp);
  assign('deterministic', body.deterministic);
  assign('companionPaths', body.gguf_companions);
  assign('yarn', body.yarn_enabled);
  assign('maxConcurrentRequests', body.continuous_batching);
  assign('jevPriority', body.jev_priority);
  if (body.jev_weights !== undefined) assign('streamLayerWeights', body.jev_weights === 'stream');
  if (body.context_size !== undefined) assign('automaticContext', body.context_size === null);
  assign('reservePercent', context.reserve_percent);
  assign('kvRamPreallocated', context.ram_preallocated ?? memory.ram_preallocated);
  assign('kvVramPreallocated', context.vram_preallocated);
  assign('kvAllocation', body.kv_allocation ?? memory.allocation);
  assign(
    'kvPlacement',
    memory.placement ??
      (context.ssd_kv === true ? 'auto_ssd' : context.ssd_kv === false ? 'auto' : undefined),
  );
  assign('kvQuantizationBits', context.precision ?? (quant.enabled === false ? 0 : quant.bits));
  if (context.qsa_mode)
    assign(
      'qsaMode',
      context.qsa_mode === 'adaptive'
        ? 'auto'
        : context.qsa_mode === 'automatic'
          ? 'affine8'
          : context.qsa_mode,
    );
  assign('qsaKvBudgetBytes', qsa.budget_bytes);
  assign('qsaKvRamBudgetBytes', qsa.ram_budget_bytes);
  return result;
}

export function nativeCacheOptions(
  options: LoadOptions,
  qsa: boolean,
  architecture: unknown,
  decision = false,
  cuda = false,
): LoadOptions {
  const result = { ...options };
  if (!qsa || result.kvPlacement === 'vram' || result.kvAllocation === 'dynamic') {
    delete result.qsaMode;
    const precisions = nativeKvPrecisions(architecture, decision, cuda);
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
  model: {
    default_context_size?: number | null;
    context_capacity?: number | null;
    sparse_attention?: boolean;
  },
): LoadOptions {
  const quick = body.context_size === undefined && !body.context_management;
  const resetKv = !quick && !body.context_management;
  const options: LoadOptions = quick
    ? { ...saved }
    : { ...(resetKv ? withoutManualKv(saved) : saved), qsaMode: undefined, kvQuantizationBits: 8 };
  if (resetKv) options.resetKv = true;
  if (!options.qsaMode) options.kvQuantizationBits ??= 8;
  Object.assign(options, loadOptions(body));
  if (
    body.mtp_enabled === undefined &&
    (body.dflash2_artifact_id || Object.hasOwn(body, 'mtp_artifact_id'))
  )
    options.draftEnabled = true;
  if (body.context_size === null) delete options.contextSize;
  if (body.context_size == null && saved.contextSize === undefined && !saved.automaticContext) {
    options.contextSize = Math.min(
      model.default_context_size ?? (model.sparse_attention ? 262144 : 32768),
      model.context_capacity || Infinity,
    );
    options.automaticContext = true;
  }
  if (model.sparse_attention && !body.context_management) options.kvPlacement ??= 'auto_ssd';
  return options;
}

export async function normalizeNativeLoad(
  options: LoadOptions,
  model: {
    architecture?: unknown;
    qsa_cache_supported?: boolean;
    structured_decisions?: boolean;
  },
  cuda: boolean,
  list: () => Promise<readonly { id: string }[]>,
  files: (id: string) => Promise<readonly { path: string }[]>,
) {
  const result = nativeCacheOptions(
    options,
    !!model.qsa_cache_supported,
    model.architecture,
    model.structured_decisions,
    cuda,
  );
  if (result.companionPaths?.length) {
    const models = await list();
    result.companionPaths = (
      await Promise.all(
        result.companionPaths.map(async (path) =>
          models.some((model) => model.id === path)
            ? (await files(path)).map((file) => file.path)
            : path,
        ),
      )
    ).flat();
  }
  return result;
}

export function nativeCacheProfile(value: ObjectValue, cuda: boolean) {
  return cacheProfile(value.config, Object.keys(record(value.tensors)), cuda);
}

export function analysisView(
  model: ModelDescription,
  value: ObjectValue,
  cuda = false,
): CheckpointAnalysis {
  const optionalNumber = (v: unknown) =>
    typeof v === 'number' && Number.isFinite(v) ? v : undefined;
  const config = record(value.config),
    c = record(config.text_config ?? config);
  const tensors = storedTensors(value).map(([name, raw]) => {
    const t = record(raw),
      shape = Array.isArray(t.shape) ? (t.shape as number[]) : [];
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
    cache_profile: nativeCacheProfile(value, cuda),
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
