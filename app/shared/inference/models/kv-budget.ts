import { ServerError } from '../errors.ts';
import { nativeKvPrecisions, usesLatentKv, usesQsa, usesRelativeKv } from './cache-profile.ts';
import type { CacheComponent, CacheProfile, LoadOptions } from './types.ts';

export function validateKvSettings(
  kind: unknown,
  settings: LoadOptions,
  cuda: boolean,
  decision = false,
) {
  const bits = settings.kvQuantizationBits;
  if (
    cuda &&
    settings.kvAllocation === 'dynamic' &&
    (settings.kvPlacement === 'ram' ||
      settings.kvPlacement === 'auto_ssd' ||
      (usesLatentKv(kind) && bits))
  )
    throw new ServerError(
      422,
      'kv_dynamic_unavailable',
      'Dynamic KV requires a GPU-resident, non-streamed cache',
    );
  if (cuda && bits && !nativeKvPrecisions(kind, decision, cuda).includes(bits))
    throw new ServerError(
      422,
      'kv_quantization_unavailable',
      'The model does not support the requested KV precision',
    );
  if (!usesRelativeKv(kind) || bits === undefined) return false;
  if (bits && (!cuda || bits !== 8))
    throw new ServerError(
      422,
      'kv_quantization_unavailable',
      'Requested precision is unavailable for relative attention',
    );
  return cuda;
}

export function fixedKvBytes(
  item: CacheProfile['fixed_components'][number],
  bits: number,
  context?: number,
) {
  const bytes = bits === 8 ? (item.int8_bytes ?? item.bytes) : item.bytes;
  return context !== undefined && item.max_rows && context < item.max_rows
    ? (bytes / item.max_rows) * context
    : bytes;
}

type RawKvRow = Pick<
  CacheComponent,
  'bytes_per_row' | 'int8_bytes_per_row' | 'head_dimension' | 'kv_heads' | 'layers'
> & { name?: string | null };

export function rawKvRowBytes(item: RawKvRow, bits: number) {
  if (!bits || bits === 16) return item.bytes_per_row;
  const words = (dim: number, n: number) =>
    1 + Math.ceil((2 ** Math.ceil(Math.log2(dim)) * n) / 32);
  if (item.name === 'latent_kv' && item.head_dimension && item.layers) {
    const rotary = item.bytes_per_row / (2 * item.layers) - item.head_dimension;
    if (rotary > 0)
      return (
        item.layers *
        (words(item.head_dimension, Math.ceil(bits)) + words(rotary, Math.floor(bits))) *
        4
      );
  }
  if (item.name !== 'raw_kv') return item.bytes_per_row;
  if (bits === 8 && item.int8_bytes_per_row) return item.int8_bytes_per_row;
  if (!item.head_dimension || !item.kv_heads || !item.layers)
    throw new ServerError(422, 'kv_memory_unsupported', 'Packed KV geometry is unavailable');
  return (
    item.layers *
    item.kv_heads *
    (words(item.head_dimension, Math.floor(bits)) + words(item.head_dimension, Math.ceil(bits))) *
    4
  );
}

export interface KvTierBudget {
  indexerBytes: number;
  rawBytes: number;
  gpuBudgetBytes: number;
  ramRequiredBytes: number;
  fraction: number;
  cacheMode: 'legacy' | 'auto' | 'fp16' | 'affine8' | 'tq4';
  ramWorkingSetBytes: number;
  ssdCapacityBytes: number;
}

/** Prices the native encoded KV layout; it never loads or decodes model weights. */
export class KvBudget {
  private inspection: Record<string, unknown>;
  private profile: CacheProfile | null;

  constructor(inspection: Record<string, unknown>, profile: CacheProfile | null) {
    this.inspection = inspection;
    this.profile = profile;
  }

  mode(settings: LoadOptions, cuda = true): KvTierBudget['cacheMode'] {
    const config = this.object(this.inspection.config);
    const text = this.object(config.text_config ?? config);
    const modelType = text.model_type ?? config.model_type;
    const kind = typeof modelType === 'string' ? modelType : '';
    const requested = settings.qsaMode;
    if (requested === 'legacy') return requested;
    // CUDA defaults to fixed Affine8. The explicit "auto" setting is adaptive.
    if (
      !requested &&
      (!cuda || this.object(this.inspection.qsa_cache_layout).tokens_per_block !== 4)
    )
      return 'legacy';
    if (!usesQsa(kind)) {
      if (requested && requested !== 'auto')
        this.invalid('qsa_cache_unsupported', 'This model does not use the encoded QSA cache');
      return 'legacy';
    }
    const compatible =
      ['ram', 'auto', 'auto_ssd'].includes(settings.kvPlacement ?? 'auto') &&
      settings.kvAllocation !== 'dynamic' &&
      !settings.kvQuantizationBits &&
      text.indexer_compress_ratio === 4 &&
      typeof text.head_dim === 'number' &&
      text.head_dim > 0 &&
      text.head_dim <= 1024;
    if (!compatible) {
      if (requested && requested !== 'auto')
        this.invalid(
          'qsa_cache_unsupported',
          'Explicit QSA precision requires four-token blocks and RAM or automatic placement',
        );
      return 'legacy';
    }
    return requested ?? 'affine8';
  }

  residentFraction(context: number): number {
    const x = [0, 131072, 262144, 1048576],
      y = [1, 0.6, 0.3, 0.1];
    if (context <= 0) return 1;
    if (context >= x[3]!) return 0.1;
    const h = x.slice(1).map((value, index) => value - x[index]!);
    const d = y.slice(1).map((value, index) => (value - y[index]!) / h[index]!);
    const slopes = [(3 * d[0]! - d[1]!) / 2];
    for (const i of [1, 2]) {
      const w1 = 2 * h[i]! + h[i - 1]!,
        w2 = h[i]! + 2 * h[i - 1]!;
      slopes.push((w1 + w2) / (w1 / d[i - 1]! + w2 / d[i]!));
    }
    slopes.push(0);
    const index = x.slice(1).findIndex((end) => context <= end);
    const t = (context - x[index]!) / h[index]!;
    const value =
      (2 * t ** 3 - 3 * t ** 2 + 1) * y[index]! +
      (t ** 3 - 2 * t ** 2 + t) * h[index]! * slopes[index]! +
      (-2 * t ** 3 + 3 * t ** 2) * y[index + 1]! +
      (t ** 3 - t ** 2) * h[index]! * slopes[index + 1]!;
    return Math.max(y[index + 1]!, Math.min(y[index]!, value));
  }

  tier(
    context: number,
    indexerBytes: number,
    rawBytes: number,
    gpuBudgetBytes?: number,
  ): KvTierBudget {
    for (const value of [
      context,
      indexerBytes,
      rawBytes,
      ...(gpuBudgetBytes === undefined ? [] : [gpuBudgetBytes]),
    ])
      this.integer(value, 'kv_memory_unsupported');
    const fraction = this.residentFraction(context);
    const budget = gpuBudgetBytes ?? indexerBytes + Math.ceil(rawBytes * fraction);
    if (budget < indexerBytes)
      this.invalid(
        'kv_budget_below_indexer',
        `VRAM KV budget must be at least ${indexerBytes} bytes`,
      );
    return this.checked({
      indexerBytes,
      rawBytes,
      gpuBudgetBytes: budget,
      ramRequiredBytes: Math.max(0, indexerBytes + rawBytes - budget),
      fraction,
      cacheMode: 'legacy',
      ramWorkingSetBytes: 0,
      ssdCapacityBytes: 0,
    });
  }

  checkpoint(context: number, settings: LoadOptions): KvTierBudget {
    this.integer(context, 'kv_memory_unsupported');
    const placement = settings.kvPlacement ?? 'auto',
      dynamic = settings.kvAllocation === 'dynamic';
    if (dynamic && !['auto', 'vram'].includes(placement))
      this.invalid('kv_dynamic_unavailable', 'Dynamic VRAM requires GPU-resident KV');
    const profile = this.profile;
    if (!profile) this.invalid('kv_memory_unsupported', 'KV capacity metadata is unavailable');
    let indexer = profile.fixed_components
      .filter((item) => item.name.startsWith('indexer'))
      .reduce((sum, item) => sum + item.bytes, 0);
    const bits = settings.kvQuantizationBits ?? 0;
    const group = profile.packed_kv_group;
    if (group && dynamic && bits)
      this.invalid('kv_dynamic_unavailable', 'Dynamic KV requires a resident cache');
    // Packed streams keep sliding and pending state on device, outside the row budget.
    let raw = group ? 0 : profile.fixed_bytes - indexer;
    if (!group)
      for (const item of profile.fixed_components) raw += fixedKvBytes(item, bits) - item.bytes;
    for (const item of profile.components) {
      const rowBytes = rawKvRowBytes(item, bits);
      const size = Math.ceil(context / item.tokens_per_row) * rowBytes;
      if (item.subgroup === 'indexer' || item.name?.startsWith('indexer')) indexer += size;
      else raw += size;
    }
    let budget = settings.kvGpuBudgetBytes;
    if (placement === 'vram' || dynamic) {
      budget ??= indexer + raw;
      if (budget < indexer + raw)
        this.invalid(
          dynamic ? 'kv_dynamic_unavailable' : 'kv_vram_insufficient',
          'GPU-resident KV budget cannot hold the target context',
        );
    } else if (placement === 'ram') budget ??= indexer;
    const plan = this.tier(context, indexer, raw, budget);
    if (group && plan.ramRequiredBytes && placement !== 'ram') {
      const layer = profile.components.find((item) => item.name === 'latent_kv');
      if (layer?.layers) {
        const block = (group * rawKvRowBytes(layer, bits)) / layer.layers;
        const resident = Math.floor((raw - plan.ramRequiredBytes) / block) * block;
        plan.ramRequiredBytes = raw - resident;
      }
    }
    const row = !group && context ? Math.floor(raw / context) : 0;
    return this.checked({
      ...plan,
      ramRequiredBytes:
        placement === 'ram'
          ? raw
          : row
            ? Math.ceil(plan.ramRequiredBytes / row) * row
            : plan.ramRequiredBytes,
    });
  }

  qsa(
    context: number,
    settings: LoadOptions,
    mode: Exclude<KvTierBudget['cacheMode'], 'legacy'>,
  ): KvTierBudget {
    const config = this.object(this.inspection.config),
      text = this.object(config.text_config ?? config);
    const layout = this.object(this.inspection.qsa_cache_layout);
    if (layout.tokens_per_block !== 4)
      this.invalid('qsa_cache_unsupported', 'QSA cache layout must use four-token blocks');
    const required = (name: string, minimum = 0) =>
      this.integer(layout[name], 'qsa_cache_unsupported', minimum);
    const quantumTokens = required('quantize_tokens', 4);
    if (quantumTokens % 4)
      this.invalid(
        'qsa_cache_unsupported',
        'QSA quantization batch must contain whole four-token blocks',
      );
    const geometry = (name: string, fallback?: number) =>
      this.integer(text[name] ?? fallback, 'qsa_cache_unsupported', 1);
    const layers = text.layer_types;
    if (
      layers !== undefined &&
      (!Array.isArray(layers) || layers.some((value) => typeof value !== 'string'))
    )
      this.invalid('qsa_cache_unsupported', 'Invalid QSA layer types');
    let count = Array.isArray(layers)
      ? layers.filter((value) => value === 'full_attention' || value === 'indexed_attention').length
      : Math.floor(geometry('num_hidden_layers') / geometry('full_attention_interval', 4));
    if (
      Object.keys(this.object(this.inspection.tensors)).some(
        (name) => name.startsWith('predictor.block.') || name.startsWith('mtp.'),
      )
    )
      count += geometry('mtp_num_hidden_layers', 1);
    const heads = geometry('num_key_value_heads'),
      width = geometry('head_dim'),
      index = geometry('indexer_head_dim');
    this.integer(context, 'qsa_cache_unsupported', 1);
    if (count <= 0 || width > 1024 || text.indexer_compress_ratio !== 4)
      this.invalid('qsa_cache_unsupported', 'Invalid adaptive QSA geometry');
    const padded = width <= 256 ? 256 : width <= 512 ? 512 : 1024;
    const rows = heads * 4 * (padded / 256),
      blocks = Math.ceil(context / 4);
    const align = (value: number, boundary: number) => Math.ceil(value / boundary) * boundary;
    const fp16 = 2 * rows * 512;
    const affine = 2 * (align(3 * rows, 4) + rows * 256);
    const tq4 =
      2 *
      (align(2 * rows + Math.floor((rows + 1) / 2) + Math.floor((3 * rows + 7) / 8), 4) +
        rows * 128);
    const quantum = quantumTokens / 4;
    let payload: number, diskImage: number;
    if (mode === 'auto') {
      const protectedBlocks = Math.floor((blocks + 9) / 10);
      payload = Math.min(
        blocks * affine,
        blocks * tq4 + (protectedBlocks + quantum - 1) * (affine - tq4),
      );
      diskImage = affine;
    } else {
      const canonical = { fp16, affine8: affine, tq4 }[mode];
      payload = blocks * canonical;
      diskImage = canonical;
    }
    const archive = index * 8 + (index + 2) * 2;
    const metadata = count * blocks * required('host_block_metadata_bytes');
    const indexer = count * blocks * ((index + 2) * 2 + required('gpu_view_bytes'));
    const selected = Math.floor((geometry('indexer_budget', 2048) + 6) / 4);
    const staging = required('graph_query_capacity', 1) * selected * align(fp16, 16);
    const codecIo = 2 * quantum * (fp16 + affine + tq4 + 64);
    const tails = count * (4 * heads * (width + padded) * 2 * 4 + 4 * index * 4);
    let working = metadata + staging + codecIo + tails;
    const ssd = settings.kvPlacement === 'auto_ssd';
    if (ssd) working += count * 5 * 2 ** 20;
    const ram = ssd ? working : working + count * (payload + blocks * archive);
    let shared =
      layout.shared_vram_cache_bytes === undefined ? 0 : required('shared_vram_cache_bytes');
    if (
      ['qwen4', 'qwen4_text'].includes(String(text.model_type ?? config.model_type)) &&
      layout.dense_shared_vram_cache_bytes !== undefined
    )
      shared = required('dense_shared_vram_cache_bytes');
    const privateCache =
      layout.private_vram_cache_bytes_per_layer === undefined
        ? 0
        : required('private_vram_cache_bytes_per_layer');
    const requiredGpu = indexer + staging + tails + shared + count * privateCache;
    const gpu = settings.kvGpuBudgetBytes ?? requiredGpu;
    if (gpu < requiredGpu)
      this.invalid(
        'kv_budget_below_indexer',
        `QSA descriptors, indexer and staging need ${requiredGpu} bytes`,
      );
    return this.checked({
      indexerBytes: indexer,
      rawBytes: count * context * heads * width * 4,
      gpuBudgetBytes: gpu,
      ramRequiredBytes: ram,
      fraction: 0,
      cacheMode: mode,
      ramWorkingSetBytes: working,
      ssdCapacityBytes: ssd ? count * blocks * (diskImage + archive) : 0,
    });
  }

  private integer(value: unknown, code: string, minimum = 0): number {
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < minimum)
      this.invalid(code, 'Invalid KV capacity or layout value');
    return value;
  }
  private checked(value: KvTierBudget): KvTierBudget {
    for (const key of [
      'indexerBytes',
      'rawBytes',
      'gpuBudgetBytes',
      'ramRequiredBytes',
      'ramWorkingSetBytes',
      'ssdCapacityBytes',
    ] as const)
      this.integer(value[key], 'kv_memory_unsupported');
    return value;
  }
  private object(value: unknown): Record<string, unknown> {
    return value && typeof value === 'object' && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : {};
  }
  private invalid(code: string, message: string): never {
    throw new ServerError(422, code, message);
  }
}
