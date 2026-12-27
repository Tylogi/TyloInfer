import { rawKvRowBytes, fixedKvBytes } from './kv.ts';
import type { KvBits } from './kv.ts';
import type { ModelCacheProfile } from '../api/models.ts';

export interface KvQuantizationRule {
  enabled: boolean;
  bits: KvBits;
  algorithm: 'turboquant';
}

export type MemoryCacheComponent = ModelCacheProfile['components'][number];
export type MemoryCacheProfile = ModelCacheProfile;

export interface CacheBreakdown {
  id: string;
  name: string;
  layers?: number | null;
  ratio?: number;
  usage: number;
  budget: number;
  children: CacheBreakdown[];
}

export const quantizableKv = (item: MemoryCacheComponent): boolean =>
  item.name === 'latent_kv' ||
  (item.name === 'raw_kv' && (item.group === 'QSA' || item.group === 'GQA'));

export function quantizedCacheProfile(
  profile: MemoryCacheProfile,
  settings: KvQuantizationRule,
): MemoryCacheProfile | null {
  if (!settings.enabled) return profile;
  const raw = profile.components.filter(quantizableKv);
  if (
    !raw.length ||
    raw.some(
      (item) =>
        !item.head_dimension || !item.layers || (item.name !== 'latent_kv' && !item.kv_heads),
    )
  )
    return null;
  const fixed = profile.fixed_components?.map((item) => ({
    ...item,
    bytes: fixedKvBytes(item, settings.bits),
  }));
  const delta =
    fixed?.reduce(
      (sum, item, index) => sum + item.bytes - profile.fixed_components![index]!.bytes,
      0,
    ) ?? 0;
  return {
    ...profile,
    fixed_bytes: profile.fixed_bytes + delta,
    fixed_components: fixed,
    components: profile.components.map((item) =>
      raw.includes(item) ? { ...item, bytes_per_row: rawKvRowBytes(item, settings.bits) } : item,
    ),
  };
}

function tokensAt(profile: MemoryCacheProfile, context: number): number {
  return Math.max(1, Math.min(profile.max_context, context));
}

function componentBytes(
  profile: MemoryCacheProfile,
  component: MemoryCacheComponent,
  context: number,
  budget: boolean,
): number {
  const tokens = tokensAt(profile, budget ? Math.floor(context) : context);
  const limit = Math.ceil(profile.max_context / component.tokens_per_row);
  const active = tokens > (component.active_after ?? 0);
  const logical = active ? tokens / component.tokens_per_row : 0;
  const used = component.row_rounding === 'floor' ? Math.floor(logical) : logical;
  if (!budget) return Math.min(limit, used) * component.bytes_per_row;
  const rows = Math.max(component.minimum_rows, Math.ceil(used));
  const capacity =
    component.allocation === 'power_of_two' && rows > 0 ? 2 ** Math.ceil(Math.log2(rows)) : rows;
  return Math.min(limit, capacity) * component.bytes_per_row;
}

export function estimateCacheBytes(profile: MemoryCacheProfile, context: number): number {
  return (
    profile.fixed_bytes +
    profile.components.reduce(
      (sum, component) => sum + componentBytes(profile, component, context, true),
      0,
    )
  );
}

export function cacheUsageBytes(profile: MemoryCacheProfile, context: number): number {
  return (
    profile.fixed_bytes +
    profile.components.reduce(
      (sum, component) => sum + componentBytes(profile, component, context, false),
      0,
    )
  );
}

export function kvOnlyProfile(profile: MemoryCacheProfile): MemoryCacheProfile {
  const excluded = new Set(['GDN', 'PLE']);
  const fixed = profile.fixed_components ?? [];
  return {
    ...profile,
    fixed_bytes: Math.max(
      0,
      profile.fixed_bytes -
        fixed.filter((item) => excluded.has(item.group)).reduce((sum, item) => sum + item.bytes, 0),
    ),
    fixed_components: fixed.filter((item) => !excluded.has(item.group)),
    components: profile.components.filter((item) => !excluded.has(item.group ?? '')),
  };
}

export function contextCacheEstimate(
  source: MemoryCacheProfile,
  context: number,
): { total: number; raw: number; indexer: number } | null {
  if (!Number.isSafeInteger(context) || context < 1) return null;
  const profile = { ...kvOnlyProfile(source), max_context: context };
  const fixed = profile.fixed_components ?? [];
  let indexer = fixed
    .filter((item) => item.name.startsWith('indexer'))
    .reduce((sum, item) => sum + item.bytes, 0);
  let raw = profile.fixed_bytes - indexer;
  for (const component of profile.components) {
    const bytes = componentBytes(profile, component, context, true);
    if (component.subgroup === 'indexer' || component.name?.startsWith('indexer')) indexer += bytes;
    else raw += bytes;
  }
  return { total: raw + indexer, raw, indexer };
}

export function streamingCacheEstimate(
  profile: MemoryCacheProfile,
  context: number,
  budget: number,
): {
  indexerLimit: number;
  rawFloor: number;
  requiredIndexer: number;
  indexerReadPerToken: number;
  rawReadPerToken: number | null;
} | null {
  if (!Number.isSafeInteger(budget) || budget <= 0) return null;
  const full = contextCacheEstimate(profile, context);
  if (!full) return null;
  const buffer = Math.min(64 * 2 ** 20, Math.floor(budget / 4));
  const raw = profile.components.filter(
    (component) => component.group === 'QSA' && component.name === 'raw_kv',
  );
  const rawReadPerToken =
    raw.length &&
    raw.every(
      (component) =>
        Number.isSafeInteger(component.max_read_rows_per_token) &&
        component.max_read_rows_per_token! > 0,
    )
      ? raw.reduce(
          (sum, component) => sum + component.bytes_per_row * component.max_read_rows_per_token!,
          0,
        )
      : null;
  return {
    indexerLimit: Math.min(budget, full.indexer),
    rawFloor: Math.min(full.raw, Math.max(0, budget - buffer - full.indexer)),
    requiredIndexer: full.indexer,
    indexerReadPerToken: Math.max(0, full.indexer - budget),
    rawReadPerToken,
  };
}

export function cacheBreakdown(profile: MemoryCacheProfile, context: number): CacheBreakdown[] {
  const groups = new Map<string, CacheBreakdown>();
  function group(name: string, layers?: number | null): CacheBreakdown {
    let item = groups.get(name);
    if (!item) {
      item = { id: name, name, usage: 0, budget: 0, children: [] };
      groups.set(name, item);
    }
    if (layers != null) item.layers = Math.max(item.layers ?? 0, layers);
    return item;
  }
  function add(parent: CacheBreakdown, item: CacheBreakdown): void {
    parent.children.push(item);
    parent.usage += item.usage;
    parent.budget += item.budget;
  }
  profile.components.forEach((component, index) => {
    const parent = group(component.group ?? 'KV', component.layers);
    const item: CacheBreakdown = {
      id: `${parent.id}:${index}`,
      name: component.name ?? 'raw_kv',
      layers: component.layers,
      ratio: component.tokens_per_row,
      usage: componentBytes(profile, component, context, false),
      budget: componentBytes(profile, component, context, true),
      children: [],
    };
    if (component.subgroup) {
      let subgroup = parent.children.find((child) => child.name === component.subgroup);
      if (!subgroup) {
        subgroup = {
          id: `${parent.id}:${component.subgroup}`,
          name: component.subgroup,
          usage: 0,
          budget: 0,
          children: [],
        };
        parent.children.push(subgroup);
      }
      add(subgroup, item);
      parent.usage += item.usage;
      parent.budget += item.budget;
    } else add(parent, item);
  });
  const fixed = profile.fixed_components ?? [];
  fixed.forEach((component, index) => {
    add(group(component.group, component.layers), {
      id: `fixed:${index}`,
      name: component.name,
      layers: component.layers,
      usage: component.bytes,
      budget: component.bytes,
      children: [],
    });
  });
  const remainder = Math.max(
    0,
    profile.fixed_bytes - fixed.reduce((sum, item) => sum + item.bytes, 0),
  );
  if (remainder)
    add(group('KV'), {
      id: 'fixed',
      name: 'fixed_cache',
      usage: remainder,
      budget: remainder,
      children: [],
    });
  return [...groups.values()];
}

export function cacheComponentLabel(
  item: Pick<CacheBreakdown, 'name' | 'ratio'>,
  tr: (zh: string, en: string) => string,
): string {
  const labels: Record<string, [string, string]> = {
    raw_kv: ['原始 KV Cache', 'Raw KV cache'],
    indexer: ['Indexer Cache', 'Indexer cache'],
    indexer_key: ['Indexer Key Cache', 'Indexer key cache'],
    indexer_pooled: ['Indexer 压缩块 Cache', 'Indexer pooled cache'],
    indexer_tail: ['Indexer 尾部状态', 'Indexer tail state'],
    compressed_kv: ['压缩 KV Cache', 'Compressed KV cache'],
    sliding_window: ['滑动窗口 KV Cache', 'Sliding-window KV cache'],
    compression_state_4: ['压缩状态（×4）', 'Compression state (×4)'],
    compression_state_128: ['压缩状态（×128）', 'Compression state (×128)'],
    fixed_cache: ['固定缓存', 'Fixed cache'],
  };
  const pair = labels[item.name];
  const label = pair ? tr(...pair) : item.name;
  return item.name === 'compressed_kv' && item.ratio ? `${label} (×${item.ratio})` : label;
}

export interface LoadRuntimeDevice {
  id: string;
  name?: string;
  memory_available_bytes?: number | null;
  unified_memory?: boolean | null;
}

export interface LoadRuntime {
  backend?: string;
  memory_architecture?: string;
  unified_memory?: boolean | null;
  host_memory_available_bytes?: number | null;
  host_memory_total_bytes?: number | null;
  runtime_memory_headroom_bytes?: number | null;
  gpu_devices?: LoadRuntimeDevice[];
  device_free_bytes?: number | null;
}

function measured(value: number | null | undefined): value is number {
  return value != null && Number.isFinite(value) && value >= 0;
}

function hasSeparateVram(runtime: LoadRuntime | null | undefined): boolean {
  return (
    runtime?.memory_architecture === 'discrete' ||
    (runtime?.memory_architecture == null && runtime?.unified_memory === false)
  );
}

function availableResidentMemory(runtime: LoadRuntime | null | undefined): number | null {
  const value = runtime?.runtime_memory_headroom_bytes ?? runtime?.host_memory_available_bytes;
  return measured(value) ? value : null;
}

export function availableLoadPools(
  runtime?: LoadRuntime | null,
  deviceIds: string[] = [],
): { vram: number | null; ram: number | null } {
  const ram = measured(runtime?.host_memory_available_bytes)
    ? runtime.host_memory_available_bytes
    : null;
  const devices = runtime?.gpu_devices ?? [];
  const selected = deviceIds.length
    ? devices.filter((device) => deviceIds.includes(device.id))
    : devices.slice(0, 1);
  if (selected.length && (!deviceIds.length || selected.length === deviceIds.length)) {
    const vram = selected.some((device) => !measured(device.memory_available_bytes))
      ? null
      : selected.reduce((sum, device) => sum + device.memory_available_bytes!, 0);
    return { vram, ram };
  }
  return {
    ram,
    vram:
      !deviceIds.length && measured(runtime?.device_free_bytes) ? runtime.device_free_bytes : null,
  };
}

export function availableLoadMemory(
  runtime?: LoadRuntime | null,
  deviceIds: string[] = [],
): number | null {
  if (!hasSeparateVram(runtime)) return availableResidentMemory(runtime);
  const { vram, ram } = availableLoadPools(runtime, deviceIds);
  return vram == null || ram == null ? null : vram + ram;
}

export interface ModelWeightEstimateInput {
  structured_decisions?: boolean;
  estimated_resident_weight_bytes?: number | null;
  jev_weight_memory?: {
    stream_vram_bytes: number;
    stream_ram_bytes: number;
    resident_vram_bytes: number;
  } | null;
}

export function estimateModelWeights(
  model: ModelWeightEstimateInput,
  placement: 'stream' | 'vram' = 'stream',
): { total: number; vram: number | null; ram: number | null } | null {
  if (!model.structured_decisions) {
    const total = model.estimated_resident_weight_bytes;
    return measured(total) ? { total, vram: null, ram: null } : null;
  }
  const estimate = model.jev_weight_memory;
  if (!estimate) return null;
  const vram = placement === 'stream' ? estimate.stream_vram_bytes : estimate.resident_vram_bytes;
  const ram = placement === 'stream' ? estimate.stream_ram_bytes : 0;
  return measured(vram) && measured(ram) ? { total: vram + ram, vram, ram } : null;
}

export interface LoadContextRuleSettings {
  context_size: number | null;
  automatic: boolean;
  yarn_enabled?: boolean;
  jev_weights?: 'stream' | 'vram';
  kv_quantization: KvQuantizationRule;
}

export interface ModelContextInput extends ModelWeightEstimateInput {
  context_capacity?: number | null;
  yarn_context_capacity?: number | null;
}

export function estimateLoadMemory(
  model: ModelContextInput,
  profile: MemoryCacheProfile,
  settings: LoadContextRuleSettings,
): { total: number; weights: number; caches: number; context: number } | null {
  const weights = estimateModelWeights(model, settings.jev_weights)?.total;
  if (!measured(weights)) return null;
  const requested = settings.context_size ?? 32768;
  const maximum =
    settings.yarn_enabled && model.yarn_context_capacity
      ? model.yarn_context_capacity
      : Math.min(model.context_capacity ?? profile.max_context, profile.max_context);
  const context = Math.min(requested, maximum);
  if (!Number.isSafeInteger(context) || context < 1) return null;
  const quantization = settings.automatic
    ? { enabled: true, bits: 8 as const, algorithm: 'turboquant' as const }
    : settings.kv_quantization;
  const quantized =
    quantization.enabled && profile.components.some(quantizableKv)
      ? quantizedCacheProfile(profile, quantization)
      : profile;
  if (!quantized) return null;
  const caches = estimateCacheBytes({ ...quantized, max_context: maximum }, context);
  return { total: weights + caches, weights, caches, context };
}

export type WeightRoles = Partial<Record<'dense' | 'experts' | 'embedding', number>>;
export type PressureSystem = {
  memory_pools?: Array<{ kind: string; capacity_bytes?: number | null }>;
  physical_memory_bytes?: number | null;
  runtime_memory_budget_bytes?: number | null;
};
export interface PressureRow {
  kind: 'vram' | 'ram' | 'shared' | 'combined';
  required: number | null | undefined;
  available: number | null | undefined;
}

export interface MemoryPressureOptions {
  weights?: number | null;
  roles?: WeightRoles;
  system?: PressureSystem;
  available?: number | null;
  cacheBytes?: number;
  moe?: boolean;
  combineMoe?: boolean;
  combineMemory?: boolean;
  useTotalCapacity?: boolean;
}

export interface VariantMemoryInput {
  estimated_resident_weight_bytes?: number | null;
  resident_weight_bytes?: number | null;
  estimated_weight_bytes_by_role?: WeightRoles;
  configuration: {
    required_memory_bytes?: number | null;
    available_memory_bytes?: number | null;
  };
}

export function variantMemoryPressureRows(
  variant: VariantMemoryInput | undefined,
  system?: PressureSystem,
  cacheBytes = 0,
  moe = false,
): PressureRow[] | undefined {
  if (!variant) return undefined;
  return memoryPressureRows({
    weights:
      variant.estimated_resident_weight_bytes ??
      variant.resident_weight_bytes ??
      (variant.configuration.required_memory_bytes == null
        ? null
        : variant.configuration.required_memory_bytes - cacheBytes),
    roles: variant.estimated_weight_bytes_by_role,
    system,
    cacheBytes,
    moe,
    combineMoe: true,
    useTotalCapacity: true,
    available: variant.configuration.available_memory_bytes,
  });
}

export function memoryPressureRows({
  weights,
  roles,
  system,
  available,
  cacheBytes = 0,
  moe = false,
  combineMoe = false,
  combineMemory = false,
  useTotalCapacity = false,
}: MemoryPressureOptions): PressureRow[] {
  const pools = system?.memory_pools ?? [];
  const vram = pools.find((pool) => pool.kind === 'vram');
  if (!vram || pools.some((pool) => pool.kind === 'uma')) {
    return [
      {
        kind: 'shared',
        required: weights == null ? null : weights + cacheBytes,
        available: useTotalCapacity
          ? (pools.find((pool) => pool.kind === 'uma' || pool.kind === 'ram')?.capacity_bytes ??
            system?.physical_memory_bytes)
          : (available ?? system?.runtime_memory_budget_bytes ?? system?.physical_memory_bytes),
      },
    ];
  }
  if (moe || (roles?.experts ?? 0) > 0 || combineMemory) {
    if (combineMoe || combineMemory) {
      const ram =
        pools.find((pool) => pool.kind === 'ram')?.capacity_bytes ?? system?.physical_memory_bytes;
      return [
        {
          kind: 'combined',
          required: weights == null ? null : weights + cacheBytes,
          available: vram.capacity_bytes == null || ram == null ? null : vram.capacity_bytes + ram,
        },
      ];
    }
    return [
      {
        kind: 'vram',
        required: roles?.dense == null ? null : roles.dense + cacheBytes,
        available: vram.capacity_bytes,
      },
      {
        kind: 'ram',
        required:
          roles?.experts == null || roles?.embedding == null
            ? null
            : roles.experts + roles.embedding,
        available:
          pools.find((pool) => pool.kind === 'ram')?.capacity_bytes ??
          system?.physical_memory_bytes,
      },
    ];
  }
  return [
    {
      kind: 'vram',
      required: weights == null ? null : weights + cacheBytes,
      available: vram.capacity_bytes,
    },
  ];
}
