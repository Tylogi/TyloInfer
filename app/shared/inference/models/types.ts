import type { ModelSummary } from './analysis.ts';
import type { LoadProgress } from '../load-progress.ts';
import type { ServingStatistics } from '../../types/contracts/serving';
import type { ModelCapabilities } from '../../types/contracts/runtime';
export interface LoadOptions {
  maxConcurrentRequests?: number;
  contextSize?: number;
  prefillChunkSize?: number;
  yarn?: boolean;
  deviceIds?: string[];
  moeGpuCacheGb?: number;
  kvQuantizationBits?: number;
  kvPlacement?: 'auto' | 'vram' | 'ram' | 'auto_ssd';
  kvGpuBudgetBytes?: number;
  kvRamBudgetBytes?: number;
  prefixCache?: boolean;
  prefixCacheRamBytes?: number;
  prefixCacheDiskBytes?: number;
  qsaKvBudgetBytes?: number;
  qsaKvRamBudgetBytes?: number;
  draftModelId?: string | null;
  mtpModelId?: string | null;
  draftEnabled?: boolean;
  loadNativeMtp?: boolean;
  deterministic?: boolean;
  jevModelId?: string;
  jevPriority?: 'primary' | 'jev';
  pinned?: boolean;
  idleTimeoutSeconds?: number;
  residentMemoryBytes?: number;
  kvAllocation?: 'dynamic' | 'preallocated' | 'safe' | 'streaming';
  kvRamPreallocated?: boolean;
  qsaMode?: 'auto' | 'legacy' | 'fp16' | 'affine8' | 'tq4';
  automaticContext?: boolean;
  resetKv?: boolean;
  maxContextSize?: number;
  reservePercent?: number;
  kvVramPreallocated?: boolean;
  companionPaths?: string[];
  streamLayerWeights?: boolean;
}

export interface GgufDetails {
  shards: number;
  component?: 'mtp' | 'mmproj';
  hasNativeMtp?: boolean;
  projectorId?: string;
  mtpIds?: string[];
}

export interface ModelDescription {
  summary?: ModelSummary;
  inspectionError?: string;
  gguf?: GgufDetails;
  id: string;
  name: string;
  source: 'local' | 'remote';
  format?: string;
  bytes: number;
  state: 'unloaded' | 'loading' | 'loaded' | 'unloading' | 'failed' | 'deleted';
  activeRequests: number;
  loadProgress?: LoadProgress;
  settings: LoadOptions;
  error?: string;
}

export interface NativeRuntimeStatus {
  [key: string]: unknown;
  model?: string;
  status?: string;
  max_context?: number;
  active_requests?: number;
  started_at?: number;
  activity?: ServingStatistics['activity'][number];
  requests?: number;
  sampling_defaults?: Record<string, unknown>;
  duplex_sampling_defaults?: Record<string, unknown>;
  tts_sampling_defaults?: Record<string, unknown>;
  chat_template_capabilities?: {
    thinking?: { supported?: boolean };
    reasoning_effort?: { values?: string[] };
  };
  model_capabilities?: { features?: Record<string, boolean> };
  decision_capabilities?: ModelCapabilities;
  vision_available?: boolean;
  video_available?: boolean;
  mtp_available?: boolean;
  duplex_available?: boolean;
}

export interface ModelStatus extends ModelDescription {
  runtime?: NativeRuntimeStatus;
}

export interface CacheQuery {
  namespace?: string;
  offset?: number;
  limit?: number;
  query?: string;
  searchIn?: 'all' | 'id' | 'text';
  text?: 'all' | 'saved' | 'missing';
  chain?: 'all' | 'complete' | 'incomplete';
  sort?: 'recent' | 'oldest' | 'size' | 'length';
}
export interface CacheEntry {
  namespace: string;
  id: string;
  parent: string;
  tokens: number;
  prefixTokens: number;
  completeChain: boolean;
  payloadBytes: number;
  bytes: number;
  textAvailable: boolean;
  lastUsedAt: string;
}
export interface CacheInventory {
  bytes: number;
  count: number;
  namespaces: string[];
  entries: CacheEntry[];
  matched: number;
  offset: number;
  limit: number;
  textSearchUnavailable: boolean;
}

export interface ModelsConfiguration {
  defaults: LoadOptions;
  maxModels: number;
  maxRequests: number;
  memoryBudgetBytes: number | null;
  preferRemote: boolean;
  localFallback: boolean;
}
export interface CacheComponent {
  group?: string;
  name?: string;
  subgroup?: string | null;
  max_read_rows_per_token?: number | null;
  layers?: number | null;
  bytes_per_row: number;
  int8_bytes_per_row?: number;
  tokens_per_row: number;
  allocation: 'exact' | 'power_of_two';
  minimum_rows: number;
  row_rounding: 'ceil' | 'floor';
  active_after: number;
  head_dimension?: number | null;
  kv_heads?: number | null;
}
export interface CacheProfile {
  max_context: number;
  fixed_bytes: number;
  fixed_components: Array<{
    group: string;
    name: string;
    layers?: number | null;
    bytes: number;
    int8_bytes?: number;
    max_rows?: number;
  }>;
  packed_kv_group?: number;
  transient_attention?: {
    projection: number;
    score: number;
    tile: number;
    ffn: number;
    output: number;
  };
  components: CacheComponent[];
  weight_memory?: {
    stream_vram_bytes: number;
    stream_ram_bytes: number;
    resident_vram_bytes: number;
  };
}
export interface LoadPlan {
  contextSize: number | null;
  maxContext: number | null;
  precision: number;
  weightsBytes: number | null;
  expertRamBytes: number | null;
  expertSsdBytes: number | null;
  kvBytes: number | null;
  gpuBudgetBytes: number | null;
  ramRequiredBytes: number | null;
  ramWorkingSetBytes: number | null;
  ramBudgetBytes: number | null;
  ssdCapacityBytes: number | null;
  ssdRequiredBytes: number | null;
  ssdAvailableBytes: number | null;
  cacheMode: 'legacy' | 'auto' | 'fp16' | 'affine8' | 'tq4';
  residentBytes: number | null;
  availableBytes: number | null;
  usable: boolean;
  reason?: string;
  components: { name: string; bytes: number }[];
  settings: LoadOptions;
}
export interface ModelResources {
  loadedModels: number;
  maxModels: number;
  reservedMemoryBytes: number;
  unbudgetedModels: number;
  memoryBudgetBytes: number | null;
}

export interface ModelAnalysisTensor {
  dtype?: string;
  encoding?: string;
  nbytes?: number;
  shape: number[];
  canonicalName?: string;
  layer: number | null;
  projection: string;
  category: string;
  parameters: number;
  bitsPerWeight: number | null;
  family?: string;
}
export interface ModelAnalysisExpert {
  tensor: string;
  layer: number;
  expert: number;
  projection: string;
  parameters: number;
  storedBytes: number;
  bitsPerWeight: number;
  granularity: string;
}
export interface ModelAnalysisGraph {
  architecture?: string;
  graph?: { kind?: string; backbone?: string };
  topology?: { text_layers?: number; vision_layers?: number; predictor_layers?: number };
  optional_components?: Record<string, boolean>;
  capabilities?: string[];
  components?: {
    kind: string;
    tensor_root: string;
    implementation: string;
    policy: string;
    input_contract?: string;
    position_policy?: string;
    requires?: string[];
  }[];
}
export interface ModelAnalysis {
  architecture?: string;
  config?: Record<string, unknown>;
  tensors: Record<string, ModelAnalysisTensor>;
  experts?: ModelAnalysisExpert[];
  graph?: ModelAnalysisGraph | null;
  warnings?: string[];
}
