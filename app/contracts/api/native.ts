import type { KvBits, KvPlacement, KvAllocation, QsaCacheMode } from '../rules/kv.ts';
import { isRecord } from './protocol.ts';
import type { ServingSample } from './serving.ts';
import type { ModelCapabilities } from './capabilities.ts';
export interface Hardware {
  backend?: 'cuda' | 'metal' | 'hip' | 'cpu';
  sample_age_ms?: number;
  sequence?: number;
  stale?: boolean;
  engines?: number;
  cudaWorkspace?: { managedKvBytes: number; stagingBytes: number };
  cpuName: string | null;
  cpuCores: number | null;
  memoryArchitecture: 'unified' | 'discrete' | 'unknown';
  host: {
    totalBytes: number | null;
    availableBytes: number | null;
    commitLimitBytes?: number | null;
    commitAvailableBytes?: number | null;
  };
  devices: {
    id: string;
    name: string;
    totalBytes: number | null;
    availableBytes: number | null;
    unified: boolean;
    reservedBytes?: number;
  }[];
}
export function isHardware(value: unknown): value is Hardware {
  return (
    isRecord(value) &&
    isRecord(value.host) &&
    Array.isArray(value.devices) &&
    value.devices.every(isRecord)
  );
}
export interface ResourceSample {
  sampledAt: number;
  intervalMs: number;
  cpuPercent: number | null;
  gpuPercent: Record<string, number>;
}
export interface LoadProgress {
  completed: number;
  total: number;
  phase?: 'experts';
}
export interface RuntimePolicy {
  mtpEnabled: boolean;
  residentBytes: number | null;
  weightBytes: number | null;
  prefixHotBytes: number | null;
  prefixRamBytes: number | null;
  prefixDiskBytes: number | null;
  cacheDirectory: string | null;
}
export interface ModelSummary {
  architecture: string;
  contextCapacity: number | null;
  yarn: { supported: boolean; native: number | null; maximum: number | null; factor: number };
  defaultContextSize: number;
  sparseAttention: boolean;
  qsaCacheSupported: boolean;
  structuredDecisions: boolean;
  decisionInspected?: boolean;
  decisionMemory?: CacheProfile['weight_memory'];
  assetKind?: string;
  hasNativeMtp?: boolean;
  draftTarget?: string;
  companionRequired: boolean;
  shards: number;
  tensorCount: number;
  dtypes: string[];
  weights?: { dense: number; experts: number; embedding: number };
  pleBytes: number | null;
}
export interface GenerationDefaults {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  presencePenalty?: number;
  frequencyPenalty?: number;
  repetitionPenalty?: number;
  seed?: number;
  reasoningEffort?: string;
}

export interface LoadOptions {
  maxConcurrentRequests?: number;
  contextSize?: number;
  prefillChunkSize?: number;
  yarn?: boolean;
  deviceIds?: string[];
  moeGpuCacheGb?: number;
  kvQuantizationBits?: KvBits | 0;
  kvPlacement?: KvPlacement;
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
  kvAllocation?: KvAllocation;
  kvRamPreallocated?: boolean;
  qsaMode?: QsaCacheMode;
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
  activity?: ServingSample['activity'][number];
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
  cacheMode: QsaCacheMode;
  residentBytes: number | null;
  availableBytes: number | null;
  usable: boolean;
  reason?: string;
  components: { name: string; bytes: number }[];
  tier?: {
    indexerBytes: number;
    rawBytes: number;
    gpuBudgetBytes: number;
    ramRequiredBytes: number;
    fraction: number;
    ramWorkingSetBytes: number;
    ssdCapacityBytes: number;
  };
  settings: LoadOptions;
  relative?: boolean;
  kvRamLimitBytes?: number;
  requiredRamBytes?: number;
  perDevice?: {
    id: string;
    totalRequiredBytes: number;
    weightBytes: number;
    kvBytes: number;
    qsaBytes: number;
    workspaceBytes: number;
    overheadBytes: number;
    availableBytes: number;
  }[];
  pairedSettings?: LoadOptions;
}
export interface ModelPlanInput {
  modelPath: string;
  companionPaths: string[];
  configPath?: string;
  draftPath?: string;
  pairedPath?: string;
  settings: LoadOptions;
  pairedSettings?: LoadOptions;
  hardware: Hardware;
  diskAvailableBytes: number | null;
  reservations: Record<
    string,
    Pick<LoadPlan, 'requiredRamBytes' | 'ssdRequiredBytes' | 'perDevice'>
  >;
  environment?: Record<string, string | undefined>;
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

export interface DeletionPlan {
  token: string;
  files: FileEntry[];
  bytes: number;
}

export interface ModelAlias {
  alias: string;
  modelId: string;
}

export interface ModelAliases {
  aliases: ModelAlias[];
}

export interface FileEntry {
  path: string;
  bytes: number;
  modified: number;
  inode: number;
}

export type EngineLogEntry = { time: string; message: string };

export interface RemoteNode {
  id: string;
  name: string;
  url: string;
  enabled: boolean;
  keyEnvironment?: string;
  models?: Record<string, string>;
  health?: { healthy: boolean; error?: string; checkedAt: string };
}

export interface ModelProfile {
  id?: string;
  name: string;
  modelId: string;
  options: LoadOptions;
}
