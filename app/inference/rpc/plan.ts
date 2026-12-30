import type { DeviceId } from './generated/common.ts';
import type {
  CacheProfile as RpcCacheProfile,
  PlanModelRequest,
  PlanResult,
} from './generated/plan.ts';
import {
  KvAllocationMode,
  KvPlacementMode,
  KvPrecisionMode,
  QsaMode,
  type LoadSpec,
  type ModelSourceSpec,
} from './generated/spec.ts';
import type {
  CacheProfile,
  Hardware,
  LoadOptions,
  LoadPlan,
  ModelPlanInput,
} from '../../contracts/api/native.ts';
import { isKvBits, KV_PLACEMENTS, QSA_MODES } from '../../contracts/rules/kv.ts';
import { ServerError } from '../errors.ts';

const placements = {
  auto: KvPlacementMode.KV_PLACEMENT_MODE_AUTO,
  vram: KvPlacementMode.KV_PLACEMENT_MODE_VRAM,
  ram: KvPlacementMode.KV_PLACEMENT_MODE_RAM,
  auto_ssd: KvPlacementMode.KV_PLACEMENT_MODE_AUTO_SSD,
};
const allocations = {
  dynamic: KvAllocationMode.KV_ALLOCATION_MODE_DYNAMIC,
  preallocated: KvAllocationMode.KV_ALLOCATION_MODE_PREALLOCATED,
  safe: KvAllocationMode.KV_ALLOCATION_MODE_SAFE,
  streaming: KvAllocationMode.KV_ALLOCATION_MODE_STREAMING,
};
const modes = {
  auto: QsaMode.QSA_MODE_AUTOMATIC,
  legacy: QsaMode.QSA_MODE_LEGACY,
  fp16: QsaMode.QSA_MODE_FP16,
  affine8: QsaMode.QSA_MODE_AFFINE8,
  tq4: QsaMode.QSA_MODE_TQ4,
};

function bytes(value: number | null | undefined) {
  if (value == null) return undefined;
  if (!Number.isSafeInteger(value) || value < 0)
    throw new ServerError(422, 'kv_memory_unsupported', 'Invalid byte count');
  return BigInt(value);
}

function number(value: bigint | undefined) {
  if (value === undefined) return null;
  if (value > BigInt(Number.MAX_SAFE_INTEGER))
    throw new ServerError(
      502,
      'runtime_protocol',
      'Native memory budget exceeds the safe integer range',
    );
  return Number(value);
}

function deviceId(value: string): DeviceId {
  return /^\d+$/.test(value) ? { index: Number(value) } : { uuid: value };
}

function hardware(value: Hardware, reserved: Map<string, bigint>) {
  return {
    os: process.platform,
    cpuModel: value.cpuName ?? '',
    cpuPhysicalCores: value.cpuCores ?? 0,
    cpuLogicalCores: value.cpuCores ?? 0,
    totalRamBytes: bytes(value.host.totalBytes) ?? 0n,
    availableRamBytes: bytes(value.host.availableBytes),
    devices: value.devices.map((item, index) => ({
      id: deviceId(item.id || String(index)),
      name: item.name,
      architecture: '',
      totalVramBytes: bytes(item.totalBytes) ?? 0n,
      freeVramBytes: bytes(item.availableBytes),
      reservedByHostBytes:
        (bytes(item.reservedBytes) ?? 0n) +
        (reserved.get(item.id) ?? 0n),
      utilizationPercent: 0,
      unifiedMemory: item.unified,
    })),
    sampledAtUnixMs: BigInt(Date.now()),
    backend: value.backend ?? '',
    pluginAbi: 0,
    cudaRuntimeMajor: 0,
    cudaRuntimeMinor: 0,
    driverVersion: '',
    metalFeatureSet: '',
    hipRuntimeVersion: '',
    commitLimitBytes: bytes(value.host.commitLimitBytes),
    commitAvailableBytes: bytes(value.host.commitAvailableBytes),
    cudaManagedKvBytes: bytes(value.cudaWorkspace?.managedKvBytes),
    cudaStagingBytes: bytes(value.cudaWorkspace?.stagingBytes),
    memoryArchitecture: value.memoryArchitecture,
    stale: value.stale,
  };
}

function source(
  modelPath: string,
  companionPaths: string[] = [],
  configPath?: string,
): ModelSourceSpec {
  return { modelPath, companionPaths, pluginPaths: [], configPath };
}

function context(settings: LoadOptions) {
  return {
    maxTokens: settings.contextSize,
    maxContextSize: settings.maxContextSize,
    automatic: settings.automaticContext,
    enableYarn: settings.yarn,
  };
}

function workspaceBytes(value?: string) {
  if (value === undefined) return undefined;
  const amount = Math.floor(Number(value) * 2 ** 30);
  if (!value.trim() || !Number.isSafeInteger(amount) || amount < 0)
    throw new ServerError(
      400,
      'invalid_configuration',
      'TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB must be finite and non-negative',
    );
  return BigInt(amount);
}

function loadSpec(input: ModelPlanInput, env: NodeJS.ProcessEnv): LoadSpec {
  const { settings: s, pairedPath, pairedSettings, draftPath } = input;
  const bits = s.kvQuantizationBits;
  const limit = Number(env.TYLOINFER_MOE_HOST_CACHE_BYTES);
  return {
    labels: {},
    source: source(input.modelPath, input.companionPaths, input.configPath),
    context: context(s),
    placement: {
      devices: s.deviceIds?.map(deviceId) ?? [],
      splitRatios: [],
      cpuOffloadLayers: [],
      moeGpuCacheBytes:
        s.moeGpuCacheGb === undefined ? undefined : bytes(Math.floor(s.moeGpuCacheGb * 2 ** 30)),
      moeHostCacheBytes: limit > 0 ? bytes(limit) : undefined,
      ssdStreaming:
        env.TYLOINFER_MOE_SSD_EXPERTS !== '0' && !Number(env.TYLOINFER_MOE_ASSERT_RESIDENT),
      streamLayerWeights: s.streamLayerWeights ?? env.TYLOINFER_LAYER_WEIGHT_STREAMING !== '0',
    },
    kv: {
      precision:
        bits === undefined
          ? undefined
          : bits === 0
            ? KvPrecisionMode.KV_PRECISION_MODE_FP16
            : KvPrecisionMode.KV_PRECISION_MODE_TURBOQUANT,
      keyBits: bits ? Math.floor(bits) : undefined,
      valueBits: bits ? Math.ceil(bits) : undefined,
      placement: s.kvPlacement && placements[s.kvPlacement],
      preallocate: s.kvRamPreallocated,
      vramPreallocated: s.kvVramPreallocated,
      gpuBudgetBytes: bytes(s.kvGpuBudgetBytes),
      ramBudgetBytes: bytes(s.kvRamBudgetBytes),
      qsaMode: s.qsaMode && modes[s.qsaMode],
      allocation: s.kvAllocation && allocations[s.kvAllocation],
      qsaGpuBudgetBytes: bytes(s.qsaKvBudgetBytes),
      qsaRamBudgetBytes: bytes(s.qsaKvRamBudgetBytes),
    },
    prefixCache: {
      enabled: s.prefixCache,
      ramBytes: bytes(s.prefixCacheRamBytes),
      diskBytes: bytes(s.prefixCacheDiskBytes),
    },
    batching: {
      maxConcurrentRequests: s.maxConcurrentRequests,
      prefillChunkTokens: bytes(s.prefillChunkSize),
      residentBudgetBytes: bytes(s.residentMemoryBytes),
      reservePercent: s.reservePercent,
      workspaceBytes:
        input.hardware.backend === 'cuda'
          ? workspaceBytes(env.TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB)
          : undefined,
    },
    speculative:
      draftPath || s.loadNativeMtp !== undefined
        ? {
            enableMtp: s.loadNativeMtp,
            draftModel: draftPath ? source(draftPath) : undefined,
          }
        : undefined,
    pairedDecision: pairedPath
      ? {
          source: source(pairedPath),
          context: pairedSettings && context(pairedSettings),
          fullVram: pairedSettings?.streamLayerWeights === false,
        }
      : undefined,
    deterministic: s.deterministic,
  };
}

export function planRequest(input: ModelPlanInput): PlanModelRequest {
  const env = { ...process.env, ...input.environment };
  const reserved = new Map<string, bigint>();
  let reservedRamBytes = 0n;
  let reservedSsdBytes = 0n;
  for (const load of Object.values(input.reservations)) {
    reservedRamBytes += bytes(load.requiredRamBytes) ?? 0n;
    reservedSsdBytes += bytes(load.ssdRequiredBytes) ?? 0n;
    // Unified memory is already included in the host total.
    if (input.hardware.memoryArchitecture === 'unified' || input.hardware.backend === 'cpu') continue;
    for (const device of load.perDevice ?? [])
      reserved.set(device.id, (reserved.get(device.id) ?? 0n) + BigInt(device.totalRequiredBytes));
  }
  const dtype = env.TYLOINFER_KV_DTYPE;
  const quantization = env.TYLOINFER_KV_TURBOQUANT_BITS;
  return {
    loadSpec: loadSpec(input, env),
    hardware: hardware(input.hardware, reserved),
    ssdAvailableBytes: bytes(input.diskAvailableBytes),
    reservedRamBytes,
    reservedSsdBytes,
    rawInt8:
      dtype === undefined && quantization === undefined
        ? undefined
        : !quantization && (dtype === 'q8' || dtype === 'int8'),
  };
}

function mode(value: QsaMode) {
  return value === QsaMode.QSA_MODE_ADAPTIVE
    ? 'auto'
    : QSA_MODES.find((name) => modes[name] === value);
}

function options(result: PlanResult, original: LoadOptions): LoadOptions {
  const kv = result.projectedSpec?.effective?.kv;
  const settings = { ...original };
  if (!kv) return settings;
  // Keep automatic context unset so the next plan can fit a different memory snapshot.
  if (kv.placement !== undefined && (original.kvPlacement || kv.placement !== placements.auto))
    settings.kvPlacement = KV_PLACEMENTS.find((name) => placements[name] === kv.placement);
  if (kv.preallocate !== undefined) settings.kvRamPreallocated = kv.preallocate;
  if (kv.qsaMode !== undefined && original.qsaMode) settings.qsaMode = mode(kv.qsaMode);
  if (kv.keyBits !== undefined && kv.valueBits !== undefined) {
    const bits = (kv.keyBits + kv.valueBits) / 2;
    if (bits !== 0 && !isKvBits(bits))
      throw new ServerError(502, 'runtime_protocol', 'Invalid native KV precision');
    settings.kvQuantizationBits = bits;
  }
  if (kv.gpuBudgetBytes !== undefined)
    settings.kvGpuBudgetBytes = number(kv.gpuBudgetBytes) ?? undefined;
  if (kv.ramBudgetBytes !== undefined)
    settings.kvRamBudgetBytes = number(result.ramBudgetBytes) ?? undefined;
  return settings;
}

export function loadPlanFromResult(result: PlanResult, input: ModelPlanInput): LoadPlan {
  const tier = result.tier;
  const limit = number(result.projectedSpec?.effective?.kv?.ramBudgetBytes);
  const pairedContextSize = result.projectedSpec?.effective?.pairedDecision?.context?.maxTokens;
  const pairedSettings = input.pairedSettings
    ? {
        ...input.pairedSettings,
        ...(pairedContextSize === undefined ? {} : { contextSize: pairedContextSize }),
      }
    : undefined;
  return {
    contextSize: result.contextSize ?? null,
    maxContext: result.maxFeasibleContext ?? null,
    precision: result.precision,
    weightsBytes: number(result.weightsBytes),
    expertRamBytes: number(result.expertRamBytes),
    expertSsdBytes: number(result.expertSsdBytes),
    kvBytes: number(result.kvBytes),
    gpuBudgetBytes: number(tier?.gpuBudgetBytes),
    ramRequiredBytes: number(tier?.ramRequiredBytes),
    ramWorkingSetBytes: number(tier?.ramWorkingSetBytes),
    ramBudgetBytes: number(result.ramBudgetBytes),
    ssdCapacityBytes: number(tier?.ssdCapacityBytes),
    ssdRequiredBytes: number(result.requiredSsdBytes),
    ssdAvailableBytes: number(result.ssdAvailableBytes),
    cacheMode: mode(result.cacheMode) ?? 'legacy',
    residentBytes: number(result.residentBytes),
    requiredRamBytes: number(result.requiredRamBytes) ?? 0,
    perDevice: result.perDevice.map((device, index) => ({
      id: device.device?.uuid || String(device.device?.index ?? index),
      totalRequiredBytes: number(device.totalRequiredBytes) ?? 0,
      weightBytes: number(device.weightBytes) ?? 0,
      kvBytes: number(device.kvBytes) ?? 0,
      qsaBytes: number(device.qsaBytes) ?? 0,
      workspaceBytes: number(device.workspaceBytes) ?? 0,
      overheadBytes: number(device.overheadBytes) ?? 0,
      availableBytes: number(device.availableBytes) ?? 0,
    })),
    availableBytes: number(result.availableBytes),
    usable: result.feasible,
    ...(result.blockingReasons[0] ? { reason: result.blockingReasons[0] } : {}),
    components: result.components.flatMap((item) => {
      const value = number(item.bytes);
      return value === null ? [] : [{ name: item.name, bytes: value }];
    }),
    settings: options(result, input.settings),
    ...(tier
      ? {
          tier: {
            indexerBytes: number(tier.indexerBytes) ?? 0,
            rawBytes: number(tier.rawBytes) ?? 0,
            gpuBudgetBytes: number(tier.gpuBudgetBytes) ?? 0,
            ramRequiredBytes: number(tier.ramRequiredBytes) ?? 0,
            fraction: tier.fraction,
            ramWorkingSetBytes: number(tier.ramWorkingSetBytes) ?? 0,
            ssdCapacityBytes: number(tier.ssdCapacityBytes) ?? 0,
          },
        }
      : {}),
    ...(result.relative ? { relative: true } : {}),
    ...(limit === null ? {} : { kvRamLimitBytes: limit }),
    ...(pairedSettings ? { pairedSettings } : {}),
  };
}

export function inspectCacheProfile(value: RpcCacheProfile | undefined): CacheProfile | undefined {
  if (!value) return undefined;
  return {
    max_context: value.maxContext,
    fixed_bytes: number(value.fixedBytes) ?? 0,
    fixed_components: value.fixedComponents.map((item) => ({
      group: item.group,
      name: item.name,
      layers: number(item.layers),
      bytes: number(item.bytes) ?? 0,
      ...(item.int8Bytes === undefined ? {} : { int8_bytes: number(item.int8Bytes) ?? undefined }),
      ...(item.maxRows === undefined ? {} : { max_rows: number(item.maxRows) ?? undefined }),
    })),
    components: value.components.map((item) => ({
      group: item.group,
      name: item.name,
      layers: number(item.layers),
      bytes_per_row: number(item.bytesPerRow) ?? 0,
      tokens_per_row: number(item.tokensPerRow) ?? 0,
      allocation: item.allocation as 'exact' | 'power_of_two',
      minimum_rows: number(item.minimumRows) ?? 0,
      row_rounding: item.rowRounding as 'ceil' | 'floor',
      active_after: number(item.activeAfter) ?? 0,
      subgroup: item.subgroup || null,
      ...(item.headDimension === undefined
        ? {}
        : { head_dimension: number(item.headDimension) ?? undefined }),
      ...(item.kvHeads === undefined ? {} : { kv_heads: number(item.kvHeads) ?? undefined }),
      ...(item.maxReadRowsPerToken === undefined
        ? {}
        : { max_read_rows_per_token: number(item.maxReadRowsPerToken) ?? undefined }),
      ...(item.int8BytesPerRow === undefined
        ? {}
        : { int8_bytes_per_row: number(item.int8BytesPerRow) ?? undefined }),
    })),
    ...(value.packedKvGroup === undefined
      ? {}
      : { packed_kv_group: number(value.packedKvGroup) ?? undefined }),
    ...(value.transientAttention
      ? {
          transient_attention: {
            projection: number(value.transientAttention.projection) ?? 0,
            score: number(value.transientAttention.score) ?? 0,
            tile: number(value.transientAttention.tile) ?? 0,
            ffn: number(value.transientAttention.ffn) ?? 0,
            output: number(value.transientAttention.output) ?? 0,
          },
        }
      : {}),
    ...(value.weightMemory
      ? {
          weight_memory: {
            stream_vram_bytes: number(value.weightMemory.streamVramBytes) ?? 0,
            stream_ram_bytes: number(value.weightMemory.streamRamBytes) ?? 0,
            resident_vram_bytes: number(value.weightMemory.residentVramBytes) ?? 0,
          },
        }
      : {}),
  };
}
