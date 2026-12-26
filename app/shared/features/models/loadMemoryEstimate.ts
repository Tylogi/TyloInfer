import type { ModelArtifact, ModelCacheProfile, RuntimeStatus } from '@shared/types/api';
import {
  availableResidentMemory,
  hasSeparateVram,
} from '@shared/features/runtime/memoryArchitecture';
import {
  estimateCacheBytes,
  quantizableKv,
  quantizedCacheProfile,
} from '@shared/features/models/cacheData';
import type { LoadContextDefaults } from '@shared/types/load-context';

function measured(value: number | null | undefined): value is number {
  return value != null && Number.isFinite(value) && value >= 0;
}

export function availableLoadPools(runtime?: RuntimeStatus | null, deviceIds: string[] = []) {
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
  runtime?: RuntimeStatus | null,
  deviceIds: string[] = [],
): number | null {
  if (!hasSeparateVram(runtime)) return availableResidentMemory(runtime);
  const { vram, ram } = availableLoadPools(runtime, deviceIds);
  return vram == null || ram == null ? null : vram + ram;
}

export function estimateModelWeights(
  model: ModelArtifact,
  placement: 'stream' | 'vram' = 'stream',
) {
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

export function estimateLoadMemory(
  model: ModelArtifact,
  profile: ModelCacheProfile,
  settings: LoadContextDefaults,
) {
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
