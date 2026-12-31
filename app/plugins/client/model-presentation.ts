import { isKvBits } from '@contracts/rules/kv';
import { loadJobProgress } from '../../shared/contracts/format/load-progress.ts';
import type { JobProgress } from '@contracts/api';
import type { LoadOptions, ModelDescription } from '../../shared/contracts/api/native.ts';
import type { LoadContextDefaults } from '@contracts/rules/load-context';

export function loadContext(settings: LoadOptions = {}): LoadContextDefaults {
  return {
    context_size: settings.contextSize ?? null,
    automatic: settings.qsaMode === undefined && settings.kvPlacement === undefined,
    ssd_kv: settings.kvPlacement === 'auto_ssd',
    ram_preallocated: settings.kvRamPreallocated ?? true,
    vram_preallocated: settings.kvVramPreallocated ?? false,
    reserve_percent:
      settings.reservePercent === 5 || settings.reservePercent === 20
        ? settings.reservePercent
        : 10,
    kv_allocation:
      settings.kvAllocation === 'safe' || settings.kvAllocation === 'streaming'
        ? settings.kvAllocation
        : undefined,
    deterministic: settings.deterministic,
    qsa_mode:
      settings.qsaMode === 'auto'
        ? 'adaptive'
        : settings.qsaMode === 'legacy' || settings.qsaMode === 'fp16'
          ? undefined
          : settings.qsaMode,
    kv_quantization: {
      enabled: true,
      bits: isKvBits(settings.kvQuantizationBits) ? settings.kvQuantizationBits : 8,
      algorithm: 'turboquant',
    },
    continuous_batching: settings.maxConcurrentRequests ?? 4,
    jev_weights: settings.streamLayerWeights === false ? 'vram' : 'stream',
    jev_priority: settings.jevPriority,
    yarn_enabled: settings.yarn,
  };
}

export function loadingJob(model: ModelDescription): JobProgress {
  return {
    id: `load:${model.id}`,
    kind: 'model.load',
    status: 'running',
    payload: { model: model.name, artifact_id: model.id },
    ...loadJobProgress(model.loadProgress),
  };
}
