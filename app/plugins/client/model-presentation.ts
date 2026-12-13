import type { LoadOptions } from './model-api.ts';
import type { LoadContextDefaults } from '@shared/types/load-context';

export function loadContext(settings: LoadOptions = {}): LoadContextDefaults {
  return { context_size: settings.contextSize ?? null, automatic: settings.qsaMode === undefined && settings.kvPlacement === undefined,
    ssd_kv: settings.kvPlacement === 'auto_ssd', ram_preallocated: settings.kvRamPreallocated ?? true,
    vram_preallocated: settings.kvVramPreallocated ?? false, reserve_percent: settings.reservePercent ?? 10,
    kv_allocation: settings.kvAllocation,
    qsa_mode: settings.qsaMode === 'auto' ? 'adaptive' : settings.qsaMode === 'legacy' ? undefined : settings.qsaMode,
    kv_quantization: { enabled: true, bits: settings.kvQuantizationBits || 8, algorithm: 'turboquant' },
    continuous_batching: settings.maxConcurrentRequests ?? 4, jev_weights: settings.streamLayerWeights === false ? 'vram' : 'stream',
    jev_priority: settings.jevPriority, yarn_enabled: settings.yarn } as LoadContextDefaults;
}

export function loadingJob(model: { id: string; name: string; loadProgress?: { completed: number; total: number } }) {
  return { id: `load:${model.id}`, kind: 'model.load', status: 'running', payload: { model: model.name, artifact_id: model.id },
    progress: model.loadProgress?.total ? model.loadProgress.completed / model.loadProgress.total : 0,
    progress_data: { completed_layers: model.loadProgress?.completed, total_layers: model.loadProgress?.total } };
}
