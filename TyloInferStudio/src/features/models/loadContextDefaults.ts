import { getApiBaseUrl } from '../../shared/api/client';
import type { KvQuantizationSettings } from '../../shared/api/resources/runtime';
import type { QsaCacheMode } from '../../shared/api/resources/models';

export interface LoadContextDefaults {
  context_size: number | null;
  automatic: boolean;
  jev_weights?: 'stream' | 'vram';
  jev_priority?: 'primary' | 'jev';
  continuous_batching?: number;
  kv_allocation?: 'safe' | 'streaming';
  yarn_enabled?: boolean;
  qsa_mode?: QsaCacheMode;
  ssd_kv: boolean;
  ram_preallocated: boolean;
  vram_preallocated: boolean;
  kv_quantization: KvQuantizationSettings;
}

export const DEFAULT_LOAD_CONTEXT: LoadContextDefaults = {
  context_size: null, automatic: true, jev_weights: 'stream', ssd_kv: false,
  ram_preallocated: true, vram_preallocated: true,
  kv_quantization: { enabled: true, bits: 8, algorithm: 'turboquant' },
};

function key(model?: string) {
  return `tyloinfer.studio.load-context.v1:${getApiBaseUrl() || window.location.origin}${model ? `:model:${model}` : ''}`;
}

export function readLoadContext(model?: string): LoadContextDefaults {
  try {
    const value = JSON.parse(localStorage.getItem(key(model)) || '{}');
    if (!value || typeof value !== 'object' || Array.isArray(value)) return structuredClone(DEFAULT_LOAD_CONTEXT);
    const result = structuredClone(DEFAULT_LOAD_CONTEXT);
    if (Number.isSafeInteger(value.context_size) && value.context_size >= 512 && value.context_size <= 2147483647)
      result.context_size = value.context_size;
    for (const field of ['automatic', 'ssd_kv', 'ram_preallocated', 'vram_preallocated'] as const)
      if (typeof value[field] === 'boolean') result[field] = value[field];
    if (typeof value.kv_quantization?.enabled === 'boolean' && [2, 2.5, 3, 3.5, 4, 6, 8].includes(value.kv_quantization.bits))
      result.kv_quantization = { enabled: true, bits: value.kv_quantization.enabled ? value.kv_quantization.bits : 8, algorithm: 'turboquant' };
    if (value.jev_weights === 'stream' || value.jev_weights === 'vram') result.jev_weights = value.jev_weights;
    if (value.jev_priority === 'primary' || value.jev_priority === 'jev') result.jev_priority = value.jev_priority;
    if (value.kv_allocation === 'safe' || value.kv_allocation === 'streaming') result.kv_allocation = value.kv_allocation;
    if (Number.isInteger(value.continuous_batching) && value.continuous_batching >= 0 && value.continuous_batching <= 32)
      result.continuous_batching = Math.max(1, value.continuous_batching);
    if (typeof value.yarn_enabled === 'boolean') result.yarn_enabled = value.yarn_enabled;
    if (['automatic', 'affine8', 'tq4', 'adaptive'].includes(value.qsa_mode)) result.qsa_mode = value.qsa_mode;
    if (!result.ssd_kv) result.ram_preallocated = true;
    return result;
  } catch { return structuredClone(DEFAULT_LOAD_CONTEXT); }
}

export function saveLoadContext(value: LoadContextDefaults, model?: string) {
  try { localStorage.setItem(key(model), JSON.stringify(value)); } catch { /* The current page remains usable without storage. */ }
}
