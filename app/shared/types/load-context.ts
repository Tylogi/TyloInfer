import type { KvQuantizationSettings } from './runtime';
import type { QsaCacheMode } from './models';

export interface LoadContextDefaults {
  reserve_percent?: 5 | 10 | 20;
  precision?: number | null;
  context_size: number | null;
  automatic: boolean;
  jev_weights?: 'stream' | 'vram';
  jev_priority?: 'primary' | 'jev';
  continuous_batching?: number;
  deterministic?: boolean;
  kv_allocation?: 'safe' | 'streaming';
  yarn_enabled?: boolean;
  qsa_mode?: QsaCacheMode;
  ssd_kv: boolean;
  ram_preallocated: boolean;
  vram_preallocated: boolean;
  kv_quantization: KvQuantizationSettings;
}
