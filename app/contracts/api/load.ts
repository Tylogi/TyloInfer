export type QsaCacheMode = 'automatic' | 'affine8' | 'tq4' | 'adaptive';
// Model data shapes shared by the Studio web app and the plugin Client.

import type { KvQuantizationSettings } from './runtime-settings.ts';

export interface ModelLoadContextSettings {
  qsa_mode?: QsaCacheMode;
  reserve_percent?: 5 | 10 | 20;
  precision?: number | null;
  automatic?: boolean;
  ssd_kv?: boolean;
  ram_preallocated?: boolean;
  vram_preallocated: boolean;
  kv_quantization?: KvQuantizationSettings;
}

export interface DownloadDirectoryStatus {
  directory: string | null;
  actual_directory: string;
  default_directory: string;
  disk_total_bytes?: number | null;
  disk_free_bytes?: number | null;
  disk_available_bytes?: number | null;
  download_reserved_bytes?: number;
  reclaimable_prefix_bytes?: number;
  evict_prefix_cache?: boolean;
}

export interface ModelDraftSelection {
  mtpId: string | null;
  draftId: string | null;
  enabled?: boolean;
}
