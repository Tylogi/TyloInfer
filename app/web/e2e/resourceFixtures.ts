import { hardware, localModel } from './mockServer';

export const GiB = 2 ** 30;
export function device(unified = false, available = 16, host = 32) {
  return {
    ...hardware,
    memoryArchitecture: unified ? 'unified' : 'discrete',
    host: { totalBytes: 128 * GiB, availableBytes: host * GiB },
    devices: [
      {
        id: '0',
        name: 'Test GPU',
        unified,
        totalBytes: (unified ? 128 : 24) * GiB,
        availableBytes: (unified ? host : available) * GiB,
      },
    ],
  };
}
export function weights(name: string, dense: number, experts: number, ple = 0) {
  const m = localModel(
    name,
    name.replaceAll(' ', '-'),
    (dense + experts + ple) * GiB,
    experts ? 'qwen4_exp' : 'qwen3_5',
  );
  return {
    ...m,
    summary: {
      ...m.summary!,
      pleBytes: ple * GiB,
      weights: { dense: dense * GiB, experts: experts * GiB, embedding: 0 },
    },
  };
}
export const memory = {
  resident_bytes: 12 * GiB,
  resident_weight_bytes: 9 * GiB,
  resident_buffer_bytes: GiB,
  kv_cache_bytes: 2 * GiB,
  kv_cache_contexts: 1,
  prefix_cache_hot_bytes: 0,
  prefix_cache_hot_blocks: 0,
  prefix_cache_ram_bytes: GiB,
  prefix_cache_ram_max_bytes: 4 * GiB,
  prefix_cache_ram_blocks: 2,
  ram_expert_enabled: true,
  ram_expert_payload_bytes: 3 * GiB,
  ram_weight_bytes: 3 * GiB,
  qsa_kv_ram_enabled: true,
  qsa_kv_ram_bytes: 2 * GiB,
  qsa_kv_ram_limit_bytes: 8 * GiB,
  ssd_expert_enabled: true,
  ssd_expert_payload_bytes: 6 * GiB,
  ssd_ple_enabled: true,
  ssd_ple_payload_bytes: GiB,
  qsa_kv_ssd_enabled: true,
  qsa_kv_ssd_bytes: 4 * GiB,
  qsa_kv_resident_bytes: 2 * GiB,
  qsa_kv_budget_bytes: 8 * GiB,
};
