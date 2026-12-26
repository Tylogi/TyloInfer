import type { RuntimePolicy } from '../inference/models/policy';
import type { Hardware } from '../inference/hardware';
import type { ModelStatus } from '../inference/models/types';
import type { RuntimeMemoryPolicy } from '../types/runtime';

const memoryPolicyFields = [
  ['total_limit_bytes', 'residentBytes'],
  ['model_limit_bytes', 'weightBytes'],
  ['prefix_limit_bytes', 'prefixHotBytes'],
  ['prefix_ram_limit_bytes', 'prefixRamBytes'],
  ['prefix_disk_limit_bytes', 'prefixDiskBytes'],
  ['prefix_directory', 'cacheDirectory'],
] as const;

export function memoryPolicyPatch(input: Partial<RuntimeMemoryPolicy>): Partial<RuntimePolicy> {
  return Object.fromEntries(
    memoryPolicyFields
      .filter(([field]) => Object.hasOwn(input, field))
      .map(([field, target]) => [target, input[field]]),
  );
}

type EffectiveRuntimePolicy = RuntimePolicy & { effectiveCacheDirectory?: string | null };

export function memoryPolicyView(
  policy: EffectiveRuntimePolicy,
  h: Hardware,
  current: ModelStatus[],
): RuntimeMemoryPolicy {
  const resident = current.reduce(
    (sum, m) => sum + Number(m.runtime?.resident_bytes ?? m.runtime?.resident_weight_bytes ?? 0),
    0,
  );
  const free =
    h.memoryArchitecture === 'unified'
      ? h.host.availableBytes
      : h.devices.reduce((sum, d) => sum + (d.availableBytes ?? 0), 0);
  const capacity =
    h.memoryArchitecture === 'unified'
      ? h.host.totalBytes
      : h.devices.reduce((sum, d) => sum + (d.totalBytes ?? 0), 0);
  const automatic = free === null ? null : Math.min(capacity ?? Infinity, free + resident);
  return {
    total_limit_bytes: policy.residentBytes,
    model_limit_bytes: policy.weightBytes,
    prefix_limit_bytes: policy.prefixHotBytes,
    prefix_ram_limit_bytes: policy.prefixRamBytes,
    prefix_disk_limit_bytes: policy.prefixDiskBytes,
    prefix_directory: policy.cacheDirectory,
    actual_prefix_directory: policy.effectiveCacheDirectory ?? '',
    effective_total_limit_bytes: policy.residentBytes ?? automatic,
    automatic_total_limit_bytes: automatic,
    total_capacity_limit_bytes: capacity,
    effective_prefix_ram_limit_bytes: current.reduce(
      (sum, m) => sum + Number(m.runtime?.prefix_cache_ram_max_bytes ?? 0),
      0,
    ),
  };
}
