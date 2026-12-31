export interface LoadRuntimeDevice {
  id: string;
  name?: string;
  memory_available_bytes?: number | null;
  unified_memory?: boolean | null;
}

export interface LoadRuntime {
  backend?: string;
  memory_architecture?: string;
  unified_memory?: boolean | null;
  host_memory_available_bytes?: number | null;
  host_memory_total_bytes?: number | null;
  runtime_memory_headroom_bytes?: number | null;
  gpu_devices?: LoadRuntimeDevice[];
  device_free_bytes?: number | null;
}

function measured(value: number | null | undefined): value is number {
  return value != null && Number.isFinite(value) && value >= 0;
}

function hasSeparateVram(runtime: LoadRuntime | null | undefined): boolean {
  return (
    runtime?.memory_architecture === 'discrete' ||
    (runtime?.memory_architecture == null && runtime?.unified_memory === false)
  );
}

function availableResidentMemory(runtime: LoadRuntime | null | undefined): number | null {
  const value = runtime?.runtime_memory_headroom_bytes ?? runtime?.host_memory_available_bytes;
  return measured(value) ? value : null;
}

export function availableLoadPools(
  runtime?: LoadRuntime | null,
  deviceIds: string[] = [],
): { vram: number | null; ram: number | null } {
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
  runtime?: LoadRuntime | null,
  deviceIds: string[] = [],
): number | null {
  if (!hasSeparateVram(runtime)) return availableResidentMemory(runtime);
  const { vram, ram } = availableLoadPools(runtime, deviceIds);
  return vram == null || ram == null ? null : vram + ram;
}

export type WeightRoles = Partial<Record<'dense' | 'experts' | 'embedding', number>>;
export type PressureSystem = {
  memory_pools?: Array<{ kind: string; capacity_bytes?: number | null }>;
  physical_memory_bytes?: number | null;
  runtime_memory_budget_bytes?: number | null;
};
export interface PressureRow {
  kind: 'vram' | 'ram' | 'shared' | 'combined';
  required: number | null | undefined;
  available: number | null | undefined;
}

export interface MemoryPressureOptions {
  weights?: number | null;
  roles?: WeightRoles;
  system?: PressureSystem;
  available?: number | null;
  moe?: boolean;
  combineMoe?: boolean;
  combineMemory?: boolean;
  useTotalCapacity?: boolean;
}

export interface VariantMemoryInput {
  estimated_resident_weight_bytes?: number | null;
  resident_weight_bytes?: number | null;
  estimated_weight_bytes_by_role?: WeightRoles;
  configuration: {
    required_memory_bytes?: number | null;
    available_memory_bytes?: number | null;
  };
}

export function variantMemoryPressureRows(
  variant: VariantMemoryInput | undefined,
  system?: PressureSystem,
  moe = false,
): PressureRow[] | undefined {
  if (!variant) return undefined;
  return memoryPressureRows({
    weights:
      variant.estimated_resident_weight_bytes ??
      variant.resident_weight_bytes ??
      (variant.configuration.required_memory_bytes == null
        ? null
        : variant.configuration.required_memory_bytes),
    roles: variant.estimated_weight_bytes_by_role,
    system,
    moe,
    combineMoe: true,
    useTotalCapacity: true,
    available: variant.configuration.available_memory_bytes,
  });
}

export function memoryPressureRows({
  weights,
  roles,
  system,
  available,
  moe = false,
  combineMoe = false,
  combineMemory = false,
  useTotalCapacity = false,
}: MemoryPressureOptions): PressureRow[] {
  const pools = system?.memory_pools ?? [];
  const vram = pools.find((pool) => pool.kind === 'vram');
  if (!vram || pools.some((pool) => pool.kind === 'uma')) {
    return [
      {
        kind: 'shared',
        required: weights,
        available: useTotalCapacity
          ? (pools.find((pool) => pool.kind === 'uma' || pool.kind === 'ram')?.capacity_bytes ??
            system?.physical_memory_bytes)
          : (available ?? system?.runtime_memory_budget_bytes ?? system?.physical_memory_bytes),
      },
    ];
  }
  if (moe || (roles?.experts ?? 0) > 0 || combineMemory) {
    if (combineMoe || combineMemory) {
      const ram =
        pools.find((pool) => pool.kind === 'ram')?.capacity_bytes ?? system?.physical_memory_bytes;
      return [
        {
          kind: 'combined',
          required: weights,
          available: vram.capacity_bytes == null || ram == null ? null : vram.capacity_bytes + ram,
        },
      ];
    }
    return [
      {
        kind: 'vram',
        required: roles?.dense == null ? null : roles.dense,
        available: vram.capacity_bytes,
      },
      {
        kind: 'ram',
        required:
          roles?.experts == null || roles?.embedding == null
            ? null
            : roles.experts + roles.embedding,
        available:
          pools.find((pool) => pool.kind === 'ram')?.capacity_bytes ??
          system?.physical_memory_bytes,
      },
    ];
  }
  return [
    {
      kind: 'vram',
      required: weights,
      available: vram.capacity_bytes,
    },
  ];
}
