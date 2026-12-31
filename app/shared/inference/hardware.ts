import { cpus, freemem, totalmem } from 'node:os';
import type { HardwareSnapshot } from '../contracts/generated/plan.ts';

import type { Hardware } from '../contracts/api/native.ts';
export type { Hardware } from '../contracts/api/native.ts';

function bytes(value: bigint | undefined): number | null {
  return value !== undefined && value <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(value) : null;
}

function architecture(value: string): Hardware['memoryArchitecture'] {
  return value === 'unified' || value === 'discrete' ? value : 'unknown';
}

/** Convert the wire snapshot once, at the gRPC seam, into the existing app contract. */
export function hardwareFromSnapshot(snapshot: HardwareSnapshot): Hardware {
  const managedKvBytes = bytes(snapshot.cudaManagedKvBytes);
  const stagingBytes = bytes(snapshot.cudaStagingBytes);
  return {
    ...(snapshot.backend === 'cuda' || snapshot.backend === 'metal' || snapshot.backend === 'hip'
      ? { backend: snapshot.backend }
      : snapshot.backend === 'cpu'
        ? { backend: 'cpu' as const }
        : {}),
    ...(snapshot.stale === undefined ? {} : { stale: snapshot.stale }),
    cpuName: snapshot.cpuModel || null,
    cpuCores: snapshot.cpuPhysicalCores || null,
    memoryArchitecture: architecture(snapshot.memoryArchitecture),
    host: {
      totalBytes: bytes(snapshot.totalRamBytes),
      availableBytes: bytes(snapshot.availableRamBytes),
      commitLimitBytes: bytes(snapshot.commitLimitBytes),
      commitAvailableBytes: bytes(snapshot.commitAvailableBytes),
    },
    ...(managedKvBytes !== null && stagingBytes !== null
      ? { cudaWorkspace: { managedKvBytes, stagingBytes } }
      : {}),
    devices: snapshot.devices.map((device, index) => ({
      id: device.id?.uuid ?? String(device.id?.index ?? index),
      name: device.name,
      totalBytes: bytes(device.totalVramBytes),
      availableBytes: bytes(device.freeVramBytes),
      unified: device.unifiedMemory,
      ...(device.reservedByHostBytes
        ? { reservedBytes: bytes(device.reservedByHostBytes) ?? undefined }
        : {}),
    })),
  };
}

export function standaloneHardware(): Promise<Hardware> {
  return Promise.resolve({
    cpuName: cpus()[0]?.model || null,
    cpuCores: null,
    memoryArchitecture: 'unknown',
    host: { totalBytes: totalmem() || null, availableBytes: freemem() },
    devices: [],
  });
}
