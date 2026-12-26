import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { cpus, freemem, totalmem } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { promisify } from 'node:util';

export interface Hardware {
  backend?: 'cuda' | 'metal' | 'hip' | 'cpu';
  sample_age_ms?: number;
  sequence?: number;
  stale?: boolean;
  engines?: number;
  cudaWorkspace?: { managedKvBytes: number; stagingBytes: number };
  cpuName: string | null;
  cpuCores: number | null;
  memoryArchitecture: 'unified' | 'discrete' | 'unknown';
  host: {
    totalBytes: number | null;
    availableBytes: number | null;
    commitLimitBytes?: number | null;
    commitAvailableBytes?: number | null;
  };
  devices: {
    id: string;
    name: string;
    totalBytes: number | null;
    availableBytes: number | null;
    unified: boolean;
  }[];
}

// The standalone HIP executable supports this query without loading a model.
// Custom transports have no device-probe contract.
export async function standaloneHardware(
  executable?: string,
  environment?: NodeJS.ProcessEnv,
): Promise<Hardware> {
  if (executable && /^tyloi-engine(?:\.exe)?$/i.test(basename(executable))) {
    const host = join(
      dirname(executable),
      process.platform === 'win32' ? 'tyloi-host.exe' : 'tyloi-host',
    );
    try {
      const { stdout } = await promisify(execFile)(
        existsSync(host) ? host : executable,
        ['--hardware-json'],
        {
          env: { ...process.env, ...environment },
          windowsHide: true,
          timeout: 5000,
        },
      );
      const sample = JSON.parse(stdout);
      if (sample?.host && Array.isArray(sample.devices)) return sample;
    } catch {
      // Older binaries do not implement --hardware-json.
    }
  }
  return {
    cpuName: cpus()[0]?.model || null,
    cpuCores: null,
    memoryArchitecture: 'unknown',
    host: { totalBytes: totalmem() || null, availableBytes: freemem() },
    devices: [],
  };
}
