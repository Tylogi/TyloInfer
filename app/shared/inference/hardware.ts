import { isHardware } from '../../contracts/api/native.ts';
import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { cpus, freemem, totalmem } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { promisify } from 'node:util';

import type { Hardware } from '../../contracts/api/native.ts';
export type { Hardware } from '../../contracts/api/native.ts';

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
      const sample: unknown = JSON.parse(stdout);
      if (isHardware(sample)) return sample;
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
