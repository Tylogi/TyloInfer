import { cpus } from 'node:os';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const execute = promisify(execFile);
function cpuTime() {
  return cpus().reduce(
    (sum, cpu) => ({
      idle: sum.idle + cpu.times.idle,
      total: sum.total + Object.values(cpu.times).reduce((a, b) => a + b, 0),
    }),
    { idle: 0, total: 0 },
  );
}

export interface ResourceSample {
  sampledAt: number;
  intervalMs: number;
  cpuPercent: number | null;
  gpuPercent: Record<string, number>;
}

export class ResourceMonitor {
  private previous = cpuTime();
  private lastAt = Date.now();
  private pending?: Promise<ResourceSample>;
  private expires = 0;

  sample() {
    if (this.pending && Date.now() < this.expires) return this.pending;
    this.expires = Date.now() + 1500;
    this.pending = this.read();
    return this.pending;
  }

  private async read() {
    const now = Date.now(),
      current = cpuTime(),
      total = current.total - this.previous.total;
    const cpuPercent =
      total > 0
        ? Math.max(0, Math.min(100, 100 * (1 - (current.idle - this.previous.idle) / total)))
        : null;
    const intervalMs = now - this.lastAt;
    this.previous = current;
    this.lastAt = now;
    const gpuPercent: Record<string, number> = {};
    try {
      const { stdout } = await execute(
        'nvidia-smi',
        ['--query-gpu=index,utilization.gpu', '--format=csv,noheader,nounits'],
        { windowsHide: true, timeout: 1000, maxBuffer: 16384 },
      );
      for (const line of stdout.trim().split(/\r?\n/)) {
        const [id, value] = line.split(',').map((s) => s.trim());
        const percent = Number(value);
        if (id && value && Number.isFinite(percent) && percent >= 0 && percent <= 100)
          gpuPercent[id] = percent;
      }
    } catch {
      /* Utilization is optional when the device monitor is unavailable. */
    }
    return { sampledAt: now, intervalMs, cpuPercent, gpuPercent };
  }
}
