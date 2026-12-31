import { cpus } from 'node:os';
import { setTimeout as delay } from 'node:timers/promises';
import type { HostRpcClient } from './rpc/client.ts';
import type { ResourceSample } from '../contracts/api/native.ts';
export type { ResourceSample } from '../contracts/api/native.ts';

type WorkerFailure = (id: string, message: string) => void;

const reconnectDelayMs = 100;
const maxReconnectDelayMs = 5_000;

function cpuTime() {
  return cpus().reduce(
    (sum, cpu) => ({
      idle: sum.idle + cpu.times.idle,
      total: sum.total + Object.values(cpu.times).reduce((a, b) => a + b, 0),
    }),
    { idle: 0, total: 0 },
  );
}

export class ResourceMonitor {
  private previous = cpuTime();
  private lastAt = Date.now();
  private latest?: ResourceSample;
  private readonly lifetime = new AbortController();
  private watching?: Promise<void>;

  start(client: Pick<HostRpcClient, 'watchTelemetry'>, onFailure?: WorkerFailure) {
    if (this.watching || this.lifetime.signal.aborted) return;
    this.watching = this.watch(client, onFailure);
  }

  private async watch(client: Pick<HostRpcClient, 'watchTelemetry'>, onFailure?: WorkerFailure) {
    let delayMs = reconnectDelayMs;
    while (!this.lifetime.signal.aborted) {
      try {
        await client.watchTelemetry(({ event }) => {
          const gpu: Record<string, number> = {};
          if (event?.$case === 'error' && event.value.metadata.event === 'INSTANCE_CRASHED') {
            const id = event.value.metadata.instance_id;
            if (id) onFailure?.(id, event.value.message);
          } else if (event?.$case === 'staticSnapshot' && event.value.hardware) {
            for (const [index, device] of event.value.hardware.devices.entries())
              gpu[device.id?.uuid || String(device.id?.index ?? index)] = device.utilizationPercent;
            this.latest = this.read(Number(event.value.hardware.sampledAtUnixMs), gpu);
            delayMs = reconnectDelayMs;
          } else if (event?.$case === 'dynamicMetrics') {
            for (const [index, metric] of event.value.devices.entries())
              gpu[metric.device?.uuid || String(metric.device?.index ?? index)] =
                metric.utilizationPercent;
            this.latest = this.read(Number(event.value.sampledAtUnixMs), gpu);
            delayMs = reconnectDelayMs;
          }
        }, this.lifetime.signal);
      } catch {
        if (this.lifetime.signal.aborted) break;
        // CPU sampling remains available if the native monitor disappears.
        this.latest = undefined;
      }
      if (this.lifetime.signal.aborted) break;
      try {
        await delay(delayMs, undefined, { signal: this.lifetime.signal });
      } catch {
        if (this.lifetime.signal.aborted) break;
        throw new Error('Telemetry reconnect delay failed');
      }
      delayMs = Math.min(delayMs * 2, maxReconnectDelayMs);
    }
  }

  close() {
    this.lifetime.abort();
    return this.watching;
  }

  sample(): ResourceSample {
    const now = Date.now();
    if (!this.latest || now - this.latest.sampledAt > 1500) this.latest = this.read(now, {});
    return this.latest;
  }

  private read(now: number, gpuPercent: Record<string, number>) {
    const current = cpuTime(),
      total = current.total - this.previous.total;
    const cpuPercent =
      total > 0
        ? Math.max(0, Math.min(100, 100 * (1 - (current.idle - this.previous.idle) / total)))
        : null;
    const intervalMs = now - this.lastAt;
    this.previous = current;
    this.lastAt = now;
    return { sampledAt: now, intervalMs, cpuPercent, gpuPercent };
  }
}
