import type { ModelStatus } from '../../contracts/api/native.ts';
import { statusWithCapabilities } from '../../contracts/format/runtime.ts';
import { SharedRead } from './wait.ts';

// A model can unload and restart between polls without ever being observed offline.
export class RuntimeCapabilityCache {
  private entries = new Map<
    string,
    { instance: string; until: number; value: SharedRead<Record<string, unknown>> }
  >();

  clear() {
    this.entries.clear();
  }

  async merge(
    status: ModelStatus,
    read: (signal: AbortSignal) => Promise<Record<string, unknown>>,
    signal?: AbortSignal,
  ): Promise<ModelStatus> {
    signal?.throwIfAborted();
    const now = Date.now();
    for (const [id, entry] of this.entries)
      if (entry.value.settled && entry.until <= now) this.entries.delete(id);
    const instance = status.runtime?.instance_id;
    if (status.state !== 'loaded' || typeof instance !== 'string' || !instance) {
      this.entries.delete(status.id);
      return status.state === 'loaded'
        ? statusWithCapabilities(status, await new SharedRead(read, () => {}).wait(signal))
        : status;
    }
    let cached = this.entries.get(status.id);
    if (cached?.instance !== instance) {
      const value: SharedRead<Record<string, unknown>> = new SharedRead(read, () => {
        if (this.entries.get(status.id)?.value === value) this.entries.delete(status.id);
      });
      cached = { instance, until: now + 60_000, value };
      this.entries.set(status.id, cached);
    }
    return statusWithCapabilities(status, await cached.value.wait(signal));
  }
}
