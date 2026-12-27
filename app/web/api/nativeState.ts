import { apiConnectionRevision, assertApiConnection, request } from './client';
import { modelObjects, type ModelDescription, type ModelStatus } from './resources/modelObjects';
import type { Hardware } from '@contracts/api/native';
import { statusWithCapabilities } from '@contracts/format/runtime';

let scope = -1;
type Sample = {
  until: number;
  value: Promise<unknown>;
  controller: AbortController;
  readers: number;
  settled: boolean;
  identity?: string;
};
const samples = new Map<string, Sample>();

function start<T>(
  key: string,
  read: (signal: AbortSignal) => Promise<T>,
  until: number,
  identity?: string,
): Sample {
  const controller = new AbortController();
  const value = read(controller.signal);
  const sample: Sample = { until, value, controller, readers: 0, settled: false, identity };
  void value.then(
    () => {
      sample.settled = true;
    },
    () => {
      sample.settled = true;
      if (samples.get(key) === sample) samples.delete(key);
    },
  );
  return sample;
}

async function wait<T>(key: string, sample: Sample, signal?: AbortSignal): Promise<T> {
  signal?.throwIfAborted();
  sample.readers++;
  let cancel: Promise<never> | undefined;
  let abort: (() => void) | undefined;
  if (signal) {
    const pending = Promise.withResolvers<never>();
    cancel = pending.promise;
    abort = () => pending.reject(signal.reason);
    signal.addEventListener('abort', abort, { once: true });
  }
  try {
    if (signal?.aborted) abort?.();
    return (cancel ? await Promise.race([sample.value, cancel]) : await sample.value) as T;
  } finally {
    if (signal && abort) signal.removeEventListener('abort', abort);
    if (--sample.readers === 0 && signal?.aborted && !sample.settled) {
      if (samples.get(key) === sample) samples.delete(key);
      sample.controller.abort(signal.reason);
    }
  }
}

export async function cached<T>(
  key: string,
  read: (signal: AbortSignal) => Promise<T>,
  ttl = 250,
  signal?: AbortSignal,
  identity?: string,
): Promise<T> {
  signal?.throwIfAborted();
  const current = apiConnectionRevision();
  if (current !== scope) {
    invalidateNativeState();
    scope = current;
  }
  const now = Date.now();
  // Analysis includes full tensor tables. Retain only the selected checkpoint.
  for (const [id, sample] of samples)
    if (
      sample.settled &&
      (sample.until <= now ||
        (key.startsWith('analysis:') && id.startsWith('analysis:') && id !== key))
    )
      samples.delete(id);
  let sample = samples.get(key);
  if (!sample || sample.identity !== identity) {
    sample = start(key, read, now + ttl, identity);
    samples.set(key, sample);
  }
  return wait<T>(key, sample, signal);
}
export const nativeModels = () => cached('models', () => modelObjects.list());
export const hardware = () => cached('hardware', () => request<Hardware>('/api/hardware'), 1000);
export const nativeStatus = (id: string): Promise<ModelStatus> =>
  cached(`status:${id}`, async (signal) => {
    const revision = apiConnectionRevision();
    const status = await modelObjects.status(id, signal);
    assertApiConnection(revision, signal);
    const instance = status.runtime?.instance_id;
    const key = `capabilities:${id}`;
    // Only a stable worker identity lets capabilities survive a status poll.
    if (status.state !== 'loaded' || typeof instance !== 'string' || !instance) {
      samples.delete(key);
      return status.state === 'loaded'
        ? statusWithCapabilities(status, await modelObjects.capabilities(id, signal))
        : status;
    }
    const capabilities = await cached(
      key,
      (shared) => modelObjects.capabilities(id, shared),
      60_000,
      signal,
      instance,
    );
    return statusWithCapabilities(status, capabilities);
  });
export function invalidateNativeState() {
  samples.clear();
}
export async function selectModel(id?: string | null): Promise<ModelDescription> {
  const list = await nativeModels();
  const exact = id && list.find((m) => m.id === id);
  if (exact) return exact;
  const matches = id ? list.filter((m) => m.name === id) : list.filter((m) => m.state === 'loaded');
  if (id && matches.length > 1)
    throw new Error('Select a model by ID. Multiple models have this name.');
  const model = matches[0];
  if (!model) throw new Error('Select a loaded model.');
  return model;
}
