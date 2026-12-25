import { apiConnectionRevision, request } from './client';
import { modelObjects, type ModelDescription, type ModelStatus } from './resources/modelObjects';
import type { Hardware } from '../../../shared/inference/hardware';
import { waitWithSignal } from '@shared/inference/wait';
import { RuntimeCapabilityCache } from '@shared/views/runtimeViews';

const capabilities = new RuntimeCapabilityCache();
let scope = -1;
type Sample = { until: number; value: Promise<unknown>; controller: AbortController; readers: number; settled: boolean };
const samples = new Map<string, Sample>();
export async function cached<T>(key: string, read: (signal: AbortSignal) => Promise<T>, ttl = 250, signal?: AbortSignal): Promise<T> {
  signal?.throwIfAborted();
  const current = apiConnectionRevision();
  if (current !== scope) { invalidateNativeState(); scope = current; }
  const now = Date.now();
  // Analysis includes full tensor tables. Retain only the selected checkpoint.
  for (const [id, sample] of samples)
    if (sample.settled && (sample.until <= now || (key.startsWith('analysis:') && id.startsWith('analysis:') && id !== key)))
      samples.delete(id);
  let sample = samples.get(key);
  if (!sample) {
    const controller = new AbortController();
    const value = read(controller.signal);
    const created = { until: now + ttl, value, controller, readers: 0, settled: false };
    sample = created;
    samples.set(key, created);
    void value.then(() => { created.settled = true; }, () => {
      created.settled = true;
      if (samples.get(key) === created) samples.delete(key);
    });
  }
  sample.readers++;
  try {
    return await waitWithSignal(sample.value as Promise<T>, signal);
  } finally {
    // Closing one panel must not cancel the same inspection for a pending load.
    if (!--sample.readers && !sample.settled && signal?.aborted) {
      if (samples.get(key) === sample) samples.delete(key);
      sample.controller.abort(signal.reason);
    }
  }
}
export const nativeModels = () => cached('models', () => modelObjects.list());
export const hardware = () => cached('hardware', () => request<Hardware>('/api/hardware'), 1000);
export const nativeStatus = (id: string): Promise<ModelStatus> => cached(`status:${id}`, async () => {
  const status = await modelObjects.status(id);
  return capabilities.merge(status, () => modelObjects.capabilities(id));
});
export function invalidateNativeState() { samples.clear(); capabilities.clear(); }
export async function selectModel(id?: string | null): Promise<ModelDescription> {
  const list = await nativeModels();
  const model = id ? list.find(m => m.id === id || m.name === id) : list.find(m => m.state === 'loaded');
  if (!model) throw new Error('Select a loaded model.');
  return model;
}
