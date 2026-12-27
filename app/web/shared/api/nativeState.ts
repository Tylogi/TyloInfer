import { apiConnectionRevision, request } from './client';
import { modelObjects, type ModelDescription, type ModelStatus } from './resources/modelObjects';
import type { Hardware } from '@contracts/api/native';
import { SharedRead } from '@shared/inference/wait';
import { RuntimeCapabilityCache } from '@shared/inference/runtime-capability-cache';

const capabilities = new RuntimeCapabilityCache();
let scope = -1;
type Sample = { until: number; value: SharedRead<unknown> };
const samples = new Map<string, Sample>();
export async function cached<T>(
  key: string,
  read: (signal: AbortSignal) => Promise<T>,
  ttl = 250,
  signal?: AbortSignal,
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
      sample.value.settled &&
      (sample.until <= now ||
        (key.startsWith('analysis:') && id.startsWith('analysis:') && id !== key))
    )
      samples.delete(id);
  let sample = samples.get(key);
  if (!sample) {
    const value: SharedRead<T> = new SharedRead(read, () => {
      if (samples.get(key)?.value === value) samples.delete(key);
    });
    sample = { until: now + ttl, value };
    samples.set(key, sample);
  }
  return sample.value.wait(signal) as Promise<T>;
}
export const nativeModels = () => cached('models', () => modelObjects.list());
export const hardware = () => cached('hardware', () => request<Hardware>('/api/hardware'), 1000);
export const nativeStatus = (id: string): Promise<ModelStatus> =>
  cached(`status:${id}`, async (signal) => {
    const status = await modelObjects.status(id, signal);
    return capabilities.merge(status, (shared) => modelObjects.capabilities(id, shared), signal);
  });
export function invalidateNativeState() {
  samples.clear();
  capabilities.clear();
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
