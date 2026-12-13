import { getApiBaseUrl, getApiToken, request } from './client';
import { modelObjects, type ModelDescription, type ModelStatus } from './resources/modelObjects';
import type { Hardware } from '../../../shared/inference/hardware';
import { statusWithCapabilities } from '@shared/views/runtimeViews';

let scope = '';
const samples = new Map<string, { until: number; value: Promise<unknown> }>();
export function cached<T>(key: string, read: () => Promise<T>, ttl = 250): Promise<T> {
  const current = `${getApiBaseUrl()}\0${getApiToken()}`;
  if (current !== scope) { samples.clear(); scope = current; }
  const previous = samples.get(key);
  if (previous && previous.until > Date.now()) return previous.value as Promise<T>;
  const value = read();
  samples.set(key, { until: Date.now() + ttl, value });
  void value.catch(() => { if (samples.get(key)?.value === value) samples.delete(key); });
  return value;
}
export const nativeModels = () => cached('models', () => modelObjects.list());
export const hardware = () => cached('hardware', () => request<Hardware>('/api/hardware'), 1000);
export const nativeStatus = (id: string): Promise<ModelStatus> => cached(`status:${id}`, async () => {
  const status = await modelObjects.status(id);
  if (status.state !== 'loaded') { samples.delete(`capabilities:${id}`); return status; }
  return statusWithCapabilities(status, await cached(`capabilities:${id}`, () => modelObjects.capabilities(id), 60000));
});
export function invalidateNativeState() { samples.clear(); }
export async function selectModel(id?: string | null): Promise<ModelDescription> {
  const list = await nativeModels();
  const model = id ? list.find(m => m.id === id || m.name === id) : list.find(m => m.state === 'loaded');
  if (!model) throw new Error('Select a loaded model.');
  return model;
}
