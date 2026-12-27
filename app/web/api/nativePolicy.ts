import { memoryPolicyView, memoryPolicyPatch } from '@contracts/format/policy';
import type { RuntimeMemoryPolicy } from '@contracts/api/runtime-settings';
import type { RuntimePolicy } from '@contracts/api/native';
import { request } from './client';
import { cached, hardware, nativeModels, nativeStatus, invalidateNativeState } from './nativeState';
import { startOperation } from './operations';

type Policy = RuntimePolicy & { effectiveCacheDirectory: string | null };
export const serverPolicy = () =>
  cached('policy', () => request<Policy>('/api/server/policy'), 1000);
export async function configureServerPolicy(value: Partial<RuntimePolicy>) {
  const policy = await request<Policy>('/api/server/policy', {
    method: 'PUT',
    body: JSON.stringify(value),
  });
  invalidateNativeState();
  return policy;
}
export async function memoryPolicy(): Promise<RuntimeMemoryPolicy> {
  const [policy, h, models] = await Promise.all([serverPolicy(), hardware(), nativeModels()]);
  const current = await Promise.all(
    models.filter((m) => m.state === 'loaded').map((m) => nativeStatus(m.id)),
  );
  return memoryPolicyView(policy, h, current);
}
export function configureMemoryPolicy(value: Partial<RuntimeMemoryPolicy>) {
  const next = memoryPolicyPatch(value);
  const job = startOperation('runtime.memory.configure', value, () => configureServerPolicy(next));
  return Promise.resolve({ operation_id: job.id });
}
