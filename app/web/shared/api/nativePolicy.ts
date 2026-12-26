import { memoryPolicyView, memoryPolicyPatch } from '@shared/views/policyViews';
import type { RuntimeMemoryPolicy } from '@shared/types/runtime';
import type { RuntimePolicy } from '../../../shared/inference/models/policy';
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
export async function configureMemoryPolicy(value: Partial<RuntimeMemoryPolicy>) {
  const next = memoryPolicyPatch(value);
  const job = startOperation('runtime.memory.configure', value, () => configureServerPolicy(next));
  return { operation_id: job.id };
}
