import type { JobResource } from '@shared/types/api';
import { ApiError, getApiBaseUrl, getApiToken } from './client';
import { invalidateNativeState } from './nativeState';

const operations = new Map<string, JobResource>();
const progress = new Map<string, () => Promise<{ completed: number; total: number } | undefined>>();
let scope = '';
function current() {
  const next = `${getApiBaseUrl()}\0${getApiToken()}`;
  if (next !== scope) { operations.clear(); progress.clear(); scope = next; }
  return scope;
}
export function startOperation(kind: string, payload: Record<string, unknown>, run: () => Promise<unknown>, poll?: () => Promise<{ completed: number; total: number } | undefined>): JobResource {
  const origin = current(), now = new Date().toISOString();
  const job: JobResource = { id: `ui-${crypto.randomUUID()}`, kind, payload, status: 'running', progress: 0, cancel_requested: false, created_at: now, updated_at: now };
  operations.set(job.id, job);
  if (poll) progress.set(job.id, poll);
  void Promise.resolve().then(() => {
    if (current() !== origin) throw new Error('The connection changed before this operation started.');
    return run();
  }).then(result => {
    job.status = 'succeeded'; job.progress = 1; job.result = result && typeof result === 'object' ? result as Record<string, unknown> : {};
  }, error => {
    job.status = 'failed'; job.error = { code: error instanceof ApiError ? error.code : 'operation_failed', message: error instanceof Error ? error.message : String(error), retryable: false, details: {} };
  }).finally(() => {
    if (current() !== origin) return;
    invalidateNativeState(); progress.delete(job.id); job.updated_at = new Date().toISOString();
    for (const [id, item] of operations) {
      if (operations.size <= 100) break;
      if (item.status !== 'running') operations.delete(id);
    }
  });
  return { ...job };
}
export async function getOperation(id: string): Promise<JobResource | undefined> {
  current(); const job = operations.get(id);
  if (!job) return;
  const value = await progress.get(id)?.();
  if (value && job.status === 'running') {
    job.progress = value.total ? value.completed / value.total : 0;
    job.progress_data = { ...value, completed_layers: value.completed, total_layers: value.total }; job.updated_at = new Date().toISOString();
  }
  return { ...job };
}
export function operationList() { current(); return [...operations.values()].map(j => ({ ...j })); }
export function removeOperation(id: string) {
  current(); const job = operations.get(id);
  if (job?.status === 'running') throw new Error('Wait for this operation to finish.');
  return operations.delete(id);
}
