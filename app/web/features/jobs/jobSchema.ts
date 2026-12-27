import type { JobResource } from '@contracts/api';

export const TERMINAL_JOB_STATUSES = new Set<JobResource['status']>([
  'succeeded',
  'failed',
  'cancelled',
  'interrupted',
]);

export function isTerminalJob(job: JobResource): boolean {
  return TERMINAL_JOB_STATUSES.has(job.status);
}
