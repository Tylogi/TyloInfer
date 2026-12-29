import type { DownloadSnapshot, DownloadEvent } from '@contracts/api/downloads';
import { request, apiConnectionRevision, assertApiConnection } from './client';
import type { JobResource, JobEventResource, RuntimeLogEntry } from '@contracts/api';
import { getOperation, operationList, removeOperation } from './operations';
import { getHubModel } from './models';
import { downloadJob, downloadTarget, matchingDownloadFiles } from '@contracts/catalog/downloads';

const endpoint = (id: string) => `/api/downloads/${encodeURIComponent(id)}`;
export const jobsApi = {
  getJob: async (id: string, signal?: AbortSignal): Promise<JobResource> => {
    const revision = apiConnectionRevision();
    const local = await getOperation(id, signal);
    assertApiConnection(revision, signal);
    if (!local && id.startsWith('ui-')) throw new Error('Operation is no longer available.');
    return local ?? downloadJob(await request<DownloadSnapshot>(endpoint(id), { signal }));
  },
  jobs: async (limit = 100): Promise<JobResource[]> => {
    const revision = apiConnectionRevision();
    const { downloads } = await request<{ downloads: DownloadSnapshot[] }>('/api/downloads');
    assertApiConnection(revision);
    return [...operationList(), ...downloads.map(downloadJob)].slice(-limit);
  },
  createJob: async (kind: string, p: Record<string, unknown>): Promise<JobResource> => {
    const { input, include } = downloadTarget(kind, p);
    if (include.length) {
      const model = await getHubModel(input.provider, input.repository, input.revision);
      input.files = matchingDownloadFiles(model.files, include);
    }
    return downloadJob(
      await request<DownloadSnapshot>('/api/downloads', {
        method: 'POST',
        body: JSON.stringify(input),
      }),
    );
  },
  cancelJob: async (id: string) => {
    return downloadJob(
      await request<DownloadSnapshot>(endpoint(id) + '/cancel', { method: 'POST' }),
    );
  },
  retryJob: async (id: string) => {
    return downloadJob(
      await request<DownloadSnapshot>(endpoint(id) + '/retry', { method: 'POST' }),
    );
  },
  deleteJob: async (id: string) => {
    if (!removeOperation(id) && !id.startsWith('ui-'))
      await request(endpoint(id), { method: 'DELETE' });
  },
  clearCompletedJobs: async () => {
    const revision = apiConnectionRevision();
    for (const job of await jobsApi.jobs()) {
      assertApiConnection(revision);
      if (['succeeded', 'failed', 'cancelled'].includes(job.status))
        await jobsApi.deleteJob(job.id);
    }
  },
  jobEvents: async (id: string, signal?: AbortSignal): Promise<RuntimeLogEntry[]> => {
    const revision = apiConnectionRevision();
    const local = await getOperation(id, signal);
    assertApiConnection(revision, signal);
    if (!local && id.startsWith('ui-')) return [];
    if (local)
      return local.error
        ? [
            {
              sequence: 1,
              level: 'error',
              message: local.error.message,
              fields: {},
              created_at: local.updated_at,
            },
          ]
        : [];
    const { events } = await request<{ events: DownloadEvent[] }>(endpoint(id) + '/events', {
      signal,
    });
    return events.map((event) => ({
      sequence: event.sequence,
      level: event.type === 'failed' ? 'error' : 'info',
      message: event.download.error ?? event.type,
      fields: {
        downloaded_bytes: event.download.bytesDownloaded,
        total_bytes: event.download.totalBytes,
      },
      created_at: event.time,
    }));
  },
  streamJobEvents: async (
    id: string,
    onEvent: (event: JobEventResource) => void,
    signal: AbortSignal,
    after = 0,
  ) => {
    const revision = apiConnectionRevision();
    let sequence = after;
    while (!signal.aborted && revision === apiConnectionRevision()) {
      const job = await jobsApi.getJob(id, signal);
      if (signal.aborted || revision !== apiConnectionRevision()) return;
      onEvent({
        job_id: id,
        sequence: ++sequence,
        type: 'state',
        level: 'info',
        progress: job.progress,
        data: { status: job.status, job },
        created_at: new Date().toISOString(),
      });
      if (!['running', 'queued', 'cancelling'].includes(job.status)) return;
      await new Promise<void>((resolve) => {
        const done = () => {
          clearTimeout(timer);
          signal.removeEventListener('abort', done);
          resolve();
        };
        const timer = setTimeout(done, 350);
        signal.addEventListener('abort', done, { once: true });
      });
    }
  },
};
