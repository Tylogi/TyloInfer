import type {
  JobResource,
  JobEventResource,
  JobKindResource,
  RuntimeLogEntry,
} from '@shared/types/api';
import type { DownloadEvent } from '@shared/types/contracts/downloads';
import { downloadsApi } from './downloads';
import { getOperation, operationList, removeOperation } from '../operations';
import { apiConnectionRevision, assertApiConnection, request } from '../client';
import { hubApi } from './hub';

import {
  downloadJob,
  downloadTarget,
  selectDownloadFiles,
} from '@shared/catalog/downloadPresentation';
export { downloadJob, selectDownloadFiles } from '@shared/catalog/downloadPresentation';
export const jobsApi = {
  async getJob(this: void, id: string): Promise<JobResource> {
    const revision = apiConnectionRevision();
    const local = await getOperation(id);
    assertApiConnection(revision);
    if (!local && id.startsWith('ui-')) throw new Error('Operation is no longer available.');
    return local ?? downloadJob(await downloadsApi.get(id));
  },
  async jobs(limit = 100): Promise<JobResource[]> {
    return [...operationList(), ...(await downloadsApi.list()).map(downloadJob)].slice(-limit);
  },
  async jobKinds(): Promise<JobKindResource[]> {
    return ['huggingface', 'modelscope'].map((provider) => ({
      kind: `download.${provider}`,
      payload_schema: {},
    }));
  },
  async createJob(this: void, kind: string, p: Record<string, unknown>): Promise<JobResource> {
    if (!/^download\.(huggingface|modelscope)$/.test(kind))
      throw new Error('Unknown download source.');
    const provider = kind.slice(9) as 'huggingface' | 'modelscope';
    const { repository, directory, revision } = downloadTarget(p);
    let files: string[] | undefined;
    if (Array.isArray(p.include) && p.include.length) {
      const model = await hubApi.get(provider, repository, revision);
      files = selectDownloadFiles(
        model.files.map((file) => file.path),
        p.include as string[],
      );
      if (!files.length) throw new Error('No matching files in this repository.');
    }
    return downloadJob(
      await downloadsApi.create({ provider, repository, directory, revision, files }),
    );
  },
  async cancelJob(id: string) {
    return downloadJob(await downloadsApi.cancel(id));
  },
  async retryJob(id: string) {
    return downloadJob(await downloadsApi.retry(id));
  },
  async deleteJob(id: string) {
    if (!removeOperation(id) && !id.startsWith('ui-')) await downloadsApi.remove(id);
  },
  async clearCompletedJobs() {
    const revision = apiConnectionRevision();
    for (const job of await jobsApi.jobs()) {
      assertApiConnection(revision);
      if (['succeeded', 'failed', 'cancelled'].includes(job.status))
        await jobsApi.deleteJob(job.id);
    }
  },
  async jobEvents(id: string, signal?: AbortSignal): Promise<RuntimeLogEntry[]> {
    const revision = apiConnectionRevision();
    const local = await getOperation(id);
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
    const { events } = await request<{ events: DownloadEvent[] }>(
      `/api/downloads/${encodeURIComponent(id)}/events`,
      { signal },
    );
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
  async streamJobEvents(
    id: string,
    onEvent: (event: JobEventResource) => void,
    signal: AbortSignal,
    after = 0,
  ) {
    const revision = apiConnectionRevision();
    let sequence = after;
    while (!signal.aborted && revision === apiConnectionRevision()) {
      const job = await jobsApi.getJob(id);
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
