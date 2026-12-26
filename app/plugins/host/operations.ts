import type { JobProgress } from '../../shared/types/contracts/jobs.ts';
import { loadJobProgress } from '../../shared/views/loadProgress.ts';
import { randomUUID } from 'node:crypto';
import type { InferenceService } from '../../shared/inference/service.ts';
import { ServerError } from '../../shared/inference/errors.ts';

const kinds: Record<string, string> = {
  'models/load': 'model.load',
  'models/unload': 'model.unload',
  'models/configure': 'model.configure',
  'models/register': 'model.register',
  'models/discover': 'model.discover',
  'policy/configure': 'runtime.memory.configure',
};

export interface Operation extends JobProgress {
  created_at: string;
  updated_at: string;
  error?: { message: string } | null;
}

/** Keeps bounded maintenance history without storing prompts or credentials. */
export class Operations {
  private readonly records = new Map<string, Operation>();
  private readonly inference: InferenceService;
  constructor(inference: InferenceService) {
    this.inference = inference;
  }
  async run<T>(
    endpoint: string,
    payload: Record<string, unknown>,
    work: () => Promise<T>,
  ): Promise<T> {
    const kind = kinds[endpoint];
    if (!kind) return work();
    const now = new Date().toISOString();
    const job: Operation = {
      id: randomUUID(),
      kind,
      status: 'running',
      progress: 0,
      payload: { instance_id: payload.id },
      created_at: now,
      updated_at: now,
    };
    this.records.set(job.id, job);
    try {
      const result = await work();
      job.status = 'succeeded';
      job.progress = 1;
      return result;
    } catch (error) {
      job.status = 'failed';
      job.error = { message: error instanceof Error ? error.message : String(error) };
      throw error;
    } finally {
      job.updated_at = new Date().toISOString();
      for (const [id, item] of this.records) {
        if (this.records.size <= 100) break;
        if (item.status !== 'running') this.records.delete(id);
      }
    }
  }
  async list() {
    return Promise.all(
      [...this.records.values()].map(async (job) => {
        if (
          job.kind === 'model.load' &&
          job.status === 'running' &&
          typeof job.payload.instance_id === 'string'
        ) {
          const value = (await this.inference.models.get(job.payload.instance_id)).describe()
            .loadProgress;
          if (value && job.status === 'running') Object.assign(job, loadJobProgress(value));
        }
        return { ...job };
      }),
    );
  }
  remove(id?: string) {
    if (id && this.records.get(id)?.status === 'running')
      throw new ServerError(409, 'operation_running', 'Wait for the operation to finish');
    for (const [key, job] of this.records)
      if ((!id || key === id) && job.status !== 'running') this.records.delete(key);
    return { removed: true };
  }
}
