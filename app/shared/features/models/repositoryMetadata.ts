import type { HubModelInfo, OfficialModelSource } from '@shared/types/api';

type Source = Pick<OfficialModelSource, 'provider' | 'repo_id' | 'revision'> & {
  available?: boolean;
};
type Load = (
  provider: Source['provider'],
  repo: string,
  revision?: string,
  signal?: AbortSignal,
) => Promise<HubModelInfo>;
interface Task {
  source: Source;
  key: string;
  background: boolean;
  controller: AbortController;
  promise: Promise<HubModelInfo>;
  resolve(info: HubModelInfo): void;
  reject(error: unknown): void;
}

export function repositoryKey(source: Source) {
  return `${source.provider}:${source.repo_id}:${source.revision || (source.provider === 'modelscope' ? 'master' : 'main')}`;
}

export class RepositoryMetadata {
  private cache = new Map<string, { info: HubModelInfo; expires: number }>();
  private pending = new Map<string, Task>();
  private retryAfter = new Map<string, number>();
  private queue: Task[] = [];
  private active = 0;

  private readonly load: Load;
  constructor(load: Load) {
    this.load = load;
  }

  peek(source: Source) {
    const cached = this.cache.get(repositoryKey(source));
    return cached && cached.expires > Date.now() ? cached.info : undefined;
  }

  read(source: Source, background = false): Promise<HubModelInfo> {
    const cached = this.peek(source);
    if (cached) return Promise.resolve(cached);
    const key = repositoryKey(source);
    const existing = this.pending.get(key);
    if (existing && !existing.controller.signal.aborted) {
      if (!background) {
        existing.background = false;
        this.pump();
      }
      return existing.promise;
    }
    let resolve!: Task['resolve'];
    let reject!: Task['reject'];
    const promise = new Promise<HubModelInfo>((done, fail) => {
      resolve = done;
      reject = fail;
    });
    const task = {
      source,
      key,
      background,
      controller: new AbortController(),
      promise,
      resolve,
      reject,
    };
    this.pending.set(key, task);
    this.queue.push(task);
    this.pump();
    return promise;
  }

  preload(sources: Source[]) {
    for (const source of sources) {
      if (
        source.available === false ||
        (this.retryAfter.get(repositoryKey(source)) ?? 0) > Date.now()
      )
        continue;
      void this.read(source, true).catch(() => {});
    }
  }

  cancelPending() {
    for (const task of this.pending.values()) {
      task.controller.abort();
      task.reject(new DOMException('Repository read cancelled', 'AbortError'));
    }
    this.pending.clear();
    this.queue = [];
  }

  private pump() {
    while (this.active < 3) {
      let index = this.queue.findIndex((task) => !task.background);
      if (index < 0) index = this.active < 2 && this.queue.length ? 0 : -1;
      if (index < 0) return;
      const task = this.queue.splice(index, 1)[0]!;
      this.active++;
      void this.run(task);
    }
  }

  private async run(task: Task) {
    try {
      const info = await this.load(
        task.source.provider,
        task.source.repo_id,
        task.source.revision || undefined,
        task.controller.signal,
      );
      if (task.controller.signal.aborted) return;
      if (this.cache.size >= 64) this.cache.delete(this.cache.keys().next().value!);
      this.cache.set(task.key, { info, expires: Date.now() + 5 * 60_000 });
      this.retryAfter.delete(task.key);
      task.resolve(info);
    } catch (error) {
      if (!task.controller.signal.aborted) this.retryAfter.set(task.key, Date.now() + 30_000);
      task.reject(error);
    } finally {
      if (this.pending.get(task.key) === task) this.pending.delete(task.key);
      this.active--;
      this.pump();
    }
  }
}
