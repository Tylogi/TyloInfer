import { repositoryKey } from '../catalog/repository.ts';
import type { HubModelInfo, OfficialModelSource } from '../api/index.ts';

type Source = Pick<OfficialModelSource, 'provider' | 'repo_id' | 'revision'> & {
  available?: boolean;
};
type Controller<S> = { signal: S; abort(): void };
type Load<T, S> = (
  provider: Source['provider'],
  repo: string,
  revision?: string,
  signal?: S,
) => Promise<T>;
interface Task<T, S> {
  source: Source;
  key: string;
  background: boolean;
  controller: Controller<S>;
  promise: Promise<T>;
  resolve(info: T): void;
  reject(error: unknown): void;
}

export class RepositoryMetadata<S extends { aborted: boolean; reason: unknown }, T = HubModelInfo> {
  private cache = new Map<string, { info: T; expires: number }>();
  private pending = new Map<string, Task<T, S>>();
  private retryAfter = new Map<string, number>();
  private queue: Task<T, S>[] = [];
  private active = 0;

  private readonly Controller: new () => Controller<S>;
  private readonly load: Load<T, S>;
  constructor(Controller: new () => Controller<S>, load: Load<T, S>) {
    this.Controller = Controller;
    this.load = load;
  }

  peek(source: Source) {
    const cached = this.cache.get(repositoryKey(source));
    return cached && cached.expires > Date.now() ? cached.info : undefined;
  }

  read(source: Source, background = false): Promise<T> {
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
    const { promise, resolve, reject } = Promise.withResolvers<T>();
    const task = {
      source,
      key,
      background,
      controller: new this.Controller(),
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
      task.reject(task.controller.signal.reason);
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

  private async run(task: Task<T, S>) {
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
