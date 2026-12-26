import { mkdir, realpath, stat } from 'node:fs/promises';
import { isAbsolute } from 'node:path';
import type { Engine } from '../engine.ts';
import type { Models } from './models.ts';
import type { Model } from './model.ts';
import type { LoadOptions } from './types.ts';
import { ServerError } from '../errors.ts';

export interface RuntimePolicy {
  mtpEnabled: boolean;
  residentBytes: number | null;
  weightBytes: number | null;
  prefixHotBytes: number | null;
  prefixRamBytes: number | null;
  prefixDiskBytes: number | null;
  cacheDirectory: string | null;
}

interface CacheRestore {
  model: Model;
  worker: Model['cacheWorker'];
  parameters: Record<string, number>;
}

export class ModelPolicy {
  private readonly pending = new Map<Model, CacheRestore>();
  private current: RuntimePolicy;
  private updating = false;
  private readonly budgetWriters = new Set<Model>();
  readonly #policyWrite = Symbol('policy cache write');
  private readonly defaultDirectory: string | undefined;
  private readonly models: Models;
  constructor(models: Models) {
    this.models = models;
    this.defaultDirectory = models.options.cacheDirectory;
    this.current = models.database.getSetting<RuntimePolicy>('runtimePolicy', {
      mtpEnabled: true,
      residentBytes: null,
      weightBytes: null,
      prefixHotBytes: null,
      prefixRamBytes: null,
      prefixDiskBytes: null,
      cacheDirectory: null,
    });
    if (this.current.cacheDirectory) models.options.cacheDirectory = this.current.cacheDirectory;
  }

  get mtpEnabled() {
    return this.current.mtpEnabled;
  }
  assertIdle(model?: Model) {
    if (model && this.pending.has(model) && this.pending.get(model)!.worker === model.cacheWorker)
      throw new ServerError(
        503,
        'cache_out_of_sync',
        'Retry the cache settings update or reload this model',
      );
    if (this.updating)
      throw new ServerError(409, 'configuration_busy', 'A settings update is already running');
  }
  // Keep per-model writes independent, but never overlap a policy snapshot or rollback.
  async writeBudget<T>(model: Model, write: () => Promise<T>, owner?: symbol): Promise<T> {
    if (owner === this.#policyWrite) return await write();
    this.assertIdle(model);
    if (this.budgetWriters.has(model))
      throw new ServerError(
        409,
        'configuration_busy',
        'A budget update is already running for this model',
      );
    this.budgetWriters.add(model);
    try {
      return await write();
    } finally {
      this.budgetWriters.delete(model);
    }
  }

  private async restore(entries: CacheRestore[], cause?: unknown) {
    const failures: unknown[] = [];
    for (const entry of entries) {
      const { model, worker, parameters } = entry;
      // Replacements start from the committed policy and must never inherit an old worker's limits.
      try {
        if (model.cacheWorker === worker)
          await model.cache('budget', parameters, this.#policyWrite);
        this.pending.delete(model);
      } catch (error) {
        if (model.cacheWorker !== worker) {
          this.pending.delete(model);
          continue;
        }
        failures.push(error);
        if (!this.pending.has(model)) {
          this.pending.set(model, entry);
          void worker?.then(() => {
            if (this.pending.get(model) === entry) this.pending.delete(model);
          });
        }
      }
    }
    if (failures.length) {
      const ids = [...this.pending.keys()].map((model) => model.id).join(', ');
      const error = new ServerError(
        503,
        'cache_rollback_failed',
        `Could not restore cache budgets for ${ids}. Retry the settings update or reload these models.`,
      );
      error.cause = new AggregateError(failures, 'Cache rollback failed', { cause });
      throw error;
    }
  }

  snapshot() {
    const outOfSyncModels = [...this.pending.keys()].map((model) => model.id);
    return {
      ...this.current,
      ...(outOfSyncModels.length ? { outOfSyncModels } : {}),
      residentBytes: this.models.configuration().memoryBudgetBytes,
      effectiveCacheDirectory: this.models.options.cacheDirectory ?? null,
    };
  }

  defaults(): LoadOptions {
    const count = this.models.configuration().maxModels;
    return {
      ...(this.current.prefixRamBytes === null
        ? {}
        : { prefixCacheRamBytes: Math.floor(this.current.prefixRamBytes / count) }),
      ...(this.current.prefixDiskBytes === null
        ? {}
        : { prefixCacheDiskBytes: Math.floor(this.current.prefixDiskBytes / count) }),
    };
  }

  environment(): Record<string, string> {
    const result: Record<string, string> = {},
      count = this.models.configuration().maxModels;
    if (this.current.prefixHotBytes !== null)
      result.TYLOINFER_RUNTIME_PREFIX_CACHE_HOT_BYTES = String(
        Math.floor(this.current.prefixHotBytes / count),
      );
    return result;
  }

  async configure(input: Partial<RuntimePolicy>) {
    this.models.assertOpen();
    this.assertIdle();
    if (this.budgetWriters.size)
      throw new ServerError(409, 'configuration_busy', 'A model budget update is already running');
    for (const [key, value] of Object.entries(input)) {
      if (!(key in this.current))
        throw new ServerError(400, 'unknown_configuration', `Unknown policy: ${key}`);
      if (key === 'mtpEnabled') {
        if (typeof value !== 'boolean')
          throw new ServerError(400, 'invalid_policy', 'mtpEnabled must be boolean');
      } else if (key === 'cacheDirectory') {
        if (
          value !== null &&
          (typeof value !== 'string' || !isAbsolute(value) || value.includes('\0'))
        )
          throw new ServerError(
            400,
            'invalid_directory',
            'Cache directory must be an absolute path or null',
          );
      } else if (
        value !== null &&
        (!Number.isSafeInteger(value) ||
          Number(value) < (key === 'residentBytes' || key === 'weightBytes' ? 1 : 0))
      )
        throw new ServerError(400, 'invalid_budget', `${key} must be a valid byte count or null`);
    }
    this.updating = true;
    try {
      if (this.pending.size) await this.restore([...this.pending.values()]);
      const before = this.snapshot(),
        next = { ...this.current, ...input };
      const changed = Object.keys(input).filter(
        (key) => input[key as keyof RuntimePolicy] !== before[key as keyof RuntimePolicy],
      );
      if (!changed.length) return before;
      const onlyInference = changed.every((key) => key === 'mtpEnabled');
      const loaded = onlyInference ? [] : this.models.localPolicyTargets();
      if (
        loaded.length &&
        changed.some(
          (key) => key === 'cacheDirectory' || key === 'residentBytes' || key === 'weightBytes',
        )
      )
        throw new ServerError(
          409,
          'models_busy',
          'Unload models before changing resident budgets or the cache directory',
        );
      if (changed.includes('cacheDirectory') && next.cacheDirectory) {
        await mkdir(next.cacheDirectory, { recursive: true });
        next.cacheDirectory = await realpath(next.cacheDirectory);
        if (!(await stat(next.cacheDirectory)).isDirectory())
          throw new ServerError(400, 'invalid_directory', 'Select a directory');
      }
      const count = this.models.configuration().maxModels;
      const applied: CacheRestore[] = [];
      try {
        const cacheChanged = changed.some((key) => key.startsWith('prefix'));
        if (cacheChanged)
          for (const model of loaded) {
            // A live policy update must respect the same overrides as a cold load.
            const overrides = this.models.effectiveSettings(model.id, undefined, {});
            if (overrides.prefixCache === false) continue;
            const changes: Record<string, number> = {};
            for (const [field, parameter, override] of [
              ['prefixHotBytes', 'target_bytes', undefined],
              ['prefixRamBytes', 'ram_target_bytes', overrides.prefixCacheRamBytes],
              ['prefixDiskBytes', 'disk_target_bytes', overrides.prefixCacheDiskBytes],
            ] as const) {
              if (!changed.includes(field) || override !== undefined) continue;
              const value = next[field];
              if (value === null)
                throw new ServerError(
                  409,
                  'models_busy',
                  'Unload models to restore automatic cache budgets',
                );
              changes[parameter] = Math.floor(value / count);
            }
            if (!Object.keys(changes).length) continue;
            const worker = model.cacheWorker;
            const status = (await model.status()).runtime;
            if (!status || model.cacheWorker !== worker)
              throw new ServerError(
                409,
                'models_busy',
                'Model changed while updating cache budgets',
              );
            const previous = {
              target_bytes: Number(status.prefix_cache_max_bytes ?? 0),
              ram_target_bytes: Number(status.prefix_cache_ram_max_bytes ?? 0),
              disk_target_bytes: Number(status.prefix_cache_disk_max_bytes ?? 0),
            };
            const parameters = { ...previous, ...changes };
            applied.push({ model, worker, parameters: previous });
            await model.cache('budget', parameters, this.#policyWrite);
          }
        this.models.assertOpen();
        this.models.database.transaction(() => {
          if (changed.includes('residentBytes'))
            this.models.configure({ memoryBudgetBytes: next.residentBytes });
          this.models.database.setSetting('runtimePolicy', next);
        });
      } catch (error) {
        await this.restore(applied.reverse(), error);
        throw error;
      }
      this.current = next;
      this.models.options.cacheDirectory = next.cacheDirectory ?? this.defaultDirectory;
      return this.snapshot();
    } finally {
      this.updating = false;
    }
  }

  async applyWeightBudget(engine: Engine, signal: AbortSignal) {
    const bytes = this.current.weightBytes;
    if (bytes === null) return;
    const status = await engine.request('status', {}, undefined, signal);
    await engine.request(
      'memory.budget',
      {
        target_bytes: Number(status.resident_memory_budget_bytes ?? 0),
        weight_target_bytes: Math.floor(bytes / this.models.configuration().maxModels),
      },
      undefined,
      signal,
    );
  }
}
