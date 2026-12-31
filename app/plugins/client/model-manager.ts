import type { OptimizationCatalog } from '../../shared/contracts/api/optimizations.ts';
import { OUTCOME_UNKNOWN } from '../../shared/contracts/rpc/outcomes.ts';
import type { LoadOptions, ModelDescription } from '../../shared/contracts/api/native.ts';
import { createModelApi, RpcError } from './model-api.ts';
import { createPageApi } from './page-api.ts';
import type { RpcConnection } from './types.ts';
export interface ManagerState {
  models: ModelDescription[];
  loading: boolean;
  error: Error | null;
  busy: boolean;
  revision: number;
  pending: string | null;
  writeError: Error | null;
  uncertainty: { reviewed: boolean; catalog?: OptimizationCatalog } | null;
}
export function canAcknowledge(state: ManagerState) {
  return Boolean(state.uncertainty?.reviewed && !state.busy && !state.loading && !state.error);
}
export class ModelManager {
  private readonly api;
  readonly pageApi;
  readonly optimizations;
  private readonly listeners = new Set<() => void>();
  private readonly lifetime = new AbortController();
  private readonly storage?: Partial<Storage>;
  private readonly reviewKeys = ['tyloinfer.models.review', 'tyloinfer.write-review'];
  private state: ManagerState;
  private controller?: AbortController;
  private timer?: ReturnType<typeof setTimeout>;
  private watchers = 0;
  private epoch = 0;
  constructor(connection: RpcConnection, storage?: Partial<Storage>) {
    this.api = createModelApi(connection);
    this.pageApi = createPageApi(connection);
    this.optimizations = this.pageApi.optimizationServices(this.exclusive, this.lifetime.signal);
    this.storage = storage;
    let uncertain = false;
    try {
      uncertain = this.reviewKeys.some((key) => storage?.getItem?.(key) === 'true');
    } catch {
      /* Storage is optional. */
    }
    this.state = {
      models: [],
      revision: 0,
      busy: false,
      loading: false,
      error: null,
      pending: null,
      writeError: null,
      uncertainty: uncertain ? { reviewed: false } : null,
    };
  }
  getSnapshot = () => this.state;
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };
  private publish(patch: Partial<ManagerState>) {
    if (this.lifetime.signal.aborted) return;
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) listener();
  }
  private persist(key?: string) {
    try {
      if (key) this.storage?.setItem?.(key, 'true');
      else for (const name of this.reviewKeys) this.storage?.removeItem?.(name);
    } catch {
      // The in-memory lock still applies when the host blocks session storage.
    }
  }
  refresh = (analysisSelection = '', selectedModel = '') => {
    if (this.state.busy) return Promise.resolve();
    this.pageApi.invalidate();
    if (!this.state.uncertainty) this.publish({ revision: this.state.revision + 1 });
    return this.readModels({ analysisSelection, selectedModel });
  };
  private async readModels(selection?: { analysisSelection: string; selectedModel: string }) {
    if (this.lifetime.signal.aborted || this.state.busy) return;
    this.controller?.abort();
    const controller = new AbortController();
    this.controller = controller;
    // Only a manual refresh started after an unknown outcome may authorize acknowledgement.
    const review = this.state.uncertainty && selection;
    this.publish({
      loading: true,
      error: null,
      ...(review && { uncertainty: { reviewed: false } }),
    });
    try {
      const models = await this.api.list(controller.signal);
      if (controller.signal.aborted) return;
      if (!review) {
        this.publish({ models });
        return;
      }
      const catalog = await this.pageApi.review(
        models,
        review.analysisSelection,
        controller.signal,
        review.selectedModel,
      );
      if (!controller.signal.aborted)
        this.publish({
          models,
          revision: this.state.revision + 1,
          uncertainty: { reviewed: true, catalog },
        });
    } catch (error) {
      if (!controller.signal.aborted)
        this.publish({
          error: error instanceof Error ? error : new Error(String(error)),
          ...(this.state.uncertainty && { uncertainty: { reviewed: false } }),
        });
    } finally {
      if (!controller.signal.aborted) this.publish({ loading: false });
    }
  }
  private exclusive = async <T>(perform: () => Promise<T>, id?: string): Promise<T> => {
    if (this.lifetime.signal.aborted || this.state.busy || this.state.uncertainty)
      throw new Error('A write is pending or needs review');
    this.controller?.abort();
    this.pageApi.invalidate();
    this.persist(this.reviewKeys[id ? 0 : 1]);
    this.publish({ busy: true, pending: id ?? null, loading: false, writeError: null });
    let succeeded = false;
    try {
      const result = await perform();
      succeeded = true;
      return result;
    } catch (error) {
      this.publish({
        writeError: error instanceof Error ? error : new Error(String(error)),
        uncertainty:
          error instanceof RpcError && error.code === OUTCOME_UNKNOWN ? { reviewed: false } : null,
      });
      throw error;
    } finally {
      this.pageApi.invalidate();
      if (!this.lifetime.signal.aborted && !this.state.uncertainty) this.persist();
      this.publish({
        busy: false,
        pending: null,
        revision: this.state.revision + 1,
      });
      if (succeeded && !id && this.watchers) void this.readModels();
    }
  };
  private write(id: string, perform: () => Promise<ModelDescription>) {
    if (!this.state.models.some((model) => model.id === id)) return Promise.resolve(null);
    return this.exclusive(async () => {
      const result = await perform();
      this.publish({
        models: this.state.models.map((model) => (model.id === id ? result : model)),
      });
      return result;
    }, id).catch(() => null);
  }
  load = (id: string, options: LoadOptions = {}) =>
    this.write(id, () => this.api.load(id, options, this.lifetime.signal));
  unload = (id: string, force = false) =>
    this.write(id, () => this.api.unload(id, force, this.lifetime.signal));
  configure = (id: string, options: LoadOptions) =>
    this.write(id, () => this.api.configure(id, options, this.lifetime.signal));
  acknowledge = () => {
    if (canAcknowledge(this.state)) {
      this.persist();
      this.publish({ uncertainty: null, writeError: null });
    }
  };
  readonly actions = {
    refresh: this.refresh,
    run: <T>(request: () => Promise<T>) => this.exclusive(request).catch(() => null),
    load: this.load,
    unload: this.unload,
    configure: this.configure,
    acknowledge: this.acknowledge,
  };
  watch = () => {
    this.watchers++;
    if (this.watchers === 1) {
      const epoch = ++this.epoch;
      const poll = async () => {
        if (!this.watchers || this.lifetime.signal.aborted) return;
        if (!this.state.loading) await this.readModels();
        if (epoch === this.epoch && this.watchers && !this.lifetime.signal.aborted) {
          clearTimeout(this.timer);
          this.timer = setTimeout(() => void poll(), 5000);
        }
      };
      void poll();
    }
    return () => {
      this.watchers--;
      if (!this.watchers) {
        clearTimeout(this.timer);
        this.controller?.abort();
        this.publish({ loading: false });
      }
    };
  };
  dispose = () => {
    this.lifetime.abort();
    this.controller?.abort();
    clearTimeout(this.timer);
    this.listeners.clear();
  };
}
export const createModelManager = (connection: RpcConnection, storage?: Partial<Storage>) =>
  new ModelManager(connection, storage);
