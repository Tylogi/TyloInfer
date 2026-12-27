import { OUTCOME_UNKNOWN } from '../../contracts/rpc/outcomes.ts';
import type { LoadOptions, ModelDescription } from '../../contracts/api/native.ts';
import { createModelApi, RpcError } from './model-api.ts';
import type { RpcConnection } from './types.ts';
export interface ManagerState {
  models: ModelDescription[];
  loading: boolean;
  error: Error | null;
  pending: string | null;
  writeError: Error | null;
  uncertainty: { reviewed: boolean } | null;
}
export class ModelManager {
  private readonly api;
  private readonly listeners = new Set<() => void>();
  private readonly lifetime = new AbortController();
  private readonly storage?: Partial<Storage>;
  private readonly storageKey = 'tyloinfer.models.review';
  private state: ManagerState;
  private controller?: AbortController;
  private timer?: ReturnType<typeof setTimeout>;
  private watchers = 0;
  constructor(connection: RpcConnection, storage?: Partial<Storage>) {
    this.api = createModelApi(connection);
    this.storage = storage;
    let uncertain = false;
    try {
      uncertain = storage?.getItem?.(this.storageKey) === 'true';
    } catch {
      /* Storage is optional. */
    }
    this.state = {
      models: [],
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
    try {
      if (this.state.pending || this.state.uncertainty)
        this.storage?.setItem?.(this.storageKey, 'true');
      else this.storage?.removeItem?.(this.storageKey);
    } catch {
      /* Storage does not affect an acknowledged server result. */
    }
    for (const listener of this.listeners) listener();
  }
  refresh = async () => {
    if (this.lifetime.signal.aborted) return;
    this.controller?.abort();
    const controller = new AbortController();
    this.controller = controller;
    const uncertain = this.state.uncertainty;
    this.publish({ loading: true, error: null });
    try {
      const models = await this.api.list(controller.signal);
      if (!controller.signal.aborted)
        this.publish({
          models,
          uncertainty:
            uncertain && this.state.uncertainty === uncertain
              ? { reviewed: true }
              : this.state.uncertainty,
        });
    } catch (error) {
      if (!controller.signal.aborted)
        this.publish({ error: error instanceof Error ? error : new Error(String(error)) });
    } finally {
      if (!controller.signal.aborted) this.publish({ loading: false });
    }
  };
  private async write(id: string, perform: () => Promise<ModelDescription>) {
    if (
      this.lifetime.signal.aborted ||
      this.state.pending ||
      this.state.uncertainty ||
      !this.state.models.some((model) => model.id === id)
    )
      return null;
    this.controller?.abort();
    this.publish({ pending: id, loading: false, writeError: null });
    try {
      const result = await perform();
      this.publish({
        models: this.state.models.map((model) => (model.id === id ? result : model)),
      });
      return result;
    } catch (error) {
      this.publish({
        writeError: error instanceof Error ? error : new Error(String(error)),
        uncertainty:
          error instanceof RpcError && error.code === OUTCOME_UNKNOWN ? { reviewed: false } : null,
      });
      return null;
    } finally {
      this.publish({ pending: null });
    }
  }
  load = (id: string, options: LoadOptions = {}) =>
    this.write(id, () => this.api.load(id, options, this.lifetime.signal));
  unload = (id: string, force = false) =>
    this.write(id, () => this.api.unload(id, force, this.lifetime.signal));
  configure = (id: string, options: LoadOptions) =>
    this.write(id, () => this.api.configure(id, options, this.lifetime.signal));
  acknowledge = () => {
    if (this.state.uncertainty?.reviewed) this.publish({ uncertainty: null, writeError: null });
  };
  readonly actions = {
    refresh: this.refresh,
    load: this.load,
    unload: this.unload,
    configure: this.configure,
    acknowledge: this.acknowledge,
  };
  watch = () => {
    this.watchers++;
    if (this.watchers === 1) {
      const poll = async () => {
        if (!this.watchers || this.lifetime.signal.aborted) return;
        if (!this.state.pending) await this.refresh();
        if (this.watchers && !this.lifetime.signal.aborted)
          this.timer = setTimeout(() => void poll(), 5000);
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
