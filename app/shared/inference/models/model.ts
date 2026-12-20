import type { Abortable } from 'node:events';
import { stat, statfs } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { Engine, type Realtime } from '../engine.ts';
import { validateMediaCapabilities, visionInputs } from '../media/capabilities.ts';
import { validateMediaInput } from '../media/validation.ts';
import { ServerError } from '../errors.ts';
import { waitWithSignal } from '../wait.ts';
import type { LoadProgress } from '../load-progress.ts';
import type { GenerationEvent, GenerationOptions, Message, MessagePart, Usage } from '../types.ts';
import type { ModelRecord, Models, RemoteNode, RealtimeAdapter } from './models.ts';
import { launchOptions } from './launch.ts';
import { analyzeInspection } from './analysis.ts';
import { type MediaCache, prepareMedia, type VideoCache } from '../media/prepare.ts';
import { modelOutput, outputDialect } from '../model-output.ts';
import { ModelCache } from './cache.ts';
import { LoadPlanner } from './load-plan.ts';
import { storageUnavailable } from './model-files.ts';

import type { LoadOptions, ModelDescription, ModelStatus, CacheQuery } from './types.ts';
export type { LoadOptions, ModelDescription } from './types.ts';

type PreparedInput = {
  messages: Message[];
  media?: Record<string, unknown>;
  prompt?: string;
  reasoningFormat?: string;
  transform?(event: GenerationEvent): Promise<GenerationEvent[]>;
  usedReferences?: boolean;
  cleanup(): Promise<void>;
};

export function mergeLoadSettings(saved: LoadOptions, options: LoadOptions): LoadOptions {
  const settings = { ...saved, ...options };
  if (options.automaticContext === true && options.contextSize === undefined)
    delete settings.contextSize;
  // A newly selected codec supersedes the other codec saved by an earlier load.
  if (options.qsaMode && options.qsaMode !== 'legacy' && options.kvQuantizationBits === undefined)
    delete settings.kvQuantizationBits;
  if (options.kvQuantizationBits && options.qsaMode === undefined)
    delete settings.qsaMode;
  return settings;
}

type UnloadOptions = { force?: boolean };
type DecisionInput = Record<string, unknown> & { media?: MessagePart[] };
export class Model {
  readonly id: string;
  private models: Models;
  private record: ModelRecord;
  private engine: Engine | undefined;
  private progress: ModelDescription['loadProgress'];
  private readonly progressListeners = new Set<(progress: LoadProgress) => void>();
  private inputs = visionInputs({});
  private decisionInputs = visionInputs({});
  private readonly videoCache: VideoCache = new Map();
  private loading: Promise<void> | undefined;
  private loadController?: AbortController;
  private unloading: Promise<void> | undefined;
  private state: ModelDescription['state'] = 'unloaded';
  private error: string | undefined;
  private active = new Set<AbortController>();
  private signalCleanup = new Map<AbortController, () => void>();
  private configuring?: Promise<void>;
  private deleting = false;
  private idleTimer: ReturnType<typeof setTimeout> | undefined;

  constructor(models: Models, record: ModelRecord) {
    this.models = models;
    this.record = record;
    this.id = record.id;
  }

  updateRecord(record: ModelRecord): void {
    this.record = { ...record, architecture: record.architecture ?? this.record.architecture };
  }
  invalidate(): void {
    this.state = 'deleted';
  }
  get name(): string {
    return this.record.name;
  }
  get transitioning(): boolean {
    return !!this.loading || !!this.unloading || !!this.configuring || this.deleting;
  }

  observeLoadProgress(listener: (progress: LoadProgress) => void, signal: AbortSignal) {
    signal.throwIfAborted();
    this.progressListeners.add(listener);
    signal.addEventListener('abort', () => this.progressListeners.delete(listener), { once: true });
  }

  describe(): ModelDescription {
    if (this.state === 'loaded' && this.engine && !this.engine.alive) this.state = 'failed';
    const settings = this.state === 'deleted' || this.record.source === 'remote'
      ? {} : this.models.effectiveSettings(this.id);
    const summary = settings.companionPaths === undefined && this.record.projector
      ? this.record.projector.summary : this.record.summary;
    return {
      id: this.id,
      name: this.name,
      source: this.record.source,
      format: this.record.format,
      ...(this.record.gguf && { gguf: this.record.gguf }),
      bytes: this.record.bytes,
      state: this.state,
      activeRequests: this.active.size,
      ...(this.state === 'loading' && this.progress ? { loadProgress: this.progress } : {}),
      settings,
      ...(summary && { summary }),
      ...(this.record.inspectionError && { inspectionError: this.record.inspectionError }),
      ...(this.error ? { error: this.error } : {}),
    };
  }

  private usable(): void {
    this.models.assertOpen();
    if (this.state === 'deleted' || this.deleting)
      throw new ServerError(409, 'model_deleted', 'Model is being deleted or no longer exists');
    if (this.configuring || this.unloading)
      throw new ServerError(409, 'model_busy', 'Model configuration or unloading is in progress');
  }

  validateSettings(options: LoadOptions): void {
    const allowed = new Set([
      'contextSize',
      'maxConcurrentRequests',
      'prefillChunkSize',
      'yarn',
      'deviceIds',
      'moeGpuCacheGb',
      'kvQuantizationBits',
      'kvPlacement',
      'kvGpuBudgetBytes',
      'kvRamBudgetBytes',
      'prefixCache',
      'prefixCacheRamBytes',
      'prefixCacheDiskBytes',
      'qsaKvBudgetBytes',
      'qsaKvRamBudgetBytes',
      'draftModelId',
      'mtpModelId',
      'draftEnabled',
      'loadNativeMtp',
      'jevModelId',
      'jevPriority',
      'pinned',
      'idleTimeoutSeconds',
      'residentMemoryBytes',
      'kvAllocation',
      'kvRamPreallocated',
      'qsaMode',
      'automaticContext',
      'maxContextSize',
      'reservePercent',
      'kvVramPreallocated',
      'companionPaths',
      'streamLayerWeights',
    ]);
    for (const [key, value] of Object.entries(options)) {
      if (!allowed.has(key))
        throw new ServerError(400, 'unknown_model_setting', `Unknown model setting: ${key}`);
      if (value === undefined) continue;
      if (
        ['contextSize', 'prefillChunkSize', 'maxContextSize', 'residentMemoryBytes'].includes(
          key,
        ) &&
        (!Number.isSafeInteger(value) || (value as number) < 1)
      )
        throw new ServerError(400, 'invalid_model_setting', `${key} must be a positive integer`);
      if (
        key === 'reservePercent' &&
        (!Number.isSafeInteger(value) || (value as number) < 0 || (value as number) > 90)
      )
        throw new ServerError(400, 'invalid_model_setting', 'Memory reserve must be 0–90 percent');
      if (key.endsWith('Bytes') || key === 'idleTimeoutSeconds') {
        if (!Number.isSafeInteger(value) || (value as number) < 0)
          throw new ServerError(
            400,
            'invalid_model_setting',
            `${key} must be a non-negative integer`,
          );
      }
      if (
        [
          'yarn',
          'prefixCache',
          'pinned',
          'kvRamPreallocated',
          'kvVramPreallocated',
          'automaticContext',
          'draftEnabled',
          'loadNativeMtp',
          'streamLayerWeights',
        ].includes(key) &&
        typeof value !== 'boolean'
      )
        throw new ServerError(400, 'invalid_model_setting', `${key} must be boolean`);
      if (
        key === 'moeGpuCacheGb' &&
        (typeof value !== 'number' || !Number.isFinite(value) || value < 0)
      )
        throw new ServerError(400, 'invalid_model_setting', 'moeGpuCacheGb must be non-negative');
      if (key === 'kvQuantizationBits' && ![0, 2, 2.5, 3, 3.5, 4, 6, 8].includes(value as number))
        throw new ServerError(
          400,
          'invalid_model_setting',
          'Unsupported KV quantization precision',
        );
      if (key === 'maxConcurrentRequests' && (!Number.isSafeInteger(value) || (value as number) < 1 || (value as number) > 32))
        throw new ServerError(400, 'invalid_model_setting', 'Concurrent request limit must be 1–32');
      if (key === 'kvAllocation' && !['dynamic', 'preallocated', 'safe', 'streaming'].includes(value as string))
        throw new ServerError(400, 'invalid_model_setting', 'Invalid KV allocation');
      if (
        key === 'qsaMode' &&
        !['auto', 'legacy', 'fp16', 'affine8', 'tq4'].includes(value as string)
      )
        throw new ServerError(400, 'invalid_model_setting', 'Invalid QSA mode');
      if (key === 'kvPlacement' && !['auto', 'vram', 'ram', 'auto_ssd'].includes(value as string))
        throw new ServerError(400, 'invalid_model_setting', 'Invalid KV placement');
      if (
        key === 'deviceIds' &&
        (!Array.isArray(value) ||
          !value.every((id) => typeof id === 'string' && /^[A-Za-z0-9_-]+$/.test(id)))
      )
        throw new ServerError(
          400,
          'invalid_model_setting',
          'deviceIds must contain device identifiers',
        );
      if (key === 'jevModelId' && (typeof value !== 'string' || !value || value === this.id))
        throw new ServerError(400, 'invalid_model_setting', 'Jev requires another local model');
      if (key === 'jevPriority' && (value !== 'primary' && value !== 'jev' || !options.jevModelId))
        throw new ServerError(400, 'invalid_model_setting', 'Jev priority requires a paired model and primary or jev');
      if (['draftModelId', 'mtpModelId'].includes(key) && value !== null &&
          (typeof value !== 'string' || !value || value === this.id))
        throw new ServerError(400, 'invalid_model_setting', `${key} requires another registered model`);
      if (
        key === 'companionPaths' &&
        (!Array.isArray(value) ||
          value.length > 64 ||
          !value.every(
            (path) => typeof path === 'string' && path.length > 0 && path.length <= 4096,
          ))
      )
        throw new ServerError(
          400,
          'invalid_model_setting',
          'Companions must be at most 64 server paths',
        );
    }
    if (options.mtpModelId && options.draftModelId)
      throw new ServerError(400, 'conflicting_drafts', 'Select either native MTP or an external draft model');
    if (options.mtpModelId && options.loadNativeMtp === false)
      throw new ServerError(400, 'conflicting_drafts', 'A native MTP head requires native MTP loading');
  }

  private assertStandalone() {
    if (this.record.gguf?.component)
      throw new ServerError(422, 'model_component', 'A GGUF companion must be loaded with its main model');
  }

  async load(options: LoadOptions = {}): Promise<void> {
    this.assertStandalone();
    this.usable();
    if (this.record.source === 'remote')
      throw new ServerError(
        409,
        'remote_model',
        'Remote models do not have a local load operation',
      );
    this.validateSettings(options);
    if (this.loading) {
      await this.loading;
      if (Object.keys(options).length) await this.load(options);
      return;
    }
    const settings = mergeLoadSettings(this.models.settings(this.id), options);
    if (this.state === 'loaded' && this.engine?.alive) {
      if (JSON.stringify(settings) !== JSON.stringify(this.models.settings(this.id)))
        throw new ServerError(409, 'model_loaded', 'Use configure to change a loaded model');
      return;
    }
    this.loading = this.loadEngine(settings);
    try {
      await this.loading;
    } finally {
      this.loading = undefined;
    }
  }

  private async resolveLoadSettings(settings: LoadOptions, signal: AbortSignal, streamLayerWeights?: boolean) {
    if (this.models.policy.busy) throw new ServerError(409, 'configuration_busy', 'A settings update is running');
    settings = mergeLoadSettings({ ...this.models.policy.defaults(), ...this.models.configuration().defaults }, settings);
    this.validateSettings(settings);
    let qsaWorkingSet = 0;
    let estimate: number | undefined;
    if (
      settings.automaticContext ||
      settings.kvPlacement === 'auto_ssd' ||
      (settings.qsaMode !== undefined && settings.qsaMode !== 'legacy')
    ) {
      const plan = await this.loadPlan(settings, streamLayerWeights, signal);
      if (!plan.usable || !plan.contextSize) {
        const capacity = (bytes: number | null) =>
          bytes === null ? 'unknown' : `${(bytes / 2 ** 30).toFixed(2)} GiB`;
        throw new ServerError(
          422,
          'load_plan_unavailable',
          plan.reason === 'kv_ssd_insufficient'
            ? `SSD KV needs ${capacity(plan.ssdRequiredBytes)} of free disk space; only ${capacity(plan.ssdAvailableBytes)} is available. Free disk space, change the cache directory, or disable SSD KV if RAM is sufficient.`
            : `Model load planning failed: ${plan.reason ?? 'unknown'}`,
        );
      }
      settings = {
        ...plan.settings,
        contextSize: plan.contextSize,
      };
      estimate = plan.residentBytes ?? undefined;
      if (plan.cacheMode !== 'legacy') qsaWorkingSet = plan.ramWorkingSetBytes ?? 0;
    } else if (settings.mtpModelId) {
      await this.models.inspect(this.record, false, settings, signal);
    }
    if (settings.maxContextSize !== undefined) {
      if (settings.contextSize !== undefined && settings.contextSize > settings.maxContextSize)
        throw new ServerError(400, 'context_limit', 'Context size exceeds the configured maximum');
      settings = { ...settings, contextSize: settings.contextSize ?? settings.maxContextSize };
    }
    return { settings, qsaWorkingSet, estimate };
  }

  private async loadEngine(savedSettings: LoadOptions): Promise<void> {
    const controller = this.loadController = new AbortController();
    const previous = this.state;
    this.state = 'loading';
    this.progress = undefined;
    this.error = undefined;
    try {
      await this.startEngine(savedSettings, controller.signal);
    } finally {
      // Planning can reject before the worker and its reservation exist.
      if (this.state === 'loading') this.state = previous;
      this.loadController = undefined;
    }
  }

  private async startEngine(savedSettings: LoadOptions, signal: AbortSignal): Promise<void> {
    this.models.assertOpen();
    if (this.unloading) throw new ServerError(409, 'model_busy', 'Model is unloading');
    if (!this.record.path)
      throw new ServerError(404, 'model_file_missing', 'Local model path is missing');
    try {
      if (this.record.format === 'safetensors') await stat(this.record.path);
      else await this.models.files(this.record.path);
    } catch (error) {
      if (!storageUnavailable(error)) throw error;
      throw new ServerError(404, 'model_file_missing', 'Model storage is unavailable. Reconnect the drive or check the model path.');
    }
    signal.throwIfAborted();
    const { settings, qsaWorkingSet, estimate } = await this.resolveLoadSettings(savedSettings, signal);
    signal.throwIfAborted();
    if (!this.models.options.executable)
      throw new ServerError(503, 'engine_unconfigured', 'Configure a native engine executable');
    if (this.engine) {
      await this.engine.close();
      this.engine = undefined;
      this.models.release(this.id);
    }
    // Plan both contexts before reserving the single shared worker.
    const jevArgs: string[] = [];
    if (settings.jevModelId) {
      const auxiliary = await this.models.get(settings.jevModelId);
      if (!auxiliary.record.path || auxiliary.id === this.id || auxiliary.deleting)
        throw new ServerError(400, 'invalid_jev_model', 'Jev must be a different local model');
      const { settings: jev } = await auxiliary.resolveLoadSettings(this.models.settings(auxiliary.id), signal, true);
      jevArgs.push('--jev-model', auxiliary.record.path, '--jev-priority', settings.jevPriority ?? 'primary');
      if (jev.contextSize !== undefined) jevArgs.push('--jev-ctx-size', String(jev.contextSize));
      if (jev.yarn) jevArgs.push('--jev-yarn-context-extension');
    }
    signal.throwIfAborted();
    const reservation = this.models.reserve(this.id, settings.residentMemoryBytes);
    const command = this.models.options.executable;
    const args = [
      ...(this.models.options.runtimeArguments ?? []),
      '--model',
      this.record.path,
      ...(this.models.options.host ? [] : ['--transport', 'stdio']),
      '--model-name',
      this.id,
      ...jevArgs,
    ];
    if (settings.contextSize !== undefined) args.push('--ctx-size', String(settings.contextSize));
    const capacity = settings.maxConcurrentRequests ?? this.models.configuration().maxRequests;
    args.push('--continuous-batching', String(capacity));
    const allocation = settings.kvAllocation;
    if (allocation === 'safe' || allocation === 'streaming')
      args.push('--kv-allocation', allocation);
    if (settings.prefillChunkSize !== undefined)
      args.push('--prefill-chunk-size', String(settings.prefillChunkSize));
    if (settings.yarn) args.push('--yarn-context-extension');
    if (settings.moeGpuCacheGb !== undefined)
      args.push('--moe-gpu-cache-gb', String(settings.moeGpuCacheGb));
    try {
      args.push(...(await this.models.companionArguments(this.record, settings, signal)));
      if (settings.draftModelId) {
        const draft = await this.models.get(settings.draftModelId);
        if (!draft.record.path || draft.id === this.id)
          throw new ServerError(
            400,
            'invalid_draft_model',
            'Draft must be a different local model',
          );
        args.push('--dflash2-draft', draft.record.path);
      }
      const prepared = await launchOptions(this.record, command);
      if (prepared?.arguments) args.push(...prepared.arguments);
      const environment: NodeJS.ProcessEnv = {
        ...this.models.policy.environment(),
        ...prepared?.environment,
        ...this.models.options.runtimeEnvironment,
      };
      if (settings.deviceIds?.length) environment.CUDA_VISIBLE_DEVICES = settings.deviceIds.join(',');
      const variables: Record<string, unknown> = {
        TYLOINFER_LOAD_NATIVE_MTP: settings.loadNativeMtp === undefined ? undefined : settings.loadNativeMtp ? 1 : 0,
        TYLOINFER_KV_TURBOQUANT_BITS: settings.kvQuantizationBits,
        TYLOINFER_KV_PLACEMENT: settings.kvPlacement,
        TYLOINFER_KV_GPU_BUDGET_BYTES: settings.kvGpuBudgetBytes,
        TYLOINFER_KV_RAM_LIMIT_BYTES:
          settings.kvRamBudgetBytes === undefined
            ? undefined
            : Math.max(0, settings.kvRamBudgetBytes - qsaWorkingSet),
        TYLOINFER_REPORT_LOAD_PROGRESS: 1,
        TYLOINFER_LAYER_WEIGHT_STREAMING: settings.streamLayerWeights === undefined ? undefined : settings.streamLayerWeights ? 1 : 0,
        TYLOINFER_KV_ALLOCATION: allocation === 'dynamic' || allocation === 'preallocated' ? allocation : undefined,
        TYLOINFER_KV_RAM_PREALLOCATED:
          settings.kvRamPreallocated === undefined ? undefined : settings.kvRamPreallocated ? 1 : 0,
        TYLOINFER_KV_VRAM_PREALLOCATED:
          settings.kvVramPreallocated === undefined
            ? undefined
            : settings.kvVramPreallocated
              ? 1
              : 0,
        TYLOINFER_QSA_CACHE_MODE: settings.qsaMode,
        TYLOINFER_SERVER_RESIDENT_BUDGET_BYTES: reservation ?? undefined,
        TYLOINFER_RUNTIME_DISABLE_PREFIX_CACHE: settings.prefixCache === false ? 1 : undefined,
        TYLOINFER_RUNTIME_PREFIX_CACHE_RAM_BYTES: settings.prefixCacheRamBytes,
        TYLOINFER_RUNTIME_PREFIX_CACHE_DISK_BYTES: settings.prefixCacheDiskBytes,
        TYLOINFER_QSA_KV_BUDGET_BYTES: settings.qsaKvBudgetBytes,
        TYLOINFER_QSA_KV_RAM_BUDGET_BYTES: settings.qsaKvRamBudgetBytes,
        TYLOINFER_RUNTIME_PREFIX_CACHE_DIR: this.models.options.cacheDirectory,
        TYLOINFER_QSA_TQ_DIRECTORY: this.models.options.cacheDirectory
          ? join(this.models.options.cacheDirectory, 'qsa-kv')
          : undefined,
      };
      for (const [key, value] of Object.entries(variables))
        if (value !== undefined) environment[key] = String(value);
      this.models.assertOpen();
      if (this.unloading) throw new ServerError(409, 'model_busy', 'Model is unloading');
      const host = this.models.options.host;
      const policy = this.models.configuration();
      this.engine = new Engine({
        managed: host ? { host, model: this.id, bytes: reservation,
          estimate, devices: settings.deviceIds, maxModels: policy.maxModels, budget: policy.memoryBudgetBytes } : undefined,
        command,
        args,
        environment,
        startupTimeoutMs: this.models.options.startupTimeoutMs,
        cancelTimeoutMs: this.models.options.cancelTimeoutMs,
        onProgress: (completed, total, phase) => {
          this.progress = phase ? { completed, total, phase } : { completed, total };
          for (const listener of this.progressListeners) listener(this.progress);
        },
        onLog: (entry) => { this.models.recordLog(this.id, entry); },
      });
      await this.engine.start();
      const engine = this.engine;
      void engine.finished.then(() => {
        if (this.engine === engine) {
          this.models.release(this.id);
          if (this.state === 'loaded') {
            this.state = 'failed';
            this.error = 'Native engine exited';
          }
        }
      });
      const health = await this.engine.request('health');
      if (health.status !== 'ok' || health.model !== this.id)
        throw new ServerError(
          502,
          'runtime_identity',
          'Runtime did not confirm the requested model identity and health',
        );
      if (settings.kvQuantizationBits) {
        const status = await this.engine.request('status');
        if (
          status.kv_quantization_supported !== 1 ||
          status.kv_quantization_bits !== settings.kvQuantizationBits
        )
          throw new ServerError(
            422,
            'kv_quantization_unavailable',
            'Native engine did not enable the requested KV precision',
          );
      }
      this.videoCache.clear();
      this.inputs = visionInputs(health);
      this.decisionInputs = visionInputs(health, 'decision_capabilities');
      const { architecture } = this.inputs;
      if (typeof architecture === 'string') this.record = { ...this.record, architecture };
      await this.models.policy.applyWeightBudget(engine, signal);
      signal.throwIfAborted();
      this.models.saveSettings(this.id, savedSettings);
      this.state = 'loaded';
      this.scheduleIdleUnload();
    } catch (error) {
      this.state = 'failed';
      this.error = error instanceof Error ? error.message : String(error);
      try {
        await this.engine?.close();
      } catch (cleanupError) {
        if (this.engine?.alive) throw new AggregateError([error, cleanupError], this.error);
      }
      this.engine = undefined;
      this.models.release(this.id);
      throw error;
    }
  }

  async unload(options: UnloadOptions = {}): Promise<void> {
    if (this.record.source === 'remote') {
      if (this.active.size && !options.force)
        throw new ServerError(409, 'model_busy', 'Model has active requests');
      for (const controller of this.active) controller.abort();
      return;
    }
    if (this.active.size && !options.force)
      throw new ServerError(409, 'model_busy', 'Model has active requests');
    if (this.unloading) return this.unloading;
    this.unloading = this.stopAndUnload();
    try {
      await this.unloading;
    } finally {
      this.unloading = undefined;
    }
  }

  private async stopAndUnload() {
    for (const controller of this.active) controller.abort();
    this.loadController?.abort(new ServerError(409, 'model_busy', 'Model is unloading'));
    const starting = this.loading ?? this.configuring;
    if (starting) {
      if (this.state === 'loading') await this.engine?.close().catch(() => {});
      await starting.catch(() => {});
    }
    await this.unloadEngine();
  }

  private async unloadEngine(): Promise<void> {
    this.videoCache.clear();
    clearTimeout(this.idleTimer);
    const previous = this.state;
    this.state = 'unloading';
    try {
      await this.engine?.close();
    } catch (error) {
      if (this.engine?.alive) {
        this.state = previous;
        this.scheduleIdleUnload();
        throw error;
      }
      // An exit notification can win the race with the unload acknowledgement.
    }
    this.engine = undefined;
    this.models.release(this.id);
    if (!this.deleting) this.state = 'unloaded';
  }

  async configure(options: LoadOptions): Promise<ModelDescription> {
    this.usable();
    this.validateSettings(options);
    const previous = this.models.settings(this.id);
    const operational = new Set(['pinned', 'idleTimeoutSeconds', 'draftEnabled']);
    const reload = [...new Set([...Object.keys(previous), ...Object.keys(options)])]
      .some(key => !operational.has(key) && JSON.stringify(previous[key as keyof LoadOptions]) !== JSON.stringify(options[key as keyof LoadOptions]));
    if (!reload && this.record.source === 'local' && !this.loading && !this.configuring) {
      this.models.saveSettings(this.id, { ...options });
      this.scheduleIdleUnload();
      return this.describe();
    }
    if (this.active.size || this.loading)
      throw new ServerError(409, 'model_busy', 'Model has active work');
    if (this.record.source === 'remote')
      throw new ServerError(409, 'remote_model', 'Remote model settings are owned by its server');
    const settings = { ...options };
    if (!this.engine?.alive) {
      this.models.saveSettings(this.id, settings);
      return this.describe();
    }
    this.configuring = this.reloadEngine(settings, previous);
    try {
      await this.configuring;
      return this.describe();
    } finally {
      this.configuring = undefined;
    }
  }

  private async reloadEngine(settings: LoadOptions, previous: LoadOptions) {
    await this.unloadEngine();
    try {
      await this.loadEngine(settings);
    } catch (error) {
      if (!this.unloading) {
        try { await this.loadEngine(previous); }
        catch { /* Failed restoration remains visible in model status. */ }
      }
      throw error;
    }
  }

  async *generate(
    messages: Message[],
    options: GenerationOptions = {},
    acceptInput?: () => Promise<void>,
  ): AsyncGenerator<GenerationEvent> {
    this.usable();
    if (this.models.policy.busy) throw new ServerError(409, 'configuration_busy', 'A settings update is running');
    const settings = this.models.settings(this.id);
    if (!this.models.policy.mtpEnabled || settings.draftEnabled === false) options = { ...options, enableMtp: false };
    const controller = this.admit(options.signal);
    let usage: Usage | undefined;
    let metrics: Record<string, unknown> | undefined;
    let complete = false;
    let prepared: PreparedInput | undefined;
    try {
      const media = validateMediaInput(messages, this.models.options.media, options.enableVision);
      let snapshot = structuredClone(messages);
      if (options.systemPrompt !== undefined)
        snapshot = [
          { role: 'system', content: options.systemPrompt },
          ...snapshot.filter((message) => message.role !== 'system'),
        ];
      if (options.includeReasoningHistory === false)
        for (const message of snapshot) delete message.reasoning_content;
      if (!snapshot.length)
        throw new ServerError(400, 'empty_messages', 'Generation requires messages');
      const candidates = this.record.nodeId
        ? [{ node: this.models.node(this.record.nodeId), modelId: this.record.remoteId! }]
        : this.models.candidates(this.id);
      await this.resolveMedia(snapshot, candidates.length > 0);
      for (const candidate of candidates) {
        let emitted = false;
        try {
          for await (const event of this.remoteGenerate(
            candidate.node,
            candidate.modelId,
            snapshot,
            { ...options, signal: controller.signal },
          )) {
            emitted = true;
            if (acceptInput) {
              await acceptInput();
              acceptInput = undefined;
            }
            if (event.event === 'complete') {
              complete = true;
              metrics = event.metrics;
            }
            if (event.event === 'usage') usage = event.usage;
            yield event;
          }
          if (!complete)
            throw new ServerError(
              502,
              'generation_incomplete',
              'Remote model ended without a completion event',
            );
          this.models.recordMetrics(this.id, usage, metrics);
          return;
        } catch (error) {
          if (
            emitted ||
            controller.signal.aborted ||
            this.record.source === 'remote' ||
            !this.models.configuration().localFallback
          )
            throw error;
        }
      }
      await this.loadForRequest(controller.signal);
      controller.signal.throwIfAborted();
      validateMediaCapabilities(media, this.inputs);
      const dialect = outputDialect(this.record.architecture);
      let cache = media.videos && options.sessionId && settings.prefixCache !== false && options.prefixCache !== false
        ? { sessionId: options.sessionId, videos: this.videoCache } : undefined;
      while (true) {
        const output = dialect ? modelOutput(dialect, { ...options, signal: controller.signal }) : {};
        prepared = { ...await this.prepareInput(snapshot, this.inputs, controller.signal, cache), ...output };
        const input = prepared.messages;
        const params = this.generationParameters(input, {
          ...options,
          reasoningFormat: prepared.reasoningFormat ?? options.reasoningFormat,
        });
        if (acceptInput) {
          await acceptInput();
          acceptInput = undefined;
        }
        if (prepared.media) params.media = prepared.media;
        if (prepared.prompt)
          (params.input as Record<string, unknown>).preformatted_prompt = prepared.prompt;
        let emitted = false;
        try {
          for await (const raw of this.engine!.stream('generate', params, controller.signal)) {
            emitted = true;
            const events = prepared.transform
              ? await prepared.transform(generationEvent(raw))
              : [generationEvent(raw)];
            for (const event of events) {
              if (event.event === 'complete') {
                if (complete)
                  throw new ServerError(502, 'runtime_protocol', 'Duplicate completion event');
                complete = true;
                metrics = event.metrics;
              }
              if (event.event === 'delta' && complete)
                throw new ServerError(
                  502,
                  'runtime_protocol',
                  'Runtime emitted a delta after completion',
                );
              if (event.event === 'usage') usage = event.usage;
              yield event;
            }
          }
          break;
        } catch (error) {
          if (emitted || !prepared.usedReferences ||
              !(error instanceof ServerError) || error.code !== 'prefix_cache_miss') throw error;
          await prepared.cleanup();
          prepared = undefined;
          cache = undefined;
        }
      }
      if (!complete)
        throw new ServerError(
          502,
          'generation_incomplete',
          'Runtime ended without a completion event',
        );
      this.models.recordMetrics(this.id, usage, metrics);
    } finally {
      try {
        await prepared?.cleanup();
      } finally {
        this.release(controller);
      }
    }
  }

  private async prepareInput(
    messages: Message[], inputs: ReturnType<typeof visionInputs>, signal: AbortSignal,
    cache?: MediaCache,
  ): Promise<PreparedInput> {
    signal.throwIfAborted();
    if (!messages.some(({ content }) => Array.isArray(content) && content.some(part => part.type !== 'text')))
      return { messages, async cleanup() {} };
    const { host, media } = this.models.options;
    if (!host) throw new ServerError(503, 'media_unavailable', 'Media input requires the native host');
    if (!inputs.processor)
      throw new ServerError(422, 'media_unavailable', 'The loaded model has no media processor');
    return prepareMedia(host, inputs.processor, messages, signal, media, cache);
  }

  private async resolveMedia(messages: Message[], remote: boolean): Promise<void> {
    for (const message of messages) {
      if (!Array.isArray(message.content)) continue;
      for (const part of message.content) {
        if (!part.mediaId) continue;
        if (!this.models.options.media)
          throw new ServerError(503, 'media_unavailable', 'Media storage is not configured');
        // Local decoders read the original bytes directly from storage.
        if (!remote && part.type !== 'document') continue;
        const media = this.models.options.media.get(part.mediaId);
        const bytes = await this.models.options.media.read(part.mediaId);
        if (bytes.length !== media.size)
          throw new ServerError(409, 'media_changed', 'Media size differs from its stored metadata');
        if (part.type === 'document') {
          const document = await this.models.options.media.extractDocument(part.mediaId);
          part.type = 'text';
          part.text = document.text;
          delete part.mediaId;
          continue;
        }
        const data = bytes.toString('base64');
        if (media.mimeType.startsWith('image/')) {
          part.type = 'image_url';
          part.image_url = { url: `data:${media.mimeType};base64,${data}` };
        } else if (media.mimeType.startsWith('video/')) {
          part.type = 'video_url';
          part.video_url = { url: `data:${media.mimeType};base64,${data}` };
        } else if (media.mimeType.startsWith('audio/')) {
          part.type = 'input_audio';
          part.input_audio = { data, format: media.mimeType.split('/')[1]! };
        } else
          throw new ServerError(
            422,
            'unsupported_media',
            'Generation accepts image, video, or audio media',
          );
        delete part.mediaId;
      }
    }
  }

  private admit(signal?: AbortSignal): AbortController {
    signal?.throwIfAborted();
    // The native scheduler owns execution slots and its bounded waiting queue.
    // Keep every submitted request here until cancellation or completion finishes.
    clearTimeout(this.idleTimer);
    const controller = new AbortController();
    if (signal) {
      const abort = () => { controller.abort(signal.reason); };
      signal.addEventListener('abort', abort, { once: true });
      this.signalCleanup.set(controller, () => { signal.removeEventListener('abort', abort); });
    }
    this.active.add(controller);
    return controller;
  }

  private release(controller: AbortController): void {
    this.signalCleanup.get(controller)?.();
    this.signalCleanup.delete(controller);
    this.active.delete(controller);
    this.scheduleIdleUnload();
  }

  private generationParameters(
    messages: Message[],
    options: GenerationOptions,
  ): Record<string, unknown> {
    const sampling: Record<string, unknown> = {};
    const mapping: Record<string, string> = {
      maxTokens: 'max_new_tokens',
      temperature: 'temperature',
      topP: 'top_p',
      topK: 'top_k',
      presencePenalty: 'presence_penalty',
      frequencyPenalty: 'frequency_penalty',
      repetitionPenalty: 'repetition_penalty',
      seed: 'seed',
      enableVision: 'enable_vision',
      enableMtp: 'enable_mtp',
      mtpMaxDraftTokens: 'mtp_max_draft_tokens',
    };
    for (const [key, value] of Object.entries(options))
      if (mapping[key] && value !== undefined) sampling[mapping[key]] = value;
    return {
      model: this.id,
      input: { messages },
      sampling,
      stream: true,
      include_usage: true,
      ...(options.template ? { template: options.template } : {}),
      ...(options.reasoningFormat ? { output: { reasoning_format: options.reasoningFormat } } : {}),
      ...(options.tools ? { tools: options.tools } : {}),
      ...(options.toolChoice ? { tool_choice: options.toolChoice } : {}),
      ...(options.responseFormat ? { response_format: options.responseFormat } : {}),
      ...(options.sessionId ? { session_id: options.sessionId } : {}),
      ...(options.prefixCache !== undefined ? { cache: { enabled: options.prefixCache } } : {}),
    };
  }

  private async *remoteGenerate(
    node: RemoteNode,
    modelId: string,
    messages: Message[],
    options: GenerationOptions,
  ): AsyncGenerator<GenerationEvent> {
    this.models.useNode(node.id);
    const controller = new AbortController();
    const signal = options.signal
      ? AbortSignal.any([options.signal, controller.signal])
      : controller.signal;
    const { signal: _signal, sessionId: _sessionId, ...settings } = options;
    let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
    try {
      const response = await fetch(
        `${node.url}/api/models/${encodeURIComponent(modelId)}/generate`,
        {
          method: 'POST',
          headers: this.models.headers(node),
          body: JSON.stringify({ messages, options: settings, stream: true }),
          signal,
          redirect: 'error',
        },
      );
      if (!response.ok)
        throw new ServerError(
          response.status,
          'remote_error',
          `Remote generation returned HTTP ${response.status}`,
        );
      if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream'))
        throw new ServerError(
          502,
          'remote_protocol',
          'Remote generation must return an event stream',
        );
      reader = response.body.getReader();
      const decoder = new TextDecoder('utf8', { fatal: true });
      let buffer = '';
      let data: string[] = [];
      let complete = false;
      let eventBytes = 0;
      let eventName = '';
      while (true) {
        const chunk = await reader.read();
        buffer += decoder.decode(chunk.value, { stream: !chunk.done });
        if (buffer.length > 4 * 1024 * 1024)
          throw new ServerError(502, 'remote_frame_size', 'Remote event exceeds the size limit');
        let newline: number;
        while ((newline = buffer.indexOf('\n')) !== -1) {
          const line = buffer.slice(0, newline).replace(/\r$/, '');
          buffer = buffer.slice(newline + 1);
          if (line.startsWith('event:')) eventName = line.slice(6).trim();
          else if (line.startsWith('data:')) {
            eventBytes += line.length;
            if (eventBytes > 4 * 1024 * 1024)
              throw new ServerError(
                502,
                'remote_frame_size',
                'Remote event exceeds the size limit',
              );
            data.push(line.slice(5).replace(/^ /, ''));
          } else if (!line && data.length) {
            const payload = data.join('\n');
            data = [];
            eventBytes = 0;
            const value: unknown = JSON.parse(payload);
            if (!value || typeof value !== 'object' || Array.isArray(value))
              throw new ServerError(502, 'remote_protocol', 'Invalid remote generation event');
            if ('error' in value)
              throw new ServerError(502, 'remote_generation_failed', 'Remote generation failed');
            const event = generationEvent(value as Record<string, unknown>);
            if (eventName !== event.event)
              throw new ServerError(
                502,
                'remote_protocol',
                'Remote event name does not match its payload',
              );
            eventName = '';
            if (complete)
              throw new ServerError(502, 'remote_protocol', 'Remote emitted data after completion');
            if (event.event === 'complete') complete = true;
            yield event;
          }
        }
        if (chunk.done) {
          if (!complete || data.length || buffer.trim())
            throw new ServerError(
              502,
              'remote_eof',
              'Remote stream closed before a complete final event',
            );
          return;
        }
      }
    } finally {
      controller.abort();
      await reader?.cancel().catch(() => {});
      reader?.releaseLock();
      this.models.releaseNode(node.id);
    }
  }

  async decide(
    { media, ...input }: DecisionInput,
    options: Abortable = {},
  ): Promise<Record<string, unknown>> {
    this.usable();
    const controller = this.admit(options.signal);
    let prepared: PreparedInput | undefined;
    try {
      if ('mfq_multimodal' in input || 'media_prompt' in input)
        throw new ServerError(400, 'invalid_media', 'Decision requests cannot supply prepared tensors');
      const messages: Message[] = media?.length ? [{ role: 'user', content: media }] : [];
      const storage = this.models.options.media;
      const summary = validateMediaInput(messages, storage);
      if (media && summary.images + summary.videos !== media.length)
        throw new ServerError(400, 'invalid_media', 'Decision media must be image or video parts');
      if (this.record.nodeId) {
        const node = this.models.node(this.record.nodeId);
        const remoteBody = JSON.stringify({ ...input, media });
        if (Buffer.byteLength(remoteBody) > 16 * 1024 * 1024)
          throw new ServerError(413, 'data_too_large', 'The decision request exceeds its 16 MiB JSON limit');
        // Both stores address files by SHA-256, so the original IDs remain valid after upload.
        const ids = media?.filter(part => part.type === 'image' || part.type === 'video').map(part => part.mediaId);
        for (const id of new Set(ids)) {
          if (!id || !storage) throw new ServerError(400, 'invalid_media_id', 'Missing stored media');
          controller.signal.throwIfAborted();
          const upload = await fetch(`${node.url}/api/media`, {
            method: 'POST', headers: { ...this.models.headers(node), 'content-type': storage.get(id).mimeType },
            body: await storage.read(id) as Buffer<ArrayBuffer>, signal: controller.signal, redirect: 'error',
          });
          if (!upload.ok || (await upload.json().catch(() => null))?.id !== id)
            throw new ServerError(upload.ok ? 502 : upload.status, 'remote_media_upload_failed', 'Remote media upload failed');
        }
        const response = await fetch(
          `${node.url}/api/models/${encodeURIComponent(this.record.remoteId!)}/decide`,
          {
            method: 'POST',
            headers: this.models.headers(node),
            body: remoteBody,
            signal: controller.signal,
            redirect: 'error',
          },
        );
        if (!response.ok)
          throw new ServerError(
            response.status,
            'remote_decision_failed',
            'Remote decision failed',
          );
        return (await response.json()) as Record<string, unknown>;
      }
      await this.loadForRequest(controller.signal);
      controller.signal.throwIfAborted();
      if (messages.length) {
        validateMediaCapabilities(summary, this.decisionInputs);
        prepared = await this.prepareInput(messages, this.decisionInputs, controller.signal);
        input.mfq_multimodal = prepared.media;
        input.media_prompt = prepared.messages[0]!.content;
      }
      return await this.engine!.request('decide', { ...input, model: this.id }, 1_800_000, controller.signal);
    } finally {
      try {
        await prepared?.cleanup();
      } finally {
        this.release(controller);
      }
    }
  }

  private async loadForRequest(signal: AbortSignal) {
    signal.throwIfAborted();
    await waitWithSignal(this.load(), signal);
  }

  async realtime(signal?: AbortSignal): Promise<ModelRealtime> {
    this.usable();
    if (this.record.source === 'remote')
      throw new ServerError(
        422,
        'remote_realtime_unavailable',
        'Realtime channels require a local native model',
      );
    if (this.active.size) throw new ServerError(409, 'model_busy', 'Model has active requests');
    const controller = this.admit(signal);
    let adapter: RealtimeAdapter | undefined;
    try {
      await this.loadForRequest(controller.signal);
      controller.signal.throwIfAborted();
      const engine = this.engine!;
      if (this.models.options.realtime) {
        const status = await engine.request('status');
        controller.signal.throwIfAborted();
        if (status.duplex_available === false)
          throw new ServerError(501, 'unsupported_operation', 'This model does not support realtime audio');
        adapter = await this.models.options.realtime(status);
        controller.signal.throwIfAborted();
      }
      const connection = new ModelRealtime(await engine.realtime(), controller, adapter);
      void connection.finished.finally(() => { this.release(controller); });
      return connection;
    } catch (error) {
      try {
        await adapter?.close();
      } finally {
        this.release(controller);
      }
      throw error;
    }
  }

  async status(): Promise<ModelStatus> {
    const description = this.describe();
    if (description.state !== 'loaded' || !this.engine?.alive) return { ...description };
    return { ...description, runtime: await this.engine.request('status') };
  }

  async capabilities(): Promise<Record<string, unknown>> {
    if (this.state !== 'loaded' || !this.engine?.alive) return { loaded: false };
    return await this.engine.request('health');
  }

  async cache(
    action: 'clear' | 'trim' | 'budget' | 'refresh',
    params: Record<string, unknown> = {},
  ): Promise<Record<string, unknown>> {
    this.usable();
    if (!['clear', 'trim', 'budget', 'refresh'].includes(action))
      throw new ServerError(400, 'invalid_cache_action', 'Unknown cache action');
    if (!this.engine?.alive)
      throw new ServerError(409, 'model_unloaded', 'Load the model before managing its cache');
    if (this.active.size && ['clear', 'trim'].includes(action))
      throw new ServerError(409, 'model_busy', 'Model has active requests');
    return await this.engine.request(`cache.${action}`, params, 1_800_000);
  }

  async memoryBudget(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    this.usable();
    if (!this.engine?.alive)
      throw new ServerError(
        409,
        'model_unloaded',
        'Load the model before changing its memory budget',
      );
    return await this.engine.request('memory.budget', params);
  }

  async forkContext(source: string, target: string): Promise<void> {
    if (this.engine?.alive)
      await this.engine.request('session.fork', {
        source_session_id: source,
        target_session_id: target,
      });
  }

  async closeContext(id: string): Promise<void> {
    if (this.engine?.alive) await this.engine.request('session.close', { session_id: id });
  }

  logs(): Engine['logs'] {
    return this.models.logs(this.id);
  }
  async analysis(): Promise<Record<string, unknown>> {
    const inspection = await this.models.inspect(this.record, true);
    return analyzeInspection(inspection);
  }

  async loadPlan(options: LoadOptions = {}, streamLayerWeights?: boolean, signal?: AbortSignal) {
    this.assertStandalone();
    this.validateSettings(options);
    const settings = mergeLoadSettings(this.models.effectiveSettings(this.id), options);
    if (settings.kvAllocation === 'safe') settings.maxConcurrentRequests ??= this.models.configuration().maxRequests;
    const reservation = this.models.plannedReservation(this.id, settings.residentMemoryBytes);
    if (reservation !== null) settings.residentMemoryBytes = reservation;
    const inspection = await this.models.inspect(this.record, false, settings, signal);
    const probes = this.models.options;
    signal?.throwIfAborted();
    const profile = probes.profile ? await waitWithSignal(probes.profile(this.record, inspection), signal) : null;
    signal?.throwIfAborted();
    const hardware = probes.hardware ? await waitWithSignal(probes.hardware(), signal) : undefined;
    const cuda =
      /cuda|hip/i.test(this.models.options.executable ?? '') || process.platform !== 'darwin';
    let ssdAvailable: number | null = null;
    if (settings.kvPlacement === 'auto_ssd' && this.models.options.cacheDirectory) {
      let directory = resolve(this.models.options.cacheDirectory);
      while (true) {
        try {
          const volume = await waitWithSignal(statfs(directory), signal);
          ssdAvailable = volume.bavail * volume.bsize;
          break;
        } catch (error) {
          signal?.throwIfAborted();
          if (
            (error as NodeJS.ErrnoException).code !== 'ENOENT' ||
            dirname(directory) === directory
          )
            break;
          directory = dirname(directory);
        }
      }
    }
    const environment = { ...process.env, ...this.models.options.runtimeEnvironment };
    const stream = streamLayerWeights ?? settings.streamLayerWeights;
    if (stream !== undefined)
      environment.TYLOINFER_LAYER_WEIGHT_STREAMING = stream ? '1' : '0';
    return new LoadPlanner(inspection, profile, hardware, cuda, ssdAvailable, environment).plan(settings);
  }

  private diskCache(): ModelCache {
    if (!this.record.path)
      throw new ServerError(409, 'remote_model', 'Remote cache files are owned by their server');
    if (!this.models.options.cacheDirectory)
      throw new ServerError(
        503,
        'cache_unconfigured',
        'The model cache directory is not configured',
      );
    const { host } = this.models.options;
    return new ModelCache(
      this.models.options.cacheDirectory,
      this.record.path,
      host ? tokens => host.decodeTokens(this.record.path!, tokens) : undefined,
    );
  }

  cacheEntries(query: CacheQuery = {}) {
    return this.diskCache().entries(query);
  }
  cacheText(namespace: string, id: string, offset?: number, limit?: number) {
    return this.diskCache().text(namespace, id, offset, limit);
  }
  async purgeCache(namespace?: string, releaseBytes = Infinity) {
    this.usable();
    if (this.active.size || this.loading || this.engine?.alive)
      throw new ServerError(409, 'model_busy', 'Unload the model before removing its disk cache');
    this.deleting = true;
    try { return await this.diskCache().purge(namespace, releaseBytes); }
    finally { this.deleting = false; }
  }
  async files() {
    if (!this.record.path)
      throw new ServerError(409, 'remote_model', 'Remote model has no local files');
    return await this.models.files(this.record.path);
  }
  async deletion() {
    this.usable();
    return await this.models.deletion(this.record);
  }

  async delete(token: string): Promise<void> {
    this.usable();
    if (this.active.size || this.loading || this.engine?.alive)
      throw new ServerError(409, 'model_busy', 'Unload the model before deleting its files');
    this.deleting = true;
    try {
      await this.models.delete(this.record, token);
      this.state = 'deleted';
    } finally {
      this.deleting = false;
    }
  }

  private scheduleIdleUnload(): void {
    clearTimeout(this.idleTimer);
    if (this.state === 'deleted' || this.active.size || !this.engine?.alive) return;
    const settings = this.models.effectiveSettings(this.id);
    if (settings.pinned || !settings.idleTimeoutSeconds) return;
    // Node turns delays larger than a signed 32-bit integer into a 1 ms timer.
    const schedule = (remaining: number) => {
      const wait = Math.min(remaining, 0x7fffffff);
      this.idleTimer = setTimeout(() => {
        if (remaining > wait) schedule(remaining - wait);
        else void this.unload().catch(() => {});
      }, wait);
      this.idleTimer.unref();
    };
    schedule(settings.idleTimeoutSeconds * 1_000);
  }
}

export class ModelRealtime {
  readonly finished: Promise<void>;
  private connection: Realtime;
  private controller: AbortController;
  private resolve!: () => void;
  private closed: Promise<void> | undefined;
  private abort: () => void;
  private adapter?: RealtimeAdapter;

  constructor(connection: Realtime, controller: AbortController, adapter?: RealtimeAdapter) {
    this.connection = connection;
    this.controller = controller;
    this.adapter = adapter;
    this.finished = new Promise((resolve) => {
      this.resolve = resolve;
    });
    this.abort = () => {
      void this.close().catch(() => {});
    };
    controller.signal.addEventListener('abort', this.abort, { once: true });
    if (controller.signal.aborted) this.abort();
  }

  async send(data: Record<string, unknown>): Promise<void> {
    for (const frame of this.adapter ? await this.adapter.input(data) : [data])
      await this.connection.send(frame);
  }

  async *events(): AsyncGenerator<Record<string, unknown>> {
    try {
      yield { type: 'session.queue_done' };
      for await (const event of this.connection.events())
        for (const frame of this.adapter ? await this.adapter.output(event) : [event]) yield frame;
    } finally {
      await this.close();
    }
  }

  close(): Promise<void> {
    this.closed ??= this.finish();
    return this.closed;
  }

  private async finish(): Promise<void> {
    try {
      await this.connection.close();
    } finally {
      try {
        await this.adapter?.close();
      } finally {
        this.controller.signal.removeEventListener('abort', this.abort);
        this.resolve();
      }
    }
  }
}

function generationEvent(raw: Record<string, unknown>): GenerationEvent {
  if (!['delta', 'complete', 'usage'].includes(String(raw.event)))
    throw new ServerError(502, 'generation_protocol', 'Unknown generation event');
  if (
    raw.event === 'delta' &&
    (!raw.delta || typeof raw.delta !== 'object' || Array.isArray(raw.delta))
  )
    throw new ServerError(502, 'generation_protocol', 'Delta event requires a delta object');
  if (raw.event === 'delta') {
    const delta = raw.delta as Record<string, unknown>;
    for (const key of ['content', 'reasoning_content'])
      if (delta[key] !== undefined && typeof delta[key] !== 'string')
        throw new ServerError(502, 'generation_protocol', `${key} must be a string`);
    if (delta.tool_calls !== undefined) {
      if (!Array.isArray(delta.tool_calls))
        throw new ServerError(502, 'generation_protocol', 'Tool call deltas must be an array');
      for (const call of delta.tool_calls) {
        if (
          !call ||
          typeof call !== 'object' ||
          !Number.isSafeInteger(call.index) ||
          call.index < 0 ||
          call.index > 1024
        )
          throw new ServerError(502, 'generation_protocol', 'Tool call index is invalid');
        if (call.id !== undefined && typeof call.id !== 'string')
          throw new ServerError(502, 'generation_protocol', 'Tool call ID must be a string');
        if (
          call.function !== undefined &&
          (!call.function || typeof call.function !== 'object' || Array.isArray(call.function))
        )
          throw new ServerError(502, 'generation_protocol', 'Tool call function must be an object');
        if (call.function)
          for (const key of ['name', 'arguments'])
            if (call.function[key] !== undefined && typeof call.function[key] !== 'string')
              throw new ServerError(
                502,
                'generation_protocol',
                `Tool call ${key} must be a string`,
              );
      }
    }
  }
  if (raw.event === 'complete' && typeof raw.finish_reason !== 'string')
    throw new ServerError(502, 'generation_protocol', 'Completion event requires a finish reason');
  if (raw.event === 'usage') {
    if (!raw.usage || typeof raw.usage !== 'object' || Array.isArray(raw.usage))
      throw new ServerError(502, 'generation_protocol', 'Usage event requires usage');
    for (const key of ['prompt_tokens', 'completion_tokens', 'total_tokens']) {
      const count = (raw.usage as Record<string, unknown>)[key];
      if (!Number.isSafeInteger(count) || (count as number) < 0)
        throw new ServerError(
          502,
          'generation_protocol',
          'Usage counts must be non-negative integers',
        );
    }
  }
  if (
    raw.metrics !== undefined &&
    (!raw.metrics || typeof raw.metrics !== 'object' || Array.isArray(raw.metrics))
  )
    throw new ServerError(502, 'generation_protocol', 'Metrics must be an object');
  return {
    event: raw.event as GenerationEvent['event'],
    ...(raw.delta ? { delta: raw.delta as GenerationEvent['delta'] } : {}),
    ...(raw.finish_reason ? { finish_reason: String(raw.finish_reason) } : {}),
    ...(raw.usage ? { usage: raw.usage as Usage } : {}),
    ...(raw.metrics ? { metrics: raw.metrics as Record<string, unknown> } : {}),
    ...(typeof raw.request_id === 'string' ? { request_id: raw.request_id } : {}),
    ...(typeof raw.model === 'string' ? { model: raw.model } : {}),
    ...(typeof raw.created === 'number' ? { created: raw.created } : {}),
  };
}
