import { isRecord } from '../../contracts/api/protocol.ts';
import {
  TransformStream,
  type TransformStreamDefaultController,
  type WritableStreamDefaultWriter,
} from 'node:stream/web';
import { randomUUID } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import type { Abortable } from 'node:events';
import type { InstanceSnapshot, LoadEvent } from '../rpc/generated/spec.ts';
import type {
  DuplexSessionInit,
  DuplexStepInput,
  RealtimeClientEvent,
  RealtimeServerEvent,
} from '../rpc/generated/inference.ts';
import { detailError } from '../rpc/client.ts';
import { CacheOperation, SessionOperation } from '../rpc/generated/common.ts';
import { validateMediaCapabilities, visionInputs } from '../../contracts/rules/capabilities.ts';
import { validateMediaInput } from '../media/validation.ts';
import { guardObserver, ServerError } from '../errors.ts';
import { maxInFlightRequests, PreparationQueue } from './admission.ts';
import { RequestLifetime, waitWithSignal } from '../wait.ts';
import type { LoadProgress } from '../../contracts/format/load-progress.ts';
import type { GenerationEvent, GenerationOptions, Message, MessagePart, Usage } from '../types.ts';
import type { ModelRecord, Models, RemoteNode, RealtimeAdapter } from './models.ts';
import { analyzeInspection } from './analysis.ts';
import { type MediaCache, prepareMedia, type VideoCache } from '../media/prepare.ts';
import { modelOutput, outputDialect } from '../model-output.ts';
import { ModelCache } from './cache.ts';
import { validateLoadOptions, withoutManualKv } from '../../contracts/rules/load-context.ts';
import { storageUnavailable } from './model-files.ts';
import { loadSpec } from '../rpc/plan.ts';
import {
  countTokensRequest,
  countTokensResponse,
  decideRequest,
  decideResponse,
  generateRequest,
  generationEvent as rpcGenerationEvent,
  mediaAttachments,
  scoreRequest,
  scoreResponse,
} from '../rpc/inference.ts';

import type {
  LoadOptions,
  ModelPlanInput,
  ModelDescription,
  ModelStatus,
  CacheQuery,
  NativeRuntimeStatus,
} from '../../contracts/api/native.ts';
export type { LoadOptions, ModelDescription } from '../../contracts/api/native.ts';

type PreparedInput = {
  messages: Message[];
  mediaHandle?: string;
  reasoningFormat?: string;
  transform?(event: GenerationEvent): Promise<GenerationEvent[]>;
  usedReferences?: boolean;
  rememberVideos?(): void;
};

export function mergeLoadSettings(saved: LoadOptions, options: LoadOptions): LoadOptions {
  const { resetKv, ...overrides } = options;
  const settings = { ...(resetKv ? withoutManualKv(saved) : saved), ...overrides };
  if (options.automaticContext === true && options.contextSize === undefined)
    delete settings.contextSize;
  // A newly selected codec supersedes the other codec saved by an earlier load.
  if (options.qsaMode && options.qsaMode !== 'legacy' && options.kvQuantizationBits === undefined)
    delete settings.kvQuantizationBits;
  if (options.kvQuantizationBits !== undefined && options.qsaMode === undefined)
    delete settings.qsaMode;
  return settings;
}

type UnloadOptions = { force?: boolean };
type DecisionInput = Record<string, unknown> & { media?: MessagePart[] };

function instanceMissing(error: unknown): boolean {
  return (
    error instanceof ServerError && error.status === 404 && error.code === 'instance_not_found'
  );
}

export class Model {
  readonly id: string;
  private models: Models;
  private record: ModelRecord;
  private replacement?: ModelRecord;
  private instance?: InstanceSnapshot;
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
  private readonly active = new Set<RequestLifetime>();
  private readonly preparation = new PreparationQueue();
  private readonly forwarding = new Set<string>();
  private requestLifetime = new AbortController();
  private configuring?: Promise<void>;
  private deleting = false;
  private idleTimer: ReturnType<typeof setTimeout> | undefined;
  private workerLifetime?: ReturnType<typeof Promise.withResolvers<void>>;

  constructor(models: Models, record: ModelRecord) {
    this.models = models;
    this.record = record;
    this.id = record.id;
  }

  private checkpointChanged(record: ModelRecord): boolean {
    return (
      record.signature !== this.record.signature ||
      record.projector?.signature !== this.record.projector?.signature
    );
  }

  private assertCurrentCheckpoint(expected = this.record): void {
    if (this.replacement || this.checkpointChanged(expected))
      throw new ServerError(
        409,
        'model_changed',
        'Checkpoint changed. Reload the model before continuing.',
      );
  }

  updateRecord(record: ModelRecord): void {
    const changed = this.checkpointChanged(record);
    // Paths identify catalog entries, not the weights owned by a running worker.
    if (changed && (this.instance || this.loadController)) {
      this.replacement = record;
      return;
    }
    this.replacement = undefined;
    this.record = changed
      ? record
      : { ...record, architecture: record.architecture ?? this.record.architecture };
  }

  private adoptReplacement() {
    if (!this.replacement) return;
    this.record = this.replacement;
    this.replacement = undefined;
    this.videoCache.clear();
  }

  private get instanceId(): string | undefined {
    return this.instance?.instanceId;
  }

  private setProgress(completed: number, total: number, stage = ''): void {
    this.progress =
      stage === 'experts' ? { completed, total, phase: 'experts' } : { completed, total };
    for (const listener of this.progressListeners) listener(this.progress);
  }

  private async consumeLoad(
    events: AsyncIterable<LoadEvent>,
    signal: AbortSignal,
  ): Promise<InstanceSnapshot> {
    let ready: InstanceSnapshot | undefined;
    for await (const event of events) {
      signal.throwIfAborted();
      const item = event.event;
      if (!item)
        throw new ServerError(502, 'runtime_protocol', 'Host load event is missing its type');
      if (item.$case === 'progress') {
        this.setProgress(item.value.completed, item.value.total, item.value.stage);
      } else if (item.$case === 'log') {
        try {
          this.models.recordLog(this.id, {
            time: new Date(Number(item.value.emittedAtUnixMs)).toISOString(),
            message: item.value.message,
          });
        } catch {
          // A log sink failure must not turn a successful native load into a failed load.
        }
      } else if (item.$case === 'error') {
        throw detailError(item.value);
      } else if (item.$case === 'ready') {
        ready = item.value;
      }
    }
    if (!ready)
      throw new ServerError(502, 'runtime_protocol', 'Host ended load without a ready event');
    return ready;
  }

  private updateInputs(snapshot: InstanceSnapshot): void {
    const runtime = snapshot.runtime;
    if (!runtime) return;
    const profile = (value: NonNullable<typeof runtime.capabilities>) => ({
      architecture_family: value.family,
      source: value.source,
      media_processor: value.mediaProcessor,
      features: {
        text: value.text,
        image_input: value.imageInput,
        video_input: value.videoInput,
        audio_input: value.audioInput,
        audio_output: value.audioOutput,
        full_duplex: value.fullDuplex,
        mtp: value.mtp,
        interleaved_vision: value.interleavedVision,
      },
    });
    const health = {
      model_type: runtime.modelType,
      model_capabilities: runtime.capabilities && profile(runtime.capabilities),
      decision_capabilities: runtime.decisionCapabilities && profile(runtime.decisionCapabilities),
      vision_available: runtime.capabilities?.imageInput ?? false,
      video_available: runtime.capabilities?.videoInput ?? false,
    };
    this.inputs = visionInputs(health);
    this.decisionInputs = visionInputs(health, 'decision_capabilities');
    if (runtime.modelType) this.record = { ...this.record, architecture: runtime.modelType };
  }

  private beginWorker(): void {
    if (this.workerLifetime) return;
    this.workerLifetime = Promise.withResolvers<void>();
    this.models.optimizations.trackWorker(this.workerLifetime.promise);
  }

  private finishWorker(): void {
    this.workerLifetime?.resolve();
    this.workerLifetime = undefined;
  }

  workerFailed(message: string): void {
    if (!this.instance && this.state !== 'loading') return;
    const failure = new ServerError(503, 'runtime_closed', message);
    this.loadController?.abort(failure);
    const lifetime = this.requestLifetime;
    this.requestLifetime = new AbortController();
    lifetime.abort(failure);
    this.instance = undefined;
    this.models.release(this.id);
    this.finishWorker();
    this.state = 'failed';
    this.error = message;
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
    const observer = guardObserver('Load progress listener', listener);
    this.progressListeners.add(observer);
    signal.addEventListener('abort', () => this.progressListeners.delete(observer), { once: true });
  }

  describe(): ModelDescription {
    if (this.state === 'loaded' && !this.instance) this.state = 'failed';
    const settings =
      this.state === 'deleted' || this.record.source === 'remote'
        ? {}
        : this.models.effectiveSettings(this.id);
    const summary =
      settings.companionPaths === undefined && this.record.projector
        ? this.record.projector.summary
        : this.record.summary;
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
      ...(this.replacement
        ? { error: 'Checkpoint changed on disk. Reload the model to use the new files.' }
        : this.error
          ? { error: this.error }
          : {}),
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
    validateLoadOptions(options, this.id);
  }

  assertStandalone() {
    if (this.record.gguf?.component)
      throw new ServerError(
        422,
        'model_component',
        'A GGUF companion must be loaded with its main model',
      );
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
      if (this.replacement || Object.keys(options).length) await this.load(options);
      return;
    }
    if (this.replacement) {
      if (this.active.size)
        throw new ServerError(
          409,
          'model_changed',
          'Checkpoint changed. Unload and reload the model.',
        );
      await this.unload();
      return this.load(options);
    }
    const settings = mergeLoadSettings(this.models.settings(this.id), options);
    if (this.state === 'loaded' && this.instance) {
      if (!isDeepStrictEqual(settings, this.models.settings(this.id)))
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

  private async prepareCheckpoint(settings: LoadOptions, signal?: AbortSignal) {
    this.assertCurrentCheckpoint();
    const original = this.record;
    const companions = await this.models.companionPaths(original, settings, signal);
    signal?.throwIfAborted();
    // Accept only the record published by this resolution, never a concurrent replacement.
    const { detached } = companions;
    if (detached && detached === this.replacement && !this.instance) this.adoptReplacement();
    this.assertCurrentCheckpoint(detached ?? original);
    return { record: this.record, companions };
  }

  private async prepareLoad(settings: LoadOptions, signal?: AbortSignal) {
    const checkpoint = await this.prepareCheckpoint(settings, signal);
    const { hardware: probe } = this.models.options;
    if (!probe)
      throw new ServerError(503, 'engine_unconfigured', 'Native host hardware is unavailable');
    const hardware = await waitWithSignal(probe(), signal);
    return { ...checkpoint, hardware };
  }

  private async resolveLoadSettings(settings: LoadOptions, signal: AbortSignal) {
    this.models.policy.assertIdle();
    settings = this.models.effectiveSettings(this.id, settings);
    this.validateSettings(settings);
    const prepared = await this.prepareLoad(settings, signal);
    this.assertStandalone();
    const { plan, input } = await this.resolvePlan(settings, prepared, signal);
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
    settings = { ...plan.settings, contextSize: plan.contextSize };
    return { record: prepared.record, input: { ...input, settings } };
  }

  private reserveSpec(input: ModelPlanInput, instanceId: string) {
    input.settings.residentMemoryBytes =
      this.models.reserve(this.id, input.settings.residentMemoryBytes) ?? undefined;
    return loadSpec(input, instanceId);
  }

  private async loadEngine(savedSettings: LoadOptions): Promise<void> {
    const controller = (this.loadController = new AbortController());
    const previous = this.state;
    this.state = 'loading';
    this.progress = undefined;
    this.error = undefined;
    try {
      await this.startEngine(savedSettings, controller.signal);
    } finally {
      if (this.state === 'loading') this.state = previous;
      this.loadController = undefined;
      if (!this.instance) this.adoptReplacement();
    }
  }

  private async startEngine(savedSettings: LoadOptions, signal: AbortSignal): Promise<void> {
    this.models.assertOpen();
    if (this.unloading) throw new ServerError(409, 'model_busy', 'Model is unloading');
    const original = this.record;
    if (!original.path)
      throw new ServerError(404, 'model_file_missing', 'Local model path is missing');
    try {
      if (original.format !== 'safetensors') await this.models.files(original.path);
    } catch (error) {
      if (!storageUnavailable(error)) throw error;
      throw new ServerError(404, 'model_file_missing', 'Model storage is unavailable');
    }
    signal.throwIfAborted();
    this.assertCurrentCheckpoint(original);
    const { record, input } = await this.resolveLoadSettings(savedSettings, signal);
    signal.throwIfAborted();
    this.assertCurrentCheckpoint(record);
    try {
      const spec = this.reserveSpec(input, this.id);
      this.beginWorker();
      const events = this.models.rpc.loadInstance(spec, signal);
      const ready = await this.consumeLoad(events, signal);
      this.instance = ready;
      this.updateInputs(ready);
      await this.models.policy.applyWeightBudget(this.instanceId!, signal);
      this.videoCache.clear();
      signal.throwIfAborted();
      this.assertCurrentCheckpoint(record);
      // A failed settings write must not prevent reloading the last committed configuration.
      if (!isDeepStrictEqual(savedSettings, this.models.settings(this.id)))
        this.models.saveSettings(this.id, savedSettings);
      this.state = 'loaded';
      this.scheduleIdleUnload();
    } catch (error) {
      this.state = 'failed';
      this.error = error instanceof Error ? error.message : String(error);
      if (this.instanceId) {
        await this.models.rpc.unloadInstance({ instanceId: this.instanceId }).catch(() => {});
      }
      this.instance = undefined;
      this.models.release(this.id);
      this.finishWorker();
      throw error;
    }
  }

  async unload(options: UnloadOptions = {}): Promise<void> {
    if (this.active.size && !options.force)
      throw new ServerError(409, 'model_busy', 'Model has active requests');
    if (this.unloading) return this.unloading;
    const lifetime = this.requestLifetime;
    this.requestLifetime = new AbortController();
    lifetime.abort(new ServerError(499, 'cancelled', 'Request was cancelled by model unload'));
    if (this.record.source === 'remote') return;
    this.unloading = this.stopAndUnload();
    try {
      await this.unloading;
    } finally {
      this.unloading = undefined;
    }
  }

  private async stopAndUnload() {
    this.loadController?.abort(new ServerError(409, 'model_busy', 'Model is unloading'));
    const starting = this.loading ?? this.configuring;
    if (starting) await starting.catch(() => {});
    await this.unloadEngine();
  }

  private async unloadEngine(): Promise<void> {
    this.videoCache.clear();
    clearTimeout(this.idleTimer);
    const previous = this.state;
    this.state = 'unloading';
    if (this.instanceId) {
      try {
        await this.models.rpc.unloadInstance(
          { instanceId: this.instanceId },
          this.requestLifetime.signal,
        );
      } catch (error) {
        if (!instanceMissing(error)) {
          this.state = previous;
          this.scheduleIdleUnload();
          throw error;
        }
      }
    }
    this.instance = undefined;
    this.models.release(this.id);
    this.finishWorker();
    this.adoptReplacement();
    if (!this.deleting) this.state = 'unloaded';
  }

  async configure(options: LoadOptions): Promise<ModelDescription> {
    this.usable();
    this.validateSettings(options);
    this.models.policy.assertIdle();
    const previous = this.models.settings(this.id);
    options = mergeLoadSettings({}, options);
    const operational = new Set(['pinned', 'idleTimeoutSeconds', 'draftEnabled']);
    const reload = [...new Set([...Object.keys(previous), ...Object.keys(options)])].some(
      (key) =>
        !operational.has(key) &&
        JSON.stringify(previous[key as keyof LoadOptions]) !==
          JSON.stringify(options[key as keyof LoadOptions]),
    );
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
    if (!this.instanceId) {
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
    const instanceId = this.instanceId;
    if (!instanceId) {
      this.models.saveSettings(this.id, settings);
      return;
    }
    const reload = async (requested: LoadOptions) => {
      const signal = this.requestLifetime.signal;
      const { input } = await this.resolveLoadSettings(requested, signal);
      signal.throwIfAborted();
      this.progress = undefined;
      this.state = 'loading';
      const spec = this.reserveSpec(input, instanceId);
      if (this.instance) {
        // Device visibility is fixed when the worker process starts.
        const rebuild = !isDeepStrictEqual(
          this.instance.effectiveLoadSpec?.effective?.placement?.devices.map((d) => d.index) ?? [],
          spec.placement?.devices.map((d) => d.index) ?? [],
        );
        try {
          if (rebuild) {
            await this.models.rpc.unloadInstance({ instanceId }, signal);
            this.instance = undefined;
            this.finishWorker();
          } else {
            const events = this.models.rpc.reloadInstance(
              { instanceId, replacement: spec },
              signal,
            );
            this.instance = await this.consumeLoad(events, signal);
          }
        } catch (error) {
          if (!instanceMissing(error)) throw error;
          this.instance = undefined;
          this.finishWorker();
          // A failed reload may have removed the worker before rollback.
          if (requested !== previous) throw error;
        }
      }
      if (!this.instance) {
        this.beginWorker();
        this.instance = await this.consumeLoad(this.models.rpc.loadInstance(spec, signal), signal);
      }
      this.videoCache.clear();
      this.updateInputs(this.instance);
      await this.models.policy.applyWeightBudget(this.instanceId!, signal);
      if (requested !== previous) this.models.saveSettings(this.id, requested);
      this.error = undefined;
      this.state = 'loaded';
      this.scheduleIdleUnload();
    };
    try {
      await reload(settings);
    } catch (error) {
      if (!this.instance) {
        this.models.release(this.id);
        this.finishWorker();
      }
      if (!this.unloading) {
        try {
          await reload(previous);
        } catch {
          await this.models.rpc.unloadInstance({ instanceId }).catch(() => {});
          this.workerFailed('Could not restore the previous model settings');
        }
      }
      throw error;
    }
  }

  // Keep the response writer tied to the worker serving this request only.
  generationScope(...sources: AbortSignal[]) {
    const request = new RequestLifetime(this.requestLifetime.signal, ...sources);
    return {
      signal: request.signal,
      generate: (
        messages: Message[],
        options: GenerationOptions,
        acceptInput?: () => Promise<void>,
      ) => this.generate(messages, { ...options, signal: request.signal }, acceptInput),
      [Symbol.dispose]: () => request[Symbol.dispose](),
    };
  }

  async *generate(
    messages: Message[],
    options: GenerationOptions = {},
    acceptInput?: () => Promise<void>,
  ): AsyncGenerator<GenerationEvent> {
    this.usable();
    const settings = this.models.effectiveSettings(this.id);
    if (!this.models.policy.mtpEnabled || settings.draftEnabled === false)
      options = { ...options, enableMtp: false };
    if (options.forwardingId && this.forwarding.has(options.forwardingId))
      throw new ServerError(
        508,
        'node_routing_loop',
        'The same generation returned to its originating model',
      );
    const request = this.admit(options.signal);
    const { signal } = request;
    const events = this.generateEvents(messages, options, settings, request, acceptInput);
    // A caller can stop reading at a yield. Close the producer so cleanup still runs.
    const stop = () => {
      void events.return(undefined).catch(() => {});
    };
    signal.addEventListener('abort', stop, { once: true });
    try {
      try {
        yield* events;
      } catch (error) {
        if (!signal.aborted) throw error;
      }
      if (signal.reason instanceof ServerError) throw signal.reason;
      if (signal.aborted) throw new ServerError(499, 'cancelled', 'Generation was cancelled');
    } finally {
      signal.removeEventListener('abort', stop);
    }
  }

  private readonly reportMetrics = guardObserver(
    'Generation metrics',
    (usage: Usage | undefined, metrics: Record<string, unknown> | undefined) =>
      this.models.recordMetrics(this.id, usage, metrics),
  );

  private async *generateEvents(
    messages: Message[],
    options: GenerationOptions,
    settings: LoadOptions,
    request: RequestLifetime,
    acceptInput?: () => Promise<void>,
  ): AsyncGenerator<GenerationEvent> {
    const { signal } = request;
    let preparation: ReturnType<PreparationQueue['request']> | undefined;
    let usage: Usage | undefined;
    let metrics: Record<string, unknown> | undefined;
    let complete = false;
    let toolIds: Map<number, string> | undefined;
    let assignedIds: Set<string> | undefined;
    let serialToolIndex: number | undefined;
    const checkOrder = (event: GenerationEvent, code: 'runtime_protocol' | 'remote_protocol') => {
      if (complete && (event.event !== 'usage' || event.delta))
        throw new ServerError(502, code, 'Unexpected generation event after completion');
      if (usage && event.usage) throw new ServerError(502, code, 'Duplicate usage event');
    };
    const record = (event: GenerationEvent) => {
      if (event.delta?.tool_calls) {
        toolIds ??= new Map();
        assignedIds ??= new Set();
        for (const call of event.delta.tool_calls) {
          if (options.parallelToolCalls === false) {
            serialToolIndex ??= call.index;
            if (serialToolIndex !== call.index)
              throw new ServerError(
                502,
                'generation_protocol',
                'Multiple tool calls returned for a serial request',
              );
          }
          if (!call.id) continue;
          const previous = toolIds.get(call.index);
          if (previous === call.id) continue;
          if (previous || assignedIds.has(call.id))
            throw new ServerError(
              502,
              'generation_protocol',
              'Conflicting tool call IDs in generation',
            );
          toolIds.set(call.index, call.id);
          assignedIds.add(call.id);
        }
      }
      if (event.event === 'complete') {
        complete = true;
        metrics = event.metrics;
      }
      if (event.usage) usage = event.usage;
    };
    let prepared: PreparedInput | undefined;
    try {
      preparation = this.preparation.request(
        this.models.inputBudget,
        [messages, options],
        settings.maxConcurrentRequests ?? this.models.configuration().maxRequests,
        signal,
      );
      await preparation.enter();
      const media = validateMediaInput(
        messages,
        this.models.options.media,
        options.enableVision,
        preparation.reserveMedia,
      );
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
      // Resolve documents once. Only remote forwarding needs inline image, video and audio bytes.
      await this.resolveMedia(snapshot, false, signal);
      const remoteSnapshot = candidates.length ? structuredClone(snapshot) : snapshot;
      if (candidates.length) {
        await this.resolveMedia(remoteSnapshot, true, signal);
        preparation.ready();
      }
      for (const candidate of candidates) {
        let emitted = false;
        try {
          for await (const event of this.remoteGenerate(
            candidate.node,
            candidate.modelId,
            remoteSnapshot,
            { ...options, signal },
          )) {
            emitted = true;
            signal.throwIfAborted();
            if (acceptInput) {
              await waitWithSignal(acceptInput(), signal);
              acceptInput = undefined;
            }
            checkOrder(event, 'remote_protocol');
            record(event);
            yield event;
          }
          if (!complete)
            throw new ServerError(
              502,
              'remote_eof',
              'Remote model ended without a completion event',
            );
          this.reportMetrics(usage, metrics);
          return;
        } catch (error) {
          if (
            emitted ||
            signal.aborted ||
            (error instanceof ServerError && error.status === 499) ||
            this.record.source === 'remote' ||
            (candidate === candidates.at(-1) && !this.models.configuration().localFallback)
          )
            throw error;
        }
      }
      await this.loadForRequest(signal);
      signal.throwIfAborted();
      validateMediaCapabilities(media, this.inputs);
      const dialect = outputDialect(this.record.architecture);
      const cache =
        media.videos &&
        options.sessionId &&
        settings.prefixCache !== false &&
        options.prefixCache !== false
          ? { sessionId: options.sessionId, videos: this.videoCache }
          : undefined;
      let retried = false;
      while (true) {
        const output = dialect ? modelOutput(dialect, { ...options, signal }) : {};
        if (candidates.length || retried) await preparation.enter();
        prepared = {
          ...(await this.prepareInput(snapshot, this.inputs, signal, cache)),
          ...output,
        };
        const input = prepared.messages;
        const requestId = randomUUID();
        const rpcRequest = generateRequest(
          this.instanceId!,
          requestId,
          input,
          {
            ...options,
            reasoningFormat: prepared.reasoningFormat ?? options.reasoningFormat,
          },
          mediaAttachments(prepared.mediaHandle),
        );
        // A cached video may still need decoding if its native prefix was evicted.
        if (acceptInput && !prepared.usedReferences) {
          signal.throwIfAborted();
          await waitWithSignal(acceptInput(), signal);
          acceptInput = undefined;
        }
        signal.throwIfAborted();
        let emitted = false;
        try {
          preparation.ready();
          for await (const raw of this.models.rpc.generate(rpcRequest, signal)) {
            emitted = true;
            const frame = rpcGenerationEvent(raw);
            if (!frame) continue;
            // A streaming parser can buffer a whole delta without emitting an event.
            checkOrder(frame, 'runtime_protocol');
            if (acceptInput) {
              signal.throwIfAborted();
              await waitWithSignal(acceptInput(), signal);
              acceptInput = undefined;
            }
            const events = prepared.transform ? await prepared.transform(frame) : [frame];
            for (const event of events) {
              signal.throwIfAborted();
              record(event);
              if (event.event === 'complete') prepared.rememberVideos?.();
              yield event;
            }
          }
          break;
        } catch (error) {
          if (
            emitted ||
            retried ||
            !cache ||
            !prepared.usedReferences ||
            !(error instanceof ServerError) ||
            error.code !== 'prefix_cache_miss'
          )
            throw error;
          this.forgetVideos(cache.sessionId);
          retried = true;
          prepared = undefined;
        }
      }
      if (!complete)
        throw new ServerError(
          502,
          'generation_incomplete',
          'Runtime ended without a completion event',
        );
      this.reportMetrics(usage, metrics);
    } finally {
      preparation?.release();
      this.release(request);
    }
  }

  private async prepareInput(
    messages: Message[],
    inputs: ReturnType<typeof visionInputs>,
    signal: AbortSignal,
    cache?: MediaCache,
  ): Promise<PreparedInput> {
    signal.throwIfAborted();
    if (
      !messages.some(
        ({ content }) => Array.isArray(content) && content.some((part) => part.type !== 'text'),
      )
    )
      return { messages };
    const { media } = this.models.options;
    if (!this.instanceId)
      throw new ServerError(503, 'media_unavailable', 'The model instance is not loaded');
    if (!inputs.processor)
      throw new ServerError(422, 'media_unavailable', 'The loaded model has no media processor');
    return prepareMedia(
      this.models.rpc,
      inputs.processor,
      messages,
      signal,
      media,
      cache,
      this.instanceId,
    );
  }

  private async resolveMedia(
    messages: Message[],
    remote: boolean,
    signal: AbortSignal,
  ): Promise<void> {
    for (const message of messages) {
      if (!Array.isArray(message.content)) continue;
      for (const part of message.content) {
        if (!part.mediaId) continue;
        if (!this.models.options.media)
          throw new ServerError(503, 'media_unavailable', 'Media storage is not configured');
        signal.throwIfAborted();
        const storage = this.models.options.media;
        if (part.type === 'document') {
          const document = await waitWithSignal(
            storage.extractDocument(part.mediaId, { signal, verifyCached: true }),
            signal,
          );
          part.type = 'text';
          part.text = document.text;
          delete part.mediaId;
          continue;
        }
        // Local decoders read the original bytes directly from storage.
        if (!remote) continue;
        const media = storage.get(part.mediaId);
        const bytes = await waitWithSignal(storage.read(part.mediaId, signal), signal);
        if (bytes.length !== media.size)
          throw new ServerError(
            409,
            'media_changed',
            'Media size differs from its stored metadata',
          );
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

  private admit(signal?: AbortSignal): RequestLifetime {
    this.assertCurrentCheckpoint();
    this.models.policy.assertIdle(this);
    if (this.active.size >= maxInFlightRequests)
      throw new ServerError(429, 'runtime_busy', 'The model request queue is full');
    const request = new RequestLifetime(this.requestLifetime.signal, signal);
    request.signal.throwIfAborted();
    clearTimeout(this.idleTimer);
    this.active.add(request);
    return request;
  }

  private release(request: RequestLifetime): void {
    request[Symbol.dispose]();
    this.active.delete(request);
    this.scheduleIdleUnload();
  }

  private async *remoteGenerate(
    node: RemoteNode,
    modelId: string,
    messages: Message[],
    options: GenerationOptions,
  ): AsyncGenerator<GenerationEvent> {
    this.models.useNode(node.id);
    using controller = new RequestLifetime(options.signal);
    const { signal } = controller;
    const {
      signal: _signal,
      sessionId: _sessionId,
      forwardingId = randomUUID(),
      ...settings
    } = options;
    this.forwarding.add(forwardingId);
    let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
    try {
      const response = await fetch(
        `${node.url}/api/models/${encodeURIComponent(modelId)}/generate`,
        {
          method: 'POST',
          headers: { ...this.models.headers(node), 'x-tyloinfer-forwarding-id': forwardingId },
          body: JSON.stringify({ messages, options: settings, stream: true }),
          signal,
          redirect: 'error',
        },
      );
      if (!response.ok) {
        await response.body?.cancel().catch(() => {});
        if (response.status === 499)
          throw new ServerError(499, 'generation_cancelled', 'Remote generation was cancelled');
        throw new ServerError(
          response.status,
          'remote_error',
          `Remote generation returned HTTP ${response.status}`,
        );
      }
      if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream')) {
        await response.body?.cancel().catch(() => {});
        throw new ServerError(
          502,
          'remote_protocol',
          'Remote generation must return an event stream',
        );
      }
      reader = response.body.getReader();
      const decoder = new TextDecoder('utf8', { fatal: true });
      let buffer = '';
      let data: string[] = [];
      let eventBytes = 0;
      let eventName = '';
      while (true) {
        const chunk = await reader.read();
        try {
          buffer += decoder.decode(chunk.value, { stream: !chunk.done });
        } catch {
          throw new ServerError(502, 'remote_protocol', 'Invalid UTF-8 in generation stream');
        }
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
            const value = remoteObject(payload);
            if ('error' in value) {
              const detail = value.error;
              if (
                detail &&
                typeof detail === 'object' &&
                'code' in detail &&
                (detail.code === 'generation_cancelled' || detail.code === 'cancelled')
              )
                throw new ServerError(
                  499,
                  'generation_cancelled',
                  'Remote generation was cancelled',
                );
              throw new ServerError(502, 'remote_generation_failed', 'Remote generation failed');
            }
            const event = generationEvent(value);
            if (eventName !== event.event)
              throw new ServerError(
                502,
                'remote_protocol',
                'Remote event name does not match its payload',
              );
            eventName = '';
            yield event;
          }
        }
        if (chunk.done) {
          if (data.length || buffer.trim())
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
      this.forwarding.delete(forwardingId);
      this.models.releaseNode(node.id);
      await reader?.cancel().catch(() => {});
      reader?.releaseLock();
    }
  }

  async decide(
    { media, ...input }: DecisionInput,
    options: Abortable = {},
  ): Promise<Record<string, unknown>> {
    this.usable();
    const request = this.admit(options.signal);
    const { signal } = request;
    let prepared: PreparedInput | undefined;
    let preparation: ReturnType<PreparationQueue['request']> | undefined;
    try {
      preparation = this.preparation.request(
        this.models.inputBudget,
        [media, input],
        this.models.effectiveSettings(this.id).maxConcurrentRequests ??
          this.models.configuration().maxRequests,
        signal,
      );
      await preparation.enter();
      if ('mfq_multimodal' in input || 'media_prompt' in input)
        throw new ServerError(
          400,
          'invalid_media',
          'Decision requests cannot supply prepared tensors',
        );
      const messages: Message[] = media?.length ? [{ role: 'user', content: media }] : [];
      const storage = this.models.options.media;
      const summary = validateMediaInput(messages, storage, undefined, preparation.reserveMedia);
      if (media && summary.images + summary.videos !== media.length)
        throw new ServerError(400, 'invalid_media', 'Decision media must be image or video parts');
      if (this.record.nodeId) {
        const node = this.models.node(this.record.nodeId);
        const remoteBody = JSON.stringify({ ...input, media });
        if (Buffer.byteLength(remoteBody) > 16 * 1024 * 1024)
          throw new ServerError(
            413,
            'data_too_large',
            'The decision request exceeds its 16 MiB JSON limit',
          );
        // Both stores address files by SHA-256, so the original IDs remain valid after upload.
        const ids = media
          ?.filter((part) => part.type === 'image' || part.type === 'video')
          .map((part) => part.mediaId);
        for (const id of new Set(ids)) {
          if (!id || !storage)
            throw new ServerError(400, 'invalid_media_id', 'Missing stored media');
          signal.throwIfAborted();
          const upload = await fetch(`${node.url}/api/media`, {
            method: 'POST',
            headers: { ...this.models.headers(node), 'content-type': storage.get(id).mimeType },
            body: (await waitWithSignal(storage.read(id, signal), signal)) as Buffer<ArrayBuffer>,
            signal,
            redirect: 'error',
          });
          if (!upload.ok) await upload.body?.cancel().catch(() => {});
          const uploaded: unknown = upload.ok ? await upload.json().catch(() => null) : null;
          if (!isRecord(uploaded) || uploaded.id !== id)
            throw new ServerError(
              upload.ok ? 502 : upload.status,
              'remote_media_upload_failed',
              'Remote media upload failed',
            );
        }
        const response = await fetch(
          `${node.url}/api/models/${encodeURIComponent(this.record.remoteId!)}/decide`,
          {
            method: 'POST',
            headers: this.models.headers(node),
            body: remoteBody,
            signal,
            redirect: 'error',
          },
        );
        if (!response.ok) {
          await response.body?.cancel().catch(() => {});
          throw new ServerError(
            response.status,
            'remote_decision_failed',
            'Remote decision failed',
          );
        }
        return remoteObject(await response.text());
      }
      await this.loadForRequest(signal);
      signal.throwIfAborted();
      if (messages.length) {
        validateMediaCapabilities(summary, this.decisionInputs);
        prepared = await this.prepareInput(messages, this.decisionInputs, signal);
      }
      signal.throwIfAborted();
      preparation.ready();
      const settings = this.models.effectiveSettings(this.id);
      const mediaPrompt =
        prepared && typeof prepared.messages[0]?.content === 'string'
          ? prepared.messages[0].content
          : '';
      const request = decideRequest(
        this.instanceId!,
        input,
        settings.jevPriority === 'jev',
        mediaAttachments(prepared?.mediaHandle),
        mediaPrompt,
      );
      const response = await this.models.rpc.decide(request, signal);
      return decideResponse(response, input, this.name);
    } finally {
      preparation?.release();
      this.release(request);
    }
  }

  async countTokens(
    input: string | Message[],
    options: Abortable = {},
  ): Promise<Record<string, unknown>> {
    this.usable();
    const request = this.admit(options.signal);
    const { signal } = request;
    try {
      await this.loadForRequest(signal);
      const instanceId = this.instanceId;
      if (!instanceId) throw new ServerError(503, 'runtime_closed', 'Native model is not loaded');
      const response = await this.models.rpc.countTokens(
        countTokensRequest(instanceId, input),
        signal,
      );
      return countTokensResponse(response);
    } finally {
      this.release(request);
    }
  }

  async score(
    prompt: string,
    continuations: string[],
    nextTokenOrOptions: boolean | Abortable = false,
    options: Abortable = {},
  ): Promise<Record<string, unknown>> {
    const nextToken = typeof nextTokenOrOptions === 'boolean' ? nextTokenOrOptions : undefined;
    const abortable = typeof nextTokenOrOptions === 'boolean' ? options : nextTokenOrOptions;
    this.usable();
    const request = this.admit(abortable.signal);
    const { signal } = request;
    try {
      await this.loadForRequest(signal);
      const instanceId = this.instanceId;
      if (!instanceId) throw new ServerError(503, 'runtime_closed', 'Native model is not loaded');
      const response = await this.models.rpc.score(
        scoreRequest(instanceId, prompt, continuations, nextToken),
        signal,
      );
      return scoreResponse(response);
    } finally {
      this.release(request);
    }
  }

  private async loadForRequest(signal: AbortSignal) {
    signal.throwIfAborted();
    await waitWithSignal(this.load(), signal);
  }

  async realtime(parent?: AbortSignal): Promise<ModelRealtime> {
    this.usable();
    if (this.record.source === 'remote')
      throw new ServerError(
        422,
        'remote_realtime_unavailable',
        'Realtime channels require a local native model',
      );
    if (this.active.size) throw new ServerError(409, 'model_busy', 'Model has active requests');
    const request = this.admit(parent);
    const { signal } = request;
    let adapter: RealtimeAdapter | undefined;
    try {
      await this.loadForRequest(signal);
      signal.throwIfAborted();
      const instanceId = this.instanceId;
      if (!instanceId) throw new ServerError(503, 'runtime_closed', 'Native model is not loaded');
      const runtime = this.runtimeView(this.instance);
      if (runtime?.duplex_available === false)
        throw new ServerError(
          501,
          'unsupported_operation',
          'This model does not support realtime audio',
        );
      if (this.models.options.realtime) {
        const preparing = this.models.options.realtime(runtime ?? {}, instanceId);
        try {
          adapter = await waitWithSignal(preparing, signal);
        } catch (error) {
          if (signal.aborted) void preparing.then((value) => value.close()).catch(() => {});
          throw error;
        }
        signal.throwIfAborted();
      }
      const connection = new ModelRealtime(this.models.rpc, signal, adapter, instanceId);
      void connection.finished.then(() => {
        this.release(request);
      });
      return connection;
    } catch (error) {
      try {
        await adapter?.close();
      } finally {
        this.release(request);
      }
      throw error;
    }
  }

  private async readRuntime(signal?: AbortSignal) {
    signal?.throwIfAborted();
    if (this.state !== 'loaded' || !this.instanceId) return;
    const worker = this.workerLifetime;
    try {
      const result = await this.models.rpc.listInstances({}, signal);
      signal?.throwIfAborted();
      if (this.state !== 'loaded' || worker !== this.workerLifetime) return;
      const snapshot = result.instances.find((item) => item.instanceId === this.instanceId);
      if (!snapshot) return;
      this.instance = snapshot;
      return snapshot;
    } catch (error) {
      signal?.throwIfAborted();
      if (this.state === 'loaded') throw error;
    }
  }

  private runtimeView(snapshot?: InstanceSnapshot): NativeRuntimeStatus | undefined {
    const runtime = snapshot?.runtime;
    if (!runtime) return;
    const capabilities = (value: NonNullable<typeof runtime.capabilities>) => ({
      architecture_family: value.family,
      source: value.source,
      media_processor: value.mediaProcessor,
      features: {
        text: value.text,
        image_input: value.imageInput,
        video_input: value.videoInput,
        audio_input: value.audioInput,
        audio_output: value.audioOutput,
        full_duplex: value.fullDuplex,
        mtp: value.mtp,
        interleaved_vision: value.interleavedVision,
      },
    });
    return {
      model_type: runtime.modelType,
      max_context: Number(runtime.maxContext),
      max_requests: runtime.maxRequests,
      vocab_size: runtime.vocabSize,
      ...(runtime.capabilities ? { model_capabilities: capabilities(runtime.capabilities) } : {}),
      ...(runtime.decisionCapabilities
        ? { decision_capabilities: capabilities(runtime.decisionCapabilities) }
        : {}),
      vision_available: runtime.capabilities?.imageInput ?? false,
      video_available: runtime.capabilities?.videoInput ?? false,
      chat_template_capabilities: {
        thinking: { supported: runtime.thinking },
        reasoning_effort: { values: runtime.reasoningEffortValues },
      },
      mtp_available: runtime.mtpAvailable,
      duplex_available: runtime.duplex,
      probability: runtime.probability,
      instance_id: snapshot?.instanceId,
      ...runtime.metrics,
    };
  }

  async status(signal?: AbortSignal): Promise<ModelStatus> {
    const snapshot = await this.readRuntime(signal);
    const runtime = this.runtimeView(snapshot);
    const description = this.describe();
    return runtime && description.state === 'loaded' ? { ...description, runtime } : description;
  }

  async capabilities(signal?: AbortSignal): Promise<Record<string, unknown>> {
    const snapshot = await this.readRuntime(signal);
    return this.runtimeView(snapshot) ?? { loaded: false };
  }

  get cacheWorker(): Promise<void> | undefined {
    return this.instanceId ? this.workerLifetime?.promise : undefined;
  }

  async cache(
    action: 'clear' | 'trim' | 'budget' | 'refresh',
    params: Record<string, unknown> = {},
    owner?: symbol,
  ): Promise<Record<string, unknown>> {
    this.usable();
    if (!['clear', 'trim', 'budget', 'refresh'].includes(action))
      throw new ServerError(400, 'invalid_cache_action', 'Unknown cache action');
    if (!this.instanceId)
      throw new ServerError(409, 'model_unloaded', 'Load the model before managing its cache');
    if (action === 'budget' && this.models.effectiveSettings(this.id).prefixCache === false)
      throw new ServerError(
        409,
        'prefix_cache_disabled',
        'Enable prefix caching before changing its budget',
      );
    if (this.active.size && ['clear', 'trim'].includes(action))
      throw new ServerError(409, 'model_busy', 'Model has active requests');
    const operations = {
      clear: CacheOperation.CACHE_OPERATION_CLEAR,
      trim: CacheOperation.CACHE_OPERATION_TRIM,
      budget: CacheOperation.CACHE_OPERATION_SET_BUDGET,
      refresh: CacheOperation.CACHE_OPERATION_REFRESH,
    } as const;
    const numberParam = (key: string) => {
      const value = params[key];
      return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
        ? BigInt(value)
        : undefined;
    };
    const request = {
      instanceId: this.instanceId,
      operation: operations[action],
      budgetBytes: numberParam('target_bytes'),
      ramBudgetBytes: numberParam('ram_target_bytes'),
      diskBudgetBytes: numberParam('disk_target_bytes'),
    } as Parameters<typeof this.models.rpc.manageCache>[0];
    const run = () => this.models.rpc.manageCache(request);
    const result =
      action === 'budget' ? await this.models.policy.writeBudget(this, run, owner) : await run();
    if (action === 'clear') this.videoCache.clear();
    return {
      affected_bytes: Number(result.affectedBytes),
      remaining_bytes: Number(result.remainingBytes),
    };
  }

  async memoryBudget(params: Record<string, unknown>): Promise<Record<string, unknown>> {
    this.usable();
    if (!this.instanceId)
      throw new ServerError(
        409,
        'model_unloaded',
        'Load the model before changing its memory budget',
      );
    const value = (key: string) => {
      const amount = params[key];
      return typeof amount === 'number' && Number.isSafeInteger(amount) && amount >= 0
        ? BigInt(amount)
        : undefined;
    };
    return this.models.policy.writeBudget(this, async () => {
      const result = await this.models.rpc.updateMemoryBudget({
        instanceId: this.instanceId!,
        gpuBudgetBytes: value('target_bytes'),
        ramBudgetBytes: value('ram_target_bytes'),
        residentBudgetBytes: value('resident_budget_bytes'),
      });
      return {
        target_bytes: Number(result.gpuBudgetBytes),
        ram_target_bytes: Number(result.ramBudgetBytes),
        resident_budget_bytes: Number(result.residentBudgetBytes),
      };
    });
  }

  async forkContext(source: string, target: string): Promise<void> {
    if (this.instanceId)
      await this.models.rpc.manageSession({
        instanceId: this.instanceId,
        sessionId: target,
        operation: SessionOperation.SESSION_OPERATION_FORK,
        parentSessionId: source,
      });
  }

  private forgetVideos(id: string) {
    for (const key of this.videoCache.keys())
      if (key.slice(0, key.lastIndexOf(':')) === id) this.videoCache.delete(key);
  }

  async closeContext(id: string): Promise<void> {
    if (this.instanceId)
      await this.models.rpc.manageSession({
        instanceId: this.instanceId,
        sessionId: id,
        operation: SessionOperation.SESSION_OPERATION_CLOSE,
      });
    this.forgetVideos(id);
  }

  logs(): Array<{ time: string; message: string }> {
    return this.models.logs(this.id);
  }
  async analysis(signal?: AbortSignal): Promise<Record<string, unknown>> {
    const settings = this.models.effectiveSettings(this.id);
    const { record, companions } = await this.prepareCheckpoint(settings, signal);
    const inspection = await this.models.inspect(record, true, settings, signal, companions);
    signal?.throwIfAborted();
    this.assertCurrentCheckpoint(record);
    return analyzeInspection(inspection);
  }

  async loadPlan(options: LoadOptions = {}, signal?: AbortSignal) {
    this.assertStandalone();
    this.validateSettings(options);
    const saved = mergeLoadSettings(this.models.settings(this.id), options);
    const settings = this.models.effectiveSettings(this.id, saved);
    this.validateSettings(settings);
    return this.planSettings(settings, await this.prepareLoad(settings, signal), signal);
  }

  private async planInput(
    settings: LoadOptions,
    prepared: Awaited<ReturnType<Model['prepareLoad']>>,
    signal?: AbortSignal,
  ): Promise<ModelPlanInput> {
    const { record, companions, hardware } = prepared;
    this.assertCurrentCheckpoint(record);
    settings.maxConcurrentRequests ??= this.models.configuration().maxRequests;
    signal?.throwIfAborted();
    const [draft, paired] = await Promise.all([
      settings.draftModelId ? this.models.get(settings.draftModelId, signal) : undefined,
      settings.jevModelId ? this.models.get(settings.jevModelId, signal) : undefined,
    ]);
    for (const [kind, model] of [
      ['draft', draft],
      ['paired', paired],
    ] as const) {
      if (model && (!model.record.path || model.id === this.id || model.deleting))
        throw new ServerError(
          400,
          `invalid_${kind}_model`,
          `${kind} must be a different local model`,
        );
    }
    const plannedReservation = this.models.plannedReservation(
      this.id,
      settings.residentMemoryBytes,
    );
    settings = { ...settings, residentMemoryBytes: plannedReservation ?? undefined };
    const diskAvailableBytes = await this.models.diskAvailable(signal);
    return {
      modelPath: record.path!,
      companionPaths: companions.paths,
      ...(draft?.record.path ? { draftPath: draft.record.path } : {}),
      ...(paired?.record.path ? { pairedPath: paired.record.path } : {}),
      settings,
      ...(paired
        ? {
            pairedSettings: {
              ...this.models.effectiveSettings(paired.id),
              streamLayerWeights: true,
            },
          }
        : {}),
      hardware,
      diskAvailableBytes,
      cacheDirectory: this.models.options.cacheDirectory,
      prefixHotBytes: this.models.policy.prefixHotBytes,
    };
  }

  private async resolvePlan(
    settings: LoadOptions,
    prepared: Awaited<ReturnType<Model['prepareLoad']>>,
    signal?: AbortSignal,
  ) {
    const rpc = this.models.options.rpc;
    if (!rpc)
      throw new ServerError(
        503,
        'engine_unconfigured',
        'Configure a native host for model planning',
      );
    const input = await this.planInput(settings, prepared, signal);
    const plan = await rpc.planModel(input, signal);
    this.assertCurrentCheckpoint(prepared.record);
    return { plan, input };
  }

  // Configure replaces the saved settings. Planning must not merge the old row a second time.
  private async planSettings(
    settings: LoadOptions,
    prepared: Awaited<ReturnType<Model['prepareLoad']>>,
    signal?: AbortSignal,
  ) {
    return (await this.resolvePlan(settings, prepared, signal)).plan;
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
    const rpc = this.models.options.rpc;
    return new ModelCache(
      this.models.options.cacheDirectory,
      this.record.path,
      rpc ? (tokens, signal) => rpc.decodeTokens(this.record.path!, tokens, signal) : undefined,
    );
  }

  cacheEntries(query: CacheQuery = {}, signal?: AbortSignal) {
    return this.diskCache().entries(query, signal);
  }
  cacheText(namespace: string, id: string, offset?: number, limit?: number, signal?: AbortSignal) {
    return this.diskCache().text(namespace, id, offset, limit, signal);
  }
  async purgeCache(namespace?: string, releaseBytes = Infinity) {
    this.usable();
    if (this.active.size || this.loading || this.instanceId)
      throw new ServerError(409, 'model_busy', 'Unload the model before removing its disk cache');
    this.deleting = true;
    try {
      return await this.diskCache().purge(namespace, releaseBytes);
    } finally {
      this.deleting = false;
    }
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
    if (this.active.size || this.loading || this.instanceId)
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
    if (this.state === 'deleted' || this.active.size || !this.instanceId) return;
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

function melBytes(value: unknown): Uint8Array {
  if (!(value instanceof Uint8Array) || value.byteLength % Float32Array.BYTES_PER_ELEMENT !== 0)
    throw new ServerError(422, 'realtime_protocol', 'Expected float32 mel features');
  return value;
}

function numberField(value: unknown, field: string, required: false): number | undefined;
function numberField(value: unknown, field: string, required?: true): number;
function numberField(value: unknown, field: string, required = true): number | undefined {
  if (value === undefined && !required) return undefined;
  if (typeof value !== 'number' || !Number.isFinite(value))
    throw new ServerError(422, 'realtime_protocol', `${field} must be finite`);
  return value;
}

export class ModelRealtime {
  readonly finished: Promise<void>;
  private controller!: TransformStreamDefaultController<RealtimeClientEvent>;
  private readonly writer: WritableStreamDefaultWriter<RealtimeClientEvent>;
  private readonly stream: AsyncIterable<RealtimeServerEvent>;
  private signal: AbortSignal;
  private readonly adapter?: RealtimeAdapter;
  private readonly instanceId: string;
  private resolve!: () => void;
  private closed: Promise<void> | undefined;
  private abort: () => void;
  private processing = 0;
  private drained?: () => void;

  constructor(
    rpc: {
      realtime(
        events: AsyncIterable<RealtimeClientEvent>,
        signal?: AbortSignal,
      ): AsyncIterable<RealtimeServerEvent>;
    },
    signal: AbortSignal,
    adapter?: RealtimeAdapter,
    instanceId = '',
  ) {
    const { readable, writable } = new TransformStream<RealtimeClientEvent, RealtimeClientEvent>(
      {
        start: (controller) => {
          this.controller = controller;
        },
      },
      undefined,
      { highWaterMark: 1 },
    );
    this.writer = writable.getWriter();
    this.stream = rpc.realtime(readable, signal);
    this.signal = signal;
    this.adapter = adapter;
    this.instanceId = instanceId;
    this.finished = new Promise((resolve) => {
      this.resolve = resolve;
    });
    this.abort = () => {
      void this.close().catch(() => {});
    };
    signal.addEventListener('abort', this.abort, { once: true });
    if (signal.aborted) this.abort();
  }

  private async convert(
    direction: 'input' | 'output',
    data: Record<string, unknown>,
  ): Promise<Record<string, unknown>[]> {
    if (!this.adapter && direction === 'output') return [data];
    if (!this.adapter)
      throw new ServerError(501, 'unsupported_operation', 'Realtime audio is unavailable');
    this.processing++;
    try {
      return await this.adapter[direction](data);
    } finally {
      if (--this.processing === 0) this.drained?.();
    }
  }

  private inputEvent(frame: Record<string, unknown>): RealtimeClientEvent[] {
    if (frame.type === 'session.close') return [];
    if (frame.type === 'session.init') {
      const payload = frame.payload as Record<string, unknown>;
      const reference = payload.reference_audio_features;
      const config = (payload.config ?? {}) as Record<string, unknown>;
      const init: DuplexSessionInit = {
        instanceId: this.instanceId,
        systemPrefix: [],
        systemSuffix: [],
        referenceAudioMelF32: melBytes(reference),
        referenceAudioFrames: numberField(payload.reference_audio_frames, 'reference_audio_frames'),
        specialIds: [],
        forbiddenIds: [],
        ...(typeof config.decode_mode === 'string'
          ? { greedy: config.decode_mode === 'greedy' }
          : {}),
        ...(numberField(config.temperature, 'temperature', false) === undefined
          ? {}
          : { temperature: numberField(config.temperature, 'temperature') }),
        ...(numberField(config.top_k, 'top_k', false) === undefined
          ? {}
          : { topK: numberField(config.top_k, 'top_k') }),
        ...(numberField(config.top_p, 'top_p', false) === undefined
          ? {}
          : { topP: numberField(config.top_p, 'top_p') }),
        ...(numberField(config.listen_prob_scale, 'listen_prob_scale', false) === undefined
          ? {}
          : { listenProbabilityScale: numberField(config.listen_prob_scale, 'listen_prob_scale') }),
        ...(numberField(config.text_repetition_penalty, 'text_repetition_penalty', false) ===
        undefined
          ? {}
          : {
              repetitionPenalty: numberField(
                config.text_repetition_penalty,
                'text_repetition_penalty',
              ),
            }),
        ...(numberField(
          config.text_repetition_window_size,
          'text_repetition_window_size',
          false,
        ) === undefined
          ? {}
          : {
              repetitionWindow: numberField(
                config.text_repetition_window_size,
                'text_repetition_window_size',
              ),
            }),
        ...(numberField(config.tts_temperature, 'tts_temperature', false) === undefined
          ? {}
          : { ttsTemperature: numberField(config.tts_temperature, 'tts_temperature') }),
        ...(numberField(config.tts_repetition_penalty, 'tts_repetition_penalty', false) ===
        undefined
          ? {}
          : {
              ttsRepetitionPenalty: numberField(
                config.tts_repetition_penalty,
                'tts_repetition_penalty',
              ),
            }),
        systemPrompt: typeof payload.system_prompt === 'string' ? payload.system_prompt : undefined,
      };
      return [{ event: { $case: 'init', value: init } }];
    }
    if (frame.type !== 'input.append')
      throw new ServerError(422, 'realtime_protocol', 'Invalid realtime input');
    const input = (frame.input ?? {}) as Record<string, unknown>;
    const step: DuplexStepInput = {
      audioMelF32:
        input.audio_features === undefined ? new Uint8Array() : melBytes(input.audio_features),
      audioFrames: numberField(input.audio_frames, 'audio_frames', false) ?? 0,
      textTokens: [],
      maxNewSpeakTokens: numberField(input.max_new_speak_tokens, 'max_new_speak_tokens'),
      forceListen: input.force_listen === true,
      forceSpeak: input.force_speak === true,
      audioPrefixExtraFrames:
        numberField(input.audio_prefix_extra_frames, 'audio_prefix_extra_frames', false) ?? 0,
      audioSuffixExtraFrames:
        numberField(input.audio_suffix_extra_frames, 'audio_suffix_extra_frames', false) ?? 0,
      text: typeof input.text === 'string' ? input.text : undefined,
    };
    return [{ event: { $case: 'step', value: step } }];
  }

  private async outputEvents(event: RealtimeServerEvent): Promise<Record<string, unknown>[]> {
    const value = event.event;
    if (!value)
      throw new ServerError(502, 'runtime_protocol', 'Realtime event is missing its type');
    if (value.$case === 'error') throw detailError(value.value);
    if (value.$case === 'ready')
      return value.value ? this.convert('output', { type: 'session.created' }) : [];
    if (value.$case !== 'step') return [];
    const step = value.value;
    const result: Record<string, unknown>[] = [];
    if (step.textDelta)
      result.push(
        ...(await this.convert('output', {
          type: 'response.output.delta',
          kind: 'text',
          text: step.textDelta,
        })),
      );
    if (step.audioTokens.length || (step.turnEos && step.mode !== 'listen'))
      result.push(
        ...(await this.convert('output', {
          type: 'response.output.delta',
          kind: 'audio_tokens',
          audio_tokens: step.audioTokens.map((token) => Number(token)),
          end_of_turn: step.turnEos,
          force_flush: step.chunkEos,
        })),
      );
    if (step.mode === 'listen')
      result.push(
        ...(await this.convert('output', {
          type: 'response.output.delta',
          kind: 'listen',
        })),
      );
    result.push(
      ...(await this.convert('output', {
        type: 'response.step.done',
        end_of_turn: step.turnEos,
      })),
    );
    return result;
  }

  async send(data: Record<string, unknown>): Promise<void> {
    if (this.closed) throw new ServerError(409, 'realtime_closed', 'Realtime channel is closed');
    if (data.type === 'session.close') {
      await this.close();
      return;
    }
    const frames = await this.convert('input', data);
    for (const frame of frames)
      for (const event of this.inputEvent(frame)) await this.writer.write(event);
  }

  async *events(): AsyncGenerator<Record<string, unknown>> {
    try {
      if (this.closed) return;
      yield { type: 'session.queue_done' };
      for await (const event of this.stream) {
        if (this.closed) return;
        for (const frame of await this.outputEvents(event)) {
          if (this.closed) return;
          yield frame;
        }
      }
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
      // abort() and close() queue behind a write waiting for an absent reader.
      if (this.signal.aborted || this.writer.desiredSize === 0)
        this.controller.error(
          this.signal.reason ??
            new ServerError(409, 'realtime_closed', 'Realtime channel is closed'),
        );
      else if (this.writer.desiredSize !== null) await this.writer.close();
    } finally {
      try {
        // Leave the renderer alive until pending preparation and synthesis finish.
        if (this.processing)
          await new Promise<void>((resolve) => {
            this.drained = resolve;
          });
        await this.adapter?.close();
      } finally {
        this.signal.removeEventListener('abort', this.abort);
        this.resolve();
      }
    }
  }
}

function remoteObject(payload: string): Record<string, unknown> {
  let value: unknown;
  try {
    value = JSON.parse(payload);
  } catch {
    throw new ServerError(502, 'remote_protocol', 'Invalid JSON from remote model');
  }
  if (!value || typeof value !== 'object' || Array.isArray(value))
    throw new ServerError(502, 'remote_protocol', 'Expected an object from remote model');
  return value as Record<string, unknown>;
}

function generationEvent(raw: Record<string, unknown>): GenerationEvent {
  if (typeof raw.event !== 'string' || !['delta', 'complete', 'usage'].includes(raw.event))
    throw new ServerError(502, 'generation_protocol', 'Unknown generation event');
  if (
    raw.event === 'delta' &&
    (!raw.delta || typeof raw.delta !== 'object' || Array.isArray(raw.delta))
  )
    throw new ServerError(502, 'generation_protocol', 'Delta event requires a delta object');
  if (raw.event !== 'delta' && raw.delta !== undefined)
    throw new ServerError(502, 'generation_protocol', 'Only delta events may carry output');
  if (raw.event === 'delta') {
    const delta = raw.delta as Record<string, unknown>;
    for (const key of ['content', 'reasoning_content'])
      if (delta[key] !== undefined && typeof delta[key] !== 'string')
        throw new ServerError(502, 'generation_protocol', `${key} must be a string`);
    if (delta.tool_calls !== undefined) {
      if (!Array.isArray(delta.tool_calls))
        throw new ServerError(502, 'generation_protocol', 'Tool call deltas must be an array');
      for (const call of delta.tool_calls as unknown[]) {
        if (
          !isRecord(call) ||
          typeof call.index !== 'number' ||
          !Number.isSafeInteger(call.index) ||
          call.index < 0 ||
          call.index > 1024
        )
          throw new ServerError(502, 'generation_protocol', 'Tool call index is invalid');
        if (call.type !== undefined && call.type !== 'function')
          throw new ServerError(502, 'generation_protocol', 'Unsupported tool call type');
        if (call.id !== undefined && typeof call.id !== 'string')
          throw new ServerError(502, 'generation_protocol', 'Tool call ID must be a string');
        if (call.function !== undefined && !isRecord(call.function))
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
  if (
    raw.event === 'complete' &&
    (typeof raw.finish_reason !== 'string' ||
      !['stop', 'length', 'tool_calls', 'cancelled'].includes(raw.finish_reason))
  )
    throw new ServerError(502, 'generation_protocol', 'Unknown or missing completion reason');
  const usage = raw.event !== 'delta' ? (raw.usage as Usage | undefined) : undefined;
  if (raw.event === 'usage' || usage != null) {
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
    if (usage?.prompt_tokens_details != null) {
      const details = usage.prompt_tokens_details as Record<string, unknown>;
      const cached = details.cached_tokens;
      if (cached !== undefined) {
        if (typeof cached === 'number' && Number.isSafeInteger(cached) && cached >= 0)
          details.cached_tokens = Math.min(cached, usage.prompt_tokens);
        else delete details.cached_tokens;
      }
    }
  }
  if (
    raw.metrics !== undefined &&
    (!raw.metrics || typeof raw.metrics !== 'object' || Array.isArray(raw.metrics))
  )
    throw new ServerError(502, 'generation_protocol', 'Metrics must be an object');
  const metrics =
    raw.event === 'complete' ? (raw.metrics as Record<string, unknown> | undefined) : undefined;
  if (metrics) {
    for (const key of [
      'first_step_tokens',
      'prefill_tokens',
      'cached_tokens',
      'ttft_ms',
      'prefill_ms',
      'decode_ms',
    ]) {
      const n = metrics[key];
      if (
        n !== undefined &&
        (typeof n !== 'number' ||
          n < 0 ||
          !Number.isFinite(n) ||
          (key.endsWith('_tokens') && !Number.isSafeInteger(n)))
      )
        delete metrics[key];
    }
  }
  return {
    event: raw.event as GenerationEvent['event'],
    ...(raw.delta ? { delta: raw.delta } : {}),
    ...(typeof raw.finish_reason === 'string' && raw.finish_reason
      ? { finish_reason: raw.finish_reason }
      : {}),
    ...(usage ? { usage } : {}),
    ...(metrics ? { metrics } : {}),
    ...(typeof raw.request_id === 'string' ? { request_id: raw.request_id } : {}),
    ...(typeof raw.model === 'string' ? { model: raw.model } : {}),
    ...(typeof raw.created === 'number' ? { created: raw.created } : {}),
  };
}
