import type { ModelsOptions } from '../../../shared/inference/models/models.ts';
import type { LoadPlan, ModelPlanInput } from '../../../shared/contracts/api/native.ts';
import { HostRpcClient } from '../../../shared/inference/rpc/client.ts';
import { ServerError } from '../../../shared/inference/errors.ts';
import type {
  DecideRequest,
  DecideResponse,
  GenerateEvent,
  GenerateRequest,
  RealtimeClientEvent,
  RealtimeServerEvent,
  ScoreResponse,
  CountTokensResponse,
  ToolCallDelta,
} from '../../../shared/contracts/generated/inference.ts';
import type {
  InstanceSnapshot,
  ListInstancesResponse,
  LoadEvent,
  LoadSpec,
  UnloadInstanceResponse,
} from '../../../shared/contracts/generated/spec.ts';
import type {
  ManageCacheRequest,
  ManageCacheResponse,
  ManageSessionRequest,
  ManageSessionResponse,
  MemoryBudgetResponse,
  UpdateMemoryBudgetRequest,
} from '../../../shared/contracts/generated/common.ts';

export function fixturePlan(input: ModelPlanInput): Promise<LoadPlan> {
  const context = input.settings.contextSize ?? input.settings.maxContextSize ?? 4096;
  return Promise.resolve({
    contextSize: context,
    maxContext: context,
    precision: input.settings.kvQuantizationBits || 16,
    weightsBytes: null,
    expertRamBytes: null,
    expertSsdBytes: null,
    kvBytes: null,
    gpuBudgetBytes: null,
    ramRequiredBytes: null,
    ramWorkingSetBytes: null,
    ramBudgetBytes: null,
    ssdCapacityBytes: null,
    ssdRequiredBytes: null,
    ssdAvailableBytes: input.diskAvailableBytes,
    cacheMode: 'legacy',
    residentBytes: null,
    availableBytes: null,
    usable: true,
    components: [],
    settings: input.settings,
    ...(input.pairedSettings ? { pairedSettings: input.pairedSettings } : {}),
  });
}
export function fixtureReads(modelType = 'fixture'): NonNullable<ModelsOptions['rpc']> {
  return {
    getHardware: () => Promise.resolve({ backend: 'metal', pluginAbi: 1, cudaRuntimeMajor: 0 }),
    inspectModel: () =>
      Promise.resolve({
        config: { model_type: modelType },
        tensors: { weight: { shape: [2, 2], nbytes: 4 } },
      }),
    decodeTokens: () => Promise.reject(new Error('Unexpected fixture token decoding')),
    planModel: fixturePlan,
  };
}

export function fixtureHardware() {
  return {
    backend: 'cuda' as const,
    cpuName: 'fixture cpu',
    cpuCores: 8,
    memoryArchitecture: 'unknown' as const,
    host: { totalBytes: 16 * 2 ** 30, availableBytes: 8 * 2 ** 30 },
    devices: [
      {
        id: '0',
        name: 'fixture gpu',
        totalBytes: 8 * 2 ** 30,
        availableBytes: 8 * 2 ** 30,
        unified: false,
      },
    ],
  };
}

function requestText(request: GenerateRequest): string {
  const input = request.input;
  if (!input) return '';
  if (input.$case === 'rawPrompt') return input.value;
  if (input.$case !== 'chat') return '';
  return input.value.messages.at(-1)?.content ?? '';
}

function delta(
  contentDelta = '',
  toolCallDeltas: ToolCallDelta[] = [],
  reasoningDelta = '',
): GenerateEvent {
  return {
    event: {
      $case: 'delta',
      value: { contentDelta, reasoningDelta, toolCallDeltas },
    },
  };
}

function completed(finishReason: string, completionTokens: number): GenerateEvent {
  return {
    event: {
      $case: 'completed',
      value: {
        finishReason,
        metrics: {
          promptTokens: 2,
          cachedTokens: 1,
          completionTokens,
          prefillMs: 1,
          decodeMs: 1,
          tokensPerSecond: completionTokens,
          mtpAcceptedTokens: 0,
          mtpProposedTokens: 0,
        },
      },
    },
  };
}

function textCall(index: number, id: string | undefined, name: string | undefined, args: string) {
  return {
    index,
    ...(id === undefined ? {} : { id }),
    ...(name === undefined ? {} : { name }),
    argumentsDelta: args,
  };
}

function waitForAbort(signal?: AbortSignal): Promise<never> {
  if (!signal) throw new Error('A parked generation requires a cancellation signal');
  signal.throwIfAborted();
  return new Promise((_, reject) => {
    signal.addEventListener(
      'abort',
      () =>
        reject(
          signal.reason instanceof Error ? signal.reason : new Error('Fixture request aborted'),
        ),
      { once: true },
    );
  });
}

export class FixtureRpc extends HostRpcClient {
  modelType = 'qwen3_5';
  private readonly instances = new Map<string, InstanceSnapshot>();
  private onFailure?: (message: string) => void;
  private active = 0;
  private queued = 0;
  private readonly waiters: (() => void)[] = [];
  readonly loadRequests: LoadSpec[] = [];
  readonly reloadRequests: { instanceId: string; replacement?: LoadSpec }[] = [];
  readonly unloadRequests: { instanceId: string }[] = [];

  setFailureHandler(handler: (message: string) => void) {
    this.onFailure = handler;
  }

  override async *loadInstance(request: LoadSpec, signal?: AbortSignal): AsyncIterable<LoadEvent> {
    yield* this.load(request.instanceId ?? `fixture-${this.instances.size + 1}`, request, signal);
  }

  override async *reloadInstance(
    request: { instanceId?: string; replacement?: LoadSpec },
    signal?: AbortSignal,
  ): AsyncIterable<LoadEvent> {
    this.reloadRequests.push({
      instanceId: request.instanceId ?? '',
      replacement: request.replacement,
    });
    yield* this.load(request.instanceId ?? '', request.replacement ?? { labels: {} }, signal);
  }

  private async *load(instanceId: string, request: LoadSpec, signal?: AbortSignal) {
    await Promise.resolve();
    signal?.throwIfAborted();
    this.loadRequests.push(request);
    const snapshot = this.snapshot(instanceId, request);
    this.instances.set(instanceId, snapshot);
    if (request.pairedDecision) {
      yield {
        event: { $case: 'progress', value: { completed: 1, total: 2, stage: '', message: '' } },
      } as LoadEvent;
      await new Promise<void>((resolve) => setTimeout(resolve, 10));
    } else
      yield {
        event: { $case: 'progress', value: { completed: 1, total: 1, stage: '', message: '' } },
      } as LoadEvent;
    yield {
      event: {
        $case: 'log',
        value: { level: 'info', message: 'worker message', emittedAtUnixMs: BigInt(Date.now()) },
      },
    } satisfies LoadEvent;
    yield { event: { $case: 'ready', value: snapshot } } as LoadEvent;
  }

  private snapshot(instanceId: string, request: LoadSpec): InstanceSnapshot {
    return {
      instanceId,
      state: 'loaded',
      modelPath: request.source?.modelPath ?? '',
      loadedAtUnixMs: BigInt(Date.now()),
      reservedVramBytes: 0n,
      reservedRamBytes: 0n,
      effectiveLoadSpec: { requested: request, effective: request, adjustments: [] },
      runtime: {
        modelType: this.modelType,
        maxContext: BigInt(request.context?.maxTokens ?? 4096),
        maxRequests: request.batching?.maxConcurrentRequests ?? 4,
        vocabSize: 32_000,
        capabilities: {
          family: 'fixture',
          text: true,
          imageInput: false,
          videoInput: false,
          audioInput: false,
          audioOutput: false,
          fullDuplex: true,
          mtp: false,
          source: 'fixture',
          interleavedVision: false,
          mediaProcessor: '',
        },
        decisionCapabilities: {
          family: 'fixture',
          text: true,
          imageInput: false,
          videoInput: false,
          audioInput: false,
          audioOutput: false,
          fullDuplex: true,
          mtp: false,
          source: 'fixture',
          interleavedVision: false,
          mediaProcessor: '',
        },
        thinkingLevels: ['none', 'on'],
        defaultThinkingLevel: 'on',
        mtpAvailable: false,
        duplex: true,
        probability: true,
        metrics: {
          active: this.active,
          queued: this.queued,
          limit: request.batching?.maxConcurrentRequests ?? 4,
        },
      },
    };
  }

  override unloadInstance(
    request: { instanceId: string },
    signal?: AbortSignal,
  ): Promise<UnloadInstanceResponse> {
    signal?.throwIfAborted();
    this.unloadRequests.push(request);
    const instance = this.instances.get(request.instanceId);
    this.instances.delete(request.instanceId);
    return Promise.resolve({ instance });
  }

  override listInstances(
    _request: { pageToken?: string; pageSize?: number } = {},
    signal?: AbortSignal,
  ): Promise<ListInstancesResponse> {
    signal?.throwIfAborted();
    return Promise.resolve({ instances: [...this.instances.values()], nextPageToken: '' });
  }

  override async *generate(
    request: GenerateRequest,
    signal?: AbortSignal,
  ): AsyncIterable<GenerateEvent> {
    const snapshot = this.instances.get(request.instanceId);
    const limit = snapshot?.runtime?.maxRequests ?? 4;
    if (this.active >= limit) {
      ++this.queued;
      this.updateMetrics();
      await new Promise<void>((resolve, reject) => {
        const abort = () => {
          const index = this.waiters.indexOf(resume);
          if (index >= 0) this.waiters.splice(index, 1);
          --this.queued;
          this.updateMetrics();
          reject(
            signal?.reason instanceof Error ? signal.reason : new Error('Fixture request aborted'),
          );
        };
        const resume = () => {
          signal?.removeEventListener('abort', abort);
          resolve();
        };
        signal?.addEventListener('abort', abort, { once: true });
        this.waiters.push(resume);
        if (signal?.aborted) abort();
      });
      --this.queued;
    }
    ++this.active;
    this.updateMetrics();
    try {
      yield* this.generateEvents(request, signal);
    } finally {
      --this.active;
      this.waiters.shift()?.();
      this.updateMetrics();
    }
  }

  private updateMetrics() {
    for (const snapshot of this.instances.values())
      if (snapshot.runtime)
        snapshot.runtime.metrics = {
          ...snapshot.runtime.metrics,
          active: this.active,
          queued: this.queued,
        };
  }

  private async *generateEvents(
    request: GenerateRequest,
    signal?: AbortSignal,
  ): AsyncIterable<GenerateEvent> {
    const text = requestText(request);
    const parallel =
      request.input?.$case === 'chat' && request.input.value.parallelToolCalls !== false;
    if (text.includes('fixture:exit-worker') || text === 'crash') {
      const error = new ServerError(503, 'runtime_closed', 'Fixture worker exited');
      this.instances.delete(request.instanceId);
      this.onFailure?.('Fixture worker exited');
      throw error;
    }
    if (text.includes('late-marker')) {
      yield delta(text);
      yield completed('stop', 1);
      yield delta('late');
      return;
    }
    if (text.includes('no_complete')) {
      yield delta(text);
      return;
    }
    if (text.includes('fixture:canceled')) {
      yield delta('cancelled');
      yield completed('cancelled', 1);
      return;
    }
    if (text.includes('fixture:truncated-tool')) {
      yield delta('', [textCall(0, 'truncated', 'read', '{"part":1}')], 'Thinking');
      yield completed('length', 1);
      return;
    }
    if (text.includes('fixture:split-tool')) {
      yield delta('', [textCall(0, 'split', 'read', '{"part')]);
      yield delta('', [textCall(0, undefined, undefined, '":1}')]);
      yield completed('tool_calls', 2);
      return;
    }
    if (text.includes('fixture:tool-stream-error')) {
      yield delta('', [textCall(0, 'error', 'read', '{"part')]);
      throw new ServerError(400, 'invalid_request_error', 'fixture tool stream error');
    }
    if (text.includes('fixture:stream-error')) {
      yield delta('before-error');
      throw new ServerError(400, 'invalid_request_error', 'fixture stream error');
    }
    if (text.includes('fixture:changed-id')) {
      yield delta('', [textCall(0, 'first', 'read', '{"part":1}')]);
      yield delta('', [textCall(0, 'second', 'read', '{"part":1}')]);
      yield completed('tool_calls', 2);
      return;
    }
    if (text.includes('fixture:duplicate-id')) {
      yield delta('', [
        textCall(0, 'same', 'read', '{"part":1}'),
        textCall(1, 'same', 'read', '{"part":2}'),
      ]);
      yield completed('tool_calls', 2);
      return;
    }
    if (text.includes('fixture:invalid-tool-args')) {
      yield delta('', [textCall(0, 'invalid', 'read', '{')]);
      yield completed('tool_calls', 1);
      return;
    }
    if (text.includes('fixture:missing-tool-id')) {
      yield delta('', [textCall(0, undefined, 'read', '{}')]);
      yield completed('tool_calls', 1);
      return;
    }
    if (text.includes('fixture:missing-tool')) {
      yield delta('', [textCall(0, 'missing', undefined, '{}')]);
      yield completed('tool_calls', 1);
      return;
    }
    if (text.includes('fixture:invalid-tool-type')) {
      yield delta('', [textCall(0, 'invalid-type', 'read', '[]')]);
      yield completed('tool_calls', 1);
      return;
    }
    if (text.includes('fixture:failed-finish')) {
      yield completed('tool_calls', 0);
      return;
    }
    if (text.includes('fixture:parallel-tools') || text.includes('fixture:park-tools')) {
      const calls = [
        textCall(0, 'read-1', 'read', '{"part":1}'),
        textCall(1, 'read-2', 'read', '{"part":2}'),
      ];
      yield delta('', calls);
      if (text.includes('fixture:park-tools')) return waitForAbort(signal);
      yield completed('tool_calls', 3);
      return;
    }
    if (text === 'tool' || text.includes('fixture:tools')) {
      yield delta('', [textCall(0, 'weather', 'weather', '{"city":"Shanghai"}')]);
      yield completed('tool_calls', 3);
      return;
    }
    if (text.includes('fixture:exact-id')) {
      yield delta('', [
        textCall(0, 'exact', 'lookup', '{"ids":[9007199254740993,-10000000000000001]}'),
      ]);
      yield completed('tool_calls', 3);
      return;
    }
    if (text.includes('fixture:parallel-policy')) {
      yield delta(String(parallel));
      yield completed('stop', 1);
      return;
    }
    if (text === 'slow' || text === 'hold' || text === 'flood' || text === 'wait') {
      yield delta(text === 'flood' ? 'x' : text);
      return waitForAbort(signal);
    }
    yield delta(text);
    yield completed('stop', 3);
  }

  override decide(request: DecideRequest, signal?: AbortSignal): Promise<DecideResponse> {
    signal?.throwIfAborted();
    if (request.reads.some((read) => read.state === 'hang'))
      return new Promise<DecideResponse>((resolve, reject) => {
        const abort = () => {
          signal?.removeEventListener('abort', abort);
          reject(
            signal?.reason instanceof Error ? signal.reason : new Error('Fixture request aborted'),
          );
        };
        signal?.addEventListener('abort', abort, { once: true });
        if (signal?.aborted) abort();
        void resolve;
      });
    return Promise.resolve({
      results: request.reads.map((read) => ({
        probabilities: read.labels.map((_, index) => (index === 0 ? 1 : 0)),
        promptTokens: 1n,
        cachedTokens: 0n,
        prefillMs: 1,
        confidence: 1,
      })),
    });
  }

  override countTokens(
    _request: {
      instanceId: string;
      input?: { $case: 'chat'; value: unknown } | { $case: 'rawPrompt'; value: string };
    },
    signal?: AbortSignal,
  ): Promise<CountTokensResponse> {
    signal?.throwIfAborted();
    return Promise.resolve({ tokenCount: 1, contextSize: 4096n });
  }

  override score(
    _request: { instanceId: string; prompt: string; continuations: string[]; nextToken?: boolean },
    signal?: AbortSignal,
  ): Promise<ScoreResponse> {
    signal?.throwIfAborted();
    return Promise.resolve({ scores: [], promptTokens: 1n });
  }

  override updateMemoryBudget(
    request: UpdateMemoryBudgetRequest,
    signal?: AbortSignal,
  ): Promise<MemoryBudgetResponse> {
    signal?.throwIfAborted();
    return Promise.resolve({
      instanceId: request.instanceId,
      gpuBudgetBytes: request.gpuBudgetBytes ?? 0n,
      ramBudgetBytes: request.ramBudgetBytes ?? 0n,
      residentBudgetBytes: request.residentBudgetBytes ?? 0n,
    });
  }

  override manageCache(
    request: ManageCacheRequest,
    signal?: AbortSignal,
  ): Promise<ManageCacheResponse> {
    signal?.throwIfAborted();
    return Promise.resolve({
      instanceId: request.instanceId,
      affectedBytes: 0n,
      remainingBytes: 0n,
    });
  }

  override manageSession(
    request: ManageSessionRequest,
    signal?: AbortSignal,
  ): Promise<ManageSessionResponse> {
    signal?.throwIfAborted();
    return Promise.resolve({
      instanceId: request.instanceId,
      sessionId: request.sessionId,
      state: 'active',
    });
  }

  override async *realtime(
    events: AsyncIterable<RealtimeClientEvent>,
    signal?: AbortSignal,
  ): AsyncIterable<RealtimeServerEvent> {
    signal?.throwIfAborted();
    yield { event: { $case: 'ready', value: true } };
    for await (const event of events) {
      signal?.throwIfAborted();
      if (event.event?.$case === 'step')
        yield {
          event: {
            $case: 'step',
            value: {
              mode: 'listen',
              textDelta: 'heard',
              audioTokens: [],
              chunkEos: true,
              turnEos: true,
            },
          },
        };
    }
  }

  override async close(): Promise<void> {}
}
