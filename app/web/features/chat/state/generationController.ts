
import { sessionsApi } from '../../../shared/api/resources/sessions';
import { ApiError } from '../../../shared/api/client';
import { streamGeneration } from '../../../shared/api/generations';
import type { Message, GenerationRecord, Session, GenerationRequest } from '@shared/types/api';
import type { GenerationFrame } from '../../../shared/api/generationProtocol';

export type GenerationPhase =
  | 'idle'
  | 'submitting'
  | 'streaming'
  | 'stopping'
  | 'syncing'
  | 'completed'
  | 'failed'
  | 'cancelled';

export interface LiveOutput {
  reasoning: string;
  text: string;
  tools: string[];
}

export interface GenerationSnapshot {
  phase: GenerationPhase;
  sessionId: string | null;
  live: LiveOutput | null;
  error: string | null;

  recoveryNeeded: boolean;
}

export interface ConversationSnapshot {
  session: Session;
  messages: Message[];
  generations: GenerationRecord[];
}

interface GenerationServices {
  stream: (
    sessionId: string,
    request: GenerationRequest,
    onFrame: (frame: GenerationFrame) => void,
    signal: AbortSignal,
    onAccepted?: () => void,
  ) => Promise<void>;
  cancel: (sessionId: string, requestId: string, signal: AbortSignal) => Promise<unknown>;
  synchronize: (sessionId: string, signal: AbortSignal) => Promise<ConversationSnapshot>;
}

export interface GenerationCallbacks {

  onSynchronized: (snapshot: ConversationSnapshot) => void;

  onSessionChanged: (session: Session) => void;
}

interface GenerationRun {
  id: string;
  sessionId: string;
  accepted: boolean;
  onAccepted?: () => void;
  controller: AbortController;
  synchronization: AbortController | null;
  cancellation: AbortController | null;
  cancelPromise: Promise<void> | null;
  cancelled: boolean;
  completed: boolean;
  error: string | null;
  output: LiveOutput;
}

const services: GenerationServices = {
  stream: streamGeneration,
  cancel: (sessionId, requestId, signal) => sessionsApi.cancelGeneration(sessionId, requestId, signal),
  synchronize: async (sessionId, signal) => {
    const [session, messages, generations] = await Promise.all([
      sessionsApi.getSession(sessionId, signal),
      sessionsApi.listMessages(sessionId, signal),
      sessionsApi.listGenerations(sessionId, signal),
    ]);
    return { session, messages, generations };
  },
};

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}


export function isGenerationBusy(phase: GenerationPhase): boolean {
  return (
    phase === 'submitting' || phase === 'streaming' || phase === 'stopping' || phase === 'syncing'
  );
}


export class GenerationController {
  private snapshot: GenerationSnapshot = {
    phase: 'idle',
    sessionId: null,
    live: null,
    error: null,
    recoveryNeeded: false,
  };
  private listeners = new Set<() => void>();
  private active: GenerationRun | null = null;
  private flushTimer: ReturnType<typeof setTimeout> | null = null;

  private callbacks: GenerationCallbacks;
  private dependencies: GenerationServices;

  constructor(
    callbacks: GenerationCallbacks,
    dependencies: GenerationServices = services,
  ) {
    this.callbacks = callbacks;
    this.dependencies = dependencies;
  }


  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };


  getSnapshot = (): GenerationSnapshot => this.snapshot;


  getPhase = (): GenerationPhase => this.snapshot.phase;

  private publish(update: Partial<GenerationSnapshot>): void {
    this.snapshot = { ...this.snapshot, ...update };
    this.listeners.forEach((listener) => listener());
  }

  private flush(run: GenerationRun): void {
    if (this.flushTimer !== null) clearTimeout(this.flushTimer);
    this.flushTimer = null;
    if (this.active !== run) return;
    this.publish({ live: { ...run.output, tools: [...run.output.tools] } });
  }

  private receive(run: GenerationRun, frame: GenerationFrame): void {
    if (this.active !== run || run.controller.signal.aborted) return;
    if (frame.type === 'accepted') {
      this.callbacks.onSessionChanged(frame.session);
      return;
    }
    if (frame.type === 'complete') {
      run.completed = frame.request.state === 'completed';
      run.cancelled = frame.request.state === 'cancelled';
      if (frame.request.error) run.error = frame.request.error;
      this.callbacks.onSessionChanged(frame.session);
      return;
    }
    if (frame.type !== 'delta') return;
    run.output.text += frame.delta.content ?? '';
    run.output.reasoning += frame.delta.reasoning_content ?? '';
    for (const call of frame.delta.tool_calls ?? []) {
      run.output.tools[call.index] = (run.output.tools[call.index] ?? '') + (call.function?.arguments ?? '');
    }
    if (this.snapshot.phase === 'submitting') this.publish({ phase: 'streaming' });
    if (this.flushTimer === null) this.flushTimer = setTimeout(() => this.flush(run), 32);
  }

  private accept(run: GenerationRun): void {
    if (this.active !== run || run.accepted) return;
    run.accepted = true;
    run.onAccepted?.();
  }


  async start(sessionId: string, request: GenerationRequest, onAccepted?: () => void): Promise<void> {
    if (isGenerationBusy(this.snapshot.phase) || this.snapshot.recoveryNeeded) {
      throw new Error('Wait for the current response to synchronize before sending again');
    }
    const run: GenerationRun = {
      id: request.requestId,
      sessionId,
      accepted: false,
      onAccepted,
      controller: new AbortController(),
      synchronization: null,
      cancellation: null,
      cancelPromise: null,
      cancelled: false,
      completed: false,
      error: null,
      output: { text: '', reasoning: '', tools: [] },
    };
    this.active = run;
    this.publish({
      phase: 'submitting',
      sessionId,
      live: { ...run.output, tools: [] },
      error: null,
      recoveryNeeded: false,
    });
    try {
      await this.dependencies.stream(
        sessionId,
        request,
        (frame) => this.receive(run, frame),
        run.controller.signal,
        () => this.accept(run),
      );
    } catch (error) {
      if (!run.cancelled) run.error = describeError(error);
    } finally {
      if (this.active === run) {
        this.flush(run);
        if (run.cancelPromise) await run.cancelPromise;
        if (this.active === run) await this.synchronize(run);
      }
    }
  }


  stop = async (): Promise<void> => {
    const run = this.active;
    if (
      !run ||
      run.cancelPromise ||
      (this.snapshot.phase !== 'submitting' && this.snapshot.phase !== 'streaming')
    )
      return;
    run.cancelled = true;
    this.publish({ phase: 'stopping' });
    run.cancelPromise = (async () => {
      const controller = new AbortController();
      run.cancellation = controller;
      const timer = setTimeout(
        () => controller.abort(new DOMException('Cancellation timed out', 'TimeoutError')),
        5000,
      );
      try {
        await this.dependencies.cancel(run.sessionId, run.id, controller.signal);
      } catch (error) {
        if (!(error instanceof ApiError && error.status === 409)) run.error = describeError(error);
      } finally {
        clearTimeout(timer);
        run.cancellation = null;
        run.controller.abort();
      }
    })();
    await run.cancelPromise;
  };

  private async synchronize(run: GenerationRun): Promise<void> {
    if (this.active !== run) return;
    this.publish({ phase: 'syncing' });
    const controller = new AbortController();
    run.synchronization = controller;
    const timer = setTimeout(
      () => controller.abort(new DOMException('History synchronization timed out', 'TimeoutError')),
      10000,
    );
    try {
      const persisted = await this.dependencies.synchronize(run.sessionId, controller.signal);
      if (this.active !== run) return;
      const response = persisted.generations.find((item) => item.requestId === run.id);
      if (run.completed && !response)
        throw new Error('The completed response is not yet available in history');
      if (response?.state === 'running') {
        throw new Error(
          'The server is still processing this response. Synchronize again before sending.',
        );
      }
      const storedOutput = Boolean(
        response?.outputMessageIds.length &&
        response.outputMessageIds.every((id) => persisted.messages.some((item) => item.id === id)),
      );
      if (response?.state === 'completed' && !storedOutput)
        throw new Error('The completed response is not yet available in history');
      if ((response?.state === 'failed' || response?.state === 'interrupted') && !run.error)
        run.error = response.error ?? 'The server could not complete this generation';
      if (response) this.accept(run);
      this.callbacks.onSynchronized(persisted);
      const hasPartial = Boolean(
        run.output.text || run.output.reasoning || run.output.tools.length,
      );
      this.publish({
        phase:
          storedOutput && response?.state === 'completed'
            ? 'completed'
            : response?.state === 'cancelled' || run.cancelled
              ? 'cancelled'
              : run.error
                ? 'failed'
                : 'completed',
        live: storedOutput || !hasPartial ? null : this.snapshot.live,
        error: response?.state === 'completed' ? null : run.error,
        recoveryNeeded: false,
      });
    } catch (error) {
      if (this.active === run)
        this.publish({ phase: 'failed', error: describeError(error), recoveryNeeded: true });
    } finally {
      clearTimeout(timer);
      if (run.synchronization === controller) run.synchronization = null;
      controller.abort();
    }
  }


  retrySynchronization = async (): Promise<void> => {
    if (this.active && this.snapshot.recoveryNeeded && !isGenerationBusy(this.snapshot.phase)) {
      await this.synchronize(this.active);
    }
  };


  reset = (): void => {
    const previous = this.active;
    this.active = null;
    previous?.controller.abort();
    previous?.synchronization?.abort();
    previous?.cancellation?.abort();
    if (this.flushTimer !== null) clearTimeout(this.flushTimer);
    this.flushTimer = null;
    this.publish({
      phase: 'idle',
      sessionId: null,
      live: null,
      error: null,
      recoveryNeeded: false,
    });
  };
}
