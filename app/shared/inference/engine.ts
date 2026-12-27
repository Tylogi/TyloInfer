import { isRecord } from '../../contracts/api/protocol.ts';
import type { NativeHost, HostFrame } from './native-host.ts';
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { guardObserver, ServerError } from './errors.ts';
import { readFrames } from './frames.ts';
import { waitWithSignal } from './wait.ts';
import { watchLoadProgress, type LoadProgress } from './load-progress.ts';

type JsonObject = Record<string, unknown>;
type Frame = Partial<LoadProgress> & {
  bytes?: number;
  type: string;
  id?: string;
  data?: unknown;
  error?: JsonObject;
};

import type { EngineLogEntry } from '../../contracts/api/native.ts';
export type { EngineLogEntry } from '../../contracts/api/native.ts';
export interface EngineOptions {
  command: string;
  managed?: {
    host: NativeHost;
    model: string;
    maxModels: number;
    budget: number | null;
    bytes: number | null;
    estimate?: number;
    devices?: string[];
  };
  args?: string[];
  environment?: NodeJS.ProcessEnv;
  startupTimeoutMs?: number;
  controlTimeoutMs?: number;
  cancelTimeoutMs?: number;
  maxFrameBytes?: number;
  maxPendingEvents?: number;
  onProgress?: (completed: number, total: number, phase?: LoadProgress['phase']) => void;
  onLog?: (entry: EngineLogEntry) => void;
}

class Reply {
  readonly id = randomUUID();
  readonly finished: Promise<void>;
  terminal = false;
  registration?: ReturnType<typeof Promise.withResolvers<void>>;
  release?: ReturnType<typeof Promise.withResolvers<void>>;
  released = false;
  private queue: Array<Frame | Error> = [];
  private bytes = 0;
  private wake: (() => void) | undefined;
  private finish!: () => void;

  onOverflow?: (error: ServerError) => void;

  constructor() {
    this.finished = new Promise((resolve) => {
      this.finish = resolve;
    });
  }

  push(value: Frame, limit: number): boolean {
    if (this.queue[0] instanceof Error) return true;
    if (this.queue.length >= limit || this.bytes + (value.bytes ?? 0) > 64 * 1024 * 1024)
      return false;
    this.bytes += value.bytes ?? 0;
    this.queue.push(value);
    this.wake?.();
    this.wake = undefined;
    return true;
  }

  fail(error: Error): void {
    // Worker exit and late frames must not replace a pending cancellation.
    if (this.queue[0] instanceof Error) return;
    this.bytes = 0;
    this.queue = [error];
    this.wake?.();
    this.wake = undefined;
  }

  markReleased(): void {
    this.released = true;
    this.registration?.resolve();
    this.release?.resolve();
  }

  end(): void {
    this.terminal = true;
    this.finish();
  }

  async next(): Promise<Frame> {
    while (!this.queue.length)
      await new Promise<void>((resolve) => {
        this.wake = resolve;
      });
    const value = this.queue.shift()!;
    if (value instanceof Error) throw value;
    this.bytes -= value.bytes ?? 0;
    return value;
  }
}

export class Engine {
  readonly options: EngineOptions;
  readonly logs: EngineLogEntry[] = [];
  private instance?: { id: string; pid: number };
  private exitedResolve?: () => void;
  private process: ChildProcessWithoutNullStreams | undefined;
  private pending = new Map<string, Reply>();
  private cancellations = new Map<string, Promise<void>>();
  private startPromise: Promise<void> | undefined;
  private readonly loadController = new AbortController();
  private closePromise: Promise<void> | undefined;
  private unloadController?: AbortController;
  private exited: Promise<void> = Promise.resolve();
  private fatal: Error | undefined;
  private readonly failureListeners = new Set<(error: Error) => void>();
  private closing = false;
  private writeTail: Promise<void> = Promise.resolve();
  private readyResolve: (() => void) | undefined;
  private readyReject: ((error: Error) => void) | undefined;
  private trackLoad?: ReturnType<typeof watchLoadProgress>;

  constructor(options: EngineOptions) {
    this.options = {
      ...options,
      onLog: options.onLog && guardObserver('Runtime log storage', options.onLog),
      onProgress: options.onProgress && guardObserver('Load progress', options.onProgress),
    };
  }

  get pid(): number | undefined {
    return this.instance?.pid ?? this.process?.pid;
  }
  get alive(): boolean {
    if (this.options.managed) return !!this.instance && !this.fatal && !this.closing;
    return (
      !!this.process &&
      this.process.exitCode === null &&
      !this.process.killed &&
      !this.fatal &&
      !this.closing
    );
  }
  get finished(): Promise<void> {
    return this.exited;
  }

  start(): Promise<void> {
    if (this.startPromise) return this.startPromise;
    this.startPromise = this.startProcess();
    return this.startPromise;
  }

  private async startManaged(managed: NonNullable<EngineOptions['managed']>) {
    this.exited = new Promise((resolve) => {
      this.exitedResolve = resolve;
    });
    const { host, model, maxModels, bytes, budget } = managed;
    try {
      const data = await host.request(
        'engine.load',
        {
          model,
          maxModels,
          bytes: bytes ?? 0,
          budget: budget ?? 0,
          estimate: managed.estimate,
          devices: managed.devices,
          args: this.options.args ?? [],
          environment: this.options.environment ?? {},
        },
        this.options.startupTimeoutMs ?? 300_000,
        (frame) => {
          this.receiveManaged(frame);
        },
        this.loadController.signal,
      );
      if (this.fatal) throw this.fatal;
      this.instance = { id: String(data.instance_id), pid: Number(data.pid) };
    } catch (error) {
      this.exitedResolve?.();
      throw error;
    }
  }

  private receiveManaged(frame: HostFrame | Error) {
    if (frame instanceof Error) {
      if (frame instanceof ServerError && frame.code === 'runtime_exited')
        this.unloadController?.abort(frame);
      this.instance = undefined;
      this.exitedResolve?.();
      this.fail(frame);
      return;
    }
    if (frame.type === 'log') {
      this.log(String(frame.data));
      return;
    }
    if (frame.type === 'load_progress') {
      this.options.onProgress?.(frame.completed!, frame.total!, frame.phase);
      return;
    }
    const reply = this.pending.get(frame.id);
    if (!reply) return;
    if (frame.rejected) {
      reply.markReleased();
    }
    const event = (frame.data as JsonObject | undefined)?.event;
    if (frame.type === 'event' && event === 'request.registered') {
      reply.registration?.resolve();
      return;
    }
    if (frame.type === 'event' && event === 'request.released') {
      reply.markReleased();
      return;
    }
    this.deliver(reply, frame);
  }

  private log(text: string) {
    const entry = { time: new Date().toISOString(), message: text.slice(-16_384) };
    this.logs.push(entry);
    this.options.onLog?.(entry);
    if (this.logs.length > 200) this.logs.shift();
  }

  private async startProcess(): Promise<void> {
    if (this.closing) throw new ServerError(503, 'runtime_closed', 'Runtime is closed');
    if (this.options.managed) return this.startManaged(this.options.managed);
    const ready = new Promise<void>((resolve, reject) => {
      this.readyResolve = resolve;
      this.readyReject = reject;
    });
    const process = spawn(this.options.command, this.options.args ?? [], {
      env: { ...globalThis.process.env, ...this.options.environment },
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });
    this.process = process;
    this.exited = new Promise((resolve) => {
      process.once('close', () => {
        resolve();
      });
    });
    process.on('error', (error) => {
      this.fail(new ServerError(503, 'runtime_start_failed', error.message));
    });
    process.on('close', (code, signal) => {
      this.fail(new ServerError(503, 'runtime_exited', `Runtime exited (${signal ?? code})`));
    });
    process.stdin.on('error', (error) => {
      this.fail(new ServerError(502, 'runtime_connection', error.message));
    });
    const limit = this.options.maxFrameBytes ?? 64 * 1024 * 1024;
    void readFrames(
      process.stdout,
      () => limit,
      (line) => this.read(line),
      Math.min(this.options.maxPendingEvents ?? 256, 32),
    ).catch((error) =>
      this.fail(
        new ServerError(
          502,
          'runtime_protocol',
          error instanceof Error ? error.message : String(error),
        ),
      ),
    );
    process.stdout.on('end', () => {
      if (!this.closing) this.fail(new ServerError(502, 'runtime_eof', 'Runtime closed stdout'));
    });
    process.stderr.setEncoding('utf8');
    process.stderr.on('data', (text: string) => {
      this.log(text);
    });
    const timer = setTimeout(() => {
      this.fail(new ServerError(504, 'runtime_start_timeout', 'Runtime did not become ready'));
    }, this.options.startupTimeoutMs ?? 300_000);
    this.trackLoad = watchLoadProgress(timer);
    try {
      await ready;
    } catch (error) {
      await this.close();
      throw error;
    } finally {
      this.trackLoad = undefined;
      clearTimeout(timer);
    }
  }

  private read(line: Buffer): void {
    if (this.fatal) return;
    const value: unknown = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(line));
    if (!value || typeof value !== 'object' || Array.isArray(value))
      throw new Error('Runtime frame must be an object');
    const frame = value as Frame;
    if (typeof frame.type !== 'string') throw new Error('Runtime frame requires a type');
    if (frame.type === 'load_progress' && frame.id === undefined) {
      if (!this.trackLoad?.(frame)) throw new Error('Invalid load progress');
      this.options.onProgress?.(frame.completed, frame.total, frame.phase);
      return;
    }
    if (frame.type === 'ready' && frame.id === undefined) {
      this.readyResolve?.();
      return;
    }
    if (typeof frame.id !== 'string') throw new Error('Runtime frame requires a string request ID');
    if (!['result', 'event', 'done', 'error'].includes(frame.type))
      throw new Error(`Unknown runtime frame type: ${frame.type}`);
    const reply = this.pending.get(frame.id);
    if (!reply) return;
    frame.bytes = line.length;
    this.deliver(reply, frame);
  }

  private deliver(reply: Reply, frame: Frame) {
    if (reply.terminal) return;
    if (frame.type === 'error' || frame.type === 'done') reply.end();
    if (!reply.push(frame, this.options.maxPendingEvents ?? 256)) {
      const error = new ServerError(
        502,
        'runtime_backpressure',
        'Runtime output exceeded the consumer queue',
      );
      reply.fail(error);
      reply.onOverflow?.(error);
    }
  }

  watchFailure(listener: (error: Error) => void): () => void {
    if (this.fatal) listener(this.fatal);
    else this.failureListeners.add(listener);
    return () => this.failureListeners.delete(listener);
  }

  private fail(error: Error): void {
    if (this.fatal) return;
    this.fatal = error;
    this.readyReject?.(error);
    for (const reply of this.pending.values()) {
      reply.fail(error);
      reply.markReleased();
      reply.end();
    }
    for (const listener of this.failureListeners) listener(error);
    this.failureListeners.clear();
    if (!this.closing && this.instance) void this.close().catch(() => {});
    if (!this.closing) this.process?.kill('SIGKILL');
  }

  private async write(
    op: string,
    params: JsonObject,
    id?: string,
    signal?: AbortSignal,
  ): Promise<void> {
    if (this.fatal) throw this.fatal;
    if (this.options.managed) {
      if (!this.instance) throw new ServerError(503, 'runtime_closed', 'Engine is closed');
      const target = { ...params, instance_id: this.instance.id };
      if (!id) {
        await this.options.managed.host.request(
          op,
          target,
          this.options.cancelTimeoutMs ?? 5000,
          undefined,
          signal,
        );
      } else await this.options.managed.host.send(op, target, id);
      return;
    }
    const encoded = JSON.stringify({ ...(id ? { id } : {}), op, params }) + '\n';
    if (Buffer.byteLength(encoded) > (this.options.maxFrameBytes ?? 64 * 1024 * 1024))
      throw new ServerError(
        413,
        'runtime_frame_size',
        'Runtime request exceeds the frame size limit',
      );
    const previous = this.writeTail;
    const next = previous.then(
      () =>
        new Promise<void>((resolve, reject) => {
          signal?.throwIfAborted();
          if (this.fatal) {
            reject(this.fatal);
            return;
          }
          if (!this.process || this.process.stdin.destroyed) {
            reject(new ServerError(502, 'runtime_connection', 'Runtime input is closed'));
            return;
          }
          const timer = setTimeout(() => {
            const error = new ServerError(
              504,
              'runtime_write_timeout',
              'Runtime stopped reading input',
            );
            this.fail(error);
            reject(error);
          }, this.options.controlTimeoutMs ?? 30_000);
          this.process.stdin.write(encoded, (error) => {
            clearTimeout(timer);
            if (error) reject(error);
            else resolve();
          });
        }),
    );
    this.writeTail = next.catch(() => {});
    await next;
  }

  private async open(
    op: string,
    params: JsonObject,
    signal?: AbortSignal,
    onOverflow?: (error: ServerError) => void,
  ): Promise<Reply> {
    signal?.throwIfAborted();
    if (!this.instance) {
      await waitWithSignal(this.start(), signal);
      signal?.throwIfAborted();
    }
    if (this.closing) throw new ServerError(503, 'runtime_closed', 'Runtime is closing');
    const reply = new Reply();
    reply.onOverflow = (error) => {
      // A blocked consumer may never resume to run its finally block.
      onOverflow?.(error);
      if (op === 'realtime.open') return;
      void this.cancel(reply)
        .finally(() => this.pending.delete(reply.id))
        .catch(() => {});
    };
    if (this.options.managed && (op === 'generate' || op === 'decide')) {
      reply.registration = Promise.withResolvers<void>();
      reply.release = Promise.withResolvers<void>();
    }
    this.pending.set(reply.id, reply);
    try {
      await this.write(op, params, reply.id, signal);
    } catch (error) {
      this.pending.delete(reply.id);
      reply.end();
      throw error;
    }
    return reply;
  }

  private error(frame: Frame): ServerError {
    const error = frame.error;
    if (!error || typeof error !== 'object')
      return new ServerError(502, 'runtime_protocol', 'Runtime error frame is missing its detail');
    return new ServerError(
      typeof error.status_code === 'number' ? error.status_code : 502,
      typeof error.code === 'string' ? error.code : 'runtime_error',
      typeof error.message === 'string' ? error.message : 'Runtime request failed',
    );
  }

  async request(
    op: string,
    params: JsonObject = {},
    timeoutMs = this.options.controlTimeoutMs ?? 30_000,
    signal?: AbortSignal,
  ): Promise<JsonObject> {
    const reply = await this.open(op, params, signal);
    // Read-only probes own no worker slot and can expire independently.
    const probe = op === 'health' || op === 'status' || op === 'engine.status';
    const abort = () => {
      if (probe || reply.release)
        reply.fail(new ServerError(499, 'cancelled', 'Request was cancelled'));
      if (!probe) void this.cancel(reply).catch(() => {});
    };
    signal?.addEventListener('abort', abort, { once: true });
    if (signal?.aborted) abort();
    const timer = setTimeout(() => {
      const error = new ServerError(504, 'runtime_timeout', `Runtime ${op} timed out`);
      if (probe) reply.fail(error);
      else this.fail(error);
    }, timeoutMs);
    try {
      const frame = await reply.next();
      if (frame.type === 'result') reply.end();
      signal?.throwIfAborted();
      if (frame.type === 'error') throw this.error(frame);
      if (
        frame.type !== 'result' ||
        !frame.data ||
        typeof frame.data !== 'object' ||
        Array.isArray(frame.data)
      )
        throw new ServerError(502, 'runtime_protocol', `Unexpected ${op} reply`);
      return frame.data as JsonObject;
    } finally {
      signal?.removeEventListener('abort', abort);
      clearTimeout(timer);
      if (reply.release) await this.cancel(reply);
      if (probe) this.options.managed?.host.forgetReply(reply.id);
      this.pending.delete(reply.id);
      if (this.fatal) await this.exited;
    }
  }

  async *stream(
    op: string,
    params: JsonObject,
    signal?: AbortSignal,
    onOverflow?: (error: ServerError) => void,
  ): AsyncGenerator<JsonObject> {
    const reply = await this.open(op, params, signal, onOverflow);
    let closing: Promise<void> | undefined;
    const close = () =>
      (closing ??= this.cancel(reply).finally(() => this.pending.delete(reply.id)));
    const abort = () => {
      reply.fail(new ServerError(499, 'cancelled', 'Generation was cancelled'));
      // A paused consumer may never resume the generator to run its finally block.
      void close().catch(() => {});
    };
    signal?.addEventListener('abort', abort, { once: true });
    if (signal?.aborted) abort();
    try {
      while (true) {
        const frame = await reply.next();
        if (frame.type === 'done') return;
        if (frame.type === 'error') throw this.error(frame);
        if (
          frame.type !== 'event' ||
          !frame.data ||
          typeof frame.data !== 'object' ||
          Array.isArray(frame.data)
        )
          throw new ServerError(502, 'runtime_protocol', 'Invalid generation event');
        yield frame.data as JsonObject;
      }
    } finally {
      signal?.removeEventListener('abort', abort);
      await close();
    }
  }

  private cancel(reply: Reply): Promise<void> {
    const current = this.cancellations.get(reply.id);
    if (current) return current;
    const cancellation = this.cancelRequest(reply).finally(() => {
      this.cancellations.delete(reply.id);
    });
    this.cancellations.set(reply.id, cancellation);
    return cancellation;
  }

  private async cancelRequest(reply: Reply): Promise<void> {
    if (reply.terminal && !reply.release) {
      if (this.fatal) await this.exited;
      return;
    }
    const timer = setTimeout(() => {
      this.fail(
        new ServerError(504, 'runtime_cancel_timeout', 'Runtime did not confirm cancellation'),
      );
    }, this.options.cancelTimeoutMs ?? 5_000);
    let acknowledgement: AbortController | undefined;
    try {
      if (!reply.terminal) await reply.registration?.promise;
      if (!reply.terminal && !reply.released) {
        const target = { target_id: reply.id };
        if (reply.release) {
          // The host acknowledges queueing the cancel. Only release frees the slot.
          acknowledgement = new AbortController();
          void this.write('request.cancel', target, undefined, acknowledgement.signal).catch(
            () => {},
          );
        } else {
          try {
            await this.write('request.cancel', target);
          } catch {
            await this.close();
            return;
          }
        }
      }
      await (reply.release?.promise ?? reply.finished);
      if (this.fatal) await this.exited;
    } finally {
      clearTimeout(timer);
      acknowledgement?.abort();
    }
  }

  async realtime(
    onOverflow?: (error: ServerError) => void,
    signal?: AbortSignal,
  ): Promise<Realtime> {
    const reply = await this.open('realtime.open', { mode: 'audio' }, signal, onOverflow);
    const channel = new Realtime(
      this,
      reply,
      async (data) => {
        await this.request('realtime.send', { target_id: reply.id, data: JSON.stringify(data) });
      },
      async () => {
        try {
          // A channel may be open on the worker before we receive its acknowledgement.
          if (!reply.terminal) {
            await this.request(
              'realtime.close',
              { target_id: reply.id },
              signal?.aborted ? (this.options.cancelTimeoutMs ?? 5_000) : undefined,
            );
            if (!reply.terminal) this.deliver(reply, { type: 'done' });
          }
        } catch (error) {
          if (!reply.terminal) throw error;
        } finally {
          this.options.managed?.host.forgetReply(reply.id);
          this.pending.delete(reply.id);
        }
      },
    );
    reply.onOverflow = (error) => {
      onOverflow?.(error);
      void channel.close().catch(() => {});
    };
    const timer = setTimeout(() => {
      this.fail(new ServerError(504, 'runtime_timeout', 'Realtime channel did not open'));
    }, this.options.controlTimeoutMs ?? 30_000);
    try {
      const frame = await waitWithSignal(reply.next(), signal);
      signal?.throwIfAborted();
      if (frame.type === 'error') throw this.error(frame);
      if (frame.type !== 'result')
        throw new ServerError(502, 'runtime_protocol', 'Expected realtime channel acknowledgement');
      return channel;
    } catch (error) {
      clearTimeout(timer);
      await channel.close().catch(() => {});
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  close(): Promise<void> {
    if (this.closePromise) return this.closePromise;
    this.closing = true;
    this.closePromise = this.closeProcess().catch((error) => {
      // A rejected unload may leave a live instance. Permit a later retry.
      if (this.options.managed && this.instance) {
        this.closePromise = undefined;
        this.closing = false;
      }
      throw error;
    });
    return this.closePromise;
  }

  private async closeProcess(): Promise<void> {
    if (this.options.managed) {
      // Wait for abort acknowledgement or a concurrently published instance.
      if (!this.instance && this.startPromise) {
        this.loadController.abort(new ServerError(503, 'runtime_closed', 'Load cancelled'));
        await this.startPromise.catch(() => {});
      }
      if (this.instance) {
        const controller = (this.unloadController = new AbortController());
        try {
          await this.options.managed.host.request(
            'engine.unload',
            { instance_id: this.instance.id, force: true },
            10_000,
            undefined,
            controller.signal,
          );
        } catch (error) {
          // A confirmed worker exit completes unload even if its reply was lost.
          if (!controller.signal.aborted) throw error;
        } finally {
          this.unloadController = undefined;
        }
        await this.exited;
      }
      return;
    }
    if (!this.process) return;
    const timer = setTimeout(
      () => this.process?.kill('SIGKILL'),
      this.options.cancelTimeoutMs ?? 5_000,
    );
    if (!this.fatal && this.process.exitCode === null) {
      try {
        await this.write('shutdown', {});
      } catch {
        /* Process may already have exited. */
      }
      this.process.stdin.end();
    }
    try {
      await this.exited;
    } finally {
      clearTimeout(timer);
    }
  }
}

export class Realtime {
  private engine: Engine;
  private reply: Reply;
  private sender: (data: JsonObject) => Promise<void>;
  private closer: () => Promise<void>;
  private closing?: Promise<void>;

  constructor(
    engine: Engine,
    reply: Reply,
    sender: (data: JsonObject) => Promise<void>,
    closer: () => Promise<void>,
  ) {
    this.engine = engine;
    this.reply = reply;
    this.sender = sender;
    this.closer = closer;
  }

  async send(data: JsonObject): Promise<void> {
    if (this.closing) throw new ServerError(409, 'realtime_closed', 'Realtime channel is closed');
    await this.sender(data);
  }

  async *events(): AsyncGenerator<JsonObject> {
    try {
      while (!this.closing) {
        const frame = await this.reply.next();
        if (frame.type === 'done') return;
        if (frame.type === 'error')
          throw new ServerError(
            502,
            'realtime_error',
            typeof frame.error?.message === 'string'
              ? frame.error.message
              : 'Realtime request failed',
          );
        if (frame.type !== 'event')
          throw new ServerError(502, 'runtime_protocol', 'Invalid realtime event');
        const value: unknown = typeof frame.data === 'string' ? JSON.parse(frame.data) : frame.data;
        if (!isRecord(value))
          throw new ServerError(502, 'runtime_protocol', 'Invalid realtime event payload');
        yield value;
      }
    } finally {
      await this.close();
    }
  }

  close(): Promise<void> {
    return (this.closing ??= this.closer().catch(async (error) => {
      await this.engine.close();
      throw error;
    }));
  }
}
