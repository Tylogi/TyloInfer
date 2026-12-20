import type { NativeHost, HostFrame } from './native-host.ts';
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { ServerError } from './errors.ts';
import { watchLoadProgress, type LoadProgress } from './load-progress.ts';

type JsonObject = Record<string, unknown>;
type Frame = Partial<LoadProgress> & { bytes?: number; type: string; id?: string; data?: unknown; error?: JsonObject };

export type EngineLogEntry = { time: string; message: string };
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
  private queue: (Frame | Error)[] = [];
  private bytes = 0;
  private wake: (() => void) | undefined;
  private finish!: () => void;

  constructor() {
    this.finished = new Promise((resolve) => {
      this.finish = resolve;
    });
  }

  push(value: Frame, limit: number): boolean {
    if (this.queue.length >= limit || this.bytes + (value.bytes ?? 0) > 64 * 1024 * 1024) return false;
    this.bytes += value.bytes ?? 0;
    this.queue.push(value);
    this.wake?.();
    this.wake = undefined;
    return true;
  }

  fail(error: Error): void {
    this.bytes = 0;
    this.queue = [error];
    this.wake?.();
    this.wake = undefined;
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
  private exited: Promise<void> = Promise.resolve();
  private fatal: Error | undefined;
  private closing = false;
  private writeTail: Promise<void> = Promise.resolve();
  private readyResolve: (() => void) | undefined;
  private readyReject: ((error: Error) => void) | undefined;
  private trackLoad?: ReturnType<typeof watchLoadProgress>;
  private buffer: Buffer = Buffer.alloc(0);

  constructor(options: EngineOptions) {
    this.options = options;
  }

  get pid(): number | undefined {
    return this.instance?.pid ?? this.process?.pid;
  }
  get alive(): boolean {
    if (this.options.managed) return !!this.instance && !this.fatal && !this.closing;
    return (
      !!this.process && this.process.exitCode === null && !this.process.killed && !this.fatal && !this.closing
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
        (frame) => { this.receiveManaged(frame); },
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
      reply.registration?.resolve();
      reply.release?.resolve();
    }
    const event = (frame.data as JsonObject | undefined)?.event;
    if (frame.type === 'event' && event === 'request.registered') {
      reply.registration?.resolve();
      return;
    }
    if (frame.type === 'event' && event === 'request.released') {
      reply.release?.resolve();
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
      process.once('close', () => { resolve(); });
    });
    process.on('error', (error) => { this.fail(new ServerError(503, 'runtime_start_failed', error.message)); });
    process.on('close', (code, signal) => {
      this.fail(new ServerError(503, 'runtime_exited', `Runtime exited (${signal ?? code})`));
    });
    process.stdin.on('error', (error) => { this.fail(new ServerError(502, 'runtime_connection', error.message)); },
    );
    process.stdout.on('data', (chunk: Buffer) => { this.read(chunk); });
    process.stdout.on('end', () => {
      if (!this.closing) this.fail(new ServerError(502, 'runtime_eof', 'Runtime closed stdout'));
    });
    process.stderr.setEncoding('utf8');
    process.stderr.on('data', (text: string) => { this.log(text); });
    const timer = setTimeout(
      () => { this.fail(new ServerError(504, 'runtime_start_timeout', 'Runtime did not become ready')); },
      this.options.startupTimeoutMs ?? 300_000,
    );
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

  private read(chunk: Buffer): void {
    if (this.fatal) return;
    this.buffer = this.buffer.length ? Buffer.concat([this.buffer, chunk]) : chunk;
    const limit = this.options.maxFrameBytes ?? 64 * 1024 * 1024;
    try {
      let newline: number;
      while ((newline = this.buffer.indexOf(10)) !== -1) {
        if (newline > limit) throw new Error('Runtime frame exceeds the size limit');
        const line = this.buffer.subarray(0, newline);
        this.buffer = this.buffer.subarray(newline + 1);
        const value: unknown = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(line));
        if (!value || typeof value !== 'object' || Array.isArray(value))
          throw new Error('Runtime frame must be an object');
        const frame = value as Frame;
        if (typeof frame.type !== 'string') throw new Error('Runtime frame requires a type');
        if (frame.type === 'load_progress' && frame.id === undefined) {
          if (!this.trackLoad?.(frame)) throw new Error('Invalid load progress');
          this.options.onProgress?.(frame.completed, frame.total, frame.phase);
          continue;
        }
        if (frame.type === 'ready' && frame.id === undefined) {
          this.readyResolve?.();
          continue;
        }
        if (typeof frame.id !== 'string') throw new Error('Runtime frame requires a string request ID');
        if (!['result', 'event', 'done', 'error'].includes(frame.type))
          throw new Error(`Unknown runtime frame type: ${frame.type}`);
        const reply = this.pending.get(frame.id);
        if (!reply) continue;
        frame.bytes = line.length;
        this.deliver(reply, frame);
      }
      if (this.buffer.length > limit) throw new Error('Runtime frame exceeds the size limit');
    } catch (error) {
      this.fail(
        new ServerError(502, 'runtime_protocol', error instanceof Error ? error.message : String(error)),
      );
    }
  }

  private deliver(reply: Reply, frame: Frame) {
    if (reply.terminal) return;
    if (frame.type === 'error' || frame.type === 'done') reply.end();
    if (!reply.push(frame, this.options.maxPendingEvents ?? 256)) {
      reply.fail(new ServerError(502, 'runtime_backpressure', 'Runtime output exceeded the consumer queue'));
      void this.cancel(reply);
    }
  }

  private fail(error: Error): void {
    if (this.fatal) return;
    this.fatal = error;
    this.readyReject?.(error);
    for (const reply of this.pending.values()) {
      reply.fail(error);
      reply.registration?.resolve();
      reply.release?.resolve();
      reply.end();
    }
    if (!this.closing && this.instance) void this.close().catch(() => {});
    if (!this.closing) this.process?.kill('SIGKILL');
  }

  private async write(op: string, params: JsonObject, id?: string): Promise<void> {
    if (this.fatal) throw this.fatal;
    if (this.options.managed) {
      if (!this.instance) throw new ServerError(503, 'runtime_closed', 'Engine is closed');
      const target = { ...params, instance_id: this.instance.id };
      if (!id) {
        await this.options.managed.host.request(op, target, this.options.cancelTimeoutMs ?? 5000);
      } else await this.options.managed.host.send(op, target, id);
      return;
    }
    const encoded = JSON.stringify({ ...(id ? { id } : {}), op, params }) + '\n';
    if (Buffer.byteLength(encoded) > (this.options.maxFrameBytes ?? 64 * 1024 * 1024))
      throw new ServerError(413, 'runtime_frame_size', 'Runtime request exceeds the frame size limit');
    const previous = this.writeTail;
    const next = previous.then(
      () =>
        new Promise<void>((resolve, reject) => {
          if (this.fatal) {
            reject(this.fatal);
            return;
          }
          if (!this.process || this.process.stdin.destroyed) {
            reject(new ServerError(502, 'runtime_connection', 'Runtime input is closed'));
            return;
          }
          const timer = setTimeout(() => {
            const error = new ServerError(504, 'runtime_write_timeout', 'Runtime stopped reading input');
            this.fail(error);
            reject(error);
          }, this.options.controlTimeoutMs ?? 30_000);
          this.process.stdin.write(encoded, (error) => {
            clearTimeout(timer);
            error ? reject(error) : resolve();
          });
        }),
    );
    this.writeTail = next.catch(() => {});
    await next;
  }

  private async open(op: string, params: JsonObject): Promise<Reply> {
    await this.start();
    if (this.closing) throw new ServerError(503, 'runtime_closed', 'Runtime is closing');
    const reply = new Reply();
    if (this.options.managed && (op === 'generate' || op === 'decide')) {
      reply.registration = Promise.withResolvers<void>();
      reply.release = Promise.withResolvers<void>();
    }
    this.pending.set(reply.id, reply);
    try {
      await this.write(op, params, reply.id);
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
    signal?.throwIfAborted();
    const reply = await this.open(op, params);
    const abort = () => {
      if (reply.release) reply.fail(new ServerError(499, 'cancelled', 'Request was cancelled'));
      void this.cancel(reply);
    };
    signal?.addEventListener('abort', abort, { once: true });
    if (signal?.aborted) abort();
    const timer = setTimeout(
      () => { this.fail(new ServerError(504, 'runtime_timeout', `Runtime ${op} timed out`)); },
      timeoutMs,
    );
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
      this.pending.delete(reply.id);
      if (this.fatal) await this.exited;
    }
  }

  async *stream(op: string, params: JsonObject, signal?: AbortSignal): AsyncGenerator<JsonObject> {
    signal?.throwIfAborted();
    const reply = await this.open(op, params);
    const abort = () => {
      reply.fail(new ServerError(499, 'cancelled', 'Generation was cancelled'));
      if (reply.release) void this.cancel(reply);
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
      await this.cancel(reply);
      this.pending.delete(reply.id);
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
    const timer = setTimeout(
      () => { this.fail(new ServerError(504, 'runtime_cancel_timeout', 'Runtime did not confirm cancellation')); },
      this.options.cancelTimeoutMs ?? 5_000,
    );
    try {
      try {
        if (!reply.terminal) {
          await reply.registration?.promise;
          if (!reply.terminal) await this.write('request.cancel', { target_id: reply.id });
        }
      } catch {
        await this.close();
        return;
      }
      await (reply.release?.promise ?? reply.finished);
      if (this.fatal) await this.exited;
    } finally {
      clearTimeout(timer);
    }
  }

  async realtime(): Promise<Realtime> {
    const reply = await this.open('realtime.open', { mode: 'audio' });
    const timer = setTimeout(
      () => { this.fail(new ServerError(504, 'runtime_timeout', 'Realtime channel did not open')); },
      this.options.controlTimeoutMs ?? 30_000,
    );
    try {
      const frame = await reply.next();
      if (frame.type === 'error') throw this.error(frame);
      if (frame.type !== 'result')
        throw new ServerError(502, 'runtime_protocol', 'Expected realtime channel acknowledgement');
      return new Realtime(
        this,
        reply,
        async (data) => {
          await this.request('realtime.send', { target_id: reply.id, data: JSON.stringify(data) });
        },
        async () => {
          try {
            await this.request('realtime.close', { target_id: reply.id });
          } finally {
            await this.cancel(reply);
            this.pending.delete(reply.id);
          }
        },
      );
    } catch (error) {
      this.pending.delete(reply.id);
      // A terminal rejection leaves no open channel to recover.
      if (!reply.terminal) await this.close();
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  close(): Promise<void> {
    if (this.closePromise) return this.closePromise;
    this.closing = true;
    this.closePromise = this.closeProcess().catch(error => {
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
        await this.options.managed.host.request(
          'engine.unload',
          { instance_id: this.instance.id, force: true },
          10_000,
        );
        await this.exited;
      }
      return;
    }
    if (!this.process) return;
    const timer = setTimeout(() => this.process?.kill('SIGKILL'), this.options.cancelTimeoutMs ?? 5_000);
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
  private closed = false;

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
    if (this.closed) throw new ServerError(409, 'realtime_closed', 'Realtime channel is closed');
    await this.sender(data);
  }

  async *events(): AsyncGenerator<JsonObject> {
    try {
      while (!this.closed) {
        const frame = await this.reply.next();
        if (frame.type === 'done') return;
        if (frame.type === 'error')
          throw new ServerError(
            502,
            'realtime_error',
            String(frame.error?.message ?? 'Realtime request failed'),
          );
        if (frame.type !== 'event') throw new ServerError(502, 'runtime_protocol', 'Invalid realtime event');
        const value = typeof frame.data === 'string' ? JSON.parse(frame.data) : frame.data;
        if (!value || typeof value !== 'object' || Array.isArray(value))
          throw new ServerError(502, 'runtime_protocol', 'Invalid realtime event payload');
        yield value;
      }
    } finally {
      await this.close();
    }
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    try {
      await this.closer();
    } catch (error) {
      await this.engine.close();
      throw error;
    }
  }
}
