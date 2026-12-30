import { spawn, type ChildProcess } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdtemp, rmdir } from 'node:fs/promises';
import { createServer, type Socket } from 'node:net';
import { join } from 'node:path';
import { isRecord } from '../contracts/api/protocol.ts';
import { ServerError } from './errors.ts';
import { readFrames } from './frames.ts';
import { waitWithSignal } from './wait.ts';
import { isHardware } from '../contracts/api/native.ts';
import { watchLoadProgress, type LoadProgress } from './load-progress.ts';

type Json = Record<string, unknown>;
type Channel = 'control' | 'inference';
export type HostFrame = Partial<LoadProgress> & {
  type: string;
  id: string;
  instance_id?: string;
  data?: unknown;
  error?: Json;
  bytes?: number;
  rejected?: boolean;
};
type Listener = (frame: HostFrame | Error) => void;
const limit = 64 * 1024 * 1024;

function failure(message: string) {
  return new ServerError(503, 'host_connection', message);
}

function errorReason(reason: unknown, fallback: string): Error {
  return reason instanceof Error ? reason : failure(fallback);
}

function isHostFrame(value: Json): value is HostFrame {
  return typeof value.type === 'string' && typeof value.id === 'string';
}

// Replace a failed session only for a new machine query or load. Never replay a stream.
export class NativeHost {
  private session = new HostSession();
  private command = '';
  private environment?: NodeJS.ProcessEnv;
  private starting?: Promise<void>;
  private restarting?: Promise<void>;
  private closing = false;

  constructor(command = '', environment?: NodeJS.ProcessEnv) {
    this.command = command;
    this.environment = environment;
  }

  async start(command: string, environment?: NodeJS.ProcessEnv, signal?: AbortSignal) {
    if (this.closing) throw failure('Host closed');
    if (this.command) throw failure('Host already started');
    this.command = command;
    this.environment = environment;
    const starting = this.session.start(command, environment, signal);
    this.starting = starting;
    try {
      await starting;
    } finally {
      if (this.starting === starting) this.starting = undefined;
    }
  }

  get pid() {
    return this.session.pid;
  }
  get reservations() {
    return this.session.reservations;
  }

  async decodeTokens(path: string, tokens: number[], signal?: AbortSignal): Promise<string> {
    const { text } = await this.request(
      'model.decode_tokens',
      { path, tokens },
      undefined,
      undefined,
      signal,
    );
    if (typeof text !== 'string')
      throw new ServerError(502, 'runtime_protocol', 'Invalid cache text');
    return text;
  }

  async request(
    op: string,
    params: Json = {},
    timeout?: number,
    listener?: Listener,
    signal?: AbortSignal,
  ) {
    if (this.closing) throw failure('Host closed');
    signal?.throwIfAborted();
    if (this.starting) await waitWithSignal(this.starting, signal);
    if (this.closing) throw failure('Host closed');
    if (modelReads.has(op) || ['hardware.status', 'model.prepare', 'engine.load'].includes(op)) {
      if (this.command && (this.session.failed || !this.session.pid) && !this.restarting) {
        this.restarting = this.restart().finally(() => {
          this.restarting = undefined;
        });
      }
      if (this.restarting) await waitWithSignal(this.restarting, signal);
      if (this.closing) throw failure('Host closed');
    }
    return this.session.request(op, params, timeout, listener, signal);
  }

  send(op: string, params: Json, id: string) {
    return this.session.sendToInstance(op, params, id);
  }

  forgetReply(id: string) {
    this.session.forgetReply(id);
  }

  async hardware() {
    const value = await this.request('hardware.status');
    if (!isHardware(value)) throw failure('Invalid hardware status');
    return value;
  }

  private async restart() {
    await this.session.close();
    if (this.closing) throw failure('Host closed');
    this.session = new HostSession();
    await this.session.start(this.command, this.environment);
  }

  async close() {
    this.closing = true;
    const starting = this.starting;
    const restarting = this.restarting;
    const closing = this.session.close();
    await Promise.allSettled([starting, restarting]);
    await closing;
  }
}

const modelReads = new Set(['model.inspect', 'model.decode_tokens', 'model.plan_media']);
class HostSession {
  readonly reservations = new Map<string, number | null>();
  private workers = new Map<string, number>();
  private child?: ChildProcess;
  get pid() {
    return this.child?.pid;
  }
  private sockets = new Map<Channel, Socket>();
  private pending = new Map<string, Listener>();
  private instances = new Map<string, Listener>();
  // Host rejections can precede worker registration and omit the instance ID.
  private awaitingFirstReply = new Map<string, string>();
  private exited = Promise.resolve();
  failed?: Error;

  async start(command: string, environment?: NodeJS.ProcessEnv, signal?: AbortSignal) {
    const token = randomUUID();
    let connected = 0;
    const directory = process.platform === 'win32' ? undefined : await mkdtemp('/tmp/tylo-');
    const prefix = directory ?? '\\\\.\\pipe\\tylo-' + randomUUID();
    const endpoint = (role: Channel) => (directory ? join(prefix, role) : prefix + '-' + role);
    const servers = [createServer(), createServer()];
    const started = Promise.withResolvers<void>();
    const fail = (error: Error) => {
      started.reject(error);
      this.fail(error);
    };
    const abort = () => {
      fail(errorReason(signal?.reason, 'Host handshake aborted'));
    };
    const timer = setTimeout(() => {
      fail(failure('Host handshake timed out'));
    }, 15_000);
    try {
      const roles = ['control', 'inference'] as const;
      await Promise.all(
        roles.map(
          (role, i) =>
            new Promise<void>((resolve, reject) => {
              const server = servers[i]!;
              server.on('error', reject);
              server.on('connection', (socket) => {
                if (this.failed || this.sockets.has(role)) return socket.destroy();
                this.sockets.set(role, socket);
                server.close();
                this.listen(socket, role, token, fail, () => {
                  if (++connected === 2) started.resolve();
                });
              });
              server.listen(endpoint(role), resolve);
            }),
        ),
      );
      signal?.throwIfAborted();
      if (this.failed) throw this.failed;
      const child = (this.child = spawn(command, ['--serve'], {
        env: { ...process.env, ...environment },
        stdio: ['pipe', 'ignore', 'inherit'],
        windowsHide: true,
      }));
      this.exited = new Promise((resolve) =>
        child.once('close', () => {
          resolve();
        }),
      );
      child.once('error', fail);
      child.once('close', () => {
        fail(failure('Native host exited'));
      });
      child.stdin.on('error', fail);
      child.stdin.write(
        JSON.stringify({ token, control: endpoint('control'), inference: endpoint('inference') }) +
          '\n',
      );
      signal?.addEventListener('abort', abort, { once: true });
      await started.promise;
    } catch (error) {
      await this.close();
      throw error;
    } finally {
      signal?.removeEventListener('abort', abort);
      clearTimeout(timer);
      for (const server of servers) if (server.listening) server.close();
      if (directory) await rmdir(directory).catch(() => {});
    }
  }
  private listen(
    socket: Socket,
    role: Channel,
    token: string,
    fail: (error: Error) => void,
    connected: () => void,
  ) {
    let ready = false;
    socket.on('error', fail);
    socket.on('close', () => {
      fail(failure('Host disconnected'));
    });
    void readFrames(
      socket,
      () => (ready ? limit : 4096),
      (bytes) => {
        const line = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
        const frame: unknown = JSON.parse(line);
        if (!isRecord(frame) || typeof frame.type !== 'string') throw failure('Invalid host frame');
        if (!ready) {
          const { capabilities } = frame;
          if (
            frame.type !== 'ready' ||
            frame.token !== token ||
            frame.role !== role ||
            !Array.isArray(capabilities) ||
            !['request.registered', 'request.released'].every((name) => capabilities.includes(name))
          )
            throw failure('Incompatible host handshake');
          ready = true;
          connected();
        } else {
          frame.bytes = bytes.length;
          this.receive(frame);
        }
      },
    ).catch((error) => fail(error instanceof Error ? error : failure('Invalid host response')));
  }

  private receive(frame: Json) {
    if (frame.type === 'reservations') {
      if (!isRecord(frame.data)) throw failure('Invalid host reservations');
      this.reservations.clear();
      for (const [model, size] of Object.entries(frame.data)) {
        if (size !== null && typeof size !== 'number') throw failure('Invalid host reservation');
        this.reservations.set(model, size);
      }
      return;
    }
    if (frame.type === 'exit') {
      const id = frame.instance_id;
      if (typeof id !== 'string') throw failure('Host exit lacks an instance ID');
      this.workers.delete(id);
      this.instances.get(id)?.(new ServerError(503, 'runtime_exited', 'Native engine exited'));
      this.instances.delete(id);
      for (const [request, instance] of this.awaitingFirstReply)
        if (instance === id) this.awaitingFirstReply.delete(request);
      return;
    }
    if (!isHostFrame(frame)) throw failure('Host frame lacks a request ID');
    if (this.awaitingFirstReply.size) {
      const instance = this.awaitingFirstReply.get(frame.id);
      if (instance !== undefined) {
        this.awaitingFirstReply.delete(frame.id);
        if (!frame.instance_id) {
          frame.instance_id = instance;
          if (frame.type === 'error') frame.rejected = true;
        }
      }
    }
    const handler = this.pending.get(frame.id) ?? this.instances.get(frame.instance_id!);
    handler?.(frame);
  }

  private fail(error: Error) {
    if (this.failed) return;
    this.failed = error;
    for (const socket of this.sockets.values()) socket.destroy();
    this.child?.stdin?.end();
    for (const handler of [...this.pending.values(), ...this.instances.values()]) handler(error);
    this.reservations.clear();
    this.instances.clear();
    this.awaitingFirstReply.clear();
    this.pending.clear();
  }

  forgetReply(id: string) {
    this.awaitingFirstReply.delete(id);
  }

  async sendToInstance(op: string, params: Json, id: string) {
    const instance = params.instance_id;
    if (typeof instance !== 'string' || !this.instances.has(instance))
      throw new ServerError(503, 'instance_unavailable', 'Engine unavailable');
    this.awaitingFirstReply.set(id, instance);
    try {
      await this.send(op, params, id);
    } catch (error) {
      this.awaitingFirstReply.delete(id);
      throw error;
    }
  }

  private async send(op: string, params: Json, id: string) {
    if (this.failed) throw this.failed;
    const role =
      [
        'health',
        'status',
        'engine.status',
        'request.cancel',
        'engine.load',
        'engine.abort_load',
        'engine.unload',
        'model.cancel',
        'model.prepare',
        'hardware.status',
      ].includes(op) || modelReads.has(op)
        ? 'control'
        : 'inference';
    const socket = this.sockets.get(role);
    if (!socket || socket.destroyed) throw failure('Host channel is unavailable');
    const line = JSON.stringify({ id, op, params }) + '\n';
    if (Buffer.byteLength(line) > limit)
      throw new ServerError(413, 'runtime_frame_size', 'Request too large');
    if (socket.writableLength > limit)
      throw new ServerError(503, 'runtime_backpressure', 'Host input queue full');
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => {
        const error = failure('Host write timed out');
        this.fail(error);
        reject(error);
      }, 30_000);
      socket.write(line, (error) => {
        clearTimeout(timer);
        if (error) reject(error);
        else resolve();
      });
    });
  }

  async request(
    op: string,
    params: Json = {},
    timeout = 30_000,
    listener?: Listener,
    signal?: AbortSignal,
  ): Promise<Json> {
    signal?.throwIfAborted();
    const id = randomUUID();
    const result = Promise.withResolvers<Json>();
    const cancel = (error: Error) => {
      if (!this.pending.delete(id)) return;
      if (op === 'engine.load') {
        void this.request('engine.abort_load', { target_id: id }, 10_000).then(
          () => {
            result.reject(error);
          },
          (reason) => {
            result.reject(reason);
          },
        );
        return;
      }
      if (modelReads.has(op)) {
        // The control pipe preserves the order of the read and its cancellation.
        void this.send('model.cancel', { target_id: id }, randomUUID()).catch(() => {});
      }
      // Teardown is supervised per worker. A late acknowledgement must not
      // close the host or drop the reservations of unrelated instances.
      // The worker exit event still reaches its instance listener.
      result.reject(error);
    };
    const timer = setTimeout(() => {
      cancel(new ServerError(504, 'runtime_timeout', op + ' timed out'));
    }, timeout);
    const track = op === 'engine.load' ? watchLoadProgress(timer) : undefined;
    const abort = () => {
      cancel(errorReason(signal?.reason, 'Host request aborted'));
    };
    this.pending.set(id, (frame) => {
      if (frame instanceof Error) {
        result.reject(frame);
        return;
      }
      if (frame.type === 'load_progress') {
        if (!track?.(frame)) {
          cancel(failure('Invalid load progress'));
          return;
        }
        return listener?.(frame);
      }
      if (frame.type === 'log') return listener?.(frame);
      if (frame.type === 'error') {
        const error = frame.error;
        result.reject(
          new ServerError(
            Number(error?.status_code ?? 502),
            typeof error?.code === 'string' ? error.code : 'runtime_error',
            typeof error?.message === 'string' ? error.message : 'Host request failed',
          ),
        );
        return;
      }
      const data = frame.data as Json;
      if (frame.type !== 'result' || !data || typeof data !== 'object')
        throw failure('Invalid host response');
      if (op === 'engine.load' && listener) {
        if (typeof data.instance_id !== 'string' || !Number.isInteger(data.pid))
          throw failure('Invalid instance');
        this.instances.set(data.instance_id, listener);
        this.workers.set(data.instance_id, Number(data.pid));
      }
      result.resolve(data);
    });
    try {
      signal?.addEventListener('abort', abort, { once: true });
      void this.send(op, params, id).catch(result.reject);
      return await result.promise;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', abort);
      this.pending.delete(id);
    }
  }

  async close() {
    this.fail(failure('Host closed'));
    const timer = setTimeout(() => this.child?.kill('SIGKILL'), 5000);
    try {
      await this.exited;
    } finally {
      clearTimeout(timer);
    }
    for (let retry = 0; this.workers.size && retry < 100; retry++) {
      for (const [id, pid] of this.workers) {
        try {
          process.kill(pid, 0);
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code === 'ESRCH') this.workers.delete(id);
        }
      }
      if (this.workers.size) await new Promise((resolve) => setTimeout(resolve, 50));
    }
    if (this.workers.size) throw failure('Previous workers have not exited');
  }
}
