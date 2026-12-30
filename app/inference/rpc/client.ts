import { spawn, type ChildProcess } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { setTimeout as delay } from 'node:timers/promises';
import { isRecord } from '../../contracts/api/protocol.ts';
import { join } from 'node:path';
import { waitWithSignal } from '../wait.ts';
import {
  credentials,
  Metadata,
  status,
  type CallOptions,
  type ClientDuplexStream,
  type ClientReadableStream,
  type ClientUnaryCall,
  type ServiceError,
} from '@grpc/grpc-js';
import type {
  HardwareSnapshot,
  ModelInspection,
  TelemetryEvent,
} from '../../contracts/generated/plan.ts';
import { ErrorCode, ErrorDetail, type LeasePing, type LeasePong } from './generated/common.ts';
import { HostControlServiceClient, HostInferenceServiceClient } from './generated/host.ts';
import type { DecodeTokensResponse, PlanModelRequest, PlanResult } from './generated/plan.ts';
import { ServerError } from '../errors.ts';

const messageLimit = 64 * 1024 * 1024;
const startupTimeoutMs = 15_000;
const requestTimeoutMs = 30_000;
const shutdownTimeoutMs = 5_000;
const endpointRetryCodes = new Set(['ENOENT', 'EPERM', 'EACCES', 'EBUSY']);

export interface HostRpcClientOptions {
  workerBin?: string;
  logLevel?: string;
}

export interface InspectModelOptions {
  pageSize?: number;
  pageToken?: string;
  companionPaths?: string[];
  configPath?: string;
  analysis?: boolean;
  signal?: AbortSignal;
}

type Endpoint = { target: string; token?: string };
type UnaryCall<TResponse> = (
  metadata: Metadata,
  options: CallOptions,
  callback: (error: ServiceError | null, response: TResponse) => void,
) => ClientUnaryCall;

function connectionFailure(message: string): ServerError {
  return new ServerError(503, 'host_connection', message);
}

function errorCodeName(code: number): string {
  const name = Object.entries(ErrorCode).find(
    ([key, value]) => key !== 'UNRECOGNIZED' && value === code,
  )?.[0];
  return name ? name.replace(/^ERROR_CODE_/, '').toLowerCase() : 'host_error';
}

function statusCode(code: status): number {
  switch (code) {
    case status.INVALID_ARGUMENT:
      return 400;
    case status.UNAUTHENTICATED:
      return 401;
    case status.PERMISSION_DENIED:
      return 403;
    case status.NOT_FOUND:
      return 404;
    case status.ALREADY_EXISTS:
      return 409;
    case status.FAILED_PRECONDITION:
      return 422;
    case status.RESOURCE_EXHAUSTED:
      return 429;
    case status.CANCELLED:
      return 499;
    case status.DEADLINE_EXCEEDED:
      return 504;
    case status.UNAVAILABLE:
      return 503;
    default:
      return 502;
  }
}

function mapGrpcError(error: ServiceError): ServerError {
  const trailer = error.metadata
    .get('tyloi-error-bin')
    .find((value): value is Buffer => Buffer.isBuffer(value));
  if (trailer) {
    try {
      const detail = ErrorDetail.decode(trailer);
      const reason = detail.metadata.reason;
      if (detail.code === ErrorCode.ERROR_CODE_INVALID_SPEC && reason)
        return new ServerError(
          error.code === status.UNAVAILABLE ? 503 : 422,
          reason,
          detail.message,
        );
      if (detail.code !== ErrorCode.ERROR_CODE_UNSPECIFIED)
        return new ServerError(statusCode(error.code), errorCodeName(detail.code), detail.message);
      if (detail.message)
        return new ServerError(
          statusCode(error.code),
          error.code === status.UNAVAILABLE
            ? 'host_connection'
            : `grpc_${status[error.code]?.toLowerCase() ?? 'unknown'}`,
          detail.message,
        );
    } catch {
      // A malformed trailer must not hide the transport failure.
    }
  }
  if (error.code === status.UNAVAILABLE)
    return new ServerError(503, 'host_connection', error.details || 'Host unavailable');
  return new ServerError(
    statusCode(error.code),
    `grpc_${status[error.code]?.toLowerCase() ?? 'unknown'}`,
    error.details,
  );
}

function endpointFromFile(value: unknown, pid: number): Endpoint {
  if (!isRecord(value)) throw connectionFailure('Invalid host endpoint file');
  const endpoint = value.endpoint;
  const token = value.token;
  const endpointPid = value.pid;
  if (
    typeof endpoint !== 'string' ||
    !/^127\.0\.0\.1:(?:[1-9]\d{0,4})$/.test(endpoint) ||
    typeof token !== 'string' ||
    !/^[0-9a-f]{64}$/i.test(token) ||
    !Number.isInteger(endpointPid) ||
    endpointPid !== pid ||
    value.protocol_version !== 1
  )
    throw connectionFailure('Invalid host endpoint file');
  const port = Number(endpoint.slice(endpoint.indexOf(':') + 1));
  if (port > 65_535) throw connectionFailure('Invalid host endpoint file');
  return { target: endpoint, token };
}

function signalReason(signal: AbortSignal): Error {
  const reason: unknown = signal.reason;
  return reason instanceof Error
    ? reason
    : new DOMException('The operation was aborted', 'AbortError');
}

export class HostRpcClient {
  private readonly options: HostRpcClientOptions;
  private executable?: string;
  private environment?: NodeJS.ProcessEnv;
  private starting?: Promise<void>;
  private child?: ChildProcess;
  private control?: HostControlServiceClient;
  private inference?: HostInferenceServiceClient;
  private lease?: ClientDuplexStream<LeasePing, LeasePong>;
  private directory?: string;
  private token?: string;
  private failure?: ServerError;
  private leaseConnected = false;
  private closing = false;
  private exited?: Promise<void>;
  private stopping?: Promise<void>;
  private closePromise?: Promise<void>;

  constructor(options: HostRpcClientOptions = {}) {
    this.options = options;
  }

  get pid(): number | undefined {
    return this.child?.pid;
  }

  async start(executable: string, environment?: NodeJS.ProcessEnv, signal?: AbortSignal) {
    if (this.closing) throw connectionFailure('Host client closed');
    if (this.starting) return this.starting;
    if (this.control && !this.failure) throw connectionFailure('Host client already started');
    this.executable = executable;
    this.environment = environment;
    this.starting = this.startHost(executable, environment, signal).finally(() => {
      this.starting = undefined;
    });
    return this.starting;
  }

  private async startHost(
    executable: string,
    environment?: NodeJS.ProcessEnv,
    signal?: AbortSignal,
  ): Promise<void> {
    signal?.throwIfAborted();
    if (this.failure) {
      await this.stopping;
      this.failure = undefined;
      this.child = undefined;
      this.exited = undefined;
      await this.clearDirectory();
    }
    const directory = await mkdtemp(
      join(process.platform === 'win32' ? tmpdir() : '/tmp', 'tylo-host-'),
    );
    if (this.closing || signal?.aborted) {
      await rm(directory, { recursive: true, force: true });
      signal?.throwIfAborted();
      throw connectionFailure('Host client closed');
    }
    this.directory = directory;
    const endpointFile = join(directory, 'host.endpoint.json');
    const unixSocket = join(directory, 'host.sock');
    const args =
      process.platform === 'win32'
        ? ['--listen', '127.0.0.1:0', '--endpoint-file', endpointFile]
        : ['--listen', `unix://${unixSocket}`];
    if (this.options.workerBin) args.push('--worker-bin', this.options.workerBin);
    if (this.options.logLevel) args.push('--log-level', this.options.logLevel);

    try {
      const child = (this.child = spawn(executable, args, {
        env: { ...process.env, ...environment },
        stdio: ['ignore', 'ignore', 'inherit'],
        windowsHide: true,
      }));
      const exited = Promise.withResolvers<void>();
      this.exited = exited.promise;
      child.on('error', (error) => {
        if (this.child !== child) return;
        const failure = connectionFailure(`Host process failed to start: ${error.message}`);
        if (!this.closing) this.markFailed(failure);
        exited.resolve();
      });
      child.on('close', () => {
        if (this.child === child && !this.closing)
          this.markFailed(connectionFailure('Native host exited'));
        exited.resolve();
      });
      const endpoint =
        process.platform === 'win32'
          ? await this.readEndpoint(child, endpointFile, signal)
          : { target: `unix://${unixSocket}` };
      if (this.closing) throw connectionFailure('Host client closed');
      signal?.throwIfAborted();
      this.token = endpoint.token;
      const channelOptions = {
        'grpc.use_local_subchannel_pool': 1,
        'grpc.max_receive_message_length': messageLimit,
        'grpc.max_send_message_length': messageLimit,
        'grpc.keepalive_time_ms': 30_000,
        'grpc.keepalive_timeout_ms': 10_000,
        'grpc.keepalive_permit_without_calls': 1,
        'grpc.http2.max_pings_without_data': 0,
      };
      this.control = new HostControlServiceClient(
        endpoint.target,
        credentials.createInsecure(),
        channelOptions,
      );
      this.inference = new HostInferenceServiceClient(
        endpoint.target,
        credentials.createInsecure(),
        channelOptions,
      );
      await this.attachLease(signal);
    } catch (error) {
      this.resetConnections();
      await this.stopHost();
      await this.clearDirectory();
      throw error;
    }
  }

  async getHardware(signal?: AbortSignal): Promise<HardwareSnapshot> {
    return this.unary<HardwareSnapshot>(
      (metadata, options, callback) =>
        this.requireControl().getHardware({}, metadata, options, callback),
      signal,
    );
  }

  async inspectModel(
    modelPath: string,
    options: InspectModelOptions = {},
  ): Promise<ModelInspection> {
    const { signal, ...requestOptions } = options;
    const request = {
      modelPath,
      ...requestOptions,
      companionPaths: requestOptions.companionPaths ?? [],
    };
    return this.unary<ModelInspection>(
      (metadata, settings, callback) =>
        this.requireControl().inspectModel(request, metadata, settings, callback),
      signal,
    );
  }

  async planModel(request: PlanModelRequest, signal?: AbortSignal): Promise<PlanResult> {
    return this.unary<PlanResult>(
      (metadata, settings, callback) =>
        this.requireControl().planModel(request, metadata, settings, callback),
      signal,
    );
  }

  async decodeTokens(
    modelPath: string,
    tokenIds: readonly (number | bigint)[],
    signal?: AbortSignal,
  ): Promise<string> {
    const request = {
      modelPath,
      tokenIds: tokenIds.map((token) => {
        if (typeof token === 'number' && !Number.isSafeInteger(token))
          throw new RangeError('Token IDs must be safe integers');
        const id = BigInt(token);
        if (id !== BigInt.asIntN(64, id)) throw new RangeError('Token IDs must fit int64');
        return id;
      }),
    };
    const response = await this.unary<DecodeTokensResponse>(
      (metadata, settings, callback) =>
        this.requireControl().decodeTokens(request, metadata, settings, callback),
      signal,
    );
    return response.text;
  }

  async watchTelemetry(
    listener: (event: TelemetryEvent) => void,
    signal: AbortSignal,
    intervalMs?: number,
  ): Promise<void> {
    signal.throwIfAborted();
    await this.ensureStarted(signal);
    signal.throwIfAborted();
    const client = this.requireControl();
    const request = { instanceIds: [], ...(intervalMs === undefined ? {} : { intervalMs }) };
    const stream: ClientReadableStream<TelemetryEvent> = client.watchTelemetry(
      request,
      this.metadata(),
    );
    await new Promise<void>((resolve, reject) => {
      let settled = false;
      const abort = () => {
        finish(signalReason(signal));
        stream.cancel();
      };
      const finish = (error?: Error) => {
        if (settled) return;
        settled = true;
        signal.removeEventListener('abort', abort);
        if (error === undefined) resolve();
        else reject(error);
      };
      stream.on('data', (event: TelemetryEvent) => {
        if (settled) return;
        try {
          listener(event);
        } catch (error) {
          stream.cancel();
          finish(error instanceof Error ? error : new Error(String(error)));
        }
      });
      stream.on('error', (error: ServiceError) => finish(mapGrpcError(error)));
      stream.on('end', () => finish());
      signal.addEventListener('abort', abort, { once: true });
    });
  }

  async close(): Promise<void> {
    if (this.closePromise) return this.closePromise;
    this.closePromise = (async () => {
      this.closing = true;
      const graceful = this.leaseConnected;
      this.leaseConnected = false;
      if (this.lease) this.lease.end();
      this.lease = undefined;
      await this.stopHost(graceful);
      this.resetConnections();
      this.child = undefined;
      this.failure = undefined;
      await this.clearDirectory();
    })();
    return this.closePromise;
  }

  private requireControl(): HostControlServiceClient {
    if (this.failure) throw this.failure;
    if (this.closing) throw connectionFailure('Host client closed');
    if (!this.control) throw connectionFailure('Host client is not started');
    return this.control;
  }

  private async ensureStarted(signal?: AbortSignal): Promise<void> {
    if (this.closing) throw connectionFailure('Host client closed');
    if (this.starting) {
      await waitWithSignal(this.starting, signal);
      signal?.throwIfAborted();
      return;
    }
    if (this.control && !this.failure) return;
    if (!this.executable) {
      throw this.failure ?? connectionFailure('Host client is not started');
    }
    await waitWithSignal(this.start(this.executable, this.environment), signal);
    signal?.throwIfAborted();
  }

  private metadata(): Metadata {
    const metadata = new Metadata({ waitForReady: true });
    if (this.token) metadata.set('authorization', `Bearer ${this.token}`);
    return metadata;
  }

  private async unary<TResponse>(
    invoke: UnaryCall<TResponse>,
    signal?: AbortSignal,
  ): Promise<TResponse> {
    signal?.throwIfAborted();
    await this.ensureStarted(signal);
    signal?.throwIfAborted();
    const result = Promise.withResolvers<TResponse>();
    const call = invoke(
      this.metadata(),
      { deadline: Date.now() + requestTimeoutMs },
      (error, response) => {
        if (error) result.reject(mapGrpcError(error));
        else result.resolve(response);
      },
    );
    const abort = () => {
      call.cancel();
      result.reject(signalReason(signal!));
    };
    signal?.addEventListener('abort', abort, { once: true });
    try {
      return await result.promise;
    } finally {
      signal?.removeEventListener('abort', abort);
    }
  }

  private async attachLease(signal?: AbortSignal): Promise<void> {
    const client = this.requireControl();
    const lease = (this.lease = client.attachOwnerLease(this.metadata()));
    const ready = Promise.withResolvers<void>();
    let readyReceived = false;
    const timer = setTimeout(() => {
      lease.cancel();
      ready.reject(connectionFailure('Timed out waiting for host lease'));
    }, startupTimeoutMs);
    const abort = () => {
      lease.cancel();
      ready.reject(signalReason(signal!));
    };
    const handleFailure = (failure: ServerError) => {
      if (!readyReceived) ready.reject(this.failure ?? failure);
      else if (this.lease === lease) this.markFailed(failure);
    };
    const onError = (error: ServiceError) => handleFailure(mapGrpcError(error));
    const onEnd = () => handleFailure(connectionFailure('Host lease ended'));
    lease.on('data', (pong: LeasePong) => {
      if (this.lease !== lease) return;
      if (pong.sequence === 1n) {
        readyReceived = true;
        ready.resolve();
      }
    });
    lease.on('error', onError);
    lease.on('end', onEnd);
    signal?.addEventListener('abort', abort, { once: true });
    try {
      lease.write({ sequence: 1n, sentAtUnixMs: BigInt(Date.now()) });
      await ready.promise;
      if (this.failure) throw this.failure;
      this.leaseConnected = true;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', abort);
    }
  }

  private async readEndpoint(
    child: ChildProcess,
    endpointFile: string,
    signal?: AbortSignal,
  ): Promise<Endpoint> {
    const deadline = Date.now() + startupTimeoutMs;
    while (Date.now() < deadline) {
      signal?.throwIfAborted();
      if (this.failure) throw this.failure;
      if (child.exitCode !== null || child.signalCode !== null)
        throw connectionFailure('Native host exited before startup');
      try {
        const data: unknown = JSON.parse(await readFile(endpointFile, 'utf8'));
        if (this.closing) throw connectionFailure('Host client closed');
        if (child.pid === undefined) throw connectionFailure('Native host has no PID');
        return endpointFromFile(data, child.pid);
      } catch (error) {
        if (error instanceof ServerError) throw error;
        if (
          !isRecord(error) ||
          typeof error.code !== 'string' ||
          !endpointRetryCodes.has(error.code)
        )
          throw connectionFailure('Invalid host endpoint file');
        await delay(25, undefined, { signal });
      }
    }
    throw connectionFailure('Timed out waiting for host endpoint');
  }

  private markFailed(error: ServerError): void {
    if (this.failure || this.closing) return;
    this.failure = error;
    this.leaseConnected = false;
    this.resetConnections();
    void this.stopHost();
  }

  private resetConnections(): void {
    const lease = this.lease;
    this.lease = undefined;
    lease?.cancel();
    this.control?.close();
    this.inference?.close();
    this.control = undefined;
    this.inference = undefined;
    this.token = undefined;
  }

  private async clearDirectory(): Promise<void> {
    const directory = this.directory;
    this.directory = undefined;
    if (directory) await rm(directory, { recursive: true, force: true });
  }

  private async stopHost(graceful = false): Promise<void> {
    if (this.stopping) return this.stopping;
    const child = this.child;
    if (!child?.pid || child.exitCode !== null || child.signalCode !== null) {
      this.child = undefined;
      this.exited = undefined;
      return;
    }
    const exited = this.exited ?? Promise.resolve();
    this.stopping = (async () => {
      if (!graceful) child.kill('SIGTERM');
      let timer: ReturnType<typeof setTimeout> | undefined;
      const timeout = new Promise<void>((resolve) => {
        timer = setTimeout(resolve, shutdownTimeoutMs);
      });
      await Promise.race([exited, timeout]);
      if (timer !== undefined) clearTimeout(timer);
      if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL');
      await exited;
      if (this.child === child) {
        this.child = undefined;
        this.exited = undefined;
      }
    })().finally(() => {
      this.stopping = undefined;
    });
    return this.stopping;
  }
}
