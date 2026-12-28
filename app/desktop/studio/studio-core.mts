import { isRecord } from '../../contracts/api/protocol.ts';
import { setTimeout as delay } from 'node:timers/promises';
import { DatabaseSync } from 'node:sqlite';
import { join, toNamespacedPath } from 'node:path';
import { CATALOG_FILE, CATALOG_ID } from '../../inference/data-dir.ts';
import {
  clientOriginForListener,
  normalizeHost,
  normalizedHttpUrl,
  DEFAULT_STUDIO_PORT,
  LOOPBACK_HOST,
} from '../../contracts/rules/network.ts';
import type { Abortable } from 'node:events';
import type { ChildProcess, SpawnOptions } from 'node:child_process';
import {
  engineEnvironment,
  packagedRuntime,
  usableProgram,
  type FileSystemAccess,
  type RuntimeLookup,
} from '../common/runtime.ts';
import type { Writable } from 'node:stream';
import type { StudioConfig, StudioStatus } from '../../contracts/desktop/studio.ts';

export type ServerIdentity = NonNullable<StudioStatus['server']>;
type ServerRequest = RequestInit & { signal: AbortSignal };
type ServerFetch = (url: string, init: ServerRequest) => Promise<Response>;
type ConfigStore = FileSystemAccess & { dataDir: string };
interface ResourcePaths {
  execPath: string;
  resourceDir: string;
}

interface StudioState {
  lock: ReturnType<typeof createLock>;
  serverChild: ChildProcess | null;
  serverInput: { url: string; pid: number | undefined; instanceId: string; stdin: Writable } | null;
  serverExited: number | null;
  externalServer: { url: string; identity: ServerIdentity } | null;
}

interface StatusDependencies {
  state: StudioState;
  fetchImpl: ServerFetch;
  expectedVersion: string;
}

export interface CoreDependencies
  extends StatusDependencies, Omit<RuntimeLookup, keyof ResourcePaths> {
  spawn: (program: string, args: string[], options: SpawnOptions) => ChildProcess;
  paths: ResourcePaths & { dataDir: string; serverDir?: string };
  env: NodeJS.ProcessEnv;
  randomUUID(): string;
  origin?: string;
  pathSeparator?: string;
}

export const CONFIG_FILE = 'studio.json';
export const LOG_FILE = 'tyloinfer-server.log';
export const LOG_ROTATE_BYTES = 16 * 1024 * 1024;

const STARTUP_TIMEOUT_MS = 30 * 60 * 1000;

export function defaultConfig(): StudioConfig {
  return {
    mode: 'local',
    remote_url: `http://${LOOPBACK_HOST}:${DEFAULT_STUDIO_PORT}`,
    local_service_port: DEFAULT_STUDIO_PORT,
  };
}

export function validateConfig(config: StudioConfig) {
  const next = { ...config };
  next.remote_url = normalizedHttpUrl(next.remote_url ?? '', 'remote_url');
  const port = next.local_service_port;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error('local_service_port must be greater than zero');
  }
  next.mode = next.mode === 'remote' ? 'remote' : 'local';
  return next;
}

type CatalogStore = FileSystemAccess & {
  paths: { dataDir: string; serverDir?: string };
};

type ConnectionDependencies = StatusDependencies & CatalogStore;

function catalogPath({ paths }: CatalogStore) {
  return join(paths.serverDir ?? paths.dataDir, CATALOG_FILE);
}

function listenerHost(database: DatabaseSync) {
  const value = database.prepare("SELECT value FROM settings WHERE key='listener'").get()?.value;
  const parsed: unknown = typeof value === 'string' ? JSON.parse(value) : undefined;
  return isRecord(parsed) ? parsed.host : undefined;
}

function savedListenerHost(path: string) {
  const database = new DatabaseSync(toNamespacedPath(path), { readOnly: true });
  try {
    database.exec('PRAGMA busy_timeout=1000');
    const host = listenerHost(database);
    if (typeof host === 'string' && host.trim() && /^[a-z0-9.:[\]_-]+$/i.test(host.trim()))
      return normalizeHost(host);
  } finally {
    database.close();
  }
}

function serviceUrl(deps: ConnectionDependencies, config: StudioConfig) {
  if (config.mode === 'remote') return config.remote_url;
  if (deps.state.serverInput) return deps.state.serverInput.url;
  let host;
  try {
    host = savedListenerHost(catalogPath(deps));
  } catch {
    /* A missing, busy or unreadable catalog must not prevent a status probe. */
  }
  return clientOriginForListener(host ?? LOOPBACK_HOST, config.local_service_port);
}

export function saveLocalPort(deps: CatalogStore, config: StudioConfig, liveUrl: string) {
  // Only the managed server initializes the catalog. Never adopt a foreign database.
  const path = catalogPath(deps);
  if (!deps.fs.existsSync(path)) throw new Error('Missing managed server catalog');
  const database = new DatabaseSync(toNamespacedPath(path));
  try {
    database.exec('PRAGMA busy_timeout=5000; BEGIN IMMEDIATE');
    if (database.prepare('PRAGMA application_id').get()?.application_id !== CATALOG_ID)
      throw new Error('Unexpected managed server catalog');
    const host = listenerHost(database) ?? normalizeHost(new URL(liveUrl).hostname);
    database
      .prepare(
        "INSERT INTO settings(key,value) VALUES('listener',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
      )
      .run(JSON.stringify({ host, port: config.local_service_port }));
    saveConfig({ fs: deps.fs, dataDir: deps.paths.dataDir }, config);
    database.exec('COMMIT');
  } finally {
    database.close(); // SQLite rolls back an uncommitted change on close.
  }
}

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function validateServerIdentity(
  value: unknown,
  expectedVersion: string,
): asserts value is ServerIdentity {
  const server = value as Partial<ServerIdentity> | null;
  if (server?.status !== 'ok' || server.version !== expectedVersion) {
    const version = server?.version || 'unknown';
    throw new Error(
      `Incompatible TyloInfer Server (version ${version}). Update the server or stop it so Studio can start its bundled backend.`,
    );
  }
  if (
    typeof server.server !== 'string' ||
    !UUID_PATTERN.test(server.server) ||
    typeof server.pid !== 'number' ||
    !Number.isInteger(server.pid) ||
    server.pid <= 0
  ) {
    throw new Error(
      'TyloInfer Server returned an invalid instance identity. Update or restart the server.',
    );
  }
}

export function loadConfig({ fs, dataDir }: ConfigStore) {
  const path = `${dataDir}/${CONFIG_FILE}`;
  if (!fs.existsSync(path)) return defaultConfig();
  return validateConfig(JSON.parse(fs.readFileSync(path, 'utf8')) as StudioConfig);
}

export function saveConfig({ fs, dataDir }: ConfigStore, config: StudioConfig) {
  fs.mkdirSync(dataDir, { recursive: true, mode: 0o700 });
  fs.writeFileSync(`${dataDir}/${CONFIG_FILE}`, `${JSON.stringify(config, null, 2)}\n`);
}

export function startupFailure(
  { fs }: FileSystemAccess,
  logPath: string,
  offset: number,
  summary: string,
) {
  let detail = '';
  try {
    const size = fs.statSync(logPath).size;
    const start = Math.max(offset, Math.max(0, size - 8192));
    const handle = fs.openSync(logPath, 'r');
    try {
      const buffer = Buffer.alloc(Math.min(8192, Math.max(0, size - start)));
      fs.readSync(handle, buffer, 0, buffer.length, start);
      detail = buffer.toString('utf8').trim();
    } finally {
      fs.closeSync(handle);
    }
  } catch {
    /* missing log keeps summary only */
  }
  if (!detail) return `${summary}\nServer log: ${logPath}`;
  return `${summary}\n\n${detail}\n\nServer log: ${logPath}`;
}

export function openLog({ fs }: FileSystemAccess, path: string) {
  try {
    if (fs.statSync(path).size >= LOG_ROTATE_BYTES) {
      const backup = `${path}.1`;
      if (fs.existsSync(backup)) fs.rmSync(backup);
      fs.renameSync(path, backup);
    }
  } catch {
    /* missing file is fine */
  }
  return fs.openSync(path, 'a');
}

export async function fetchJson(
  fetchImpl: ServerFetch,
  url: string,
  timeoutMs: number,
  init: RequestInit = {},
) {
  return fetchImpl(url, { ...init, signal: AbortSignal.timeout(timeoutMs) });
}

interface ProbeOptions {
  timeoutMs: number;
  expectedVersion: string;
}

export async function probeServer(
  fetchImpl: ServerFetch,
  baseUrl: string,
  { timeoutMs, expectedVersion }: ProbeOptions,
) {
  const response = await fetchJson(fetchImpl, `${baseUrl}/health`, timeoutMs, {
    redirect: 'error',
  }).catch(() => null);
  if (!response) return null;
  if (!response.ok) {
    throw new Error(
      `The service at ${baseUrl} did not provide a healthy TyloInfer Server identity.`,
    );
  }
  const server: unknown = await response.json().catch(() => {
    throw new Error('TyloInfer Server returned an invalid instance identity.');
  });
  validateServerIdentity(server, expectedVersion);
  return server;
}

export function resolveServerProgram({
  fs,
  platform,
  execPath,
  resourceDir,
  development = false,
}: RuntimeLookup) {
  const suffix = platform === 'win32' ? '.exe' : '';
  const directory = `${resourceDir}/tyloinfer-server`;
  const program = `${directory}/node${suffix}`;
  const entry = `${directory}/dist/main.js`;
  if ([program, entry].every((file) => usableProgram({ fs }, file, execPath))) {
    return { program, entry };
  }
  const source = `${resourceDir}/server/main.ts`;
  if (development && fs.existsSync(source)) return { program: `node${suffix}`, entry: source };
  throw new Error('The package is missing TyloInfer Server or its Node runtime.');
}

export function createLock() {
  let tail = Promise.resolve();
  return {
    async use<T>(fn: () => T | Promise<T>) {
      const previous = tail;
      let release!: () => void;
      tail = new Promise((done) => {
        release = done;
      });
      await previous;
      try {
        return await fn();
      } finally {
        release();
      }
    },
  };
}

export function createStudioState(): StudioState {
  return {
    lock: createLock(),
    serverChild: null,
    serverInput: null,
    serverExited: null,
    externalServer: null, // { url, identity }
  };
}

export function ownsServer(state: StudioState, server: ServerIdentity) {
  return Boolean(
    state.serverInput &&
    server.pid === state.serverInput.pid &&
    server.server === state.serverInput.instanceId,
  );
}

export function acceptsServer(state: StudioState, url: string, server: ServerIdentity) {
  const accepted = state.externalServer;
  return Boolean(
    accepted &&
    accepted.url === url &&
    accepted.identity.server === server.server &&
    accepted.identity.version === server.version &&
    accepted.identity.pid === server.pid,
  );
}

export function releaseServer(state: StudioState, pid: number | undefined) {
  if (state.serverInput && state.serverInput.pid === pid) {
    try {
      state.serverInput.stdin.end();
    } catch {
      /* already closed */
    }
    state.serverInput = null;
  }
}

export function reapExitedServer(state: StudioState) {
  if (state.serverChild && state.serverExited !== null) {
    releaseServer(state, state.serverChild.pid);
    state.serverChild = null;
    state.serverExited = null;
  }
}

export async function statusFor(
  deps: ConnectionDependencies,
  config: StudioConfig,
): Promise<StudioStatus> {
  const { state, fetchImpl, expectedVersion } = deps;
  reapExitedServer(state);
  const url = serviceUrl(deps, config);
  let server: ServerIdentity | null = null;
  let connectionError: string | null = null;
  try {
    server = await probeServer(fetchImpl, url, { timeoutMs: 2000, expectedVersion });
  } catch (error) {
    connectionError = error instanceof Error ? error.message : String(error);
  }
  const owned = server !== null && ownsServer(state, server);
  const accepted = server !== null && acceptsServer(state, url, server);
  let connection: StudioStatus['connection'] = 'offline';
  if (connectionError) connection = 'incompatible';
  else if (owned) connection = 'managed';
  else if (server && accepted) connection = 'external';
  else if (server) connection = 'confirmation_required';
  return {
    config,
    service_url: url,
    reachable: owned || accepted,
    managed_pid: owned ? (server?.pid ?? null) : null,
    connection,
    server,
    connection_error: connectionError,
  };
}

type AuthenticatedRequest = RequestInit & { headers: Record<string, string> };

function withCredential(init: AuthenticatedRequest, token?: string) {
  const trimmed = String(token || '').trim();
  if (!trimmed) return init;
  return { ...init, headers: { ...init.headers, Authorization: `Bearer ${trimmed}` } };
}

interface StudioRequest {
  method: string;
  url: string;
  token?: string;
  serverId?: string;
  body?: unknown;
  timeoutMs?: number;
}

export async function studioFetchJson(
  deps: Pick<StatusDependencies, 'fetchImpl'>,
  { method, url, token, serverId, body, timeoutMs = 10000 }: StudioRequest,
) {
  const { fetchImpl } = deps;
  const headers: Record<string, string> = {};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (serverId) headers['X-TyloInfer-Server'] = serverId;
  const init: RequestInit & { headers: Record<string, string> } = {
    method,
    headers,
    redirect: 'error',
  };
  if (body !== undefined) init.body = JSON.stringify(body);
  const response = await fetchJson(fetchImpl, url, timeoutMs, withCredential(init, token));
  return response;
}

function startupListener(
  { fs }: FileSystemAccess,
  path: string,
  offset: number,
  instanceId: string,
) {
  let partial = '';
  const buffer = Buffer.alloc(8192);
  return () => {
    const file = fs.openSync(path, 'r');
    try {
      const end = fs.fstatSync(file).size;
      while (offset < end) {
        const count = fs.readSync(file, buffer, 0, Math.min(buffer.length, end - offset), offset);
        if (!count) break;
        offset += count;
        const lines = (partial + buffer.toString('utf8', 0, count)).split('\n');
        partial = lines.pop()!;
        for (const line of lines) {
          if (!line.startsWith('{')) continue;
          let message: unknown;
          try {
            message = JSON.parse(line);
          } catch {
            continue;
          }
          if (!isRecord(message) || message.event !== 'listening' || message.server !== instanceId)
            continue;
          const host = message.host;
          const port = message.port;
          if (
            typeof host !== 'string' ||
            !host.trim() ||
            typeof port !== 'number' ||
            !Number.isInteger(port) ||
            port < 1 ||
            port > 65535
          )
            throw new Error('Invalid server listening address');
          return clientOriginForListener(host, port);
        }
      }
    } finally {
      fs.closeSync(file);
    }
  };
}

export async function startLocal(
  deps: CoreDependencies,
  config: StudioConfig,
  { signal }: Abortable = {},
): Promise<StudioStatus> {
  const { fs, state, spawn, fetchImpl, expectedVersion, paths, platform } = deps;
  reapExitedServer(state);
  const url = serviceUrl(deps, config);
  signal?.throwIfAborted();
  const existing = await probeServer(fetchImpl, url, { timeoutMs: 500, expectedVersion });
  if (existing) {
    if (!ownsServer(state, existing)) {
      throw new Error(
        'An independently managed TyloInfer Server is already running. Connect to it explicitly, or stop it before starting Studio\u2019s backend.',
      );
    }
    return statusFor(deps, config);
  }
  if (state.serverInput) {
    throw new Error(
      'Studio\u2019s server is already starting or unavailable. Retry after it stops; a second backend will not be launched.',
    );
  }

  const dataDir = paths.serverDir ?? paths.dataDir;
  const { program, entry } = resolveServerProgram({
    fs,
    platform,
    ...paths,
    development: deps.development,
  });
  fs.mkdirSync(dataDir, { recursive: true, mode: 0o700 });
  const logPath = `${dataDir}/${LOG_FILE}`;
  const instanceId = deps.randomUUID();
  const args = [
    entry,
    '--exit-on-stdin-close',
    '--id',
    instanceId,
    '--data-dir',
    dataDir,
    '--port',
    String(config.local_service_port),
  ];
  if (deps.origin) args.push('--origin', deps.origin);
  const runtime = packagedRuntime({ fs, platform, ...paths, development: deps.development });
  if (runtime) args.push('--runtime', runtime);
  const env = engineEnvironment({
    fs,
    platform,
    pathSeparator: deps.pathSeparator || ':',
    baseEnv: deps.env,
    resourceDir: paths.resourceDir,
    execPath: paths.execPath,
    runtimePath: runtime,
  });

  const logFd = openLog({ fs }, logPath);
  let logOffset: number;
  let child: ChildProcess;
  try {
    logOffset = fs.fstatSync(logFd).size;
    child = spawn(program, args, {
      cwd: dataDir,
      env,
      stdio: ['pipe', logFd, logFd],
      detached: true, // keep the server alive across Studio restarts; stdin EOF stops it
      windowsHide: true,
    });
  } finally {
    fs.closeSync(logFd);
  }
  state.serverChild = child;
  state.serverExited = null;
  const stdin = child.stdin!;
  state.serverInput = { url, pid: child.pid, instanceId, stdin };
  stdin.on('error', () => {
    /* EPIPE once the server exits: stdin EOF is the stop signal */
  });
  let failure: Error | undefined;
  function checkStartup() {
    signal?.throwIfAborted();
    if (failure) throw failure;
  }
  child.once('exit', (code) => {
    if (state.serverChild === child) state.serverExited = code ?? -1;
    failure = new Error(`TyloInfer Server could not start (exit ${code ?? -1}).`);
  });
  child.on('error', (error) => {
    if (state.serverChild === child) state.serverExited = -1;
    failure = new Error(`failed to start TyloInfer Server: ${error.message}`);
  });
  try {
    const listening = startupListener({ fs }, logPath, logOffset, instanceId);
    const deadline = Date.now() + STARTUP_TIMEOUT_MS;
    let announced = false;
    while (Date.now() < deadline) {
      checkStartup();
      if (state.serverInput?.instanceId !== instanceId)
        throw new Error('TyloInfer Server stopped during startup.');
      if (!announced) {
        const origin = listening();
        if (origin) {
          state.serverInput.url = origin;
          announced = true;
        }
      }
      // Older servers can be identified on the configured endpoint without a log event.
      const status = await statusFor(deps, config);
      checkStartup();
      if (status.connection === 'managed') return status;
      if (announced && status.connection !== 'offline')
        throw new Error(
          status.connection_error ?? 'Studio could not confirm the new server identity.',
        );
      await delay(100, undefined, { signal });
    }
    throw new Error('TyloInfer Server did not become ready within 30 minutes.');
  } catch (error) {
    releaseServer(state, child.pid);
    if (state.serverChild === child) {
      state.serverChild = null;
      state.serverExited = null;
    }
    if (signal?.aborted || !(error instanceof Error)) throw error;
    throw new Error(startupFailure({ fs }, logPath, logOffset, error.message), { cause: error });
  }
}

export async function stopOwnedServer(state: StudioState, { timeoutMs = 30000 } = {}) {
  const child = state.serverChild;
  if (!child) return;
  releaseServer(state, child.pid);
  if (state.serverExited === null) {
    await new Promise<void>((resolve) => {
      const done = () => {
        clearTimeout(timer);
        child.removeListener('exit', done);
        resolve();
      };
      const timer = setTimeout(done, timeoutMs);
      child.once('exit', done);
    });
  }
  if (state.serverExited === null) {
    throw new Error(
      'TyloInfer Server did not stop within 30 seconds; finish active requests and retry',
    );
  }
  state.serverChild = null;
  state.serverExited = null;
}

export async function connectExisting(deps: ConnectionDependencies, serverId: string, pid: number) {
  const { fs, state, fetchImpl, expectedVersion } = deps;
  await state.lock.use(async () => {
    const config = loadConfig({ fs, dataDir: deps.paths.dataDir });
    const url = serviceUrl(deps, config);
    const server = await probeServer(fetchImpl, url, { timeoutMs: 2000, expectedVersion });
    if (!server) throw new Error('The server stopped before connecting. Refresh and try again.');
    if (server.server !== serverId || server.pid !== pid) {
      throw new Error(
        'The server instance changed. Refresh and confirm the new server before connecting.',
      );
    }
    state.externalServer = { url, identity: server };
  });
}

export async function configure(deps: CoreDependencies, rawConfig: StudioConfig) {
  const { fs, state } = deps;
  const config = validateConfig(rawConfig);
  return state.lock.use(async () => {
    const store = { fs, dataDir: deps.paths.dataDir };
    const previous = loadConfig(store);
    if (
      config.mode === 'local' &&
      previous.mode === 'local' &&
      previous.local_service_port !== config.local_service_port
    ) {
      const status = await statusFor(deps, previous);
      if (status.connection === 'external' || status.connection === 'confirmation_required')
        throw new Error(
          'This server is managed outside Studio. Change its port through its own service settings.',
        );
      if (status.connection === 'managed') {
        saveLocalPort(deps, config, status.service_url);
        return { ...status, config };
      }
      if (state.serverChild) await stopOwnedServer(state);
    }
    let status = await statusFor(deps, config);
    if (config.mode === 'local' && status.connection === 'offline')
      status = await startLocal(deps, config);
    if (status.connection === 'managed') saveLocalPort(deps, config, status.service_url);
    else if (config.mode === 'local' && status.connection === 'incompatible')
      return { ...status, config: previous };
    else saveConfig(store, config);
    return status;
  });
}

export const TRUSTED_EXTERNAL_HOSTS = new Set([
  'github.com',
  'www.github.com',
  'huggingface.co',
  'www.huggingface.co',
  'modelscope.cn',
  'www.modelscope.cn',
  'www.deepseek.com',
  'opencode.ai',
  'code.claude.com',
  'openclaw.ai',
]);

export function trustedExternalUrl(value: string) {
  const parsed = new URL(value);
  const host = parsed.hostname.toLowerCase();
  if (
    parsed.protocol !== 'https:' ||
    parsed.username ||
    parsed.password ||
    (parsed.port && parsed.port !== '443') ||
    !TRUSTED_EXTERNAL_HOSTS.has(host)
  ) {
    throw new Error('external links are limited to trusted TyloInfer model and release hosts');
  }
  return parsed.toString();
}
