import type { ChildProcess } from 'node:child_process';
import { dirname, join } from 'node:path';
import type { Writable } from 'node:stream';
import type { StudioConfig, StudioStatus } from '../web/shared/platform/studio.ts';

type FileSystem = typeof import('node:fs');
type ServerIdentity = NonNullable<StudioStatus['server']>;
type ServerFetch = (url: string, init: RequestInit & { signal: AbortSignal }) => Promise<Response>;
type ConfigStore = { fs: FileSystem; dataDir: string };
type ResourcePaths = { execPath: string; resourceDir: string };
type RuntimeLookup = ResourcePaths & { fs: FileSystem; platform: NodeJS.Platform; development?: boolean };

interface StudioState {
  lock: ReturnType<typeof createLock>;
  serverChild: ChildProcess | null;
  serverInput: { pid: number | undefined; instanceId: string; stdin: Writable } | null;
  serverExited: number | null;
  externalServer: { url: string; identity: ServerIdentity } | null;
  startupError?: string | null;
}

type StatusDependencies = { state: StudioState; fetchImpl: ServerFetch; expectedVersion: string };

export interface CoreDependencies extends StatusDependencies, Omit<RuntimeLookup, keyof ResourcePaths> {
  net: typeof import('node:net');
  spawn: typeof import('node:child_process').spawn;
  paths: ResourcePaths & { dataDir: string };
  env: NodeJS.ProcessEnv;
  randomUUID(): string;
  origin?: string;
  pathSeparator?: string;
  startupPollMs?: number;
}

export const CONFIG_FILE = 'studio.json';
export const LOG_FILE = 'tyloinfer-server.log';
export const LOG_ROTATE_BYTES = 16 * 1024 * 1024;

export function coreDataDir(app: { getPath(name: 'appData' | 'home'): string }, platform = process.platform, env = process.env) {
  const appId = 'com.tylogi.tyloinfer';
  if (platform === 'win32') return join(env.LOCALAPPDATA || join(dirname(app.getPath('appData')), 'Local'), appId);
  if (platform === 'darwin') return join(app.getPath('appData'), appId);
  return join(env.XDG_DATA_HOME || join(app.getPath('home'), '.local', 'share'), appId);
}
const STARTUP_POLL_ATTEMPTS = 3600;
const STARTUP_POLL_MS = 500;

export function defaultConfig(): StudioConfig {
  return { mode: 'local', remote_url: 'http://127.0.0.1:8090', local_service_port: 8090 };
}

export function normalizedHttpUrl(value: unknown, field: string) {
  const trimmed = String(value).trim().replace(/\/+$/, '');
  let parsed;
  try { parsed = new URL(trimmed); } catch (error) { throw new Error(`invalid ${field}: ${error instanceof Error ? error.message : String(error)}`); }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`${field} must be an HTTP or HTTPS URL`);
  }
  if (!parsed.hostname) throw new Error(`${field} must be an HTTP or HTTPS URL`);
  if (parsed.username || parsed.password) throw new Error(`${field} must not contain credentials`);
  return trimmed;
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

export function localServiceUrl(config: Pick<StudioConfig, 'local_service_port'>) {
  return `http://127.0.0.1:${config.local_service_port}`;
}

export function serviceUrl(config: StudioConfig) {
  return config.mode === 'remote' ? config.remote_url : localServiceUrl(config);
}

export function isLoopbackService(value: string) {
  let url;
  try { url = new URL(value); } catch { return false; }
  const host = url.hostname.toLowerCase();
  if (host === 'localhost') return true;
  if (/^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(host)) return true;
  if (host === '[::1]' || host === '::1') return true;
  return false;
}

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function validateServerIdentity(value: unknown, expectedVersion: string): asserts value is ServerIdentity {
  const server = value as Partial<ServerIdentity> | null;
  if (server?.status !== 'ok' || server.version !== expectedVersion) {
    const version = server?.version || 'unknown';
    throw new Error(`Incompatible TyloInfer Server (version ${version}). Update the server or stop it so Studio can start its bundled backend.`);
  }
  if (typeof server.server !== 'string' || !UUID_PATTERN.test(server.server)
    || typeof server.pid !== 'number' || !Number.isInteger(server.pid) || server.pid <= 0) {
    throw new Error('TyloInfer Server returned an invalid instance identity. Update or restart the server.');
  }
}

export function loadConfig({ fs, dataDir }: ConfigStore) {
  const path = `${dataDir}/${CONFIG_FILE}`;
  if (!fs.existsSync(path)) return defaultConfig();
  return validateConfig(JSON.parse(fs.readFileSync(path, 'utf8')) as StudioConfig);
}

export function saveConfig({ fs, dataDir }: ConfigStore, config: StudioConfig) {
  fs.writeFileSync(`${dataDir}/${CONFIG_FILE}`, `${JSON.stringify(config, null, 2)}\n`);
}

export async function checkLocalPort(net: CoreDependencies['net'], port: number) {
  await new Promise<void>((resolve, reject) => {
    const server = net.createServer();
    server.once('error', (error: NodeJS.ErrnoException) => {
      if (error.code === 'EADDRINUSE') {
        reject(new Error(`The server port ${port} is already in use. Close the other service or choose a different port.`));
      } else if (error.code === 'EACCES') {
        reject(new Error(`Permission denied for the server port ${port}. Choose a different port.`));
      } else {
        reject(new Error(`Could not use the server port ${port}: ${error.message}`));
      }
    });
    server.listen({ host: '127.0.0.1', port }, () => server.close(() => resolve()));
  });
}

export function startupFailure({ fs }: { fs: FileSystem }, logPath: string, offset: number, summary: string) {
  let detail = '';
  try {
    const size = fs.statSync(logPath).size;
    const start = Math.max(offset, Math.max(0, size - 8192));
    const handle = fs.openSync(logPath, 'r');
    try {
      const buffer = Buffer.alloc(Math.min(8192, Math.max(0, size - start)));
      fs.readSync(handle, buffer, 0, buffer.length, start);
      detail = buffer.toString('utf8').trim();
    } finally { fs.closeSync(handle); }
  } catch { /* missing log keeps summary only */ }
  if (!detail) return `${summary}\nServer log: ${logPath}`;
  return `${summary}\n\n${detail}\n\nServer log: ${logPath}`;
}

export function openLog({ fs }: { fs: FileSystem }, path: string) {
  try {
    if (fs.statSync(path).size >= LOG_ROTATE_BYTES) {
      const backup = `${path}.1`;
      if (fs.existsSync(backup)) fs.rmSync(backup);
      fs.renameSync(path, backup);
    }
  } catch { /* missing file is fine */ }
  return fs.openSync(path, 'a');
}

export async function fetchJson(fetchImpl: ServerFetch, url: string, timeoutMs: number, init: RequestInit = {}) {
  return fetchImpl(url, { ...init, signal: AbortSignal.timeout(timeoutMs) });
}

export async function probeServer(fetchImpl: ServerFetch, baseUrl: string, { timeoutMs, expectedVersion }: { timeoutMs: number; expectedVersion: string }) {
  const response = await fetchJson(fetchImpl, `${baseUrl}/health`, timeoutMs, { redirect: 'error' }).catch(() => null);
  if (!response) return null;
  if (!response.ok) {
    throw new Error(`The service at ${baseUrl} did not provide a healthy TyloInfer Server identity.`);
  }
  const server: unknown = await response.json().catch(() => {
    throw new Error('TyloInfer Server returned an invalid instance identity.');
  });
  validateServerIdentity(server, expectedVersion);
  return server;
}

function dirnameOf(value: string) {
  const index = Math.max(value.lastIndexOf('/'), value.lastIndexOf('\\'));
  return index <= 0 ? value : value.slice(0, index);
}

function usableProgram({ fs }: { fs: FileSystem }, candidate: string, execPath: string) {
  let real;
  try {
    real = fs.realpathSync(candidate);
    if (!fs.statSync(real).isFile()) return false;
  } catch { return false; }
  try { return real !== fs.realpathSync(execPath); }
  catch { return true; } // execPath unresolvable: nothing to compare against
}

export function resolveServerProgram({ fs, platform, execPath, resourceDir, development = false }: RuntimeLookup) {
  const suffix = platform === 'win32' ? '.exe' : '';
  const directory = `${resourceDir}/tyloinfer-server`;
  const program = `${directory}/node${suffix}`;
  const entry = `${directory}/dist/main.js`;
  const adapter = `${directory}/model-adapter/model-adapter${suffix}`;
  if ([program, entry, adapter].every(file => usableProgram({ fs }, file, execPath))) {
    return { program, entry, adapter };
  }
  const source = `${resourceDir}/server/main.ts`;
  if (development && fs.existsSync(source)) return { program: `node${suffix}`, entry: source };
  throw new Error('The package is missing TyloInfer Server, its Node runtime, or its model adapter.');
}

export function packagedRuntime({ fs, platform, execPath, resourceDir, development = false }: RuntimeLookup) {
  const names = platform === 'darwin' ? ['mfq-decode-metal']
    : platform === 'win32' ? ['mfq-runtime.exe'] : ['mfq-runtime'];
  // Windows keeps mfq-runtime.exe next to its CUDA/PyTorch/MSVC DLLs in
  // <resources>/runtime; macOS ships mfq-decode-metal beside the executable.
  const directories = [`${resourceDir}/runtime`, resourceDir];
  if (execPath) directories.unshift(dirnameOf(execPath));
  if (development) {
    const build = join(resourceDir, '..', 'build');
    directories.push(platform === 'darwin' ? join(build, 'metal') : build);
  }
  for (const directory of directories) {
    for (const name of names) {
      const path = join(directory, name);
      if (usableProgram({ fs }, path, execPath)) return path;
    }
  }
  return null;
}

export function serverEnvironment({ fs, platform, pathSeparator, baseEnv, resourceDir, execPath, runtimePath }:
  Omit<RuntimeLookup, 'development'> & { pathSeparator: string; baseEnv: NodeJS.ProcessEnv; runtimePath: string | null }) {
  const env = { ...baseEnv };
  if (platform === 'win32' && runtimePath) {
    const dllDir = dirnameOf(runtimePath);
    const pathKey = Object.keys(env).find(key => key.toUpperCase() === 'PATH') ?? 'PATH';
    env[pathKey] = [dllDir, env[pathKey]].filter(Boolean).join(pathSeparator);
  }
  const metallib = `${resourceDir}/mlx.metallib`;
  if (fs.existsSync(metallib)) env.TYLOINFER_MLX_METALLIB = metallib;
  if (platform === 'darwin' && execPath) {
    const library = `${dirnameOf(dirnameOf(execPath))}/Frameworks/libmfq_avfoundation_video.dylib`;
    if (fs.existsSync(library)) env.TYLOINFER_AVFOUNDATION_VIDEO_LIBRARY = library;
  }
  return env;
}

export function createLock() {
  let tail = Promise.resolve();
  return {
    async use<T>(fn: () => T | Promise<T>): Promise<T> {
      const previous = tail;
      let release!: () => void;
      tail = new Promise<void>(done => { release = done; });
      await previous;
      try { return await fn(); } finally { release(); }
    },
  };
}

export function createStudioState(): StudioState {
  return {
    lock: createLock(),
    serverChild: null,
    serverInput: null, // { pid, instanceId, stdin }
    serverExited: null,
    externalServer: null, // { url, identity }
  };
}

export function ownsServer(state: StudioState, server: ServerIdentity) {
  return Boolean(state.serverInput
    && server.pid === state.serverInput.pid
    && server.server === state.serverInput.instanceId);
}

export function acceptsServer(state: StudioState, url: string, server: ServerIdentity) {
  const accepted = state.externalServer;
  return Boolean(accepted && accepted.url === url
    && accepted.identity.server === server.server
    && accepted.identity.version === server.version
    && accepted.identity.pid === server.pid);
}

export function releaseServer(state: StudioState, pid: number | undefined) {
  if (state.serverInput && state.serverInput.pid === pid) {
    try { state.serverInput.stdin.end(); } catch { /* already closed */ }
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

export async function statusFor(deps: StatusDependencies, config: StudioConfig): Promise<StudioStatus> {
  const { state, fetchImpl, expectedVersion } = deps;
  reapExitedServer(state);
  const url = serviceUrl(config);
  let server: ServerIdentity | null = null;
  let connectionError: string | null = null;
  try { server = await probeServer(fetchImpl, url, { timeoutMs: 2000, expectedVersion }); }
  catch (error) { connectionError = error instanceof Error ? error.message : String(error); }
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
    managed_pid: owned ? server?.pid ?? null : null,
    connection,
    server,
    connection_error: connectionError,
  };
}

function withCredential(init: RequestInit & { headers: Record<string, string> }, token?: string) {
  const trimmed = String(token || '').trim();
  if (!trimmed) return init;
  return { ...init, headers: { ...init.headers, Authorization: `Bearer ${trimmed}` } };
}

export async function studioFetchJson(
  deps: Pick<StatusDependencies, 'fetchImpl'>,
  { method, url, token, serverId, body, timeoutMs = 10000 }:
    { method: string; url: string; token?: string; serverId?: string; body?: unknown; timeoutMs?: number },
) {
  const { fetchImpl } = deps;
  const headers: Record<string, string> = {};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (serverId) headers['X-TyloInfer-Server'] = serverId;
  const init: RequestInit & { headers: Record<string, string> } = { method, headers, redirect: 'error' };
  if (body !== undefined) init.body = JSON.stringify(body);
  const response = await fetchJson(fetchImpl, url, timeoutMs, withCredential(init, token));
  return response;
}

export function startLocal(deps: CoreDependencies, config: StudioConfig, options?: { agent?: false; signal?: AbortSignal }): Promise<StudioStatus>;
export function startLocal(deps: CoreDependencies, config: StudioConfig, options: { agent: true; signal?: AbortSignal }): Promise<void>;
export async function startLocal(
  deps: CoreDependencies, config: StudioConfig, { agent = false, signal }: { agent?: boolean; signal?: AbortSignal } = {},
): Promise<StudioStatus | void> {
  const { fs, state, spawn, fetchImpl, expectedVersion, paths, platform } = deps;
  reapExitedServer(state);
  const url = localServiceUrl(config);
  signal?.throwIfAborted();
  const existing = await probeServer(fetchImpl, url, { timeoutMs: 500, expectedVersion });
  if (existing) {
    if (agent) return;
    if (!ownsServer(state, existing)) {
      throw new Error('An independently managed TyloInfer Server is already running. Connect to it explicitly, or stop it before starting Studio\u2019s backend.');
    }
    return statusFor(deps, config);
  }
  if (state.serverInput) {
    throw new Error('Studio\u2019s server is already starting or unavailable. Retry after it stops; a second backend will not be launched.');
  }

  const dataDir = join(paths.dataDir, 'ts');
  await checkLocalPort(deps.net, config.local_service_port);
  signal?.throwIfAborted();
  const { program, entry, adapter } = resolveServerProgram({
    fs, platform, ...paths, development: deps.development,
  });
  fs.mkdirSync(dataDir, { recursive: true });
  const logPath = `${dataDir}/${LOG_FILE}`;
  const logFd = openLog({ fs }, logPath);
  const logOffset = fs.fstatSync(logFd).size;
  const instanceId = deps.randomUUID();
  const args = [entry,
    '--exit-on-stdin-close', '--id', instanceId,
    '--data-dir', dataDir,
    '--host', '127.0.0.1', '--port', String(config.local_service_port),
  ];
  if (deps.origin) args.push('--origin', deps.origin);
  const runtime = packagedRuntime({ fs, platform, ...paths, development: deps.development });
  if (runtime) args.push('--runtime', runtime);
  const env = serverEnvironment({
    fs, platform, pathSeparator: deps.pathSeparator || ':', baseEnv: deps.env,
    resourceDir: paths.resourceDir, execPath: paths.execPath, runtimePath: runtime,
  });
  if (adapter) env.TYLOINFER_MODEL_ADAPTER = adapter;

  const child = spawn(program, args, {
    cwd: dataDir, env,
    stdio: ['pipe', logFd, logFd],
    detached: true, // keep the server alive across Studio restarts; stdin EOF stops it
    windowsHide: true,
  });
  state.serverChild = child;
  state.serverExited = null;
  const stdin = child.stdin!;
  state.serverInput = { pid: child.pid, instanceId, stdin };
  stdin.on('error', () => { /* EPIPE once the server exits: stdin EOF is the stop signal */ });
  // serverExited stays sticky until statusFor/start reap it, so the startup
  // poll below can see an early death.
  child.on('exit', code => { state.serverExited = code === null ? -1 : code; });
  child.on('error', error => {
    if (state.serverChild === child && state.serverExited === null) {
      state.serverExited = -1;
      state.startupError = `failed to start TyloInfer Server: ${error.message}`;
    }
  });

  const pollMs = deps.startupPollMs ?? STARTUP_POLL_MS;
  const deadline = agent ? Date.now() + 30_000 : Infinity;
  try {
    for (let attempt = 0; attempt < STARTUP_POLL_ATTEMPTS && Date.now() < deadline; attempt += 1) {
      await sleep(pollMs);
      signal?.throwIfAborted();
      if (state.startupError) throw new Error(state.startupError);
      if (state.serverExited !== null) {
        throw new Error(startupFailure({ fs }, logPath, logOffset, `TyloInfer Server could not start (exit ${state.serverExited}).`));
      }
      const server = await probeServer(fetchImpl, url, { timeoutMs: 500, expectedVersion });
      if (server) {
        if (!ownsServer(state, server)) {
          throw new Error('Another server appeared on the port during startup. Studio did not connect to it.');
        }
        return agent ? undefined : statusFor(deps, config);
      }
    }
    const wait = agent ? '30 seconds' : '30 minutes';
    throw new Error(startupFailure({ fs }, logPath, logOffset, `TyloInfer Server did not become ready within ${wait}.`));
  } catch (error) {
    releaseServer(state, child.pid);
    if (state.serverChild === child) { state.serverChild = null; state.serverExited = null; }
    throw error;
  } finally {
    state.startupError = null;
    try { fs.closeSync(logFd); } catch { /* spawn inherited the descriptor */ }
  }
}

export async function stopOwnedServer(state: StudioState, { timeoutMs = 30000 } = {}) {
  const child = state.serverChild;
  if (!child) return;
  releaseServer(state, child.pid);
  if (state.serverExited === null) {
    await new Promise<void>(resolve => {
      const done = () => { clearTimeout(timer); child.removeListener('exit', done); resolve(); };
      const timer = setTimeout(done, timeoutMs);
      child.once('exit', done);
    });
  }
  if (state.serverExited === null) {
    throw new Error('TyloInfer Server did not stop within 30 seconds; finish active requests and retry');
  }
  state.serverChild = null;
  state.serverExited = null;
}

export async function connectExisting(deps: StatusDependencies & { fs: FileSystem; paths: { dataDir: string } }, serverId: string, pid: number) {
  const { fs, state, fetchImpl, expectedVersion } = deps;
  await state.lock.use(async () => {
    const config = loadConfig({ fs, dataDir: deps.paths.dataDir });
    const url = serviceUrl(config);
    const server = await probeServer(fetchImpl, url, { timeoutMs: 2000, expectedVersion });
    if (!server) throw new Error('The server stopped before connecting. Refresh and try again.');
    if (server.server !== serverId || server.pid !== pid) {
      throw new Error('The server instance changed. Refresh and confirm the new server before connecting.');
    }
    state.externalServer = { url, identity: server };
  });
}

export async function configure(deps: CoreDependencies & { credentialGet(): string | Promise<string> }, rawConfig: StudioConfig) {
  const { fs, state, fetchImpl, expectedVersion } = deps;
  const config = validateConfig(rawConfig);
  return state.lock.use(async () => {
    const previous = loadConfig({ fs, dataDir: deps.paths.dataDir });
    if (config.mode === 'local' && previous.local_service_port !== config.local_service_port) {
      const previousUrl = localServiceUrl(previous);
      const server = await probeServer(fetchImpl, previousUrl, { timeoutMs: 10000, expectedVersion });
      if (server) {
        if (!ownsServer(state, server)) {
          throw new Error('This server is managed outside Studio. Change its port through its own service settings.');
        }
        const response = await studioFetchJson(deps, {
          method: 'PUT',
          url: `${previousUrl}/api/server/listener`,
          token: await deps.credentialGet(),
          serverId: server.server,
          body: { host: '127.0.0.1', port: config.local_service_port },
        });
        if (!response.ok) {
          throw new Error(`failed to change server port: ${await response.text()}`);
        }
      }
    }
    let status;
    if (config.mode === 'remote') {
      status = await statusFor(deps, config);
    } else {
      status = await statusFor(deps, config);
      if (status.connection === 'offline') status = await startLocal(deps, config);
    }
    saveConfig({ fs, dataDir: deps.paths.dataDir }, config);
    return status;
  });
}

export const TRUSTED_EXTERNAL_HOSTS = new Set([
  'github.com', 'www.github.com', 'huggingface.co', 'www.huggingface.co',
  'modelscope.cn', 'www.modelscope.cn', 'www.deepseek.com', 'opencode.ai',
  'code.claude.com', 'openclaw.ai',
]);

export function trustedExternalUrl(value: string) {
  const parsed = new URL(value);
  const host = parsed.hostname.toLowerCase();
  if (parsed.protocol !== 'https:' || parsed.username || parsed.password
    || (parsed.port && parsed.port !== '443') || !TRUSTED_EXTERNAL_HOSTS.has(host)) {
    throw new Error('external links are limited to trusted TyloInfer model and release hosts');
  }
  return parsed.toString();
}

function sleep(ms: number) {
  return new Promise(resolve => setTimeout(resolve, ms));
}
