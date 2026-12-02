import { dirname, join } from 'node:path';

// Studio backend manager: pure logic, no Electron imports. studio.mjs injects
// { fs, net, spawn, fetchImpl, paths, ... } so this stays testable via node --test.

export const CONFIG_FILE = 'studio.json';
export const LOG_FILE = 'tyloinfer-server.log';
export const LOG_ROTATE_BYTES = 16 * 1024 * 1024;

export function coreDataDir(app, platform = process.platform, env = process.env) {
  const appId = 'com.tylogi.tyloinfer';
  if (platform === 'win32') return join(env.LOCALAPPDATA || join(dirname(app.getPath('appData')), 'Local'), appId);
  if (platform === 'darwin') return join(app.getPath('appData'), appId);
  return join(env.XDG_DATA_HOME || join(app.getPath('home'), '.local', 'share'), appId);
}
const STARTUP_POLL_ATTEMPTS = 3600;
const STARTUP_POLL_MS = 500;

export function defaultConfig() {
  return { mode: 'local', remote_url: 'http://127.0.0.1:8090', local_service_port: 8090 };
}

export function normalizedHttpUrl(value, field) {
  const trimmed = String(value).trim().replace(/\/+$/, '');
  let parsed;
  try { parsed = new URL(trimmed); } catch (error) { throw new Error(`invalid ${field}: ${error.message}`); }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`${field} must be an HTTP or HTTPS URL`);
  }
  if (!parsed.hostname) throw new Error(`${field} must be an HTTP or HTTPS URL`);
  if (parsed.username || parsed.password) throw new Error(`${field} must not contain credentials`);
  return trimmed;
}

export function validateConfig(config) {
  const next = { ...config };
  next.remote_url = normalizedHttpUrl(next.remote_url ?? '', 'remote_url');
  const port = next.local_service_port;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error('local_service_port must be greater than zero');
  }
  next.mode = next.mode === 'remote' ? 'remote' : 'local';
  return next;
}

export function localServiceUrl(config) {
  return `http://127.0.0.1:${config.local_service_port}`;
}

export function serviceUrl(config) {
  return config.mode === 'remote' ? config.remote_url : localServiceUrl(config);
}

export function isLoopbackService(value) {
  let url;
  try { url = new URL(value); } catch { return false; }
  const host = url.hostname.toLowerCase();
  if (host === 'localhost') return true;
  if (/^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(host)) return true;
  if (host === '[::1]' || host === '::1') return true;
  return false;
}

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function validateServerIdentity(server, expectedVersion) {
  if (server.service !== 'tyloinfer-server' || server.protocol_version !== '1.0'
    || server.studio_protocol_version !== '1.0' || server.version !== expectedVersion) {
    const version = server.version ? server.version : 'unknown';
    throw new Error(`Incompatible TyloInfer Server (version ${version}). Update the server or stop it so Studio can start its bundled backend.`);
  }
  if (!UUID_PATTERN.test(server.instance_id) || !Number.isInteger(server.pid) || server.pid === 0
    || typeof server.workspace_id !== 'string' || !/^[0-9a-f]{64}$/i.test(server.workspace_id)
    || (server.launch_mode !== 'cli' && server.launch_mode !== 'studio')) {
    throw new Error('TyloInfer Server returned an invalid instance identity. Update or restart the server.');
  }
}

export function loadConfig({ fs, dataDir }) {
  const path = `${dataDir}/${CONFIG_FILE}`;
  if (!fs.existsSync(path)) return defaultConfig();
  return validateConfig(JSON.parse(fs.readFileSync(path, 'utf8')));
}

export function saveConfig({ fs, dataDir }, config) {
  fs.writeFileSync(`${dataDir}/${CONFIG_FILE}`, `${JSON.stringify(config, null, 2)}\n`);
}

export function readAnthropicPort({ fs, dataDir }) {
  try {
    const value = JSON.parse(fs.readFileSync(`${dataDir}/listener.json`, 'utf8'));
    const port = value.anthropic_port;
    if (Number.isInteger(port) && port > 0 && port <= 65535) return port;
  } catch { /* fall through to default */ }
  return 8091;
}

export async function checkLocalPorts({ fs, net, dataDir, openaiPort }) {
  const anthropicPort = readAnthropicPort({ fs, dataDir });
  if (openaiPort === anthropicPort) {
    throw new Error(`OpenAI and Anthropic cannot share port ${openaiPort}. Choose different API ports.`);
  }
  for (const [protocol, port] of [['OpenAI', openaiPort], ['Anthropic', anthropicPort]]) {
    await new Promise((resolve, reject) => {
      const server = net.createServer();
      server.once('error', error => {
        if (error.code === 'EADDRINUSE') {
          reject(new Error(`The ${protocol} API port ${port} is already in use. Close the other service or choose a different port.`));
        } else if (error.code === 'EACCES') {
          reject(new Error(`Permission denied for the ${protocol} API port ${port}. Choose a different port.`));
        } else {
          reject(new Error(`Could not use the ${protocol} API port ${port}: ${error.message}`));
        }
      });
      server.listen({ host: '127.0.0.1', port }, () => server.close(resolve));
    });
  }
}

export function startupFailure({ fs }, logPath, offset, summary) {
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

export function openLog({ fs }, path) {
  try {
    if (fs.statSync(path).size >= LOG_ROTATE_BYTES) {
      const backup = `${path}.1`;
      if (fs.existsSync(backup)) fs.rmSync(backup);
      fs.renameSync(path, backup);
    }
  } catch { /* missing file is fine */ }
  return fs.openSync(path, 'a');
}

export async function fetchJson(fetchImpl, url, timeoutMs, init = {}) {
  return fetchImpl(url, { ...init, signal: AbortSignal.timeout(timeoutMs) });
}

export async function probeServer(fetchImpl, baseUrl, { timeoutMs, expectedVersion }) {
  const health = await fetchJson(fetchImpl, `${baseUrl}/health`, timeoutMs).catch(() => null);
  if (!health || !health.ok) return null;
  const payload = await health.json().catch(() => null);
  if (!payload || payload.service !== 'tyloinfer-server') return null;
  let response;
  try { response = await fetchJson(fetchImpl, `${baseUrl}/health/identity`, timeoutMs); }
  catch { throw new Error('Could not verify the TyloInfer Server instance. Restart or update the server.'); }
  if (!response.ok) {
    throw new Error("This TyloInfer Server does not support Studio's instance handshake. Update it or stop it so Studio can start its bundled backend.");
  }
  const server = await response.json().catch(() => {
    throw new Error('TyloInfer Server returned an invalid instance identity.');
  });
  validateServerIdentity(server, expectedVersion);
  return server;
}

function dirnameOf(value) {
  const index = Math.max(value.lastIndexOf('/'), value.lastIndexOf('\\'));
  return index <= 0 ? value : value.slice(0, index);
}

function usableProgram({ fs }, candidate, execPath) {
  let real;
  try {
    real = fs.realpathSync(candidate);
    if (!fs.statSync(real).isFile()) return false;
  } catch { return false; }
  try { return real !== fs.realpathSync(execPath); }
  catch { return true; } // execPath unresolvable: nothing to compare against
}

function executableOnPath({ fs }, pathValue, name, execPath) {
  const names = process.platform === 'win32'
    ? [`${name}.exe`, `${name}.cmd`, name]
    : [name];
  for (const directory of String(pathValue || '').split(process.platform === 'win32' ? ';' : ':')) {
    for (const candidate of names) {
      const path = `${directory}/${candidate}`;
      if (usableProgram({ fs }, path, execPath)) return path;
    }
  }
  return null;
}

// Returns { program, pythonModule } like studio.rs::mfq_program.
export function resolveServerProgram({ fs, platform, execPath, resourceDir, pathValue, bundledOnly = false }) {
  const suffix = platform === 'win32' ? '.exe' : '';
  const bundledServer = `${resourceDir}/tyloinfer-server/tyloinfer-server${suffix}`;
  if (usableProgram({ fs }, bundledServer, execPath)) return { program: bundledServer, pythonModule: false };
  if (bundledOnly) throw new Error('The Agent package is missing TyloInfer Server.');
  const names = platform === 'win32' ? ['tyloinfer.exe', 'tyloinfer.cmd', 'tyloinfer'] : ['tyloinfer'];
  const directories = [resourceDir];
  if (execPath) directories.unshift(dirnameOf(execPath));
  for (const directory of directories) {
    for (const name of names) {
      const path = `${directory}/${name}`;
      if (usableProgram({ fs }, path, execPath)) return { program: path, pythonModule: false };
    }
  }
  const found = executableOnPath({ fs }, pathValue, 'tyloinfer', execPath);
  if (found) return { program: found, pythonModule: false };
  const python = platform === 'win32' ? 'python' : 'python3';
  const pythonPath = executableOnPath({ fs }, pathValue, python, execPath);
  if (pythonPath) return { program: pythonPath, pythonModule: true };
  throw new Error('TyloInfer is not bundled and neither tyloinfer nor Python is on PATH');
}

export function packagedRuntime({ fs, platform, execPath, resourceDir }) {
  const names = platform === 'darwin' ? ['mfq-decode-metal']
    : platform === 'win32' ? ['mfq-runtime.exe'] : ['mfq-runtime'];
  // Windows keeps mfq-runtime.exe next to its CUDA/PyTorch/MSVC DLLs in
  // <resources>/runtime; macOS ships mfq-decode-metal beside the executable.
  const directories = [`${resourceDir}/runtime`, resourceDir];
  if (execPath) directories.unshift(dirnameOf(execPath));
  for (const directory of directories) {
    for (const name of names) {
      const path = `${directory}/${name}`;
      if (usableProgram({ fs }, path, execPath)) return path;
    }
  }
  return null;
}

export function serverEnvironment({ fs, platform, pathSeparator, baseEnv, resourceDir, execPath, runtimePath }) {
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
    async use(fn) {
      const previous = tail;
      let release;
      tail = new Promise(done => { release = done; });
      await previous;
      try { return await fn(); } finally { release(); }
    },
  };
}

export function createStudioState() {
  return {
    lock: createLock(),
    serverChild: null,
    serverInput: null, // { pid, instanceId, stdin }
    serverExited: null,
    externalServer: null, // { url, identity }
  };
}

export function ownsServer(state, server) {
  return Boolean(state.serverInput
    && server.launch_mode === 'studio'
    && server.pid === state.serverInput.pid
    && server.instance_id === state.serverInput.instanceId);
}

export function acceptsServer(state, url, server) {
  return Boolean(state.externalServer
    && state.externalServer.url === url
    && state.externalServer.identity.service === server.service
    && state.externalServer.identity.protocol_version === server.protocol_version
    && state.externalServer.identity.studio_protocol_version === server.studio_protocol_version
    && state.externalServer.identity.version === server.version
    && state.externalServer.identity.instance_id === server.instance_id
    && state.externalServer.identity.workspace_id === server.workspace_id
    && state.externalServer.identity.pid === server.pid
    && state.externalServer.identity.launch_mode === server.launch_mode);
}

export function releaseServer(state, pid) {
  if (state.serverInput && state.serverInput.pid === pid) {
    try { state.serverInput.stdin.end(); } catch { /* already closed */ }
    state.serverInput = null;
  }
}

export function reapExitedServer(state) {
  if (state.serverChild && state.serverExited !== null) {
    releaseServer(state, state.serverChild.pid);
    state.serverChild = null;
    state.serverExited = null;
  }
}

export async function statusFor(deps, config) {
  const { fs, state, fetchImpl, expectedVersion } = deps;
  reapExitedServer(state);
  const url = serviceUrl(config);
  let server = null;
  let connectionError = null;
  try { server = await probeServer(fetchImpl, url, { timeoutMs: 2000, expectedVersion }); }
  catch (error) { connectionError = error.message; }
  const owned = server !== null && ownsServer(state, server);
  const accepted = server !== null && acceptsServer(state, url, server);
  let connection = 'offline';
  if (connectionError) connection = 'incompatible';
  else if (owned) connection = 'managed';
  else if (server && accepted) connection = 'external';
  else if (server) connection = 'confirmation_required';
  return {
    config,
    service_url: url,
    reachable: owned || accepted,
    managed_pid: owned ? server.pid : null,
    connection,
    server,
    connection_error: connectionError,
  };
}

function withCredential(init, token) {
  const trimmed = String(token || '').trim();
  if (!trimmed) return init;
  return { ...init, headers: { ...init.headers, Authorization: `Bearer ${trimmed}` } };
}

export async function studioFetchJson(deps, { method, url, token, instanceId, body, timeoutMs = 10000 }) {
  const { fetchImpl } = deps;
  const headers = {};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  if (instanceId) headers['X-TyloInfer-Instance-ID'] = instanceId;
  const init = { method, headers };
  if (body !== undefined) init.body = JSON.stringify(body);
  const response = await fetchJson(fetchImpl, url, timeoutMs, withCredential(init, token));
  return response;
}

export async function startLocal(deps, config, { agent = false, signal } = {}) {
  const { fs, state, spawn, fetchImpl, expectedVersion, paths, platform } = deps;
  reapExitedServer(state);
  const url = localServiceUrl(config);
  signal?.throwIfAborted();
  if (agent) {
    const health = await fetchJson(fetchImpl, `${url}/health`, 500, { redirect: 'error' })
      .then(response => response.ok ? response.json() : null).catch(() => null);
    if (health?.service === 'tyloinfer-server' && health.protocol_version === '1.0') return;
  }
  const existing = await probeServer(fetchImpl, url, { timeoutMs: 500, expectedVersion });
  if (existing) {
    if (!ownsServer(state, existing)) {
      throw new Error('An independently managed TyloInfer Server is already running. Connect to it explicitly, or stop it before starting Studio\u2019s backend.');
    }
    return statusFor(deps, config);
  }
  if (state.serverInput) {
    throw new Error('Studio\u2019s server is already starting or unavailable. Retry after it stops; a second backend will not be launched.');
  }

  const dataDir = paths.dataDir;
  await checkLocalPorts({ fs, net: deps.net, dataDir, openaiPort: config.local_service_port });
  signal?.throwIfAborted();
  const { program, pythonModule } = resolveServerProgram({
    fs, platform, execPath: paths.execPath, resourceDir: paths.resourceDir, pathValue: deps.env.PATH, bundledOnly: agent,
  });
  const logPath = `${dataDir}/${LOG_FILE}`;
  const logFd = openLog({ fs }, logPath);
  const logOffset = fs.fstatSync(logFd).size;
  const instanceId = deps.randomUUID();
  const args = agent ? ['--no-web-ui'] : [];
  if (pythonModule) args.push('-m', 'serve');
  args.push(
    '--exit-on-stdin-close', '--studio-instance-id', instanceId, '--no-access-log',
    '--data-dir', dataDir, '--work-dir', dataDir,
    '--host', '127.0.0.1', '--port', String(config.local_service_port),
  );
  const runtime = packagedRuntime({ fs, platform, execPath: paths.execPath, resourceDir: paths.resourceDir });
  if (runtime) args.push('--running-executable', runtime);
  const env = serverEnvironment({
    fs, platform, pathSeparator: deps.pathSeparator || ':', baseEnv: deps.env,
    resourceDir: paths.resourceDir, execPath: paths.execPath, runtimePath: runtime,
  });

  const child = spawn(program, args, {
    cwd: dataDir, env,
    stdio: ['pipe', logFd, logFd],
    detached: true, // keep the server alive across Studio restarts; stdin EOF stops it
    windowsHide: true,
  });
  state.serverChild = child;
  state.serverExited = null;
  state.serverInput = { pid: child.pid, instanceId, stdin: child.stdin };
  child.stdin.on('error', () => { /* EPIPE once the server exits: stdin EOF is the stop signal */ });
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

export async function stopOwnedServer(state, { timeoutMs = 30000 } = {}) {
  const child = state.serverChild;
  if (!child) return;
  releaseServer(state, child.pid);
  if (state.serverExited === null) {
    await new Promise(resolve => {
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

export async function connectExisting(deps, instanceId, workspaceId) {
  const { fs, state, fetchImpl, expectedVersion } = deps;
  await state.lock.use(async () => {
    const config = loadConfig({ fs, dataDir: deps.paths.dataDir });
    const url = serviceUrl(config);
    const server = await probeServer(fetchImpl, url, { timeoutMs: 2000, expectedVersion });
    if (!server) throw new Error('The server stopped before connecting. Refresh and try again.');
    if (server.instance_id !== instanceId || server.workspace_id !== workspaceId) {
      throw new Error('The server instance changed. Refresh and confirm the new server before connecting.');
    }
    state.externalServer = { url, identity: server };
  });
}

export async function configure(deps, rawConfig) {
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
          url: `${previousUrl}/api/v1/runtime/listener`,
          token: await deps.credentialGet(),
          instanceId: server.instance_id,
          body: { port: config.local_service_port },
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

export function trustedExternalUrl(value) {
  const parsed = new URL(value);
  const host = parsed.hostname.toLowerCase();
  if (parsed.protocol !== 'https:' || parsed.username || parsed.password
    || (parsed.port && parsed.port !== '443') || !TRUSTED_EXTERNAL_HOSTS.has(host)) {
    throw new Error('external links are limited to trusted TyloInfer model and release hosts');
  }
  return parsed.toString();
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}
