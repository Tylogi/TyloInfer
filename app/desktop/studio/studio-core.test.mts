import { isLoopbackService, normalizedHttpUrl } from '../../contracts/rules/network.ts';
import { DatabaseSync } from 'node:sqlite';
import { CATALOG_ID } from '../../inference/data-dir.ts';
import {
  clientOriginForListener,
  isLoopbackHost,
  normalizeHost,
} from '../../contracts/rules/network.ts';
import { packagedRuntime, engineEnvironment, type RuntimeLookup } from '../common/runtime.ts';
import assert from 'node:assert/strict';
import { ChildProcess } from 'node:child_process';
import { PassThrough } from 'node:stream';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
  type CoreDependencies,
  type ServerIdentity,
  LOG_FILE,
  LOG_ROTATE_BYTES,
  configure,
  connectExisting,
  createStudioState,
  defaultConfig,
  loadConfig,
  openLog,
  ownsServer,
  acceptsServer,
  probeServer,
  releaseServer,
  resolveServerProgram,
  saveConfig,
  saveLocalPort,
  startLocal,
  startupFailure,
  statusFor,
  stopOwnedServer,
  trustedExternalUrl,
  validateConfig,
  validateServerIdentity,
} from './studio-core.mts';

const VERSION = '0.1.0';

function tempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'studio-core-'));
}

function identity(overrides: Partial<ServerIdentity> = {}): ServerIdentity {
  return {
    status: 'ok',
    version: VERSION,
    server: '22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11',
    pid: 4242,
    ...overrides,
  };
}

function jsonResponse(body: unknown, ok = true, status = 200) {
  assert.equal(ok, status >= 200 && status < 300);
  return Response.json(body, { status });
}

void test('remote urls normalize and reject credentials or non-http schemes', () => {
  assert.equal(
    normalizedHttpUrl('https://example.com:8443/base//', 'remote_url'),
    'https://example.com:8443/base',
  );
  for (const bad of [
    'ftp://example.com',
    'https://user:pass@example.com',
    'not a url',
    'https://',
  ]) {
    assert.throws(() => normalizedHttpUrl(bad, 'remote_url'), bad);
  }
  const config = validateConfig({
    mode: 'remote',
    remote_url: 'http://192.168.1.5:9000/',
    local_service_port: 8090,
  });
  assert.equal(config.remote_url, 'http://192.168.1.5:9000');
  assert.throws(() => validateConfig({ ...defaultConfig(), local_service_port: 0 }));
  assert.throws(() => validateConfig({ ...defaultConfig(), local_service_port: 70000 }));
});

void test('only loopback service endpoints count as loopback', () => {
  for (const url of [
    'http://localhost:8090',
    'https://LOCALHOST:8090',
    'http://127.0.0.1:8090',
    'http://127.0.0.2:8090',
    'http://[::1]:8090',
  ]) {
    assert.ok(isLoopbackService(url), url);
  }
  for (const url of [
    'https://example.com',
    'http://localhost.example.com',
    'http://192.168.1.2:8090',
    'http://[::2]:8090',
    'not a URL',
  ]) {
    assert.ok(!isLoopbackService(url), url);
  }
});

void test('identity requires compatible versions and real instance fields', () => {
  validateServerIdentity(identity(), VERSION);
  for (const invalid of [
    null,
    identity({ version: '0.0.0' }),
    { ...identity(), status: 'error' },
    identity({ server: '' }),
    identity({ pid: 0 }),
    identity({ pid: -1 }),
  ]) {
    assert.throws(() => {
      validateServerIdentity(invalid, VERSION);
    }, JSON.stringify(invalid));
  }
});

void test('probe distinguishes offline, unexpected HTTP replies and valid server identities', async () => {
  const options = { timeoutMs: 100, expectedVersion: VERSION };
  const offline = await probeServer(
    () => Promise.reject(new TypeError('fetch failed')),
    'http://127.0.0.1:1',
    options,
  );
  assert.equal(offline, null);
  await assert.rejects(
    probeServer(() => Promise.resolve(jsonResponse({}, false, 404)), 'http://x', options),
    /did not provide a healthy/,
  );
  await assert.rejects(
    probeServer(() => Promise.resolve(jsonResponse({ status: 'ok' })), 'http://x', options),
    /Incompatible/,
  );
  const found = await probeServer(
    (url, init) => {
      assert.equal(url, 'http://x/health');
      assert.equal(init.redirect, 'error');
      return Promise.resolve(jsonResponse(identity()));
    },
    'http://x',
    options,
  );
  assert.deepEqual(found, identity());
});

void test('config survives a save-load round trip and rejects corrupt files', () => {
  const dataDir = tempDir();
  assert.deepEqual(loadConfig({ fs, dataDir }), defaultConfig());
  saveConfig(
    { fs, dataDir },
    { mode: 'remote', remote_url: 'https://gpu.example:9443', local_service_port: 8090 },
  );
  assert.equal(loadConfig({ fs, dataDir }).remote_url, 'https://gpu.example:9443');
  fs.writeFileSync(path.join(dataDir, 'studio.json'), '{ nope');
  assert.throws(() => loadConfig({ fs, dataDir }));
  fs.rmSync(dataDir, { recursive: true, force: true });
});

void test('startup failure shows only this launch and bounds the log tail', () => {
  const dataDir = tempDir();
  const logPath = path.join(dataDir, LOG_FILE);
  const previous = 'previous-launch-private-text\n';
  fs.writeFileSync(logPath, `${previous}new launch: library not found\n`);
  let message = startupFailure({ fs }, logPath, previous.length, 'Server exited.');
  assert.match(message, /Server exited\./);
  assert.match(message, /library not found/);
  assert.ok(!message.includes('previous-launch-private-text'));
  fs.writeFileSync(logPath, `${'x'.repeat(20000)}\nlast error`);
  message = startupFailure({ fs }, logPath, 0, 'Server exited.');
  assert.ok(message.length < 8500 && message.includes('last error'));
  assert.ok(
    startupFailure({ fs }, path.join(dataDir, 'missing.log'), 0, 'Server exited.').startsWith(
      'Server exited.\nServer log:',
    ),
  );
  fs.rmSync(dataDir, { recursive: true, force: true });
});

void test('openLog rotates a full log and keeps the backup', () => {
  const dataDir = tempDir();
  const logPath = path.join(dataDir, LOG_FILE);
  fs.writeFileSync(logPath, 'previous-launch-private-text');
  fs.writeFileSync(logPath, 'x'.repeat(LOG_ROTATE_BYTES));
  const fd = openLog({ fs }, logPath);
  fs.writeSync(fd, 'current launch error\n');
  fs.closeSync(fd);
  assert.equal(fs.statSync(`${logPath}.1`).size, LOG_ROTATE_BYTES);
  assert.ok(fs.readFileSync(logPath, 'utf8').includes('current launch error'));
  fs.rmSync(dataDir, { recursive: true, force: true });
});

function bundleServer(resourceDir: string, suffix = '') {
  const root = `${resourceDir}/tyloinfer-server`;
  const program = `${root}/node${suffix}`;
  const entry = `${root}/dist/main.js`;
  for (const file of [program, entry]) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, 'fixture');
  }
  return { program, entry };
}

void test('program discovery requires the packaged Node and TS entry', (t) => {
  const resourceDir = tempDir();
  t.after(() => {
    fs.rmSync(resourceDir, { recursive: true, force: true });
  });
  const execPath = `${resourceDir}/TyloInfer`;
  const deps: RuntimeLookup = { fs, platform: 'win32', execPath, resourceDir };
  const bundled = bundleServer(resourceDir, '.exe');
  assert.deepEqual(resolveServerProgram(deps), bundled);
  fs.unlinkSync(bundled.entry);
  assert.throws(() => resolveServerProgram(deps), /missing TyloInfer Server/);
  fs.mkdirSync(`${resourceDir}/server`);
  fs.writeFileSync(`${resourceDir}/server/main.ts`, 'fixture');
  assert.deepEqual(resolveServerProgram({ ...deps, development: true }), {
    program: 'node.exe',
    entry: `${resourceDir}/server/main.ts`,
  });
});

void test('runtime and environment follow the packaged layout', () => {
  const directory = tempDir();
  const appDir = path.join(directory, 'TyloInfer.app', 'Contents', 'MacOS');
  const frameworks = path.join(directory, 'TyloInfer.app', 'Contents', 'Frameworks');
  const resourceDir = path.join(directory, 'TyloInfer.app', 'Contents', 'Resources');
  fs.mkdirSync(appDir, { recursive: true });
  fs.mkdirSync(frameworks, { recursive: true });
  fs.mkdirSync(resourceDir, { recursive: true });
  const execPath = path.join(appDir, 'TyloInfer');
  fs.writeFileSync(execPath, 'studio');
  const runtime = path.join(appDir, 'tyloi-host');
  fs.writeFileSync(runtime, 'runtime');
  fs.writeFileSync(path.join(resourceDir, 'mlx.metallib'), 'metal');
  fs.writeFileSync(path.join(frameworks, 'libmfq_avfoundation_video.dylib'), 'dylib');
  assert.equal(packagedRuntime({ fs, platform: 'darwin', execPath, resourceDir }), runtime);
  const env = engineEnvironment({
    fs,
    platform: 'darwin',
    pathSeparator: ':',
    baseEnv: { PATH: '/usr/bin' },
    resourceDir,
    execPath,
    runtimePath: runtime,
  });
  assert.equal(env.TYLOINFER_MLX_METALLIB, `${resourceDir}/mlx.metallib`);
  assert.ok(
    env.TYLOINFER_AVFOUNDATION_VIDEO_LIBRARY?.endsWith(
      'Frameworks/libmfq_avfoundation_video.dylib',
    ),
  );
  assert.equal(env.PATH, '/usr/bin');

  const winEnv = engineEnvironment({
    fs,
    platform: 'win32',
    pathSeparator: ';',
    baseEnv: { Path: 'C:\\Windows' },
    resourceDir,
    execPath: 'C:\\apps\\TyloInfer.exe',
    runtimePath: 'C:\\resources\\tyloi-host.exe',
  });
  assert.equal(winEnv.Path, 'C:\\resources;C:\\Windows');
  fs.rmSync(directory, { recursive: true, force: true });
});

void test('desktop development can use the native engine from the repository build', (t) => {
  const root = tempDir();
  t.after(() => {
    fs.rmSync(root, { recursive: true, force: true });
  });
  const runtime = path.join(root, 'build', 'metal', 'tyloi-host');
  fs.mkdirSync(path.dirname(runtime), { recursive: true });
  fs.writeFileSync(runtime, 'fixture');
  const deps: RuntimeLookup = {
    fs,
    platform: 'darwin',
    resourceDir: path.join(root, 'app'),
    execPath: process.execPath,
  };
  assert.equal(packagedRuntime(deps), null);
  assert.equal(packagedRuntime({ ...deps, development: true }), runtime);
});

void test('ownership needs pid and instance id and accepts bind url and identity', () => {
  const state = createStudioState();
  const server = identity({ pid: 555 });
  assert.ok(!ownsServer(state, server));
  state.serverInput = {
    url: 'http://127.0.0.1:8090',
    pid: 555,
    instanceId: server.server,
    stdin: new PassThrough(),
  };
  assert.ok(ownsServer(state, server));
  assert.ok(!ownsServer(state, { ...server, server: 'other' }));
  assert.ok(!ownsServer(state, { ...server, pid: 556 }));
  assert.ok(!acceptsServer(state, 'http://127.0.0.1:8090', server));
  state.externalServer = { url: 'http://127.0.0.1:8090', identity: server };
  assert.ok(acceptsServer(state, 'http://127.0.0.1:8090', server));
  assert.ok(!acceptsServer(state, 'http://127.0.0.1:8092', server));

  let closed = 0;
  state.serverInput = {
    url: 'http://127.0.0.1:8090',
    pid: 555,
    instanceId: server.server,
    stdin: new PassThrough().on('prefinish', () => {
      closed += 1;
    }),
  };
  releaseServer(state, 999);
  assert.equal(closed, 0);
  releaseServer(state, 555);
  assert.equal(closed, 1);
  assert.equal(state.serverInput, null);
});

void test('external confirmation is bound to URL, UUID and PID', () => {
  const state = createStudioState();
  const server = identity();
  state.externalServer = { url: 'http://127.0.0.1:8090', identity: server };
  assert.ok(!acceptsServer(state, 'http://127.0.0.1:8090', { ...server, server: 'different' }));
  assert.ok(!acceptsServer(state, 'http://127.0.0.1:8090', { ...server, pid: 4243 }));
});

void test('Studio starts and stops its bundled Server', async (t) => {
  const directory = tempDir();
  const dataDir = path.join(directory, 'data');
  const resourceDir = path.join(directory, 'resources');
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(resourceDir, { recursive: true });
  const bundled = bundleServer(resourceDir);
  const fakeChild = Object.assign(new ChildProcess(), { pid: 4242, stdin: new PassThrough() });
  const spawn = t.mock.fn<CoreDependencies['spawn']>(() => {
    // Legacy servers may write no startup event.
    fakeChild.stdin.once('finish', () => fakeChild.emit('exit', 0));
    return fakeChild;
  });
  const deps: CoreDependencies = {
    fs,
    state: createStudioState(),
    env: { PATH: '/usr/bin' },
    randomUUID: () => '22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11',
    paths: { dataDir, execPath: path.join(directory, 'TyloInfer'), resourceDir },
    platform: 'linux',
    expectedVersion: VERSION,
    origin: 'tyloinfer://studio',
    spawn,
    // The port is free until Studio spawns its own server.
    fetchImpl: (url) => {
      if (!spawn.mock.callCount()) throw new TypeError('connection refused');
      if (url.endsWith('/health')) return Promise.resolve(jsonResponse(identity()));
      return Promise.resolve(jsonResponse({}, false, 404));
    },
  };
  const config = { ...defaultConfig(), local_service_port: 18811 };
  const status = await startLocal(deps, config);
  assert.equal(status.connection, 'managed');
  assert.equal(status.managed_pid, 4242);
  assert.equal(spawn.mock.callCount(), 1);
  const [program, args, options] = spawn.mock.calls[0]!.arguments;
  assert.equal(args.includes('--origin'), true);
  assert.equal(args.includes('--host'), false);
  assert.equal(program, bundled.program);
  assert.equal(args[0], bundled.entry);
  assert.equal(options.env?.TYLOINFER_MODEL_ADAPTER, undefined);
  assert.equal(options.cwd, dataDir);
  assert.equal(args[args.indexOf('--data-dir') + 1], dataDir);
  assert.ok(args.includes('--exit-on-stdin-close'));
  assert.ok(args.includes('22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11'));
  assert.equal(options.detached, true);

  const again = await startLocal(deps, config);
  assert.equal(again.connection, 'managed');

  // stop closes stdin and waits for the exit that stdin EOF triggers
  await stopOwnedServer(deps.state, { timeoutMs: 5000 });
  assert.equal(deps.state.serverChild, null);
  assert.equal(deps.state.serverInput, null);
  await stopOwnedServer(deps.state); // idempotent
  fs.rmSync(directory, { recursive: true, force: true });
});

void test('stopOwnedServer times out with an error and leaves no pending waiters', async () => {
  const fakeChild = Object.assign(new ChildProcess(), { pid: 9, stdin: new PassThrough() });
  const state = createStudioState();
  state.serverChild = fakeChild;
  state.serverInput = {
    url: 'http://127.0.0.1:8090',
    pid: 9,
    instanceId: 'x',
    stdin: fakeChild.stdin,
  };
  let ended = false;
  fakeChild.stdin.on('prefinish', () => {
    ended = true;
  });
  await assert.rejects(stopOwnedServer(state, { timeoutMs: 20 }), /did not stop within 30 seconds/);
  assert.ok(ended);
  // A late exit finds no dangling state: cleanup already ran for the pipe.
  assert.equal(state.serverInput, null);
  fakeChild.emit('exit', 0);
});

void test('startLocal reports a fast server death with only this-launch logs', async () => {
  const directory = tempDir();
  const dataDir = path.join(directory, 'data');
  const resourceDir = path.join(directory, 'resources');
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(resourceDir, { recursive: true });
  bundleServer(resourceDir);
  fs.writeFileSync(path.join(dataDir, LOG_FILE), 'old launch text\n');
  const fakeChild = Object.assign(new ChildProcess(), { pid: 7, stdin: new PassThrough() });
  const deps: CoreDependencies = {
    fs,
    state: createStudioState(),
    env: { PATH: '/usr/bin' },
    randomUUID: () => '22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11',
    paths: { dataDir, execPath: `${directory}/TyloInfer`, resourceDir },
    platform: 'linux',
    expectedVersion: VERSION,
    spawn: (_, __, options) => {
      const fd = options.stdio?.[1];
      assert.ok(typeof fd === 'number');
      fs.writeSync(fd, 'diagnostic before exit\n');
      setTimeout(() => fakeChild.emit('exit', 1), 0);
      return fakeChild;
    },
    fetchImpl: () => Promise.reject(new TypeError('connection refused')),
  };
  await assert.rejects(
    startLocal(deps, { ...defaultConfig(), local_service_port: 18812 }),
    (error: Error) => {
      assert.match(error.message, /could not start \(exit 1\)/);
      assert.match(error.message, /diagnostic before exit/);
      assert.doesNotMatch(error.message, /old launch/);
      return true;
    },
  );
  assert.equal(deps.state.serverChild, null);
  assert.equal(deps.state.serverInput, null);
  fs.rmSync(directory, { recursive: true, force: true });
});

void test('startLocal refuses to double-start or hijack a foreign server', async () => {
  const directory = tempDir();
  const dataDir = path.join(directory, 'data');
  fs.mkdirSync(dataDir, { recursive: true });
  const deps: CoreDependencies = {
    fs,
    state: createStudioState(),
    env: { PATH: '/usr/bin' },
    randomUUID: () => '22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11',
    paths: { dataDir, execPath: `${directory}/TyloInfer`, resourceDir: directory },
    platform: 'linux',
    expectedVersion: VERSION,
    spawn: () => {
      throw new Error('must not spawn');
    },
    fetchImpl: () => Promise.resolve(jsonResponse(identity())),
  };
  assert.equal(deps.state.serverChild, null);
  await assert.rejects(
    startLocal(deps, { ...defaultConfig(), local_service_port: 18813 }),
    /independently managed TyloInfer Server/,
  );

  // Second launch while Studio's own pipe is open must not spawn a second core.
  deps.fetchImpl = () => Promise.reject(new TypeError('connection refused'));
  deps.spawn = () => {
    throw new Error('must not spawn twice');
  };
  deps.state.serverInput = {
    url: 'http://127.0.0.1:8090',
    pid: 4242,
    instanceId: 'locked-instance',
    stdin: new PassThrough(),
  };
  await assert.rejects(
    startLocal(deps, { ...defaultConfig(), local_service_port: 18814 }),
    /already starting or unavailable/,
  );
  fs.rmSync(directory, { recursive: true, force: true });
});

void test('connectExisting confirms the exact instance before accepting it', async () => {
  const directory = tempDir();
  fs.writeFileSync(
    path.join(directory, 'studio.json'),
    JSON.stringify({
      mode: 'remote',
      remote_url: 'https://gpu.example',
      local_service_port: 8090,
    }),
  );
  const server = identity();
  const deps = {
    fs,
    state: createStudioState(),
    expectedVersion: VERSION,
    paths: { dataDir: directory },
    fetchImpl: () => Promise.resolve(jsonResponse(server)),
  };
  await assert.rejects(connectExisting(deps, 'wrong', server.pid), /instance changed/);
  await connectExisting(deps, server.server, server.pid);
  assert.ok(acceptsServer(deps.state, 'https://gpu.example', server));
  const status = await statusFor(deps, loadConfig({ fs, dataDir: directory }));
  assert.equal(status.connection, 'external');
  assert.equal(status.reachable, true);
  fs.rmSync(directory, { recursive: true, force: true });
});

void test('status marks incompatible servers and offline endpoints apart', async () => {
  const directory = tempDir();
  const deps = {
    fs,
    state: createStudioState(),
    expectedVersion: VERSION,
    paths: { dataDir: directory },
    fetchImpl: () => Promise.resolve(jsonResponse(identity({ version: '9.9.9' }))),
  };
  const broken = await statusFor(deps, { ...defaultConfig(), remote_url: 'https://gpu.example' });
  assert.equal(broken.connection, 'incompatible');
  assert.match(broken.connection_error ?? '', /Incompatible TyloInfer Server/);
  deps.fetchImpl = () => Promise.reject(new TypeError('offline'));
  const offline = await statusFor(deps, defaultConfig());
  assert.equal(offline.connection, 'offline');
  assert.equal(offline.reachable, false);
  fs.rmSync(directory, { recursive: true, force: true });
});

void test('external links are limited to the trusted host list', () => {
  assert.equal(
    trustedExternalUrl('https://github.com/Tylogi/TyloInfer'),
    'https://github.com/Tylogi/TyloInfer',
  );
  for (const bad of [
    'http://github.com/x',
    'https://evil.example',
    'https://github.com:8443/x',
    'https://user@github.com',
    'https://huggingface.co.evil.example',
  ]) {
    assert.throws(() => trustedExternalUrl(bad), /trusted TyloInfer model and release hosts/, bad);
  }
});

function localDeps(dataDir: string) {
  return {
    fs,
    expectedVersion: VERSION,
    platform: process.platform,
    env: {},
    paths: { dataDir, execPath: process.execPath, resourceDir: dataDir },
    spawn: () => assert.fail('unexpected spawn'),
    randomUUID: () => assert.fail('unexpected new instance'),
  };
}

void test('configure saves remote settings and rejects invalid configs before locking', async () => {
  const directory = tempDir();
  const deps = {
    ...localDeps(directory),
    state: createStudioState(),
    fetchImpl: () => Promise.reject(new TypeError('offline')),
  };
  const status = await configure(deps, {
    mode: 'remote',
    remote_url: 'https://gpu.example:9443/',
    local_service_port: 8090,
  });
  assert.equal(status.connection, 'offline');
  assert.equal(loadConfig({ fs, dataDir: directory }).remote_url, 'https://gpu.example:9443');
  await assert.rejects(
    configure(deps, { mode: 'remote', remote_url: 'ftp://x', local_service_port: 8090 }),
    /must be an HTTP or HTTPS URL/,
  );
  fs.rmSync(directory, { recursive: true, force: true });
});

void test('port changes never initialize or adopt a missing or foreign catalog', (t) => {
  const dataDir = tempDir();
  t.after(() => fs.rmSync(dataDir, { recursive: true, force: true }));
  const deps = localDeps(dataDir);
  const save = () => saveLocalPort(deps, defaultConfig(), 'http://127.0.0.1:8090');
  const pathToDb = path.join(dataDir, 'server.sqlite');
  assert.throws(save, /Missing managed server catalog/);
  assert.equal(fs.existsSync(pathToDb), false);
  const foreign = new DatabaseSync(pathToDb);
  foreign.exec('CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)');
  foreign.close();
  assert.throws(save, /Unexpected managed server catalog/);
  assert.equal(fs.existsSync(path.join(dataDir, 'studio.json')), false);
});

function openCatalog(file: string) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  if (fs.existsSync(file)) return new DatabaseSync(file);
  const db = new DatabaseSync(file);
  db.exec(
    `PRAGMA journal_mode=WAL; PRAGMA application_id=${CATALOG_ID}; CREATE TABLE settings (key TEXT PRIMARY KEY,value TEXT NOT NULL)`,
  );
  return db;
}
function setListener(db: DatabaseSync, value: unknown) {
  db.prepare("INSERT OR REPLACE INTO settings VALUES('listener',?)").run(JSON.stringify(value));
}
function listener(db: DatabaseSync): unknown {
  const value = db.prepare("SELECT value FROM settings WHERE key='listener'").get()?.value;
  assert.ok(typeof value === 'string');
  return JSON.parse(value);
}
void test('a failed Studio config write rolls back the catalog port', (t) => {
  const dataDir = tempDir();
  t.after(() => fs.rmSync(dataDir, { recursive: true, force: true }));
  const db = openCatalog(path.join(dataDir, 'server.sqlite'));
  t.after(() => db.close());
  const original = { host: '127.0.0.1', port: 9911 };
  setListener(db, original);
  fs.mkdirSync(path.join(dataDir, 'studio.json'));
  assert.throws(() => saveLocalPort(localDeps(dataDir), defaultConfig(), 'http://127.0.0.1:8090'));
  assert.deepEqual(listener(db), original);
});

void test('configure saves the next port and keeps using the owned server until restart', async (t) => {
  const dataDir = tempDir();
  t.after(() => {
    fs.rmSync(dataDir, { recursive: true, force: true });
  });
  openCatalog(path.join(dataDir, 'server.sqlite')).close();
  const server = identity();
  const state = createStudioState();
  state.serverInput = {
    url: 'http://127.0.0.1:8090',
    pid: server.pid,
    instanceId: server.server,
    stdin: new PassThrough(),
  };
  const deps = {
    ...localDeps(dataDir),
    state,
    fetchImpl: (url: string, init: RequestInit) => {
      assert.equal(init.method ?? 'GET', 'GET');
      assert.equal(url, 'http://127.0.0.1:8090/health');
      return Promise.resolve(jsonResponse(server));
    },
  };
  const occupied = net.createServer();
  await new Promise<void>((resolve) => occupied.listen(0, '127.0.0.1', resolve));
  t.after(() => occupied.close());
  const address = occupied.address();
  assert.ok(address && typeof address !== 'string');
  const port = address.port;
  const status = await configure(deps, { ...defaultConfig(), local_service_port: port });
  assert.equal(status.service_url, 'http://127.0.0.1:8090');
  assert.equal(status.connection, 'managed');
  const saved = loadConfig({ fs, dataDir });
  assert.equal(saved.local_service_port, port);
  const database = openCatalog(path.join(dataDir, 'server.sqlite'));
  assert.deepEqual(listener(database), { host: '127.0.0.1', port });
  database.close();
  assert.equal((await statusFor(deps, saved)).service_url, status.service_url);
  releaseServer(state, server.pid);
  const restarted = await statusFor(
    { ...deps, fetchImpl: () => Promise.resolve(jsonResponse(server)) },
    saved,
  );
  assert.equal(restarted.service_url, `http://127.0.0.1:${port}`);
});

void test('listener origins distinguish wildcard, loopback and network addresses', () => {
  assert.equal(normalizeHost(' [::1] '), '::1');
  for (const [host, target, loopback] of [
    ['localhost', 'localhost', true],
    ['127.0.0.1', '127.0.0.1', true],
    ['127.8.9.10', '127.8.9.10', true],
    ['0.0.0.0', '127.0.0.1', false],
    ['::', '[::1]', false],
    ['::1', '[::1]', true],
    ['[::1]', '[::1]', true],
    ['::0', '[::1]', false],
    ['0:0:0:0:0:0:0:0', '[::1]', false],
    ['::0001', '[::1]', true],
    ['0:0:0:0:0:0:0:1', '[::1]', true],
    ['192.168.1.2', '192.168.1.2', false],
    ['2001:db8::2', '[2001:db8::2]', false],
    ['gpu.example', 'gpu.example', false],
  ] as const) {
    assert.equal(clientOriginForListener(host, 8090), `http://${target}:8090`);
    assert.equal(isLoopbackHost(host), loopback);
  }
  assert.throws(() => clientOriginForListener('fe80::1%en0', 8090), /IPv6/);
  for (const invalid of [
    '::1%en0',
    '127.999.1.1',
    '127.0.0.1.example',
    '[localhost]',
    '127.0.00.1',
  ])
    assert.equal(isLoopbackHost(invalid), false);
});

for (const [previous, host, url] of [
  ['offline', '::1', 'http://[::1]:9123'],
  ['incompatible', '192.168.1.42', 'http://192.168.1.42:9123'],
] as const)
  void test(
    `recover from ${previous} and follow the managed listening event for ${host}`,
    { timeout: 3000 },
    async (t) => {
      const dataDir = tempDir();
      t.after(() => fs.rmSync(dataDir, { recursive: true, force: true }));
      bundleServer(dataDir);
      const serverDir = path.join(dataDir, 'catalog');
      const database = openCatalog(path.join(serverDir, 'server.sqlite'));
      t.after(() => database.close());
      setListener(database, { host: '127.0.0.2', port: 8090 });
      const child = Object.assign(new ChildProcess(), { pid: 4242, stdin: new PassThrough() });
      const probes: string[] = [];
      const deps: CoreDependencies = {
        ...localDeps(dataDir),
        platform: 'linux',
        paths: { ...localDeps(dataDir).paths, serverDir },
        state: createStudioState(),
        randomUUID: () => identity().server,
        fetchImpl: (address) => {
          probes.push(address);
          if (address === url + '/health') return Promise.resolve(jsonResponse(identity()));
          if (previous === 'incompatible' && address.endsWith(':8090/health'))
            return Promise.resolve(jsonResponse(identity({ version: 'old' })));
          return Promise.reject(new TypeError('offline'));
        },
        spawn: (_, args, options) => {
          assert.equal(args[args.indexOf('--port') + 1], '9100');
          const fd = options.stdio?.[1];
          assert.ok(typeof fd === 'number');
          assert.deepEqual(options.stdio, ['pipe', fd, fd]);
          const event = JSON.stringify({
            event: 'listening',
            server: identity().server,
            host,
            port: 9123,
          });
          fs.writeSync(
            fd,
            'booting\n' + event.replace(identity().server, 'another') + '\n' + event.slice(0, 15),
          );
          setTimeout(
            () => fs.appendFileSync(path.join(serverDir, LOG_FILE), event.slice(15) + '\n'),
            10,
          );
          return child;
        },
      };
      const status = await configure(deps, { ...defaultConfig(), local_service_port: 9100 });
      assert.equal(probes[0], 'http://127.0.0.2:8090/health');
      assert.ok(probes.includes('http://127.0.0.2:9100/health'));
      assert.equal(status.connection, 'managed');
      assert.equal(status.service_url, url);
      assert.equal(loadConfig({ fs, dataDir }).local_service_port, 9100);
      assert.deepEqual(listener(database), { host: '127.0.0.2', port: 9100 });
      child.emit('exit', 0);
      await stopOwnedServer(deps.state);
      await t.waitFor(() =>
        assert.match(
          fs.readFileSync(path.join(serverDir, LOG_FILE), 'utf8'),
          /booting\n.*listening/,
        ),
      );
    },
  );

void test('external and unconfirmed listeners reject local port edits', async (t) => {
  const dataDir = tempDir();
  t.after(() => fs.rmSync(dataDir, { recursive: true, force: true }));
  const deps = {
    ...localDeps(dataDir),
    state: createStudioState(),
    fetchImpl: () => Promise.resolve(jsonResponse(identity())),
  };
  for (const connection of ['confirmation_required', 'external']) {
    assert.equal((await statusFor(deps, defaultConfig())).connection, connection);
    await assert.rejects(
      configure(deps, { ...defaultConfig(), local_service_port: 9100 }),
      /managed outside/,
    );
    assert.equal(loadConfig({ fs, dataDir }).local_service_port, 8090);
    await connectExisting(deps, identity().server, identity().pid);
  }
});

void test('host probes read a busy WAL without writes and tolerate missing or broken settings', async (t) => {
  const dataDir = tempDir();
  t.after(() => fs.rmSync(dataDir, { recursive: true, force: true }));
  const file = path.join(dataDir, 'server.sqlite');
  const deps = {
    ...localDeps(dataDir),
    state: createStudioState(),
    fetchImpl: () => Promise.reject(new Error('offline')),
  };
  const origin = async () => (await statusFor(deps, defaultConfig())).service_url;
  const fallback = 'http://127.0.0.1:8090';
  assert.equal(await origin(), fallback);
  assert.equal(fs.existsSync(file), false);
  const db = openCatalog(file);
  try {
    assert.equal(db.prepare('PRAGMA journal_mode').get()?.journal_mode, 'wal');
    setListener(db, { host: '::0001' });
    db.exec('BEGIN IMMEDIATE');
    assert.equal(await origin(), 'http://[::1]:8090');
    db.exec('ROLLBACK');
    for (const host of [null, '', '   ', 1, '::1%zone']) {
      setListener(db, { host });
      assert.equal(await origin(), fallback);
    }
    db.exec("UPDATE settings SET value='{' WHERE key='listener'");
    assert.equal(await origin(), fallback);
  } finally {
    db.close();
  }
  fs.writeFileSync(file, 'corrupt');
  assert.equal(await origin(), fallback);
});

void test('failed and incompatible port changes retain the previous config and close log descriptors', async (t) => {
  const root = tempDir(),
    dataDir = path.join(root, 'new', 'studio');
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  saveConfig({ fs, dataDir }, defaultConfig());
  bundleServer(dataDir);
  let fd: number | undefined;
  const deps: CoreDependencies = {
    ...localDeps(dataDir),
    state: createStudioState(),
    platform: 'linux',
    randomUUID: () => identity().server,
    fetchImpl: () => Promise.reject(new Error('offline')),
    spawn: (_, __, options) => {
      fd = options.stdio?.[1] as number;
      throw new Error('spawn failed');
    },
  };
  const next = { ...defaultConfig(), local_service_port: 9111 };
  await assert.rejects(configure(deps, next), /spawn failed/);
  assert.ok(typeof fd === 'number');
  assert.throws(() => fs.fstatSync(fd!), { code: 'EBADF' });
  assert.deepEqual(loadConfig({ fs, dataDir }), defaultConfig());
  deps.fetchImpl = () => Promise.resolve(jsonResponse(identity({ version: 'old' })));
  const status = await configure(deps, next);
  assert.equal(status.connection, 'incompatible');
  assert.match(status.connection_error!, /Incompatible/);
  assert.deepEqual(status.config, defaultConfig());
  assert.deepEqual(loadConfig({ fs, dataDir }), defaultConfig());
});
