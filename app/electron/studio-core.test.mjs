import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
  LOG_FILE, LOG_ROTATE_BYTES, checkLocalPorts, configure, connectExisting, createStudioState,
  defaultConfig, isLoopbackService, loadConfig, normalizedHttpUrl, openLog, ownsServer,
  acceptsServer, packagedRuntime, probeServer, releaseServer, resolveServerProgram,
  saveConfig, serverEnvironment, startLocal, startupFailure, statusFor, stopOwnedServer,
  trustedExternalUrl, validateConfig, validateServerIdentity,
} from './studio-core.mjs';

const VERSION = '0.1.0';

function tempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'studio-core-'));
}

function identity(overrides = {}) {
  return {
    service: 'tyloinfer-server', protocol_version: '1.0', studio_protocol_version: '1.0',
    version: VERSION, instance_id: '22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11',
    workspace_id: 'a'.repeat(64), pid: 4242, launch_mode: 'cli', ...overrides,
  };
}

function jsonResponse(body, ok = true, status = 200) {
  return { ok, status, json: async () => body, text: async () => JSON.stringify(body) };
}

test('remote urls normalize and reject credentials or non-http schemes', () => {
  assert.equal(normalizedHttpUrl('https://example.com:8443/base//', 'remote_url'), 'https://example.com:8443/base');
  for (const bad of ['ftp://example.com', 'https://user:pass@example.com', 'not a url', 'https://']) {
    assert.throws(() => normalizedHttpUrl(bad, 'remote_url'), undefined, bad);
  }
  const config = validateConfig({ mode: 'remote', remote_url: 'http://192.168.1.5:9000/', local_service_port: 8090 });
  assert.equal(config.remote_url, 'http://192.168.1.5:9000');
  assert.throws(() => validateConfig({ ...defaultConfig(), local_service_port: 0 }));
  assert.throws(() => validateConfig({ ...defaultConfig(), local_service_port: 70000 }));
});

test('only loopback service endpoints count as loopback', () => {
  for (const url of ['http://localhost:8090', 'https://LOCALHOST:8090', 'http://127.0.0.1:8090', 'http://127.0.0.2:8090', 'http://[::1]:8090']) {
    assert.ok(isLoopbackService(url), url);
  }
  for (const url of ['https://example.com', 'http://localhost.example.com', 'http://192.168.1.2:8090', 'http://[::2]:8090', 'not a URL']) {
    assert.ok(!isLoopbackService(url), url);
  }
});

test('identity requires compatible versions and real instance fields', () => {
  validateServerIdentity(identity(), VERSION);
  for (const invalid of [
    identity({ version: '0.0.0' }), identity({ protocol_version: '2.0' }),
    identity({ studio_protocol_version: '' }), identity({ instance_id: '' }),
    identity({ workspace_id: 'invalid' }), identity({ pid: 0 }), identity({ launch_mode: 'unknown' }),
  ]) {
    assert.throws(() => validateServerIdentity(invalid, VERSION), JSON.stringify(invalid));
  }
});

test('probe maps health and handshake failures to stable messages', async () => {
  const offline = await probeServer(async () => { throw new TypeError('fetch failed'); }, 'http://127.0.0.1:1', { timeoutMs: 100, expectedVersion: VERSION });
  assert.equal(offline, null);
  const foreign = await probeServer(async () => jsonResponse({ service: 'other' }), 'http://x', { timeoutMs: 100, expectedVersion: VERSION });
  assert.equal(foreign, null);
  await assert.rejects(
    probeServer(async url => url.endsWith('/health/identity') ? jsonResponse({}, false, 404) : jsonResponse({ service: 'tyloinfer-server' }),
      'http://x', { timeoutMs: 100, expectedVersion: VERSION }),
    /does not support Studio's instance handshake/,
  );
  const found = await probeServer(async url => url.endsWith('/health/identity') ? jsonResponse(identity()) : jsonResponse({ service: 'tyloinfer-server' }),
    'http://x', { timeoutMs: 100, expectedVersion: VERSION });
  assert.equal(found.instance_id, identity().instance_id);
});

test('config survives a save-load round trip and rejects corrupt files', () => {
  const dataDir = tempDir();
  assert.deepEqual(loadConfig({ fs, dataDir }), defaultConfig());
  saveConfig({ fs, dataDir }, { mode: 'remote', remote_url: 'https://gpu.example:9443', local_service_port: 8090 });
  assert.equal(loadConfig({ fs, dataDir }).remote_url, 'https://gpu.example:9443');
  fs.writeFileSync(path.join(dataDir, 'studio.json'), '{ nope');
  assert.throws(() => loadConfig({ fs, dataDir }));
  fs.rmSync(dataDir, { recursive: true, force: true });
});

test('startup rejects shared or occupied api ports', async () => {
  const dataDir = tempDir();
  fs.writeFileSync(path.join(dataDir, 'listener.json'), '{"anthropic_port":19290}');
  await assert.rejects(checkLocalPorts({ fs, net, dataDir, openaiPort: 19290 }), /cannot share port 19290/);

  const occupied = net.createServer();
  await new Promise(resolve => occupied.listen(0, '127.0.0.1', resolve));
  const occupiedPort = occupied.address().port;
  fs.writeFileSync(path.join(dataDir, 'listener.json'), `{"anthropic_port":${occupiedPort}}`);
  await assert.rejects(checkLocalPorts({ fs, net, dataDir, openaiPort: 18777 }), new RegExp(`Anthropic API port ${occupiedPort} is already in use`));
  fs.writeFileSync(path.join(dataDir, 'listener.json'), `{"anthropic_port":18778}`);
  await assert.rejects(checkLocalPorts({ fs, net, dataDir, openaiPort: occupiedPort }), new RegExp(`OpenAI API port ${occupiedPort} is already in use`));
  occupied.close();
  fs.rmSync(dataDir, { recursive: true, force: true });
});

test('startup failure shows only this launch and bounds the log tail', () => {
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
  assert.ok(startupFailure({ fs }, path.join(dataDir, 'missing.log'), 0, 'Server exited.').startsWith('Server exited.\nServer log:'));
  fs.rmSync(dataDir, { recursive: true, force: true });
});

test('openLog rotates a full log and keeps the backup', () => {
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

test('program discovery skips Studio itself and falls back to python', () => {
  const directory = tempDir();
  const resourceDir = path.join(directory, 'resources');
  const execPath = path.join(directory, 'TyloInfer');
  fs.mkdirSync(resourceDir, { recursive: true });
  const deps = { fs, platform: 'linux', execPath, resourceDir, pathValue: `${directory}:${os.tmpdir()}` };
  const bundled = path.join(resourceDir, 'tyloinfer-server', 'tyloinfer-server');
  fs.mkdirSync(path.dirname(bundled), { recursive: true });
  fs.writeFileSync(bundled, 'server');
  assert.deepEqual(resolveServerProgram(deps), { program: `${resourceDir}/tyloinfer-server/tyloinfer-server`, pythonModule: false });

  fs.rmSync(path.join(resourceDir, 'tyloinfer-server'), { recursive: true });
  fs.writeFileSync(execPath, 'studio'); // real executable for the self-reference check
  const onPath = path.join(directory, 'tyloinfer');
  fs.writeFileSync(onPath, 'cli');
  assert.deepEqual(resolveServerProgram(deps), { program: `${directory}/tyloinfer`, pythonModule: false });
  fs.unlinkSync(onPath);

  const alias = path.join(directory, 'tyloinfer');
  fs.symlinkSync(execPath, alias);
  let error = null;
  try { resolveServerProgram({ ...deps, pathValue: directory }); } catch (failure) { error = failure; }
  // With only a self-referencing alias there is no python either, so this throws.
  assert.match(error.message, /neither tyloinfer nor Python is on PATH/);
  fs.unlinkSync(alias);

  const python = path.join(directory, 'python3');
  fs.writeFileSync(python, 'python');
  assert.deepEqual(resolveServerProgram({ ...deps, pathValue: directory }), { program: `${directory}/python3`, pythonModule: true });
  fs.rmSync(directory, { recursive: true, force: true });
});

test('runtime and environment follow the packaged layout', () => {
  const directory = tempDir();
  const appDir = path.join(directory, 'TyloInfer.app', 'Contents', 'MacOS');
  const frameworks = path.join(directory, 'TyloInfer.app', 'Contents', 'Frameworks');
  const resourceDir = path.join(directory, 'TyloInfer.app', 'Contents', 'Resources');
  fs.mkdirSync(appDir, { recursive: true });
  fs.mkdirSync(frameworks, { recursive: true });
  fs.mkdirSync(resourceDir, { recursive: true });
  const execPath = path.join(appDir, 'TyloInfer');
  fs.writeFileSync(execPath, 'studio');
  const runtime = path.join(appDir, 'mfq-decode-metal');
  fs.writeFileSync(runtime, 'runtime');
  fs.writeFileSync(path.join(resourceDir, 'mlx.metallib'), 'metal');
  fs.writeFileSync(path.join(frameworks, 'libmfq_avfoundation_video.dylib'), 'dylib');
  assert.equal(packagedRuntime({ fs, platform: 'darwin', execPath, resourceDir }), runtime);
  const env = serverEnvironment({
    fs, platform: 'darwin', pathSeparator: ':', baseEnv: { PATH: '/usr/bin' },
    resourceDir, execPath, runtimePath: runtime,
  });
  assert.equal(env.TYLOINFER_MLX_METALLIB, `${resourceDir}/mlx.metallib`);
  assert.ok(env.TYLOINFER_AVFOUNDATION_VIDEO_LIBRARY.endsWith('Frameworks/libmfq_avfoundation_video.dylib'));
  assert.equal(env.PATH, '/usr/bin');

  const winEnv = serverEnvironment({
    fs, platform: 'win32', pathSeparator: ';', baseEnv: { Path: 'C:\\Windows' },
    resourceDir, execPath: 'C:\\apps\\TyloInfer.exe', runtimePath: 'C:\\resources\\mfq-runtime.exe',
  });
  assert.equal(winEnv.Path, 'C:\\resources;C:\\Windows');
  fs.rmSync(directory, { recursive: true, force: true });
});

test('ownership needs pid and instance id and accepts bind url and identity', () => {
  const state = createStudioState();
  const server = identity({ pid: 555, launch_mode: 'studio' });
  assert.ok(!ownsServer(state, server));
  state.serverInput = { pid: 555, instanceId: server.instance_id, stdin: { end() {}, on() {} } };
  assert.ok(ownsServer(state, server));
  assert.ok(!ownsServer(state, { ...server, instance_id: 'other' }));
  assert.ok(!ownsServer(state, { ...server, launch_mode: 'cli' }));
  assert.ok(!acceptsServer(state, 'http://127.0.0.1:8090', server));
  state.externalServer = { url: 'http://127.0.0.1:8090', identity: server };
  assert.ok(acceptsServer(state, 'http://127.0.0.1:8090', server));
  assert.ok(!acceptsServer(state, 'http://127.0.0.1:8092', server));

  let closed = 0;
  state.serverInput = { pid: 555, instanceId: server.instance_id, stdin: { end() { closed += 1; } } };
  releaseServer(state, 999);
  assert.equal(closed, 0);
  releaseServer(state, 555);
  assert.equal(closed, 1);
  assert.equal(state.serverInput, null);
});

test('external confirmation is bound to url instance and workspace', () => {
  const state = createStudioState();
  const server = identity();
  state.externalServer = { url: 'http://127.0.0.1:8090', identity: server };
  assert.ok(!acceptsServer(state, 'http://127.0.0.1:8090', { ...server, instance_id: 'different' }));
  assert.ok(!acceptsServer(state, 'http://127.0.0.1:8090', { ...server, workspace_id: 'b'.repeat(64) }));
});

function spawnHarness(childFactory) {
  return { childFactory, seen: null };
}

for (const agent of [false, true]) {
  test((agent ? 'Agent' : 'Studio') + ' starts and stops its bundled Core', async () => {
    const directory = tempDir();
    const dataDir = path.join(directory, 'data');
    const resourceDir = path.join(directory, 'resources');
    fs.mkdirSync(dataDir, { recursive: true });
    fs.mkdirSync(resourceDir, { recursive: true });
    const bundled = path.join(resourceDir, 'tyloinfer-server', 'tyloinfer-server');
    fs.mkdirSync(path.dirname(bundled), { recursive: true });
    fs.writeFileSync(bundled, 'server');

    let instanceId = null;
    const fakeChild = Object.assign(new EventEmitter(), { pid: 4242, stdin: { end() {}, on() {} } });
    const deps = {
      fs, net, state: createStudioState(), startupPollMs: 5,
      env: { PATH: '/usr/bin' }, randomUUID: () => '22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11',
      paths: { dataDir, execPath: path.join(directory, 'TyloInfer'), resourceDir },
      platform: 'linux', expectedVersion: VERSION,
      spawn: (program, args, options) => {
        deps.spawnSeen = { program, args, options };
        setTimeout(() => fakeChild.emit('exit', 0), 1000); // keep it alive during the probe
        return fakeChild;
      },
      // The port is free until Studio spawns its own server.
      fetchImpl: async url => {
        if (!deps.spawnSeen) throw new TypeError('connection refused');
        if (url.endsWith('/health/identity')) return jsonResponse(identity({ pid: 4242, launch_mode: 'studio' }));
        if (url.endsWith('/health')) return jsonResponse({ service: 'tyloinfer-server' });
        return jsonResponse({}, false, 404);
      },
    };
    const config = { mode: 'local', remote_url: 'http://127.0.0.1:8090', local_service_port: 18811 };
    const status = await startLocal(deps, config, { agent });
    if (!agent) {
      assert.equal(status.connection, 'managed');
      assert.equal(status.managed_pid, 4242);
    }
    assert.equal(deps.spawnSeen.args.includes('--no-web-ui'), agent);
    assert.equal(deps.spawnSeen.program, bundled);
    assert.ok(deps.spawnSeen.args.includes('--exit-on-stdin-close'));
    assert.ok(deps.spawnSeen.args.includes('22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11'));
    assert.equal(deps.spawnSeen.options.detached, true);

    if (!agent) {
      const again = await startLocal(deps, config);
      assert.equal(again.connection, 'managed');
    }

    // stop closes stdin and waits for the exit that stdin EOF triggers
    await stopOwnedServer(deps.state, { timeoutMs: 5000 });
    assert.equal(deps.state.serverChild, null);
    assert.equal(deps.state.serverInput, null);
    await stopOwnedServer(deps.state); // idempotent
    fs.rmSync(directory, { recursive: true, force: true });
  });
}

test('stopOwnedServer times out with an error and leaves no pending waiters', async () => {
  const fakeChild = Object.assign(new EventEmitter(), { pid: 9, stdin: { end() {}, on() {} } });
  const state = createStudioState();
  state.serverChild = fakeChild;
  state.serverInput = { pid: 9, instanceId: 'x', stdin: fakeChild.stdin };
  let ended = false;
  fakeChild.stdin.end = () => { ended = true; };
  await assert.rejects(stopOwnedServer(state, { timeoutMs: 20 }), /did not stop within 30 seconds/);
  assert.ok(ended);
  // A late exit finds no dangling state: cleanup already ran for the pipe.
  assert.equal(state.serverInput, null);
  fakeChild.emit('exit', 0);
});

test('startLocal reports a fast server death with only this-launch logs', async () => {
  const directory = tempDir();
  const dataDir = path.join(directory, 'data');
  const resourceDir = path.join(directory, 'resources');
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(resourceDir, { recursive: true });
  const bundled = path.join(resourceDir, 'tyloinfer-server', 'tyloinfer-server');
  fs.mkdirSync(path.dirname(bundled), { recursive: true });
  fs.writeFileSync(bundled, 'server');
  fs.writeFileSync(path.join(dataDir, LOG_FILE), 'old launch text\n');
  const fakeChild = Object.assign(new EventEmitter(), { pid: 7, stdin: { end() {}, on() {} } });
  const deps = {
    fs, net, state: createStudioState(), startupPollMs: 5, env: { PATH: '/usr/bin' },
    randomUUID: () => '22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11',
    paths: { dataDir, execPath: `${directory}/TyloInfer`, resourceDir },
    platform: 'linux', expectedVersion: VERSION,
    spawn: () => { setTimeout(() => fakeChild.emit('exit', 1), 0); return fakeChild; },
    fetchImpl: async () => { throw new TypeError('connection refused'); },
  };
  await assert.rejects(
    startLocal(deps, { ...defaultConfig(), local_service_port: 18812 }),
    /could not start \(exit 1\)/,
  );
  assert.equal(deps.state.serverChild, null);
  assert.equal(deps.state.serverInput, null);
  fs.rmSync(directory, { recursive: true, force: true });
});

test('startLocal refuses to double-start or hijack a foreign server', async () => {
  const directory = tempDir();
  const dataDir = path.join(directory, 'data');
  fs.mkdirSync(dataDir, { recursive: true });
  const deps = {
    fs, net, state: createStudioState(), startupPollMs: 5, env: { PATH: '/usr/bin' },
    randomUUID: () => '22f0c4a2-9a5e-4c73-b3a8-8f0a1f6e1c11',
    paths: { dataDir, execPath: `${directory}/TyloInfer`, resourceDir: directory },
    platform: 'linux', expectedVersion: VERSION,
    spawn: () => { throw new Error('must not spawn'); },
    fetchImpl: async url => {
      if (url.endsWith('/health/identity')) return jsonResponse(identity({ launch_mode: 'cli' }));
      return jsonResponse({ service: 'tyloinfer-server', protocol_version: '1.0' });
    },
  };
  await startLocal(deps, { ...defaultConfig(), local_service_port: 18813 }, { agent: true });
  assert.equal(deps.state.serverChild, null);
  await assert.rejects(
    startLocal(deps, { ...defaultConfig(), local_service_port: 18813 }),
    /independently managed TyloInfer Server/,
  );

  // Second launch while Studio's own pipe is open must not spawn a second core.
  deps.fetchImpl = async () => { throw new TypeError('connection refused'); };
  const fakeChild = Object.assign(new EventEmitter(), { pid: 4242, stdin: { end() {}, on() {} } });
  deps.spawn = () => { throw new Error('must not spawn twice'); };
  deps.state.serverInput = { pid: 4242, instanceId: 'locked-instance', stdin: { end() {}, on() {} } };
  await assert.rejects(
    startLocal(deps, { ...defaultConfig(), local_service_port: 18814 }),
    /already starting or unavailable/,
  );
  fs.rmSync(directory, { recursive: true, force: true });
});

test('connectExisting confirms the exact instance before accepting it', async () => {
  const directory = tempDir();
  fs.writeFileSync(path.join(directory, 'studio.json'), JSON.stringify({
    mode: 'remote', remote_url: 'https://gpu.example', local_service_port: 8090,
  }));
  const server = identity();
  const deps = {
    fs, state: createStudioState(), expectedVersion: VERSION,
    paths: { dataDir: directory },
    fetchImpl: async url => url.endsWith('/health/identity') ? jsonResponse(server) : jsonResponse({ service: 'tyloinfer-server' }),
  };
  await assert.rejects(connectExisting(deps, 'wrong', server.workspace_id), /instance changed/);
  await connectExisting(deps, server.instance_id, server.workspace_id);
  assert.ok(acceptsServer(deps.state, 'https://gpu.example', server));
  const status = await statusFor(deps, loadConfig({ fs, dataDir: directory }));
  assert.equal(status.connection, 'external');
  assert.equal(status.reachable, true);
  fs.rmSync(directory, { recursive: true, force: true });
});

test('status marks incompatible servers and offline endpoints apart', async () => {
  const directory = tempDir();
  const deps = {
    fs, state: createStudioState(), expectedVersion: VERSION, paths: { dataDir: directory },
    fetchImpl: async url => url.endsWith('/health/identity')
      ? jsonResponse(identity({ version: '9.9.9' }))
      : jsonResponse({ service: 'tyloinfer-server' }),
  };
  const broken = await statusFor(deps, { ...defaultConfig(), remote_url: 'https://gpu.example' });
  assert.equal(broken.connection, 'incompatible');
  assert.match(broken.connection_error, /Incompatible TyloInfer Server/);
  deps.fetchImpl = async () => { throw new TypeError('offline'); };
  const offline = await statusFor(deps, defaultConfig());
  assert.equal(offline.connection, 'offline');
  assert.equal(offline.reachable, false);
  fs.rmSync(directory, { recursive: true, force: true });
});

test('external links are limited to the trusted host list', () => {
  assert.equal(trustedExternalUrl('https://github.com/Tylogi/TyloInfer'), 'https://github.com/Tylogi/TyloInfer');
  for (const bad of ['http://github.com/x', 'https://evil.example', 'https://github.com:8443/x',
    'https://user@github.com', 'https://huggingface.co.evil.example']) {
    assert.throws(() => trustedExternalUrl(bad), /trusted TyloInfer model and release hosts/, bad);
  }
});

test('configure saves remote settings and rejects invalid configs before locking', async () => {
  const directory = tempDir();
  const deps = {
    fs, state: createStudioState(), expectedVersion: VERSION, paths: { dataDir: directory },
    credentialGet: async () => '',
    fetchImpl: async () => { throw new TypeError('offline'); },
  };
  const status = await configure(deps, { mode: 'remote', remote_url: 'https://gpu.example:9443/', local_service_port: 8090 });
  assert.equal(status.connection, 'offline');
  assert.equal(loadConfig({ fs, dataDir: directory }).remote_url, 'https://gpu.example:9443');
  await assert.rejects(configure(deps, { mode: 'remote', remote_url: 'ftp://x', local_service_port: 8090 }), /must be an HTTP or HTTPS URL/);
  fs.rmSync(directory, { recursive: true, force: true });
});
