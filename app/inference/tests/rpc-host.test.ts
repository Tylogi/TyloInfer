import assert from 'node:assert/strict';
import { spawn, type ChildProcess } from 'node:child_process';
import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { credentials, Metadata, status, type ServiceError } from '@grpc/grpc-js';
import { HostControlServiceClient, HostControlServiceService } from '../rpc/generated/host.ts';
import { HostRpcClient } from '../rpc/client.ts';
import type { ModelInspection, TensorEntry, TelemetryEvent } from '../rpc/generated/plan.ts';

const executable = process.argv[2] ?? process.env.TYLOINFER_TEST_HOST;
const hasHost = executable !== undefined && existsSync(executable);

const deadline = (milliseconds: number) => Date.now() + milliseconds;

function unary<TRequest, TResponse>(
  invoke: (
    request: TRequest,
    metadata: Metadata,
    options: { deadline: number },
    callback: (error: ServiceError | null, response: TResponse) => void,
  ) => unknown,
  request: TRequest,
  metadata = new Metadata(),
): Promise<TResponse> {
  return new Promise((resolve, reject) => {
    invoke(request, metadata, { deadline: deadline(10_000) }, (error, response) => {
      if (error) reject(error);
      else resolve(response);
    });
  });
}

function collectTensorNames(...pages: ModelInspection[]): string[] {
  return pages.flatMap((page) => page.tensors.map((tensor: TensorEntry) => tensor.name));
}

async function waitForFile(path: string, milliseconds = 10_000): Promise<void> {
  const end = Date.now() + milliseconds;
  for (;;) {
    try {
      await stat(path);
      return;
    } catch (error) {
      if (!(error instanceof Error) || !('code' in error) || error.code !== 'ENOENT') throw error;
      if (Date.now() >= end) throw new Error(`Timed out waiting for ${path}`, { cause: error });
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
  }
}

async function waitForExit(child: ChildProcess): Promise<[number | null, NodeJS.Signals | null]> {
  if (child.exitCode !== null || child.signalCode !== null)
    return [child.exitCode, child.signalCode];
  const [code, signal] = (await once(child, 'exit')) as [number | null, NodeJS.Signals | null];
  return [code, signal];
}

type Endpoint = { endpoint: string; token?: string; pid?: number; protocol_version?: number };

async function startHost(
  listen: string,
  endpointFile?: string,
): Promise<{
  child: ChildProcess;
  client: HostControlServiceClient;
  endpoint: Endpoint;
  socketPath?: string;
  stop: () => Promise<[number | null, NodeJS.Signals | null]>;
}> {
  assert.ok(executable);
  const args = ['--listen', listen];
  if (endpointFile) args.push('--endpoint-file', endpointFile);
  const child = spawn(executable, args, { stdio: 'ignore', windowsHide: true });
  try {
    const socketPath = listen.startsWith('unix://') ? listen.slice('unix://'.length) : undefined;
    const endpoint: Endpoint = endpointFile
      ? (await waitForFile(endpointFile),
        JSON.parse(await readFile(endpointFile, 'utf8')) as Endpoint)
      : { endpoint: listen };
    const client = new HostControlServiceClient(endpoint.endpoint, credentials.createInsecure(), {
      'grpc.use_local_subchannel_pool': 1,
      'grpc.max_receive_message_length': 64 * 1024 * 1024,
      'grpc.max_send_message_length': 64 * 1024 * 1024,
    });
    await new Promise<void>((resolve, reject) => {
      client.waitForReady(deadline(10_000), (error) => {
        if (error) {
          client.close();
          reject(error);
        } else resolve();
      });
    });
    let stopped = false;
    const stop = async () => {
      if (!stopped) {
        stopped = true;
        client.close();
        if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
      }
      const result = await waitForExit(child);
      if (endpointFile) await rm(endpointFile, { force: true });
      if (socketPath) await rm(socketPath, { force: true });
      return result;
    };
    return { child, client, endpoint, socketPath, stop };
  } catch (error) {
    if (child.pid && child.exitCode === null && child.signalCode === null) {
      child.kill();
      await waitForExit(child);
    }
    throw error;
  }
}

function u64(value: bigint): Buffer {
  const result = Buffer.alloc(8);
  result.writeBigUInt64LE(value);
  return result;
}

function u32(value: number): Buffer {
  const result = Buffer.alloc(4);
  result.writeUInt32LE(value);
  return result;
}

function ggufString(value: string): Buffer {
  const data = Buffer.from(value);
  return Buffer.concat([u64(BigInt(data.length)), data]);
}

function ggufValue(type: number, value: string | number | boolean | string[] | number[]): Buffer {
  if (Array.isArray(value)) {
    const itemType = typeof value[0] === 'string' ? 8 : type;
    return Buffer.concat([
      u32(9),
      u32(itemType),
      u64(BigInt(value.length)),
      ...value.map((item) => (itemType === 8 ? ggufString(String(item)) : u32(Number(item)))),
    ]);
  }
  if (type === 8) return Buffer.concat([u32(type), ggufString(String(value))]);
  if (type === 7) return Buffer.concat([u32(type), Buffer.from([value ? 1 : 0])]);
  if (type === 6) {
    const result = Buffer.alloc(4);
    result.writeFloatLE(Number(value));
    return Buffer.concat([u32(type), result]);
  }
  return Buffer.concat([u32(type), u32(Number(value))]);
}

function makeGguf(options: { fixture: string; companion?: boolean }): Buffer {
  const metadata: [string, number, string | number | boolean | string[] | number[]][] = [
    ['general.architecture', 8, 'llama'],
    ['rpc.fixture', 8, options.fixture],
  ];
  if (!options.companion) {
    metadata.push(
      ['llama.block_count', 4, 1],
      ['llama.embedding_length', 4, 4],
      ['llama.feed_forward_length', 4, 8],
      ['llama.attention.head_count', 4, 1],
      ['llama.attention.head_count_kv', 4, 1],
      ['llama.context_length', 4, 16],
      ['llama.attention.layer_norm_rms_epsilon', 6, 1e-5],
      ['llama.rope.freq_base', 6, 10_000],
      ['tokenizer.ggml.model', 8, 'gpt2'],
      ['tokenizer.ggml.pre', 8, 'gpt-2'],
      ['tokenizer.ggml.tokens', 8, ['a', 'b', 'Ã', '<eos>', '©', 'c']],
      ['tokenizer.ggml.merges', 8, []],
      ['tokenizer.ggml.token_type', 5, [1, 1, 1, 3, 1, 1]],
      ['tokenizer.ggml.eos_token_id', 4, 3],
      ['tokenizer.ggml.add_bos_token', 7, false],
    );
  }
  const tensors = options.companion
    ? [{ name: 'extra.weight', shape: [2], bytes: 8 }]
    : [
        { name: 'token_embd.weight', shape: [4, 6], bytes: 96 },
        { name: 'blk.0.attn_norm.weight', shape: [4], bytes: 16 },
      ];
  const header = Buffer.concat([
    Buffer.from('GGUF'),
    u32(3),
    u64(BigInt(tensors.length)),
    u64(BigInt(metadata.length)),
  ]);
  const metadataBytes = Buffer.concat(
    metadata.map(([key, type, value]) => Buffer.concat([ggufString(key), ggufValue(type, value)])),
  );
  let offset = 0;
  const tensorInfo = Buffer.concat(
    tensors.map((tensor) => {
      const current = Buffer.concat([
        ggufString(tensor.name),
        u32(tensor.shape.length),
        ...tensor.shape.map((dimension) => u64(BigInt(dimension))),
        u32(0),
        u64(BigInt(offset)),
      ]);
      offset += tensor.bytes;
      return current;
    }),
  );
  const preamble = Buffer.concat([header, metadataBytes, tensorInfo]);
  const padding = Buffer.alloc((32 - (preamble.length % 32)) % 32);
  return Buffer.concat([preamble, padding, ...tensors.map((tensor) => Buffer.alloc(tensor.bytes))]);
}

async function makeFixtures(directory: string): Promise<{ model: string; companion: string }> {
  const model = join(directory, 'rpc-host-model.gguf');
  const companion = join(directory, 'rpc-host-companion.gguf');
  await writeFile(model, makeGguf({ fixture: 'main' }));
  await writeFile(companion, makeGguf({ fixture: 'companion', companion: true }));
  assert.equal((await readFile(model)).subarray(0, 4).toString(), 'GGUF');
  return { model, companion };
}

function auth(token: string): Metadata {
  const metadata = new Metadata();
  metadata.set('authorization', `Bearer ${token}`);
  return metadata;
}

void test('closing while allocating an endpoint prevents a late host spawn', async () => {
  const client = new HostRpcClient();
  const started = client.start(process.execPath);
  await client.close();
  await assert.rejects(started, { code: 'host_connection' });
  assert.equal(client.pid, undefined);
});

void test(
  'a missing host fails startup without waiting for the lease timeout',
  { timeout: 5000 },
  async () => {
    const client = new HostRpcClient();
    await assert.rejects(
      client.start(join(tmpdir(), 'nonexistent-tyloi-host', String(process.pid))),
      { code: 'host_connection' },
    );
    await client.close();
    assert.equal(client.pid, undefined);
  },
);

void test(
  'one replacement host serves concurrent reads after the lease process crashes',
  { timeout: 30_000 },
  async (t) => {
    if (!executable) return t.skip('Set TYLOINFER_TEST_HOST or run the RPC CTest');
    const client = new HostRpcClient();
    t.after(() => client.close());
    await client.start(executable);
    const pid = client.pid;
    assert.ok(pid);
    await assert.rejects(
      client.watchTelemetry((event) => {
        if (event.event?.$case === 'staticSnapshot') process.kill(pid, 'SIGKILL');
      }, AbortSignal.timeout(10_000)),
      { status: 503 },
    );
    const [hardware, other] = await Promise.all([client.getHardware(), client.getHardware()]);
    assert.ok(hardware.os);
    assert.equal(other.cpuModel, hardware.cpuModel);
    const replacement = client.pid;
    assert.ok(replacement && replacement !== pid);
    assert.throws(() => process.kill(pid, 0), { code: 'ESRCH' });
    await client.close();
    assert.throws(() => process.kill(replacement, 0), { code: 'ESRCH' });
    await assert.rejects(client.getHardware(), { code: 'host_connection' });
  },
);

void test(
  'TS client reaches a real tyloi-host over UDS and authenticated loopback',
  { timeout: 60_000 },
  async (t) => {
    if (!hasHost && !executable) return t.skip('Set TYLOINFER_TEST_HOST or run the RPC CTest');
    assert.ok(hasHost, 'Configured host executable does not exist');
    assert.ok(executable);
    const directory = await mkdtemp(
      join(process.platform === 'win32' ? tmpdir() : '/tmp', 'tyloi-rpc-host-'),
    );
    const rpc = new HostRpcClient();
    const hosts: Awaited<ReturnType<typeof startHost>>[] = [];
    t.after(async () => {
      try {
        await Promise.all([rpc.close(), ...hosts.map((host) => host.stop())]);
      } finally {
        await rm(directory, { recursive: true, force: true });
      }
    });
    const { model, companion } = await makeFixtures(directory);
    await rpc.start(executable);

    const hardware = await rpc.getHardware();
    assert.ok(hardware.os);
    assert.ok(hardware.cpuModel);
    assert.ok(hardware.cpuLogicalCores > 0);
    assert.equal(typeof hardware.backend, 'string');
    assert.equal(hardware.pluginAbi, 1);
    assert.equal(typeof hardware.cudaRuntimeMajor, 'number');
    assert.equal(typeof hardware.cudaRuntimeMinor, 'number');
    if (hardware.backend === 'cuda') {
      assert.ok(hardware.cudaRuntimeMajor > 0);
      assert.ok(hardware.cudaManagedKvBytes !== undefined);
      assert.ok(hardware.cudaStagingBytes !== undefined);
    }

    const first = await rpc.inspectModel(model, { pageSize: 1, companionPaths: [companion] });
    assert.equal(first.format, 'gguf');
    assert.equal(first.cacheProfile?.components[0]?.bytesPerRow, 16n);
    assert.equal(first.yarn?.native, 16);
    const loadSpec = {
      source: { modelPath: model, companionPaths: [companion], pluginPaths: [] },
      context: { automatic: true },
      labels: {},
    };
    const plan = await rpc.planModel({ loadSpec });
    assert.equal(plan.feasible, true);
    assert.equal(plan.weightsBytes, first.totalWeightBytes);
    assert.equal(plan.contextSize, 16);
    assert.equal(plan.maxFeasibleContext, 16);
    assert.equal(plan.projectedSpec?.requested?.context?.maxTokens, undefined);
    assert.equal(plan.projectedSpec?.effective?.context?.maxTokens, 16);
    assert.deepEqual(plan.cacheProfile, first.cacheProfile);
    assert.deepEqual(plan.yarn, first.yarn);
    assert.equal(plan.tier?.rawBytes, 256n);
    const blocked = await rpc.planModel({
      loadSpec: { ...loadSpec, context: { maxTokens: 17 } },
    });
    assert.equal(blocked.feasible, false);
    assert.deepEqual(blocked.blockingReasons, ['model_context_limit']);
    await assert.rejects(rpc.planModel({}), { code: 'invalid_spec', status: 400 });
    await assert.rejects(rpc.planModel({ loadSpec, model: first }), {
      code: 'invalid_spec',
      status: 400,
    });
    await assert.rejects(rpc.planModel({ loadSpec }, AbortSignal.abort()), { name: 'AbortError' });
    const configPath = join(directory, 'config.json');
    await writeFile(configPath, JSON.stringify({ model_type: 7 }));
    const unknown = await rpc.inspectModel(model, { configPath });
    assert.deepEqual(unknown.qsaCacheLayout, {});
    assert.equal(first.vocabSize, 6);
    assert.ok(first.metadata.gguf_metadata);
    assert.match(first.metadata.gguf_metadata, /rpc\.fixture/);
    assert.ok(first.paths.some((path) => path.endsWith('rpc-host-companion.gguf')));
    assert.equal(first.tensors.length, 1);
    assert.ok(first.nextPageToken);
    const pages = [first];
    for (;;) {
      const pageToken = pages.at(-1)?.nextPageToken;
      if (!pageToken) break;
      pages.push(
        await rpc.inspectModel(model, {
          pageSize: 1,
          pageToken,
          companionPaths: [companion],
        }),
      );
    }
    const names = collectTensorNames(...pages);
    assert.equal(names.length, 3);
    assert.equal(new Set(names).size, names.length);
    assert.ok(names.some((name) => name.includes('token_embedding')));
    assert.ok(names.some((name) => name.includes('extra')));

    assert.equal(await rpc.decodeTokens(model, [0n, 1n]), 'ab');
    // GPT-2 pieces Ã and © represent the two bytes of é.
    assert.equal(await rpc.decodeTokens(model, [2]), '\uFFFD');
    assert.equal(await rpc.decodeTokens(model, [2, 4]), 'é');

    const telemetryController = new AbortController();
    let staticEvent: TelemetryEvent | undefined;
    let dynamicEvent: TelemetryEvent | undefined;
    const telemetryDone = rpc.watchTelemetry(
      (event) => {
        if (event.event?.$case === 'staticSnapshot') staticEvent = event;
        if (event.event?.$case === 'dynamicMetrics') {
          dynamicEvent = event;
          telemetryController.abort();
        }
      },
      telemetryController.signal,
      20,
    );
    await assert.rejects(telemetryDone, { name: 'AbortError' });
    assert.equal(staticEvent?.event?.$case, 'staticSnapshot');
    assert.ok(staticEvent?.event?.value.hardware);
    assert.equal(dynamicEvent?.event?.$case, 'dynamicMetrics');

    const controller = new AbortController();
    const cancelled = rpc.watchTelemetry(() => {}, controller.signal, 20);
    controller.abort();
    await assert.rejects(cancelled, { name: 'AbortError' });
    await assert.rejects(rpc.inspectModel(join(directory, 'missing')), {
      code: 'model_not_found',
      status: 404,
    });
    await assert.rejects(rpc.inspectModel(model, { pageToken: 'bad' }), {
      code: 'invalid_spec',
      status: 400,
    });
    await assert.rejects(rpc.decodeTokens(model, [6]), { code: 'invalid_spec', status: 400 });
    await assert.rejects(rpc.decodeTokens(model, [1n << 64n]), RangeError);
    const pid = rpc.pid;
    assert.ok(pid);
    await rpc.close();
    assert.throws(() => process.kill(pid, 0), { code: 'ESRCH' });

    if (process.platform !== 'win32') {
      const socket = join(directory, 'host.sock');
      const uds = await startHost(`unix://${socket}`);
      hosts.push(uds);

      const lease = uds.client.attachOwnerLease({ deadline: deadline(10_000) });
      lease.on('error', () => {});
      lease.write({ sequence: 1n, sentAtUnixMs: BigInt(Date.now()) });
      const stream = uds.client.watchTelemetry(
        { instanceIds: [], intervalMs: 60_000 },
        { deadline: deadline(30_000) },
      );
      stream.on('error', () => {});
      await once(stream, 'data', { signal: AbortSignal.timeout(10_000) });
      assert.equal((await stat(socket)).mode & 0o777, 0o600);
      assert.equal((await stat(directory)).mode & 0o777, 0o700);
      lease.end();
      const [code, signal] = await waitForExit(uds.child);
      assert.equal(code, 0);
      assert.equal(signal, null);
      assert.equal(existsSync(socket), false);
      await uds.stop();
      stream.cancel();
    }
    const endpointFile = join(directory, 'host.endpoint.json');
    const loopback = await startHost('127.0.0.1:0', endpointFile);
    hosts.push(loopback);
    assert.ok(loopback.endpoint.token);
    assert.match(loopback.endpoint.token, /^[0-9a-f]{64}$/i);
    const token = loopback.endpoint.token;
    const wrongToken = (token.startsWith('0') ? '1' : '0') + token.slice(1);
    for (const metadata of [new Metadata(), auth(wrongToken)]) {
      await assert.rejects(
        unary(loopback.client.getHardware.bind(loopback.client), { refresh: false }, metadata),
        { code: status.UNAUTHENTICATED },
      );
    }
    assert.equal(loopback.endpoint.pid, loopback.child.pid);
    assert.equal(loopback.endpoint.protocol_version, 1);
    const authenticated = await unary(
      loopback.client.getHardware.bind(loopback.client),
      { refresh: false },
      auth(loopback.endpoint.token),
    );
    assert.ok(authenticated.os);
    // grpc-js normally repairs malformed UTF-8 while decoding. Check the wire bytes first.
    const decode = HostControlServiceService.decodeTokens;
    const encoded = await new Promise<Buffer>((resolve, reject) => {
      loopback.client.makeUnaryRequest(
        decode.path,
        decode.requestSerialize,
        (bytes) => bytes,
        { modelPath: model, tokenIds: [2n] },
        auth(token),
        { deadline: deadline(5_000) },
        (error, response) => {
          if (error || !response) reject(error ?? new Error('Missing token response'));
          else resolve(response);
        },
      );
    });
    assert.deepEqual(encoded, decode.responseSerialize({ text: '\uFFFD' }));
    const loopbackLease = loopback.client.attachOwnerLease(auth(loopback.endpoint.token), {
      deadline: deadline(10_000),
    });
    loopbackLease.on('error', () => {});
    loopbackLease.write({ sequence: 1n, sentAtUnixMs: BigInt(Date.now()) });
    loopbackLease.end();
    const [loopbackCode, loopbackSignal] = await waitForExit(loopback.child);
    assert.equal(loopbackCode, 0);
    assert.equal(loopbackSignal, null);
    assert.equal(existsSync(endpointFile), false);
    await loopback.stop();
  },
);
