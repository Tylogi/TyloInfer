import assert from 'node:assert/strict';
import { fork, spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, readdir, rm, rmdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { PassThrough, Readable } from 'node:stream';
import { text } from 'node:stream/consumers';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { credentials } from '@grpc/grpc-js';
import { channelOptions } from '../rpc/generated/config.ts';
import { WorkerControlServiceClient } from '../rpc/generated/worker.ts';
import type { RealtimeClientEvent } from '../../contracts/generated/inference.ts';
import { HostRpcClient } from '../rpc/client.ts';
import { generateRequest } from '../rpc/inference.ts';
import { tinyQwen, tinySpec } from './rpc-gguf.ts';

const executable = process.argv[2] ?? process.env.TYLOINFER_TEST_CUDA_HOST;

function monoWav(rate: number, samples: number) {
  const data = Buffer.alloc(44 + samples * 2);
  data.write('RIFF');
  data.writeUInt32LE(data.length - 8, 4);
  data.write('WAVEfmt ', 8);
  data.writeUInt32LE(16, 16);
  data.writeUInt16LE(1, 20);
  data.writeUInt16LE(1, 22);
  data.writeUInt32LE(rate, 24);
  data.writeUInt32LE(rate * 2, 28);
  data.writeUInt16LE(2, 32);
  data.writeUInt16LE(16, 34);
  data.write('data', 36);
  data.writeUInt32LE(samples * 2, 40);
  return data;
}

await test('CUDA Host and Worker serve a deterministic one-layer GGUF over two gRPC hops', async (t) => {
  if (!executable) return t.skip('Set TYLOINFER_TEST_CUDA_HOST or run the CUDA RPC CTest target');
  const root = await mkdtemp(join(tmpdir(), 'tyloi-rpc-engine-'));
  const rpc = new HostRpcClient();
  t.after(async () => {
    try {
      await rpc.close();
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });
  const modelPath = join(root, 'tiny-qwen.gguf');
  await writeFile(modelPath, tinyQwen());
  await rpc.start(executable);
  const instanceId = 'tiny-qwen';
  const spec = tinySpec(modelPath);
  const plan = await rpc.planModel({ loadSpec: spec });
  assert.ok(plan.feasible, plan.blockingReasons.join(', '));
  const load = await Array.fromAsync(rpc.loadInstance(spec));
  assert.ok(load.some(({ event }) => event?.$case === 'progress'));
  assert.equal(load.at(-1)?.event?.$case, 'ready');
  const { instances } = await rpc.listInstances({});
  assert.deepEqual(
    instances.map((i) => i.instanceId),
    [instanceId],
  );
  assert.deepEqual(instances[0]?.runtime?.thinkingLevels, ['none', 'on']);
  assert.equal(instances[0]?.runtime?.defaultThinkingLevel, 'on');
  const unsupported = generateRequest(
    instanceId,
    'invalid-effort',
    [{ role: 'user', content: 'hello' }],
    { reasoningEffort: 'unknown' },
  );
  await assert.rejects(Array.fromAsync(rpc.generate(unsupported)), {
    status: 400,
    code: 'unsupported_reasoning_effort',
    message: /none, on/,
  });
  const input = { $case: 'rawPrompt', value: 'abc' } as const;
  assert.deepEqual(await rpc.countTokens({ instanceId, input }), {
    tokenCount: 3,
    contextSize: 1024n,
  });
  const { scores } = await rpc.score({ instanceId, prompt: 'a', continuations: ['b', 'ca'] });
  assert.deepEqual(
    scores.map((score) => score.tokenIds),
    [[1n], [2n, 0n]],
  );
  for (const score of scores) {
    assert.equal(score.tokenLogprobs.length, score.tokenIds.length);
    assert.ok(
      Math.abs(score.logLikelihood - score.tokenLogprobs.reduce((a, b) => a + b, 0)) < 0.001,
    );
  }
  const [likely, unlikely] = scores;
  assert.ok(likely && unlikely && likely.logLikelihood > unlikely.logLikelihood);
  const generate = (requestId: string, maxTokens: number, signal?: AbortSignal) =>
    rpc.generate(
      {
        instanceId,
        requestId,
        input,
        sampling: { temperature: 0, maxTokens, stopSequences: [], stopTokenIds: [] },
        media: [],
      },
      signal,
    );
  const abort = new AbortController();
  await assert.rejects(async () => {
    for await (const { event } of generate('cancel', 900, abort.signal)) {
      if (event?.$case === 'delta') abort.abort(new Error('cancel after first token'));
    }
  }, /cancel after first token/);
  const reply = await Array.fromAsync(generate('resume', 4));
  assert.deepEqual(
    reply.flatMap(({ event }) => (event?.$case === 'delta' ? [event.value.contentDelta] : [])),
    ['b', 'b', 'b', 'b'],
  );
  const last = reply.at(-1)?.event;
  assert.ok(last?.$case === 'completed');
  assert.equal(last.value.finishReason, 'length');
  assert.equal(last.value.metrics?.completionTokens, 4);
  const wav = monoWav(16000, 1600);
  wav.writeInt16LE(16384, 44);
  const decoded = await rpc.decodeAudio({ instanceId, data: wav });
  assert.equal(decoded.pcmF32.length, 1600 * 4);
  assert.equal(Buffer.from(decoded.pcmF32).readFloatLE(), 0.5);
  await assert.rejects(rpc.decodeAudio({ instanceId, data: monoWav(1000, 601000) }), {
    status: 413,
    code: 'media_too_large',
  });
  await assert.rejects(
    rpc.prepareMedia(
      Readable.from([
        {
          instanceId,
          mimeType: '',
          input: {
            processor: 'qwen_image',
            texts: [],
            items: [{ type: 'image_url', role: 'user', size: wav.length }],
          },
          data: wav,
        },
      ]),
    ),
    { status: 422, code: 'media_invalid' },
  );
  const pcm = Buffer.alloc(16000 * 4);
  pcm.writeFloatLE(0.5, pcm.length / 2);
  const mel = await rpc.computeMel({ instanceId, sampleRate: 16000, pcmF32: pcm });
  assert.ok(mel.frames > 0 && mel.bins > 0);
  assert.equal(mel.melF32.length, mel.frames * mel.bins * 4);
  assert.ok(new Float32Array(Uint8Array.from(mel.melF32).buffer).every(Number.isFinite));
  const chunks = [pcm.subarray(0, 32123), pcm.subarray(32123)].map((data) => ({
    instanceId,
    mimeType: 'audio/pcm',
    data,
  }));
  const media = await rpc.prepareMedia(Readable.from(chunks));
  assert.ok(media.mediaHandle.length > 0);
  const init: RealtimeClientEvent = {
    event: {
      $case: 'init',
      value: {
        instanceId,
        systemPrefix: [],
        systemSuffix: [],
        referenceAudioMelF32: new Uint8Array(),
        referenceAudioFrames: 0,
        specialIds: [],
        forbiddenIds: [],
      },
    },
  };
  const pending = new PassThrough({ objectMode: true });
  pending.write(init);
  await assert.rejects(Array.fromAsync(rpc.realtime(pending, AbortSignal.timeout(5000))), {
    message: /realtime duplex is unavailable/,
    status: 422,
  });
  assert.ok(pending.destroyed);
  const replacement = { ...spec, context: { maxTokens: 512 } };
  const reload = await Array.fromAsync(rpc.reloadInstance({ instanceId, replacement }));
  assert.equal(reload.at(-1)?.event?.$case, 'ready');
  assert.equal((await rpc.countTokens({ instanceId, input })).contextSize, 512n);
  await rpc.unloadInstance({ instanceId });
  assert.deepEqual((await rpc.listInstances({})).instances, []);
});

await test('ending the Worker lease drains tyloi-engine and unlinks its socket', async (t) => {
  if (!executable) return t.skip('Set TYLOINFER_TEST_CUDA_HOST or run the CUDA RPC CTest target');
  if (process.platform === 'win32') return t.skip('Unix domain socket lifecycle');
  const root = await mkdtemp('/tmp/tyloi-engine-');
  const socket = join(root, 'worker.sock');
  const address = 'unix://' + socket;
  const worker = spawn(join(dirname(executable), 'tyloi-engine'), [
    '--listen',
    address,
    '--log-level',
    'debug',
  ]);
  const diagnostics = text(worker.stderr);
  const exited = once(worker, 'exit', { signal: AbortSignal.timeout(20000) });
  const client = new WorkerControlServiceClient(
    address,
    credentials.createInsecure(),
    channelOptions,
  );
  t.after(async () => {
    client.close();
    if (worker.exitCode === null && worker.signalCode === null) worker.kill('SIGKILL');
    await exited;
    await rm(root, { force: true, recursive: true });
  });
  const deadline = Date.now() + 10000;
  await new Promise<void>((resolve, reject) => {
    client.waitForReady(deadline, (error) => (error ? reject(error) : resolve()));
  });
  const lease = client.attachLease({ deadline });
  const pong = once(lease, 'data');
  lease.write({ sequence: 42n, sentAtUnixMs: BigInt(Date.now()) });
  assert.partialDeepStrictEqual((await pong)[0], { sequence: 42n });
  const ended = once(lease, 'end');
  lease.end();
  await ended;
  assert.deepEqual(await exited, [0, null]);
  assert.ok((await diagnostics).includes('Worker control service listening on ' + address));
  assert.equal(existsSync(socket), false);
});

async function socketFor(pid: number) {
  const args = (await readFile('/proc/' + pid + '/cmdline', 'utf8')).split('\0');
  const address = args[args.indexOf('--listen') + 1];
  assert.ok(address && address.startsWith('unix://'));
  const socket = address.slice('unix://'.length);
  assert.ok(existsSync(socket));
  return socket;
}

await test('Linux owner death reaps a loaded CUDA worker and removes both sockets', async (t) => {
  if (!executable) return t.skip('Set TYLOINFER_TEST_CUDA_HOST or run the CUDA RPC CTest target');
  if (process.platform !== 'linux') return t.skip('Linux /proc and PR_SET_PDEATHSIG');
  const root = await mkdtemp(join(tmpdir(), 'tyloi-owner-'));
  const path = join(root, 'owner.gguf');
  t.after(() => rm(root, { recursive: true, force: true }));
  await writeFile(path, tinyQwen());
  const owner = fork(new URL('./rpc-owner.ts', import.meta.url), [executable, path]);
  const exited = once(owner, 'exit');
  t.after(async () => {
    if (owner.exitCode === null && owner.signalCode === null) owner.kill('SIGKILL');
    await exited;
  });
  const host: unknown = (await once(owner, 'message', { signal: AbortSignal.timeout(30000) }))[0];
  assert.ok(typeof host === 'number' && host > 1);
  const task = '/proc/' + host + '/task';
  const children = await Promise.all(
    (await readdir(task)).map((tid) => readFile(join(task, tid, 'children'), 'utf8')),
  );
  const pids = children.join(' ').trim().split(/\s+/).map(Number);
  const [worker] = pids;
  assert.ok(pids.length === 1 && worker && worker > 1);
  const hostSocket = await socketFor(host);
  const workerSocket = await socketFor(worker);
  t.after(() => rmdir(dirname(hostSocket)));
  owner.kill('SIGKILL');
  await exited;
  const deadline = Date.now() + 10000;
  while ((existsSync('/proc/' + host) || existsSync('/proc/' + worker)) && Date.now() < deadline)
    await delay(25);
  for (const pid of [host, worker]) assert.throws(() => process.kill(pid, 0), { code: 'ESRCH' });
  assert.equal(existsSync(hostSocket), false);
  assert.equal(existsSync(workerSocket), false);
});
