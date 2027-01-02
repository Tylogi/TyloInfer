import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { readFile, readdir } from 'node:fs/promises';
import { connect } from 'node:http2';
import { createInterface } from 'node:readline';
import { test } from 'node:test';
import { credentials, Metadata, status, type ServiceError } from '@grpc/grpc-js';
import { ErrorCode } from '../../contracts/generated/common.ts';
import { KvPrecisionMode, type LoadSpec } from '../../contracts/generated/spec.ts';
import { channelOptions, errorMetadataKey } from '../rpc/generated/config.ts';
import { ErrorDetail } from '../rpc/generated/common.ts';
import { detailError } from '../rpc/client.ts';
import { HostControlServiceClient } from '../rpc/generated/host.ts';
import type { PlanResult } from '../rpc/generated/plan.ts';
import { LoadSpec as LoadSpecCodec } from '../rpc/generated/spec.ts';

void test('the design embeds every protocol file verbatim', async () => {
  const protocol = new URL('../../../../protocol/', import.meta.url);
  const design = await readFile(new URL('../docs/design/grpc-architecture.md', protocol), 'utf8');
  const blocks = [...design.matchAll(/^```protobuf\r?\n([\s\S]*?)^```/gm)].map((match) => match[1]);
  const schemas = (await readdir(protocol)).filter((name) => name.endsWith('.proto'));
  assert.equal(blocks.length, schemas.length);
  for (const name of schemas) {
    assert.ok(blocks.includes(await readFile(new URL(name, protocol), 'utf8')), name);
  }
});

void test('media trailers map to their HTTP error classes', () => {
  for (const [reason, transport, expected] of [
    ['media_invalid', 400, 422],
    ['media_too_large', 429, 413],
    ['cancelled', 499, 499],
    ['timeout', 504, 504],
  ] as const) {
    const code =
      reason === 'cancelled' ? ErrorCode.ERROR_CODE_CANCELLED : ErrorCode.ERROR_CODE_INVALID_SPEC;
    const error = detailError({ code, message: 'media failure', metadata: { reason } }, transport);
    assert.equal(error.status, expected);
    assert.equal(error.code, reason);
  }
});

const specs: LoadSpec[] = [
  { labels: {} },
  {
    instanceId: 'model',
    source: { modelPath: 'model.gguf', companionPaths: ['vision.gguf'], pluginPaths: [] },
    placement: {
      devices: [{ index: 0 }],
      splitRatios: [1],
      cpuOffloadLayers: [],
      tensorParallel: false,
    },
    deterministic: false,
    context: { maxTokens: 0 },
    kv: {
      precision: KvPrecisionMode.KV_PRECISION_MODE_AUTO,
      preallocate: false,
      gpuBudgetBytes: 0n,
    },
    prefixCache: { enabled: true, hotBytes: 1n << 54n },
    batching: { prefillChunkTokens: -(1n << 63n), residentBudgetBytes: (1n << 64n) - 1n },
    speculative: { enableMtp: false },
    pairedDecision: { priority: 0 },
    labels: { owner: '协议测试' },
  },
  { batching: { prefillChunkTokens: (1n << 63n) - 1n, residentBudgetBytes: 0n }, labels: {} },
];

function checkSpec(actual: LoadSpec | undefined, expected: LoadSpec) {
  assert.ok(actual);
  assert.partialDeepStrictEqual(actual, expected);
  assert.equal(actual.deterministic, expected.deterministic);
  assert.equal(actual.context?.maxTokens, expected.context?.maxTokens);
  assert.equal(actual.context?.enableYarn, undefined);
  assert.equal(actual.kv?.ramBudgetBytes, undefined);
  assert.equal(actual.batching?.maxConcurrentRequests, undefined);
  assert.equal(actual.batching?.prefillChunkTokens, expected.batching?.prefillChunkTokens);
  assert.equal(actual.batching?.residentBudgetBytes, expected.batching?.residentBudgetBytes);
}

void test('LoadSpec preserves absent fields, explicit defaults and 64-bit limits', () => {
  for (const spec of specs) {
    checkSpec(LoadSpecCodec.decode(LoadSpecCodec.encode(spec).finish()), spec);
  }
});

void test('C++ transport accepts idle pings, echoes LoadSpec and returns binary error trailers', async (t) => {
  const fixture = process.argv[2] ?? process.env.TYLOINFER_TEST_RPC;
  if (!fixture || !existsSync(fixture))
    return t.skip('Run tyloinfer-rpc-roundtrip via CTest with the native fixture');
  const server = spawn(fixture, ['serve'], { stdio: ['ignore', 'pipe', 'inherit'] });
  t.after(() => {
    server.kill();
  });
  const exited = once(server, 'exit');
  const lines = createInterface({ input: server.stdout });
  const timeout = setTimeout(() => server.kill('SIGKILL'), 10_000);
  const address = await Promise.race([
    new Promise<string>((resolve) => lines.once('line', resolve)),
    exited.then(() => {
      if (server.killed) throw new Error('RPC fixture startup timed out');
      throw new Error('RPC fixture exited before startup');
    }),
  ]).finally(() => {
    clearTimeout(timeout);
    lines.close();
  });
  assert.equal(channelOptions['grpc.keepalive_permit_without_calls'], 0);
  assert.equal(channelOptions['grpc.http2.max_pings_without_data'], 0);
  // An idle HTTP/2 connection must survive more pings than gRPC's strike limit.
  const idle = connect(`http://${address}`);
  t.after(() => idle.destroy());
  await once(idle, 'remoteSettings');
  for (let i = 0; i < 5; i++) {
    await new Promise<void>((resolve, reject) => {
      idle.ping((error) => (error ? reject(error) : resolve()));
    });
  }
  idle.close();

  const client = new HostControlServiceClient(
    address,
    credentials.createInsecure(),
    channelOptions,
  );
  t.after(() => client.close());
  const plan = (loadSpec?: LoadSpec) =>
    new Promise<PlanResult>((resolve, reject) => {
      client.planModel(
        { loadSpec },
        new Metadata(),
        { deadline: Date.now() + 5000 },
        (error, result) => {
          if (error) reject(error);
          else resolve(result);
        },
      );
    });
  for (const spec of specs) {
    const response = await plan(spec);
    checkSpec(response.projectedSpec?.requested, spec);
  }
  await assert.rejects(plan(), (error: ServiceError) => {
    assert.equal(error.code, status.INVALID_ARGUMENT);
    assert.equal(error.details, 'Missing LoadSpec');
    const [trailer] = error.metadata.get(errorMetadataKey);
    assert.ok(Buffer.isBuffer(trailer));
    assert.deepEqual(ErrorDetail.decode(trailer), {
      code: ErrorCode.ERROR_CODE_INVALID_SPEC,
      message: 'Missing LoadSpec',
      metadata: { field_path: 'load_spec' },
    });
    return true;
  });
  assert.deepEqual(await exited, [0, null]);
});
