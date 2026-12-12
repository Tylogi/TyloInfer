import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, rm, symlink, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { ModelCache } from '../../shared/inference/models/cache.ts';
import { LoadPlanner } from '../../shared/inference/models/load-plan.ts';

const namespace = 'a'.repeat(64),
  first = 'b'.repeat(64),
  second = 'c'.repeat(64),
  zero = '0'.repeat(64);
async function block(directory: string, id: string, parent: string, tokens: number[]) {
  const path = join(directory, namespace, id.slice(0, 2), id + '.tqkv');
  await mkdir(join(directory, namespace, id.slice(0, 2)), { recursive: true });
  const header = Buffer.alloc(156);
  header.write('MFQKVB1\0');
  header.writeUInt32LE(1, 8);
  Buffer.from(namespace, 'hex').copy(header, 12);
  Buffer.from(id, 'hex').copy(header, 44);
  Buffer.from(parent, 'hex').copy(header, 76);
  header.writeUInt32LE(512, 108);
  header.writeUInt32LE(tokens.length, 112);
  header.writeBigUInt64LE(3n, 116);
  await writeFile(path, Buffer.concat([header, Buffer.from('KV!')]));
  const payload = Buffer.alloc(tokens.length * 8);
  tokens.forEach((token, index) => payload.writeBigInt64LE(BigInt(token), index * 8));
  const text = Buffer.alloc(108);
  text.write('MFQTXT1\0');
  Buffer.from(namespace, 'hex').copy(text, 8);
  Buffer.from(id, 'hex').copy(text, 40);
  text.writeUInt32LE(tokens.length, 72);
  createHash('sha256').update(payload).digest().copy(text, 76);
  await writeFile(path + '.tokens', Buffer.concat([text, payload]));
  return path;
}

test('model disk cache validates identity, follows prefix chains and decodes checked tokens', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-cache-'));
  try {
    await mkdir(join(directory, namespace));
    await writeFile(
      join(directory, namespace, 'identity.txt'),
      `mfq-cache-identity-v1\nnamespace=${namespace}\nmodel_path=/model.tq\n`,
    );
    await block(directory, first, zero, [65, 66]);
    const path = await block(directory, second, first, [67]);
    const cache = new ModelCache(directory, '/model.tq', async (tokens) =>
      String.fromCharCode(...tokens),
    );
    const entries = await cache.entries({ namespace, sort: 'length' });
    assert.equal(entries.count, 2);
    assert.equal(entries.entries[0]?.prefixTokens, 3);
    assert.equal(entries.entries[0]?.completeChain, true);
    assert.deepEqual(await cache.text(namespace, second, 1, 2), {
      text: 'BC',
      tokens: 3,
      characters: 3,
      offset: 1,
      limit: 2,
    });
    assert.equal((await cache.entries({ namespace, query: 'c', searchIn: 'text' })).matched, 1);
    assert.equal((await new ModelCache(directory, '/another.tq').entries()).count, 0);
    const corrupted = await readFile(path + '.tokens');
    corrupted[108] = 0;
    await writeFile(path + '.tokens', corrupted);
    await assert.rejects(cache.text(namespace, second), { code: 'cache_text_changed' });
    assert.equal((await cache.purge(namespace)).removed, 2);
    assert.equal((await cache.entries()).count, 0);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('model disk cache rejects missing ancestors and ignores linked namespaces', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-cache-')),
    outside = await mkdtemp(join(tmpdir(), 'tylo-cache-outside-'));
  try {
    await mkdir(join(directory, namespace));
    await writeFile(
      join(directory, namespace, 'identity.txt'),
      `mfq-cache-identity-v1\nnamespace=${namespace}\nmodel_path=/model.tq\n`,
    );
    await block(directory, second, first, [10]);
    const cache = new ModelCache(directory, '/model.tq', async () => 'text');
    assert.equal((await cache.entries()).entries[0]?.completeChain, false);
    await assert.rejects(cache.text(namespace, second), { code: 'cache_chain_incomplete' });
    await symlink(outside, join(directory, 'd'.repeat(64)), process.platform === 'win32' ? 'junction' : 'dir');
    assert.equal((await cache.entries()).count, 1);
    await assert.rejects(cache.entries({ namespace: '../escape' }), { code: 'invalid_cache_id' });
  } finally {
    await rm(directory, { recursive: true, force: true });
    await rm(outside, { recursive: true, force: true });
  }
});

test('load plan calculates packed KV and does not charge offloaded experts as GPU resident weights', () => {
  const inspection = {
    config: { max_position_embeddings: 1024 },
    tensors: { dense: { nbytes: 100 }, 'layers.0.experts.weight': { nbytes: 900 } },
  };
  const profile = {
    max_context: 1024,
    fixed_bytes: 0,
    fixed_components: [],
    components: [
      {
        group: 'GQA',
        name: 'raw_kv',
        layers: 2,
        bytes_per_row: 1024,
        tokens_per_row: 1,
        allocation: 'exact' as const,
        minimum_rows: 0,
        row_rounding: 'ceil' as const,
        active_after: 0,
        head_dimension: 64,
        kv_heads: 2,
      },
    ],
  };
  const hardware = {
    cpuName: null,
    cpuCores: 1,
    memoryArchitecture: 'discrete' as const,
    host: { totalBytes: 8e9, availableBytes: 4e9 },
    devices: [{ id: '0', name: 'fixture', totalBytes: 2e9, availableBytes: 2e9, unified: false }],
  };
  const plan = new LoadPlanner(inspection, profile, hardware, false).plan({
    contextSize: 10,
    kvQuantizationBits: 4,
    reservePercent: 0,
  });
  assert.equal(plan.weightsBytes, 1000);
  assert.equal(plan.kvBytes, 2880);
  assert.equal(plan.residentBytes, 2980);
  assert.equal(plan.usable, true);
  assert.equal(
    new LoadPlanner(inspection, null, hardware, false).plan({}).reason,
    'metadata_unavailable',
  );
});
