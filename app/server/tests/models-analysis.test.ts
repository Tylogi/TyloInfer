import { itemAt } from '../../contracts/tests/itemAt.ts';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { InferenceService } from '../../shared/inference/service.ts';
import { executable, native, nativeCleanup } from './fixtures/native-host.ts';

function uint(value: number, bytes = 4) {
  const buffer = Buffer.alloc(bytes);
  buffer.writeUIntLE(value, 0, Math.min(4, bytes));
  return buffer;
}

function field(value: string) {
  return Buffer.concat([uint(Buffer.byteLength(value)), Buffer.from(value)]);
}

const name = 'model.block.0.mlp.experts.gate_up.weight';

// One expert with two 2-bit gate rows and two 8-bit up rows. Rows store
// 256 padded values, but the model exposes only 16 logical columns.
function checkpoint() {
  const descriptors = Buffer.alloc(32);
  let words = 0;
  for (const [row, bits] of [2, 2, 8, 8].entries()) {
    descriptors.writeUInt32LE(words, row * 8);
    descriptors[row * 8 + 4] = bits - 1;
    descriptors.writeUInt16LE(0x3c00, row * 8 + 5);
    words += bits * 8;
  }
  const rows = Buffer.concat([
    Buffer.from('RTRELL05'),
    uint(5),
    uint(4),
    uint(256),
    uint(0),
    uint(16),
    uint(words * 4),
    Buffer.alloc(32),
    descriptors,
    Buffer.alloc(32, 0x89),
    Buffer.alloc(words * 4),
  ]);
  const experts = Buffer.concat([
    Buffer.from('RTQEXP01'),
    uint(1),
    uint(1),
    uint(4),
    uint(16),
    uint(16),
    Buffer.alloc(36),
    uint(80, 8),
    uint(rows.length, 8),
    rows,
  ]);
  return Buffer.concat([
    Buffer.from('MFQ1'),
    uint(2),
    field('qwen3_5'),
    uint(1),
    field('hf_config'),
    field(JSON.stringify({ model_type: 'qwen3_5', num_hidden_layers: 1 })),
    uint(1),
    field(name),
    field('TQ'),
    uint(experts.length, 8),
    experts,
  ]);
}

void test(
  'Host reads legacy config and per-row TQ precision without Python or a worker',
  native,
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), 'tylo-analysis-'));
    const cleanup = nativeCleanup(t, root);
    const path = join(root, 'fixture.tq');
    await writeFile(path, checkpoint());
    const runtime = await InferenceService.open({ directory: root, executable });
    cleanup.defer(() => runtime.close());
    const model = await runtime.models.register(path);
    const result = await model.analysis();
    assert.equal((result.config as { model_type: string }).model_type, 'qwen3_5');
    assert.deepEqual(
      (result.tensors as Record<string, { shape: number[] }>)[name]?.shape,
      [1, 4, 16],
    );
    const experts = result.experts as Record<string, unknown>[];
    assert.deepEqual(
      experts.map((e) => [e.layer, e.projection, e.storedBytes, e.granularity]),
      [
        [0, 'gate', 232, 'row'],
        [0, 'up', 616, 'row'],
      ],
    );
    assert.equal((await runtime.hardware()).engines, 0);
  },
);

function shard(index: number, tensor: string) {
  const fields = {
    'split.no': String(index),
    'split.count': '3',
    'split.tensors.count': '3',
    'split.records.count': '3',
    hf_config: JSON.stringify({ model_type: 'qwen3_5', num_hidden_layers: 1 }),
  };
  return Buffer.concat([
    Buffer.from('MFQ1'),
    uint(2),
    field('qwen3_5'),
    uint(Object.keys(fields).length),
    ...Object.entries(fields).flatMap(([key, value]) => [field(key), field(value)]),
    uint(1),
    field(tensor),
    field('BF16'),
    uint(14, 8),
    uint(1),
    uint(1, 8),
    uint(0, 2),
  ]);
}

void test(
  'TQ shards and a shared Engram table register as one model with only private shards removable',
  native,
  async (t) => {
    const root = await realpath(await mkdtemp(join(tmpdir(), 'tylo-shards-')));
    const directory = join(root, 'models');
    const first = join(directory, 'TQ3', 'Example-TQ3-00001-of-00003.tq');
    const table = join(directory, 'Engram', 'Example-Engram-MXFP8-00002-of-00003.tq');
    const last = join(directory, 'TQ3', 'Example-TQ3-00003-of-00003.tq');
    let service: InferenceService | undefined;
    t.after(async () => {
      try {
        await service?.close();
      } finally {
        await rm(root, { recursive: true, force: true });
      }
    });
    await mkdir(join(directory, 'TQ3'), { recursive: true });
    await mkdir(join(directory, 'Engram'));
    const parts = [
      shard(0, 'model.embedding.weight'),
      shard(1, 'model.block.1.associative_memory.embedding.weight'),
      shard(2, 'model.block.0.attention.key.weight'),
    ];
    await Promise.all([first, table, last].map((path, i) => writeFile(path, itemAt(parts, i))));
    service = await InferenceService.open({ directory: root, executable });
    for (const [id, path] of [
      ['old-table', table],
      ['old-shard', last],
    ] as const) {
      service.database.connection
        .prepare('INSERT INTO models(id,record) VALUES(?,?)')
        .run(id, JSON.stringify({ id, path, source: 'local', format: 'tq', bytes: 1, name: id }));
    }
    await service.close();
    service = await InferenceService.open({ directory: root, executable });
    assert.equal((await service.models.list()).length, 1);
    await assert.rejects(service.models.get('old-table'), { code: 'model_component' });
    const model = await service.models.register(last);
    const info = await model.analysis();
    assert.equal((info.paths as string[]).length, 3);
    const catalog = await service.models.list({ refresh: true });
    assert.equal(catalog.length, 1);
    assert.equal(catalog[0]?.id, model.id);
    assert.equal(catalog[0]?.name, 'Example-TQ3');
    assert.equal(
      catalog[0]?.bytes,
      parts.reduce((sum, part) => sum + part.length, 0),
    );
    assert.equal((await model.files()).length, 3);
    await rm(table);
    await service.models.refresh();
    await assert.rejects(model.files(), { code: 'model_shard_missing' });
    await assert.rejects(model.load(), { code: 'model_shard_missing' });
    await writeFile(table, itemAt(parts, 1));
    assert.equal((await model.files()).length, 3);
    await service.models.refresh();
    const reads = t.mock.method(service.models, 'inspect');
    await service.models.refresh();
    assert.equal(reads.mock.callCount(), 0);
    await writeFile(table, shard(1, 'model.block.12.associative_memory.embedding.weight'));
    await service.models.refresh();
    assert.equal(reads.mock.callCount(), 1);
    const plan = (await model.deletion()) as { files: { path: string }[] };
    assert.deepEqual(
      plan.files.map((file) => file.path),
      [first, last],
    );
    assert.equal((await service.models.discover(directory)).length, 1);
    await assert.rejects(service.models.register(table), { code: 'model_component' });
  },
);
