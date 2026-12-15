import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { InferenceService } from '../../shared/inference/service.ts';
import { executable, native } from './fixtures/native-host.ts';

function uint(value: number, bytes = 4) {
  const buffer = Buffer.alloc(bytes);
  buffer.writeUIntLE(value, 0, 4);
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
    Buffer.from('RTRELL05'), uint(5), uint(4), uint(256), uint(0), uint(16), uint(words * 4),
    Buffer.alloc(32), descriptors, Buffer.alloc(32, 0x89), Buffer.alloc(words * 4),
  ]);
  const experts = Buffer.concat([
    Buffer.from('RTQEXP01'), uint(1), uint(1), uint(4), uint(16), uint(16), Buffer.alloc(36),
    uint(80, 8), uint(rows.length, 8), rows,
  ]);
  return Buffer.concat([
    Buffer.from('MFQ1'), uint(2), field('qwen3_5'), uint(1),
    field('hf_config'), field(JSON.stringify({ model_type: 'qwen3_5', num_hidden_layers: 1 })),
    uint(1), field(name), field('TQ'), uint(experts.length, 8), experts,
  ]);
}

test('Host reads legacy config and per-row TQ precision without Python or a worker', native, async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'tylo-analysis-'));
  let runtime: InferenceService | undefined;
  t.after(async () => {
    try { await runtime?.close(); }
    finally { await rm(root, { recursive: true, force: true }); }
  });
  const path = join(root, 'fixture.tq');
  await writeFile(path, checkpoint());
  runtime = await InferenceService.open({ directory: root, executable });
  const model = await runtime.models.register(path);
  const result = await model.analysis();
  assert.equal((result.config as { model_type: string }).model_type, 'qwen3_5');
  assert.deepEqual((result.tensors as Record<string, { shape: number[] }>)[name]?.shape, [1, 4, 16]);
  const experts = result.experts as Array<Record<string, unknown>>;
  assert.deepEqual(experts.map(e => [e.layer, e.projection, e.storedBytes, e.granularity]), [
    [0, 'gate', 232, 'row'],
    [0, 'up', 616, 'row'],
  ]);
  assert.equal((await runtime.hardware()).engines, 0);
});
