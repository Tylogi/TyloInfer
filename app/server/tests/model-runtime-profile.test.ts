import assert from 'node:assert/strict';
import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { ModelAdapter } from '../../shared/inference/model-adapter.ts';
import { cacheProfile } from '../../shared/inference/models/cache-profile.ts';

const adapter = new ModelAdapter();
const model = { id: 'sample', name: 'sample', source: 'local' as const, bytes: 0 };
const config = {
  model_type: 'qwen3_5_text',
  num_hidden_layers: 4,
  max_position_embeddings: 4096,
  num_key_value_heads: 2,
  head_dim: 64,
  linear_num_key_heads: 2,
  linear_num_value_heads: 4,
  linear_key_head_dim: 32,
  linear_value_head_dim: 32,
  linear_conv_kernel_dim: 4,
  mtp_num_hidden_layers: 2,
};

test('native model metadata and directory config yield the same KV profile without Python', async (t) => {
  const path = await mkdtemp(join(tmpdir(), 'tylo-profile-'));
  t.after(() => rm(path, { recursive: true, force: true }));
  await writeFile(join(path, 'config.json'), JSON.stringify({ text_config: config }));
  const profile = await adapter.profile({ ...model, path }, {});
  assert.equal(profile?.fixed_bytes, 116736);
  assert.equal(profile?.components[0]?.bytes_per_row, 512);
  const tq = { ...model, path: 'model.tq' };
  assert.deepEqual(await adapter.profile(tq, { config }), profile);
  for (const name of ['mtp.layer', 'predictor.block.0.attn']) {
    const predicted = await adapter.profile(tq, { config, tensors: { [name]: {} } });
    assert.equal(predicted?.components[0]?.bytes_per_row, 1536);
  }
  assert.equal(await adapter.profile({ ...model, path: 'model.gguf' }, {}), null);
  await writeFile(join(path, 'config.json'), '{');
  await assert.rejects(adapter.profile({ ...model, path }, {}), { status: 422 });
});

test('QSA index allocation differs between Metal and CUDA', () => {
  const qsa = {
    ...config,
    model_type: 'qwen4_moe',
    indexer_head_dim: 32,
    indexer_compress_ratio: 4,
    indexer_budget: 128,
  };
  const metal = cacheProfile(qsa, [], false)!;
  const cuda = cacheProfile(qsa, [], true)!;
  assert.equal(metal.fixed_bytes, 58368 + 578);
  assert.equal(cuda.fixed_bytes, 58368);
  assert.deepEqual(
    metal.components.map((c) => [c.name, c.bytes_per_row, c.row_rounding]),
    [
      ['raw_kv', 512, 'ceil'],
      ['indexer_pooled', 128, 'floor'],
    ],
  );
  assert.deepEqual(
    cuda.components.map((c) => [c.name, c.bytes_per_row, c.row_rounding]),
    [
      ['raw_kv', 512, 'ceil'],
      ['indexer_key', 64, 'ceil'],
      ['indexer_pooled', 64, 'ceil'],
    ],
  );
  assert.equal(cuda.components[0]?.max_read_rows_per_token, 128);
});

test('compressed attention and invalid geometries', () => {
  const deepseek = {
    ...config,
    model_type: 'deepseek_v4',
    compress_ratios: [0, 4, 4, 128],
    index_head_dim: 32,
    sliding_window: 64,
  };
  const profile = cacheProfile(deepseek, [], false)!;
  assert.equal(profile.fixed_bytes, 74752);
  assert.deepEqual(
    profile.components.map((c) => [c.tokens_per_row, c.bytes_per_row]),
    [
      [4, 256],
      [4, 128],
      [128, 128],
    ],
  );
  for (const invalid of [
    null,
    {},
    { ...deepseek, compress_ratios: [1, 2, 3, 4] },
    { ...config, head_dim: Number.MAX_SAFE_INTEGER },
    { ...config, layer_types: [] },
    { ...config, linear_key_head_dim: 3 },
  ])
    assert.equal(cacheProfile(invalid, [], false), null);
});

test('Metal and CUDA launch arguments for TQ and GGUF require no Python adapter', async (t) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'tylo-resources-')));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, 'lib'));
  const library = join(root, 'lib', 'mlx.metallib');
  await writeFile(library, '');
  const tq = { ...model, path: 'sample.tq' };
  const metal = await adapter.runtime(tq, join(root, 'tyloi-metal'));
  assert.deepEqual(metal.arguments, []);
  if (!process.env.TYLOINFER_MLX_METALLIB)
    assert.equal(metal.environment?.TYLOINFER_MLX_METALLIB, library);
  assert.deepEqual(await adapter.runtime(tq, 'tyloi-cuda'), { arguments: [], environment: {} });
  const gguf = { ...model, path: 'sample.gguf' };
  assert.deepEqual((await adapter.runtime(gguf, 'tyloi-cuda')).arguments, [
    '--tokenizer',
    gguf.path,
  ]);
  assert.deepEqual(
    (await adapter.runtime({ ...model, path: 'sample.gguf.part-1-of-2' }, 'tyloi-cuda')).arguments,
    [],
  );
});
