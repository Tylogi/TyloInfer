import assert from 'node:assert/strict';
import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { launchOptions, profileFor } from '../../shared/inference/models/launch.ts';
import { cacheProfile } from '../../contracts/rules/cache-profile.ts';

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

await test('native model metadata and directory config yield the same KV profile without Python', async (t) => {
  const path = await mkdtemp(join(tmpdir(), 'tylo-profile-'));
  t.after(() => rm(path, { recursive: true, force: true }));
  await writeFile(join(path, 'config.json'), JSON.stringify({ text_config: config }));
  const profile = await profileFor({ ...model, path }, {});
  assert.equal(profile?.fixed_bytes, 116736);
  assert.equal(profile?.components[0]?.bytes_per_row, 512);
  const tq = { ...model, path: 'model.tq' };
  assert.deepEqual(await profileFor(tq, { config }), profile);
  for (const name of ['mtp.layer', 'predictor.block.0.attn']) {
    const predicted = await profileFor(tq, { config, tensors: { [name]: {} } });
    assert.equal(predicted?.components[0]?.bytes_per_row, 1536);
  }
  assert.equal(await profileFor({ ...model, path: 'model.gguf' }, {}), null);
  await writeFile(join(path, 'config.json'), '{');
  await assert.rejects(profileFor({ ...model, path }, {}), { status: 422 });
});

await test('QSA index allocation differs between Metal and CUDA', () => {
  const qsa = {
    ...config,
    model_type: 'qwen4_moe',
    indexer_head_dim: 32,
    indexer_compress_ratio: 4,
    indexer_budget: 128,
  };
  const metal = cacheProfile(qsa, [], false)!;
  const cuda = cacheProfile(qsa, [], true)!;
  for (const model_type of [
    'qwen4',
    'qwen4_text',
    'qwen4_exp',
    'qwen4_exp_text',
    'qwen4_moe_text',
  ]) {
    assert.deepEqual(cacheProfile({ ...qsa, model_type }, [], true), cuda);
  }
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

await test('loop attention budgets accept the native layer list and the legacy recurrent pattern', () => {
  const loop = { ...config, model_type: 'sensenova_loop' };
  const layers = {
    ...loop,
    layer_types: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
  };
  const expected = cacheProfile(config, [], true);
  assert.ok(expected);
  assert.deepEqual(cacheProfile(layers, [], true), expected);
  assert.deepEqual(
    cacheProfile({ ...loop, recurrent_layer_pattern: [true, true, true, false] }, [], true),
    expected,
  );
  assert.equal(cacheProfile(loop, [], true), null);
  assert.equal(cacheProfile({ ...loop, layer_types: ['full_attention'] }, [], true), null);
});

await test('compressed attention and invalid geometries', () => {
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

await test('Metal and CUDA use a bundled tokenizer only when present in a safetensors directory', async (t) => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'tylo-resources-')));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, 'lib'));
  const library = join(root, 'lib', 'mlx.metallib');
  await writeFile(library, '');
  const tq = { ...model, path: 'sample.tq' };
  const metal = await launchOptions(tq, join(root, 'tyloi-metal'));
  assert.deepEqual(metal.arguments, []);
  if (!process.env.TYLOINFER_MLX_METALLIB)
    assert.equal(metal.environment?.TYLOINFER_MLX_METALLIB, library);
  assert.deepEqual(await launchOptions(tq, 'tyloi-cuda'), { arguments: [], environment: {} });
  const directory = { ...model, path: root, format: 'safetensors' as const };
  assert.deepEqual((await launchOptions(directory, 'tyloi-cuda')).arguments, []);
  const tokenizer = join(root, 'tokenizer.gguf');
  await writeFile(tokenizer, '');
  assert.deepEqual((await launchOptions(directory, 'tyloi-cuda')).arguments, [
    '--tokenizer',
    tokenizer,
  ]);
});

await test('GGUF files and parts leave tokenizer selection to the engine', async () => {
  for (const path of ['sample.gguf', 'sample-00001-of-00002.gguf', 'sample.gguf.part-1-of-2']) {
    const gguf = { ...model, path, format: 'gguf' as const };
    assert.deepEqual((await launchOptions(gguf, 'tyloi-cuda')).arguments, [], path);
    assert.equal(await profileFor(gguf, {}), null);
  }
});

await test('cache sizing uses the numerical profile', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'tylo-profile-'));
  try {
    await writeFile(
      join(directory, 'config.json'),
      JSON.stringify({
        model_type: 'qwen3',
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 64,
        hidden_size: 256,
        num_hidden_layers: 2,
        max_position_embeddings: 4096,
      }),
    );
    const profile = await profileFor(
      {
        id: 'profile',
        name: 'profile',
        path: directory,
        source: 'local',
        bytes: 0,
      },
      {},
    );
    assert.equal(profile?.max_context, 4096);
    assert.equal(profile?.components[0]?.bytes_per_row, 1024);
    const gguf = await profileFor(
      {
        id: 'gguf',
        name: 'gguf',
        path: join(directory, 'model.gguf'),
        format: 'gguf',
        source: 'local',
        bytes: 0,
      },
      {
        config: {
          model_type: 'qwen3',
          num_attention_heads: 4,
          num_key_value_heads: 2,
          head_dim: 64,
          hidden_size: 256,
          num_hidden_layers: 2,
          max_position_embeddings: 4096,
        },
      },
    );
    assert.equal(gguf?.components[0]?.bytes_per_row, profile?.components[0]?.bytes_per_row);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

await test('decision profiles reuse the layer streaming estimate for buffers, tables and readout', async () => {
  const record = {
    id: 'decision',
    name: 'decision',
    path: 'decision.gguf',
    source: 'local' as const,
    bytes: 0,
  };
  const inspection = {
    structured_decisions: true,
    decision_vocabulary_readout: false,
    config: {
      model_type: 'qwen3',
      num_attention_heads: 4,
      num_key_value_heads: 2,
      head_dim: 64,
      hidden_size: 256,
      num_hidden_layers: 2,
      max_position_embeddings: 65536,
    },
    tensors: {
      'model.block.0.mlp.up.weight': { dtype: 'F8_E4M3', nbytes: 4096 },
      'model.block.1.mlp.up.weight': { dtype: 'F8_E4M3', nbytes: 8192 },
      'model.token_embedding.weight': { dtype: 'Q4_K', nbytes: 16384 },
      'model.output_norm.weight': { dtype: 'F16', shape: [256], nbytes: 512 },
      'vision.block.0.attn.qkv.weight': { dtype: 'BF16', shape: [16, 32], nbytes: 1024 },
    },
  };
  const trained = await profileFor(record, inspection);
  assert.deepEqual(trained?.weight_memory, {
    stream_vram_bytes: 278528,
    stream_ram_bytes: 28672,
    resident_vram_bytes: 290816,
  });
  const resident = await profileFor(record, { ...inspection, vision_resident: true });
  assert.deepEqual(resident?.weight_memory, {
    stream_vram_bytes: 279552,
    stream_ram_bytes: 28672,
    resident_vram_bytes: 291840,
  });
  const vocabulary = await profileFor(record, { ...inspection, decision_vocabulary_readout: true });
  assert.deepEqual(vocabulary?.weight_memory, {
    stream_vram_bytes: 17408,
    stream_ram_bytes: 28672,
    resident_vram_bytes: 29696,
  });
  const d1 = await profileFor(record, {
    ...inspection,
    decision_vocabulary_readout: true,
    config: { ...inspection.config, architectures: ['D1Model'] },
    tensors: {
      'model.language_model.layers.0.up.weight': { dtype: 'F32', shape: [4], nbytes: 16 },
      'blk.0.down.weight': { dtype: 'F16', shape: [8], nbytes: 16 },
      'token_embd.weight': { dtype: 'Q4_K', nbytes: 1024 },
      'embedding_norm.weight': { dtype: 'F32', shape: [256], nbytes: 1024 },
    },
  });
  assert.deepEqual(d1?.weight_memory, {
    stream_vram_bytes: 1056,
    stream_ram_bytes: 1296,
    resident_vram_bytes: 1808,
  });
  const ordinary = await profileFor(record, { ...inspection, structured_decisions: false });
  assert.equal(ordinary?.weight_memory, undefined);
});
