import { itemAt } from '../../contracts/tests/itemAt.ts';
import test from 'node:test';
import assert from 'node:assert/strict';
import { analyzeInspection } from '../../shared/inference/models/analysis.ts';

void test('non-TQ tensors keep the Python analysis behavior', () => {
  const result = analyzeInspection({
    config: {},
    tensors: {
      'model.block.2.attention.wqkv.weight': { dtype: 'BF16', nbytes: 524288, shape: [512, 512] },
      'model.embed_tokens.weight': { dtype: 'BF16', nbytes: 1024, shape: [128, 4] },
      'model.block.0.mlp.experts.gate_up.weight': {
        dtype: 'BF16',
        nbytes: 1024,
        shape: [4, 64, 32],
      },
      'model.block.0.mlp.router.e_score_correction_bias': { dtype: 'I32', nbytes: 32, shape: [8] },
    },
  });
  const attention = result.tensors['model.block.2.attention.wqkv.weight'] as Record<
    string,
    unknown
  >;
  assert.equal(attention.category, 'attention');
  assert.equal(attention.projection, 'wqkv');
  assert.equal(attention.layer, 2);
  assert.equal(attention.parameters, 512 * 512);
  assert.equal(attention.bitsPerWeight, 16);
  assert.equal(attention.family, 'BF16');
  const embedding = result.tensors['model.embed_tokens.weight'] as Record<string, unknown>;
  assert.equal(embedding.category, 'embedding');
  assert.equal(embedding.projection, 'embed_tokens');
  assert.equal(embedding.layer, null);
  const bias = result.tensors['model.block.0.mlp.router.e_score_correction_bias'] as Record<
    string,
    unknown
  >;
  assert.equal(bias.parameters, 0);
  assert.equal(bias.bitsPerWeight, null);
  assert.deepEqual(result.warnings, [
    'model.block.0.mlp.router.e_score_correction_bias: integer storage is not a logical parameter shape',
  ]);
  // Dense fused experts: estimated stored bytes, tensor granularity, like the Python non-TQ path.
  assert.equal(result.experts.length, 8);
  assert.deepEqual(result.experts[0], {
    tensor: 'model.block.0.mlp.experts.gate_up.weight',
    layer: 0,
    expert: 0,
    projection: 'gate',
    parameters: 32 * 32,
    storedBytes: (1024 * 32) / (4 * 64),
    bitsPerWeight: (8 * 128) / (32 * 32),
    granularity: 'tensor',
  });
  assert.equal(itemAt(result.experts, 1).projection, 'up');
  assert.equal(itemAt(result.experts, 1).expert, 0);
});

void test('native TQ tensors prefer expertBytes and granularity and strip internal fields', () => {
  const result = analyzeInspection({
    config: { model_type: 'test' },
    tensors: {
      'model.block.1.mlp.experts.gate_up.weight': {
        dtype: 'TQ',
        nbytes: 999,
        shape: [2, 8, 16],
        expertBytes: [10, 20, 30, 40],
        granularity: 'row',
        family: 'TQ',
      },
    },
    graph: { architecture: 'test' },
    warnings: ['cpp warning'],
  });
  const tensor = result.tensors['model.block.1.mlp.experts.gate_up.weight'] as Record<
    string,
    unknown
  >;
  assert.deepEqual(tensor.shape, [2, 8, 16]);
  assert.equal(tensor.family, 'TQ');
  assert.equal('expertBytes' in tensor, false);
  assert.equal('granularity' in tensor, false);
  assert.deepEqual(result.graph, { architecture: 'test' });
  // Expert order: per expert gate first, then up.
  assert.deepEqual(
    result.experts.map((expert) => [expert.expert, expert.projection, expert.storedBytes]),
    [
      [0, 'gate', 10],
      [0, 'up', 20],
      [1, 'gate', 30],
      [1, 'up', 40],
    ],
  );
  const gate = itemAt(result.experts, 0);
  assert.equal(gate.parameters, 4 * 16);
  assert.equal(gate.bitsPerWeight, (8 * 10) / 64);
  assert.equal(gate.granularity, 'row');
  assert.deepEqual(result.warnings, ['cpp warning']);
});

void test('odd fused gate/up size warns instead of failing the analysis', () => {
  const result = analyzeInspection({
    tensors: {
      'model.block.0.mlp.experts.gate_up.weight': {
        dtype: 'TQ',
        nbytes: 64,
        shape: [1, 3, 16],
        expertBytes: [1, 2, 3],
      },
    },
  });
  assert.equal(result.experts.length, 0);
  assert.deepEqual(result.warnings, [
    'model.block.0.mlp.experts.gate_up.weight: Fused Gate/Up has an odd output size',
  ]);
});

void test('non-object config is rejected', () => {
  assert.throws(() => analyzeInspection({ config: [] }), /Model configuration must be an object/);
});
