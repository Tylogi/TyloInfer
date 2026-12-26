import { itemAt } from '../../shared/tests/itemAt.ts';
import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { KvBudget } from '../../shared/inference/models/kv-budget.ts';
import type { CacheProfile, LoadOptions } from '../../shared/inference/models/types.ts';

interface Budget {
  indexerBytes: number;
  rawBytes: number;
  gpuBudgetBytes: number;
  ramRequiredBytes: number;
  fraction: number;
  cacheMode: string;
  ramWorkingSetBytes: number;
  ssdCapacityBytes: number;
}
interface OracleCase {
  operation: 'fraction' | 'tier' | 'qsa' | 'checkpoint';
  context: number;
  indexer?: number;
  raw?: number;
  gpu?: number;
  inspection?: Record<string, unknown>;
  settings?: LoadOptions;
  profile?: CacheProfile | null;
  mode?: 'auto' | 'fp16' | 'affine8' | 'tq4';
}
type OracleResult = { value: Budget | number; error?: never } | { error: string; value?: never };

// Reference results were produced by the Python oracle (kv_budget/qsa_cache_policy)
// before the Python Server was retired; regenerate from Python history if inputs change.
const fixtures = new Map(
  (
    JSON.parse(
      readFileSync(
        join(dirname(fileURLToPath(import.meta.url)), 'models-kv-budget.fixtures.json'),
        'utf8',
      ),
    ) as { case: OracleCase; result: OracleResult }[]
  ).map((entry) => [caseKey(entry.case), entry.result]),
);

// Stable key: object property order must not matter.
function caseKey(input: OracleCase): string {
  return JSON.stringify(input, (_key, value) =>
    value !== null && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).sort())
      : value,
  );
}

async function oracle(cases: OracleCase[]): Promise<OracleResult[]> {
  return cases.map((input) => {
    const result = fixtures.get(caseKey(input));
    assert.ok(result !== undefined, `missing fixture for ${JSON.stringify(input)}`);
    return result;
  });
}

function actual(input: OracleCase): Budget {
  const budget = new KvBudget(input.inspection ?? {}, input.profile ?? null);
  if (input.operation === 'tier')
    return budget.tier(input.context, input.indexer!, input.raw!, input.gpu);
  if (input.operation === 'qsa')
    return budget.qsa(input.context, input.settings ?? {}, input.mode!);
  if (input.operation === 'checkpoint')
    return budget.checkpoint(input.context, input.settings ?? {});
  throw new Error('Fraction cases use tier().fraction');
}

function compare(input: OracleCase, expected: OracleResult): void {
  const label = JSON.stringify(input);
  if (expected.error !== undefined) {
    assert.throws(
      () => actual(input),
      (error: unknown) => {
        assert.ok(error instanceof Error, label);
        const code = expected.error.split(':', 1)[0];
        if (code && /^(qsa_|kv_)/.test(code))
          assert.equal((error as Error & { code?: string }).code, code, label);
        return true;
      },
      label,
    );
    return;
  }
  assert.notEqual(typeof expected.value, 'number', label);
  const expectedBudget = expected.value as Budget;
  const result = actual(input);
  assert.deepEqual(Object.keys(result).sort(), Object.keys(expectedBudget).sort(), label);
  for (const key of Object.keys(expectedBudget) as (keyof Budget)[]) {
    if (key === 'fraction') {
      assert.ok(
        Math.abs(result.fraction - expectedBudget.fraction) <= 4 * Number.EPSILON,
        `${label}: fraction ${result.fraction} differs from ${expectedBudget.fraction}`,
      );
    } else {
      assert.equal(result[key], expectedBudget[key], `${label}: ${key}`);
      if (typeof result[key] === 'number')
        assert.ok(
          Number.isSafeInteger(result[key]),
          `${label}: ${key} is not an integer byte count`,
        );
    }
  }
}

async function compareCases(cases: OracleCase[]): Promise<void> {
  const results = await oracle(cases);
  assert.equal(results.length, cases.length);
  cases.forEach((input, index) => {
    compare(input, results[index]!);
  });
}

// These geometry values are also used by the existing Python numerical tests.
// Shared/private cache capacities are explicit inputs from native inspection.
const layout = {
  tokens_per_block: 4,
  quantize_tokens: 2048,
  gpu_view_bytes: 72,
  host_block_metadata_bytes: 512,
  graph_query_capacity: 8,
  shared_vram_cache_bytes: 512 * 2 ** 20,
  dense_shared_vram_cache_bytes: 0,
  private_vram_cache_bytes_per_layer: 0,
};
const textConfig = {
  model_type: 'qwen4_exp',
  num_hidden_layers: 28,
  full_attention_interval: 4,
  num_key_value_heads: 2,
  head_dim: 256,
  indexer_head_dim: 128,
  indexer_compress_ratio: 4,
  indexer_budget: 2048,
};
function inspection(
  config: Record<string, unknown> = {},
  extra: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    config: { ...textConfig, ...config },
    qsa_cache_layout: { ...layout },
    tensors: {},
    ...extra,
  };
}

const profile: CacheProfile = {
  max_context: 2 ** 20,
  fixed_bytes: 7168,
  fixed_components: [
    { group: 'attention', name: 'indexer_state', bytes: 4096 },
    { group: 'attention', name: 'indexer_table', bytes: 2048 },
    { group: 'recurrent', name: 'recurrent_state', bytes: 1024 },
  ],
  components: [
    {
      group: 'attention',
      name: 'raw_kv',
      layers: 3,
      head_dimension: 80,
      kv_heads: 2,
      bytes_per_row: 1920,
      tokens_per_row: 1,
      allocation: 'exact',
      minimum_rows: 0,
      row_rounding: 'ceil',
      active_after: 0,
    },
    {
      group: 'attention',
      name: 'compressed_keys',
      subgroup: 'indexer',
      bytes_per_row: 80,
      tokens_per_row: 4,
      allocation: 'exact',
      minimum_rows: 0,
      row_rounding: 'ceil',
      active_after: 0,
    },
    {
      group: 'attention',
      name: 'indexer_sparse',
      bytes_per_row: 96,
      tokens_per_row: 8,
      allocation: 'exact',
      minimum_rows: 0,
      row_rounding: 'ceil',
      active_after: 0,
    },
    {
      group: 'attention',
      name: 'compressed_kv',
      bytes_per_row: 160,
      tokens_per_row: 4,
      allocation: 'exact',
      minimum_rows: 0,
      row_rounding: 'ceil',
      active_after: 0,
    },
  ],
};

test('KV interpolation matches the Python curve at anchors, boundaries and intermediate contexts', async () => {
  const contexts = [
    0, 1, 65536, 131071, 131072, 131073, 196608, 262143, 262144, 262145, 524288, 1048575, 1048576,
    2097152,
  ];
  const expected = await oracle(contexts.map((context) => ({ operation: 'fraction', context })));
  const budget = new KvBudget({}, null);
  contexts.forEach((context, index) => {
    const result = itemAt(expected, index);
    assert.equal(result.error, undefined);
    assert.ok(
      Math.abs(budget.tier(context, 0, 0).fraction - (result.value as number)) <=
        4 * Number.EPSILON,
      `context=${context}`,
    );
  });
});

test('KV tier byte budgets match Python with automatic, exact-fit and overprovisioned GPU capacity', async () => {
  const cases: OracleCase[] = [0, 1, 65536, 131072, 196608, 262144, 524288, 1048576].flatMap(
    (context) => [
      { operation: 'tier', context, indexer: 8193, raw: 123456789 },
      { operation: 'tier', context, indexer: 8193, raw: 123456789, gpu: 8193 },
      { operation: 'tier', context, indexer: 8193, raw: 123456789, gpu: 123464982 },
      { operation: 'tier', context, indexer: 8193, raw: 123456789, gpu: 123464983 },
    ],
  );
  cases.push({ operation: 'tier', context: 4096, indexer: 8193, raw: 123456789, gpu: 8192 });
  await compareCases(cases);
});

test('QSA precision modes match Python across block tails, batch tails and SSD placement', async () => {
  const cases: OracleCase[] = [];
  for (const mode of ['auto', 'fp16', 'affine8', 'tq4'] as const) {
    for (const context of [1, 4, 7, 2047, 2048, 2049, 32769, 131072]) {
      for (const kvPlacement of ['auto', 'auto_ssd'] as const)
        cases.push({
          operation: 'qsa',
          context,
          mode,
          inspection: inspection(),
          settings: { kvPlacement },
        });
    }
  }
  await compareCases(cases);
});

test('QSA padded head dimensions, explicit layer schedules and predictor layers match Python', async () => {
  const cases: OracleCase[] = [];
  for (const head_dim of [64, 128, 256, 257, 512, 513, 1024]) {
    for (const num_key_value_heads of [1, 3])
      cases.push({
        operation: 'qsa',
        context: 10001,
        mode: 'tq4',
        inspection: inspection({
          head_dim,
          num_key_value_heads,
          indexer_head_dim: 65,
          indexer_budget: 2051,
        }),
      });
  }
  for (const tensors of [
    {},
    { 'predictor.block.0.attention.weight': {} },
    { 'mtp.0.weight': {} },
  ]) {
    for (const mtp_num_hidden_layers of [undefined, 2]) {
      const config = {
        ...textConfig,
        layer_types: ['full_attention', 'linear_attention', 'linear_attention', 'full_attention'],
        ...(mtp_num_hidden_layers === undefined ? {} : { mtp_num_hidden_layers }),
      };
      cases.push({
        operation: 'qsa',
        context: 65537,
        mode: 'auto',
        inspection: inspection(
          {},
          { config: { model_type: 'qwen4_exp', text_config: config }, tensors },
        ),
        settings: { kvPlacement: 'auto_ssd' },
      });
    }
  }
  await compareCases(cases);
});

test('indexed attention consumes the same block budget as a full QSA layer', () => {
  const estimate = (kind: string) =>
    new KvBudget(
      inspection({
        num_hidden_layers: 3,
        layer_types: ['linear_attention', kind, 'full_attention'],
      }),
      null,
    ).qsa(4096, { kvPlacement: 'ram' }, 'affine8');
  assert.deepEqual(estimate('indexed_attention'), estimate('full_attention'));
  assert.ok(
    estimate('indexed_attention').ramRequiredBytes > estimate('linear_attention').ramRequiredBytes,
  );
});

test('dense QSA uses its explicit shared cache, while private cache is charged once per layer', async () => {
  const cases: OracleCase[] = [];
  for (const model_type of ['qwen4_exp', 'qwen4', 'qwen4_text']) {
    for (const dense of [undefined, 0, 64 * 2 ** 20]) {
      const nativeLayout: Record<string, number> = {
        ...layout,
        private_vram_cache_bytes_per_layer: 8 * 2 ** 20,
      };
      if (dense === undefined) delete nativeLayout.dense_shared_vram_cache_bytes;
      else nativeLayout.dense_shared_vram_cache_bytes = dense;
      cases.push({
        operation: 'qsa',
        context: 131072,
        mode: 'affine8',
        inspection: inspection({ model_type }, { qsa_cache_layout: nativeLayout }),
      });
    }
  }
  await compareCases(cases);
});

test('QSA fails for absent layout, unsupported geometry and a GPU budget below staging requirements', async () => {
  const cases: OracleCase[] = [
    {
      operation: 'qsa',
      context: 4096,
      mode: 'auto',
      inspection: inspection({}, { qsa_cache_layout: null }),
    },
    {
      operation: 'qsa',
      context: 4096,
      mode: 'auto',
      inspection: inspection({}, { qsa_cache_layout: { ...layout, tokens_per_block: 8 } }),
    },
    { operation: 'qsa', context: 0, mode: 'auto', inspection: inspection() },
    { operation: 'qsa', context: 4096, mode: 'auto', inspection: inspection({ head_dim: 1025 }) },
    {
      operation: 'qsa',
      context: 4096,
      mode: 'auto',
      inspection: inspection({ num_key_value_heads: 0 }),
    },
    {
      operation: 'qsa',
      context: 4096,
      mode: 'auto',
      inspection: inspection({ indexer_compress_ratio: 2 }),
    },
    {
      operation: 'qsa',
      context: 4096,
      mode: 'auto',
      inspection: inspection({ layer_types: ['linear_attention'] }),
    },
    {
      operation: 'qsa',
      context: 4096,
      mode: 'auto',
      inspection: inspection(),
      settings: { kvGpuBudgetBytes: 1 },
    },
  ];
  await compareCases(cases);
  const baseline: OracleCase = {
    operation: 'qsa',
    context: 131072,
    mode: 'tq4',
    inspection: inspection(),
  };
  const expected = itemAt(await oracle([baseline]), 0);
  assert.equal(expected.error, undefined);
  const required = (expected.value as Budget).gpuBudgetBytes;
  await compareCases(
    [required - 1, required, required + 65536].map((kvGpuBudgetBytes) => ({
      ...baseline,
      settings: { kvGpuBudgetBytes },
    })),
  );
});

test('checkpoint KV capacity matches Python for placement, fractional quantization and context rounding', async () => {
  const cases: OracleCase[] = [];
  for (const context of [0, 1, 7, 4097, 131072, 524288]) {
    for (const kvPlacement of ['auto', 'auto_ssd', 'ram', 'vram'] as const) {
      for (const kvQuantizationBits of [0, 2, 2.5, 3.5, 4, 6, 8])
        cases.push({
          operation: 'checkpoint',
          context,
          profile,
          settings: { kvPlacement, kvQuantizationBits },
        });
    }
    for (const kvPlacement of ['auto', 'vram'] as const)
      cases.push({
        operation: 'checkpoint',
        context,
        profile,
        settings: { kvPlacement, kvAllocation: 'dynamic' },
      });
  }
  await compareCases(cases);
});

test('checkpoint budgets reject unsupported dynamic placement, missing profiles and insufficient GPU capacity', async () => {
  const missingGeometry = structuredClone(profile);
  delete itemAt(missingGeometry.components, 0).head_dimension;
  const cases: OracleCase[] = [
    { operation: 'checkpoint', context: 4096, profile: null },
    {
      operation: 'checkpoint',
      context: 4096,
      profile: missingGeometry,
      settings: { kvQuantizationBits: 2.5 },
    },
    {
      operation: 'checkpoint',
      context: 4096,
      profile,
      settings: { kvAllocation: 'dynamic', kvPlacement: 'ram' },
    },
    {
      operation: 'checkpoint',
      context: 4096,
      profile,
      settings: { kvAllocation: 'dynamic', kvPlacement: 'auto_ssd' },
    },
    {
      operation: 'checkpoint',
      context: 4096,
      profile,
      settings: { kvPlacement: 'vram', kvGpuBudgetBytes: 1 },
    },
    {
      operation: 'checkpoint',
      context: 4096,
      profile,
      settings: { kvAllocation: 'dynamic', kvPlacement: 'auto', kvGpuBudgetBytes: 1 },
    },
  ];
  await compareCases(cases);
  const baseline: OracleCase = {
    operation: 'checkpoint',
    context: 4097,
    profile,
    settings: { kvPlacement: 'vram' },
  };
  const expected = itemAt(await oracle([baseline]), 0);
  assert.equal(expected.error, undefined);
  const { indexerBytes, rawBytes } = expected.value as Budget;
  await compareCases([
    { ...baseline, settings: { kvPlacement: 'auto', kvGpuBudgetBytes: indexerBytes } },
    {
      ...baseline,
      settings: { kvPlacement: 'ram', kvGpuBudgetBytes: indexerBytes + rawBytes + 1 },
    },
    {
      ...baseline,
      settings: { kvPlacement: 'vram', kvGpuBudgetBytes: indexerBytes + rawBytes - 1 },
    },
    { ...baseline, settings: { kvPlacement: 'vram', kvGpuBudgetBytes: indexerBytes + rawBytes } },
    {
      ...baseline,
      settings: { kvAllocation: 'dynamic', kvGpuBudgetBytes: indexerBytes + rawBytes - 1 },
    },
  ]);
});
