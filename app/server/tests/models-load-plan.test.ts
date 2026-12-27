import assert from 'node:assert/strict';
import test from 'node:test';
import { cacheProfile } from '../../contracts/rules/cache-profile.ts';
import { KvBudget } from '../../contracts/rules/kv.ts';
import { LoadPlanner } from '../../shared/inference/models/load-plan.ts';
import type { CacheProfile } from '../../contracts/api/native.ts';
import type { Hardware } from '../../shared/inference/hardware.ts';

const profile: CacheProfile = {
  max_context: 65536,
  fixed_bytes: 0,
  fixed_components: [],
  components: [
    {
      name: 'raw_kv',
      bytes_per_row: 1,
      tokens_per_row: 1,
      allocation: 'exact',
      minimum_rows: 0,
      row_rounding: 'ceil',
      active_after: 0,
    },
  ],
};
const [rawKv] = profile.components;
assert.ok(rawKv);
const inspection = {
  config: { max_position_embeddings: 65536 },
  tensors: { weight: { nbytes: 100 } },
};
const hardware: Hardware = {
  cpuName: null,
  cpuCores: 1,
  memoryArchitecture: 'discrete',
  host: { totalBytes: 8 * 2 ** 30, availableBytes: 8 * 2 ** 30 },
  devices: [
    {
      id: '0',
      name: 'fixture',
      totalBytes: 8 * 2 ** 30,
      availableBytes: 8 * 2 ** 30,
      unified: false,
    },
  ],
};
const [gpu] = hardware.devices;
assert.ok(gpu);

void test('an expired device sample cannot determine the next model size', () => {
  const planner = new LoadPlanner(inspection, profile, { ...hardware, stale: true }, true, null);
  assert.throws(() => planner.plan({ automaticContext: true }), {
    status: 503,
    code: 'hardware_stale',
  });
});

const qsaInspection = {
  config: {
    model_type: 'qwen4',
    num_hidden_layers: 4,
    full_attention_interval: 4,
    num_key_value_heads: 2,
    head_dim: 256,
    indexer_head_dim: 128,
    indexer_compress_ratio: 4,
  },
  tensors: { weight: { nbytes: 100 } },
  qsa_cache_layout: {
    tokens_per_block: 4,
    quantize_tokens: 2048,
    gpu_view_bytes: 72,
    host_block_metadata_bytes: 512,
    graph_query_capacity: 8,
    dense_shared_vram_cache_bytes: 0,
  },
};

void test('streamed layer plans budget reusable buffers while keeping resident loads unchanged', () => {
  const GiB = 2 ** 30;
  const model = {
    ...inspection,
    structured_decisions: true,
    tensors: { weight: { nbytes: 40 * GiB } },
  };
  const cache = {
    ...profile,
    weight_memory: {
      stream_vram_bytes: 2 * GiB,
      stream_ram_bytes: 40 * GiB,
      resident_vram_bytes: 40 * GiB,
    },
  };
  const settings = { automaticContext: true, reservePercent: 0 };
  const planner = new LoadPlanner(model, cache, hardware, true, null, {});
  const stream = planner.plan(settings);
  assert.equal(stream.usable, true);
  assert.equal(stream.contextSize, profile.max_context);
  assert.equal(stream.weightsBytes, 40 * GiB);
  assert.equal(stream.residentBytes, 3 * GiB + stream.gpuBudgetBytes!);
  assert.equal(
    new LoadPlanner(model, cache, hardware, true, null, {
      TYLOINFER_LAYER_WEIGHT_STREAMING: '0',
    }).plan(settings).usable,
    false,
  );
  assert.equal(new LoadPlanner(model, profile, hardware, true).plan(settings).usable, false);
  const shortHost = { ...hardware, host: { totalBytes: GiB, availableBytes: GiB } };
  assert.equal(
    new LoadPlanner(model, cache, shortHost, true, null, {}).plan(settings).reason,
    'kv_memory_insufficient',
  );
  assert.equal(new LoadPlanner(model, cache, hardware, false).plan(settings).usable, false);
  assert.throws(
    () =>
      new LoadPlanner(
        model,
        {
          ...cache,
          weight_memory: {
            ...cache.weight_memory,
            stream_vram_bytes: NaN,
          },
        },
        hardware,
        true,
      ).plan(settings),
    { code: 'weight_memory_unsupported' },
  );
});

void test('automatic CUDA context fits the RAM tier and the global GPU share independently', () => {
  const device = { ...hardware, host: { totalBytes: 1000, availableBytes: 1000 } };
  const planner = new LoadPlanner(inspection, profile, device, true);
  const plan = planner.plan({
    automaticContext: true,
    kvPlacement: 'ram',
    kvGpuBudgetBytes: 0,
    reservePercent: 0,
    residentMemoryBytes: 2 ** 30 + 100,
  });
  assert.equal(plan.usable, true);
  assert.equal(plan.contextSize, 1000);
  assert.equal(plan.gpuBudgetBytes, 0);
  assert.equal(plan.ramRequiredBytes, 1000);
  assert.equal(plan.settings.kvRamBudgetBytes, 1000);
  const reserved = { ...plan.settings, prefixCacheRamBytes: 500 };
  assert.equal(planner.plan({ ...reserved, prefixCache: false }).contextSize, 1000);
  assert.equal(planner.plan({ ...reserved, prefixCache: true }).contextSize, 500);
  assert.equal(plan.residentBytes, 2 ** 30 + 100);
  assert.equal(
    planner.plan({ ...plan.settings, contextSize: 1001 }).reason,
    'kv_memory_insufficient',
  );
});

void test('QSA automatic context uses exact SSD images, block tails and volume headroom', () => {
  const settings = {
    automaticContext: true,
    qsaMode: 'affine8' as const,
    kvPlacement: 'auto_ssd' as const,
    reservePercent: 0,
  };
  const tier = new KvBudget(qsaInspection, profile).qsa(8192, settings, 'affine8');
  const disk = tier.ssdCapacityBytes + 64 * 2 ** 20;
  const planner = new LoadPlanner(qsaInspection, profile, hardware, true, disk);
  const plan = planner.plan(settings);
  assert.equal(plan.usable, true);
  assert.equal(plan.contextSize, 8192);
  assert.equal(plan.gpuBudgetBytes, tier.gpuBudgetBytes);
  assert.equal(plan.ramRequiredBytes, tier.ramRequiredBytes);
  assert.equal(plan.ramWorkingSetBytes, tier.ramWorkingSetBytes);
  assert.equal(plan.ssdCapacityBytes, tier.ssdCapacityBytes);
  assert.equal(plan.ssdRequiredBytes, disk);
  assert.equal(planner.plan({ ...settings, contextSize: 8193 }).reason, 'kv_ssd_insufficient');
  assert.equal(
    new LoadPlanner(qsaInspection, profile, hardware, true).plan({ ...settings, contextSize: 8192 })
      .reason,
    'kv_ssd_unavailable',
  );
});

void test('QSA automatic context checks host working memory and unified GPU plus RAM residency', () => {
  const settings = { automaticContext: true, qsaMode: 'tq4' as const, reservePercent: 0 };
  const tier = new KvBudget(qsaInspection, profile).qsa(8192, settings, 'tq4');
  const device = {
    ...hardware,
    host: { totalBytes: tier.ramRequiredBytes, availableBytes: tier.ramRequiredBytes },
  };
  const plan = new LoadPlanner(qsaInspection, profile, device, true).plan(settings);
  assert.equal(plan.contextSize, 8192);
  assert.equal(plan.usable, true);
  const capacity = 2 ** 30 + 100 + tier.gpuBudgetBytes + tier.ramRequiredBytes;
  const unified = {
    ...hardware,
    memoryArchitecture: 'unified' as const,
    host: { totalBytes: capacity, availableBytes: capacity },
  };
  const shared = new LoadPlanner(qsaInspection, profile, unified, true).plan(settings);
  assert.equal(shared.contextSize, 8192);
  assert.equal(shared.residentBytes, capacity);
  assert.throws(
    () =>
      new LoadPlanner(
        { ...qsaInspection, qsa_cache_layout: undefined },
        profile,
        hardware,
        true,
      ).plan(settings),
    { code: 'qsa_cache_unsupported' },
  );
});

void test('QSA estimates leave automatic runtime limits open and retain explicit limits', () => {
  const planner = new LoadPlanner(qsaInspection, profile, hardware, true);
  const settings = { contextSize: 8192, qsaMode: 'affine8' as const, maxConcurrentRequests: 4 };
  const automatic = planner.plan(settings);
  assert.equal(automatic.usable, true);
  assert.ok(automatic.gpuBudgetBytes! > 0);
  assert.ok(automatic.ramBudgetBytes! > 0);
  assert.equal(automatic.settings.kvGpuBudgetBytes, undefined);
  assert.equal(automatic.settings.kvRamBudgetBytes, undefined);
  const explicit = planner.plan({
    ...settings,
    kvGpuBudgetBytes: automatic.gpuBudgetBytes!,
    kvRamBudgetBytes: automatic.ramBudgetBytes!,
  });
  assert.equal(explicit.settings.kvGpuBudgetBytes, automatic.gpuBudgetBytes);
  assert.equal(explicit.settings.kvRamBudgetBytes, automatic.ramBudgetBytes);
  assert.equal(
    planner.plan({ ...settings, kvGpuBudgetBytes: 1 }).reason,
    'kv_budget_below_indexer',
  );
});

void test('legacy SSD distinguishes preallocated RAM from RAM that may release all cold blocks', () => {
  const settings = {
    contextSize: 10000,
    kvPlacement: 'auto_ssd' as const,
    kvGpuBudgetBytes: 1000,
    kvRamBudgetBytes: 2000,
    reservePercent: 0,
  };
  const plan = new LoadPlanner(inspection, profile, hardware, true, 17000).plan(settings);
  assert.equal(plan.usable, true);
  assert.equal(plan.ramRequiredBytes, 9000);
  assert.equal(plan.ramWorkingSetBytes, 2000);
  assert.equal(plan.ssdCapacityBytes, 7000);
  assert.equal(plan.ssdRequiredBytes, 17000);
  const dynamicRam = new LoadPlanner(inspection, profile, hardware, true, 17000).plan({
    ...settings,
    kvRamPreallocated: false,
  });
  assert.equal(dynamicRam.ssdCapacityBytes, 9000);
  assert.equal(dynamicRam.ssdRequiredBytes, 19000);
  assert.equal(dynamicRam.reason, 'kv_ssd_insufficient');
});

void test('the native RAM limit uses available host memory when a requested SSD cap exceeds it', () => {
  const limited = { ...hardware, host: { totalBytes: 2000, availableBytes: 2000 } };
  const plan = new LoadPlanner(inspection, profile, limited, true, 17000).plan({
    contextSize: 10000,
    kvPlacement: 'auto_ssd',
    kvGpuBudgetBytes: 1000,
    kvRamBudgetBytes: 100000,
    reservePercent: 0,
  });
  assert.equal(plan.usable, true);
  assert.equal(plan.ramBudgetBytes, 2000);
  assert.equal(plan.settings.kvRamBudgetBytes, 2000);
  assert.equal(plan.ssdCapacityBytes, 7000);
});

void test('legacy automatic context finds the later feasible region of the nonmonotone GPU curve', () => {
  const large = { ...profile, max_context: 300000 };
  const memory = {
    ...hardware,
    devices: [{ ...gpu, availableBytes: 2 ** 30 + 100 + 80000 }],
  };
  const planner = new LoadPlanner(inspection, large, memory, true);
  const plan = planner.plan({ automaticContext: true, reservePercent: 0 });
  let expected = 300000;
  const budget = new KvBudget(inspection, large);
  while (budget.checkpoint(expected, {}).gpuBudgetBytes > 80000) expected--;
  assert.equal(plan.contextSize, expected);
  assert.ok(expected > 260000);
  assert.equal(plan.usable, true);
  const manual = planner.plan({ contextSize: 260000, reservePercent: 0 });
  assert.equal(manual.usable, true);
  assert.equal(manual.maxContext, expected);
  assert.equal(
    planner.plan({ contextSize: expected + 1, reservePercent: 0 }).reason,
    'memory_limit',
  );
});

void test('curved-budget interval pruning allows cold RAM to spill to SSD', () => {
  const large = { ...profile, max_context: 300000 };
  const memory = {
    ...hardware,
    host: { totalBytes: 0, availableBytes: 0 },
    devices: [{ ...gpu, availableBytes: 2 ** 30 + 100 + 80000 }],
  };
  const planner = new LoadPlanner(inspection, large, memory, true, 1000000);
  const plan = planner.plan({ automaticContext: true, kvPlacement: 'auto_ssd', reservePercent: 0 });
  assert.equal(plan.usable, true);
  assert.ok(plan.contextSize! > 260000);
  assert.equal(plan.ramBudgetBytes, 0);
  assert.equal(plan.ssdCapacityBytes, plan.ramRequiredBytes);
});

void test('safe CUDA budgets all contexts without duplicating weights or streamed tables', () => {
  const planner = new LoadPlanner(
    {
      ...inspection,
      default_context_size: 1000,
      tensors: {
        ...inspection.tensors,
        'layer.mlp.experts.up': { nbytes: 20 },
        'layer.mlp.experts.0.up': { nbytes: 20 },
        'layer.engram.embed.weight': { nbytes: 1000000 },
      },
    },
    profile,
    hardware,
    true,
  );
  const plan = planner.plan({ kvAllocation: 'safe', maxConcurrentRequests: 4 });
  assert.equal(plan.contextSize, 1000);
  assert.equal(plan.kvBytes, 4000);
  assert.equal(plan.gpuBudgetBytes, 4000);
  assert.equal(plan.weightsBytes, 120);
  assert.equal(plan.residentBytes, 2 ** 30 + 100 + 4000);
  assert.equal(planner.plan({ ...plan.settings, contextSize: 1000 }).gpuBudgetBytes, 4000);
  assert.equal(planner.plan({ kvAllocation: 'streaming', maxConcurrentRequests: 4 }).kvBytes, 1000);
});

void test('automatic context only selects TurboQuant for GQA, leaving QSA precision to the QSA cache', () => {
  const component = {
    ...rawKv,
    group: 'GQA',
    layers: 1,
    kv_heads: 2,
    head_dimension: 256,
    bytes_per_row: 2048,
  };
  const gqa = new LoadPlanner(inspection, { ...profile, components: [component] }, hardware, true);
  assert.equal(gqa.plan({ automaticContext: true }).settings.kvQuantizationBits, 8);
  const qsa = new LoadPlanner(
    qsaInspection,
    {
      ...profile,
      components: [{ ...component, group: 'QSA' }],
    },
    hardware,
    true,
  );
  const automatic = qsa.plan({ automaticContext: true });
  assert.equal(automatic.precision, 8);
  assert.equal(automatic.cacheMode, 'affine8');
  assert.equal(automatic.settings.qsaMode, undefined);
  assert.equal(automatic.settings.kvQuantizationBits, undefined);
  const raw = qsa.plan({ automaticContext: true, qsaMode: 'legacy' });
  assert.equal(raw.precision, 16);
  assert.equal(raw.settings.qsaMode, 'legacy');
  assert.equal(raw.settings.kvQuantizationBits, undefined);
  assert.equal(raw.kvBytes, profile.max_context * component.bytes_per_row);
  const encoded = qsa.plan({ automaticContext: true, qsaMode: 'affine8' });
  assert.equal(encoded.cacheMode, 'affine8');
  assert.equal(encoded.precision, 8);
  assert.equal(encoded.settings.kvQuantizationBits, undefined);
  assert.equal(automatic.kvBytes, encoded.kvBytes);
  assert.equal(qsa.plan({ kvPlacement: 'ram' }).cacheMode, 'affine8');
  assert.equal(qsa.plan({ qsaMode: 'fp16' }).precision, 16);
  assert.equal(qsa.plan({ qsaMode: 'auto' }).cacheMode, 'auto');
  const moe = new LoadPlanner(
    {
      ...qsaInspection,
      config: { ...qsaInspection.config, model_type: 'qwen4_moe_text' },
    },
    profile,
    hardware,
    true,
  );
  assert.equal(moe.plan({ automaticContext: true, kvAllocation: 'safe' }).precision, 8);
  const noLayout = new LoadPlanner(
    { ...qsaInspection, qsa_cache_layout: undefined },
    profile,
    hardware,
    true,
  );
  assert.equal(noLayout.plan({ automaticContext: true }).settings.qsaMode, undefined);
});

void test('packed latent KV keeps device state out of host spill and aligns partial GPU blocks', () => {
  const config = {
    model_type: 'hy_v4_flash',
    max_position_embeddings: 4096,
    num_hidden_layers: 3,
    sliding_window: 512,
    kv_lora_rank: 80,
    rotary_dim: 32,
    layer_types: ['sliding_attention', 'index_pool_attention', 'full_attention'],
    index_pool: { key_head_dim: 64, group_size: 4, token_budget: 128 },
  };
  const profile = cacheProfile(config, [], true)!;
  const planner = new LoadPlanner(
    { ...inspection, config, sparse_attention: true },
    profile,
    hardware,
    true,
  );
  const context = 257;
  const index = Math.ceil(context / 4) * (64 + 2) * 2;
  const fixed = context * 112 * 2 + 4 * 64 * 8;
  const stream = (bits: number) => (128 * bits) / 8 + (32 * bits) / 8 + 8;
  const input = { automaticContext: true, maxContextSize: context, kvPlacement: 'ram' as const };
  const plan = planner.plan(input);
  assert.equal(plan.usable, true);
  assert.equal(plan.precision, 8);
  assert.equal(plan.settings.kvQuantizationBits, 8);
  assert.equal(plan.settings.kvGpuBudgetBytes, index);
  assert.equal(plan.ramRequiredBytes, 2 * context * stream(8));
  assert.equal(plan.kvBytes, fixed + index + plan.ramRequiredBytes);
  assert.equal(plan.residentBytes, 2 ** 30 + 100 + fixed + index);
  const native = new LoadPlanner(
    { ...inspection, config, sparse_attention: true },
    profile,
    { ...hardware, cudaWorkspace: { managedKvBytes: 4 * 2 ** 30, stagingBytes: 2 ** 30 } },
    true,
    null,
    {},
  );
  assert.equal(native.plan(input).residentBytes, 4 * 2 ** 30 + 100 + fixed + index);
  assert.equal(
    plan.components.reduce((sum, item) => sum + item.bytes, 0),
    plan.kvBytes,
  );
  const multi = planner.plan({ ...input, kvAllocation: 'safe', maxConcurrentRequests: 3 });
  assert.equal(multi.ramRequiredBytes, plan.ramRequiredBytes * 3);
  assert.equal(multi.kvBytes, plan.kvBytes * 3);
  const partial = planner.plan({
    ...input,
    kvPlacement: 'auto',
    kvQuantizationBits: 4,
    kvGpuBudgetBytes: index + 5 * stream(4),
  });
  assert.equal(partial.ramRequiredBytes, (2 * context - 4) * stream(4));
  assert.throws(() => planner.plan({ ...input, kvQuantizationBits: 3.5 }), {
    code: 'kv_quantization_unavailable',
  });
  const larger = planner.plan({ ...input, maxContextSize: 4096, kvQuantizationBits: 6 });
  assert.equal(
    larger.components.find((item) => item.name === 'MLA sliding_window')?.bytes,
    512 * 112 * 2,
  );
  assert.equal(larger.ramRequiredBytes, 2 * 4096 * stream(6));
});

void test('MoE counts GPU experts once and streams only checkpoint-backed overflow', () => {
  const GiB = 2 ** 30;
  const memory = {
    ...hardware,
    host: { totalBytes: 32 * GiB, availableBytes: 32 * GiB },
    devices: [{ ...gpu, totalBytes: 24 * GiB, availableBytes: 24 * GiB }],
  };
  const model = {
    ...inspection,
    tensors: {
      weight: { nbytes: 4 * GiB },
      'layer.mlp.experts.up': { nbytes: 40 * GiB },
    },
  };
  const settings = { automaticContext: true, moeGpuCacheGb: 16, kvPlacement: 'ram' as const };
  const plan = new LoadPlanner(model, profile, memory, true).plan(settings);
  assert.equal(plan.usable, true);
  assert.equal(plan.expertRamBytes, 24 * GiB);
  assert.equal(plan.residentBytes, 21 * GiB);

  const checkpoint = { ...model, paths: ['model.tq'] };
  const options = { ...settings, reservePercent: 0, prefixCacheRamBytes: 10 * GiB };
  const streamed = new LoadPlanner(checkpoint, profile, memory, true, null, {}).plan(options);
  assert.equal(streamed.usable, true);
  assert.equal(streamed.expertRamBytes, 22 * GiB - profile.max_context);
  assert.equal(streamed.expertSsdBytes, 2 * GiB + profile.max_context);
  assert.equal(streamed.ssdRequiredBytes, 0);
  const capped = new LoadPlanner(checkpoint, profile, memory, true, null, {
    TYLOINFER_MOE_HOST_CACHE_BYTES: String(8 * GiB),
  }).plan(options);
  assert.equal(capped.expertRamBytes, 8 * GiB);
  assert.equal(capped.expertSsdBytes, 16 * GiB);
  const resident = new LoadPlanner(checkpoint, profile, memory, true, null, {
    TYLOINFER_MOE_SSD_EXPERTS: '0',
  });
  assert.equal(resident.plan(options).usable, false);
  assert.equal(resident.plan(settings).usable, true);
});

void test('discrete MoE plans reserve offloaded experts before fitting KV and prefix cache into RAM', () => {
  const GiB = 2 ** 30;
  const model = {
    ...inspection,
    tensors: {
      'model.block.0.mlp.shared_expert.up.weight': { nbytes: 4 * GiB },
      'model.block.0.mlp.experts.up.weight': { nbytes: 48 * GiB },
    },
  };
  const memory = { ...hardware, host: { totalBytes: 48 * GiB, availableBytes: 48 * GiB } };
  const cache = { ...profile, components: [{ ...rawKv, bytes_per_row: 512 * 1024 }] };
  const planner = new LoadPlanner(model, cache, memory, true);
  const settings = { kvPlacement: 'ram' as const, reservePercent: 0 };
  const plan = planner.plan(settings);
  assert.equal(plan.weightsBytes, 52 * GiB);
  assert.equal(plan.expertRamBytes, 48 * GiB);
  assert.equal(plan.ramRequiredBytes, 32 * GiB);
  assert.equal(plan.usable, false);
  assert.equal(plan.maxContext, 0);

  const withHost = (availableBytes: number | null) =>
    new LoadPlanner(
      model,
      cache,
      {
        ...memory,
        host: { totalBytes: 50 * GiB, availableBytes },
      },
      true,
    );
  const automatic = withHost(50 * GiB).plan({
    ...settings,
    automaticContext: true,
    moeGpuCacheGb: 2,
    prefixCacheRamBytes: GiB,
  });
  assert.equal(automatic.usable, true);
  assert.equal(automatic.contextSize, 6144);
  assert.equal(automatic.expertRamBytes, 46 * GiB);
  assert.equal(automatic.ramBudgetBytes, 3 * GiB);
  assert.equal(automatic.residentBytes, 7 * GiB);
  const gpuKv = { kvPlacement: 'vram' as const, contextSize: 1, reservePercent: 0 };
  assert.equal(planner.plan(gpuKv).usable, true);
  assert.equal(planner.plan({ ...gpuKv, prefixCacheRamBytes: 1 }).usable, false);
  assert.equal(withHost(47 * GiB).plan(gpuKv).reason, 'memory_limit');
  assert.equal(withHost(null).plan(gpuKv).reason, 'host_memory_unavailable');

  const shared = new LoadPlanner(
    model,
    cache,
    {
      ...memory,
      memoryArchitecture: 'unified',
      host: { totalBytes: 56 * GiB, availableBytes: 56 * GiB },
    },
    true,
  );
  assert.equal(shared.plan({ ...settings, automaticContext: true }).contextSize, 6144);
});

void test('explicit CUDA workspace reserves are respected without changing planner defaults', () => {
  const small = { ...hardware, devices: [{ ...gpu, availableBytes: 512 * 1024 ** 2 }] };
  const plan = (reserve?: string) =>
    new LoadPlanner(inspection, profile, small, true, null, {
      TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB: reserve,
    }).plan({ contextSize: 128, kvPlacement: 'vram' });
  assert.equal(plan().reason, 'memory_limit');
  assert.equal(plan('0.125').usable, true);
  assert.equal(plan('2').reason, 'memory_limit');
  for (const invalid of ['', '-1', 'NaN', 'Infinity'])
    assert.throws(() => plan(invalid), { code: 'invalid_configuration' });
});

void test('native workspace floors follow the KV allocator and explicit worker settings', () => {
  const GiB = 2 ** 30;
  const machine = {
    ...hardware,
    cudaWorkspace: { managedKvBytes: 4 * GiB, stagingBytes: GiB / 2 },
  };
  const raw = {
    ...profile,
    components: profile.components.map((item) => ({ ...item, group: 'QSA' })),
  };
  const legacy = { contextSize: 128, qsaMode: 'legacy' as const };
  const estimate = (cache: CacheProfile, env = {}) =>
    new LoadPlanner(qsaInspection, cache, machine, true, null, env).plan(legacy);
  const managed = estimate(raw);
  const ordinary = estimate(profile);
  assert.equal(managed.residentBytes! - ordinary.residentBytes!, 3.5 * GiB);
  assert.equal(
    estimate(raw, { TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB: '0.5' }).residentBytes,
    ordinary.residentBytes,
  );
  const encoded = new LoadPlanner(qsaInspection, raw, machine, true, null, {}).plan({
    contextSize: 128,
  });
  assert.equal(encoded.residentBytes, encoded.weightsBytes! + encoded.gpuBudgetBytes! + GiB / 2);
  const bad = { ...machine, cudaWorkspace: { ...machine.cudaWorkspace, managedKvBytes: -1 } };
  assert.throws(() => new LoadPlanner(qsaInspection, raw, bad, true, null, {}).plan(legacy), {
    code: 'kv_memory_unsupported',
  });
});
