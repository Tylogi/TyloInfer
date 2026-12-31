import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import type { CacheProfile, Hardware, LoadOptions } from '../../contracts/api/native.ts';
import type { ModelInspection } from '../../contracts/generated/plan.ts';
import { HostRpcClient } from '../rpc/client.ts';
import { loadPlanFromResult, loadSpec, planRequest } from '../rpc/plan.ts';

type Metadata = {
  config: Record<string, unknown>;
  tensors?: Record<string, { nbytes?: number }>;
  default_context_size?: number;
  sparse_attention?: boolean;
  structured_decisions?: boolean;
  paths?: string[];
  qsa_cache_layout?: Record<string, number>;
};

function inspectionFixture(input: Metadata, cache?: CacheProfile): ModelInspection {
  const tensors = Object.entries(input.tensors ?? {}).map(([name, t]) => ({
    name,
    nbytes: BigInt(t.nbytes ?? 0),
    dtype: '',
    shape: [],
    expertBytes: [],
    granularity: '',
  }));
  return {
    architecture: '',
    format: '',
    totalWeightBytes: 0n,
    numLayers: 0,
    hiddenSize: 0,
    vocabSize: 0,
    nativeContextLength: 0,
    graphJson: '',
    nextPageToken: '',
    metadata: {},
    warnings: [],
    tensorCount: BigInt(tensors.length),
    tensors,
    configJson: JSON.stringify(input.config),
    defaultContextSize: input.default_context_size ?? 0,
    sparseAttention: input.sparse_attention ?? false,
    paths: input.paths ?? [],
    capabilities: input.structured_decisions
      ? {
          decision: true,
          chat: false,
          tools: false,
          thinking: false,
          vision: false,
          video: false,
          audioIn: false,
          audioDuplex: false,
          mtp: false,
          prefixCache: false,
        }
      : undefined,
    qsaCacheLayout: Object.fromEntries(
      Object.entries(input.qsa_cache_layout ?? {}).map(([key, size]) => [key, BigInt(size)]),
    ),
    cacheProfile: cache && {
      maxContext: cache.max_context,
      fixedBytes: BigInt(cache.fixed_bytes),
      fixedComponents: cache.fixed_components.map((f) => ({
        group: f.group,
        name: f.name,
        layers: BigInt(f.layers ?? 0),
        bytes: BigInt(f.bytes),
      })),
      components: cache.components.map((c) => ({
        name: c.name ?? '',
        group: c.group ?? '',
        layers: BigInt(c.layers ?? 0),
        bytesPerRow: BigInt(c.bytes_per_row),
        tokensPerRow: BigInt(c.tokens_per_row),
        allocation: c.allocation,
        minimumRows: BigInt(c.minimum_rows),
        rowRounding: c.row_rounding,
        activeAfter: BigInt(c.active_after),
        subgroup: c.subgroup ?? '',
        headDimension: c.head_dimension ? BigInt(c.head_dimension) : undefined,
        kvHeads: c.kv_heads ? BigInt(c.kv_heads) : undefined,
      })),
      weightMemory: cache.weight_memory && {
        streamVramBytes: BigInt(cache.weight_memory.stream_vram_bytes),
        streamRamBytes: BigInt(cache.weight_memory.stream_ram_bytes),
        residentVramBytes: BigInt(cache.weight_memory.resident_vram_bytes),
      },
    },
  };
}

const executable = process.argv[2] ?? process.env.TYLOINFER_PLAN_HOST;

void test('loadSpec preserves paired Jev priority', () => {
  const input = {
    modelPath: '/tmp/model.gguf',
    companionPaths: [],
    pairedPath: '/tmp/jev.gguf',
    settings: { jevPriority: 'jev' as const },
    pairedSettings: {},
    hardware: {
      backend: 'cpu' as const,
      cpuName: 'test',
      cpuCores: 1,
      memoryArchitecture: 'unknown' as const,
      host: { totalBytes: 1, availableBytes: 1 },
      devices: [],
    },
    diskAvailableBytes: null,
  };
  assert.equal(loadSpec(input).pairedDecision?.priority, 1);
  assert.equal(loadSpec({ ...input, settings: {} }).pairedDecision?.priority, 0);
});

void test(
  'PlanModel reproduces the load and KV budget reference cases',
  { timeout: 60_000 },
  async (t) => {
    if (!executable) return t.skip('Set TYLOINFER_PLAN_HOST or run the RPC CTest');
    const rpc = new HostRpcClient();
    t.after(() => rpc.close());
    await rpc.start(executable);

    function scenario(
      metadata: Metadata,
      cache: CacheProfile | undefined,
      hardware: Hardware,
      cuda: boolean,
      diskAvailableBytes: number | null = null,
      overrides: {
        workspaceBytes?: bigint;
        moeHostCacheBytes?: bigint;
        ssdStreaming?: boolean;
      } = {},
    ) {
      return async (settings: LoadOptions) => {
        const input = {
          modelPath: '',
          companionPaths: [],
          settings,
          hardware: { ...hardware, backend: cuda ? ('cuda' as const) : ('metal' as const) },
          diskAvailableBytes,
          reservations: {},
        };
        const request = planRequest(input);
        const { workspaceBytes, ...placement } = overrides;
        assert.ok(request.loadSpec?.placement);
        Object.assign(request.loadSpec.placement, placement);
        if (workspaceBytes !== undefined)
          request.loadSpec.batching = { ...request.loadSpec.batching, workspaceBytes };
        const response = await rpc.planModel({
          ...request,
          model: inspectionFixture(metadata, cache),
        });
        return loadPlanFromResult(response, input);
      };
    }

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

    await t.test('an expired device sample cannot determine the next model size', async () => {
      const planner = scenario(inspection, profile, { ...hardware, stale: true }, true, null);
      await assert.rejects(async () => await planner({ automaticContext: true }), {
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

    await t.test(
      'streamed layer plans budget reusable buffers while keeping resident loads unchanged',
      async () => {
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
        const planner = scenario(model, cache, hardware, true);
        const stream = await planner(settings);
        assert.equal(stream.usable, true);
        assert.equal(stream.contextSize, profile.max_context);
        assert.equal(stream.weightsBytes, 40 * GiB);
        assert.equal(stream.residentBytes, 3 * GiB + stream.gpuBudgetBytes!);
        assert.equal((await planner({ ...settings, streamLayerWeights: false })).usable, false);
        assert.equal((await scenario(model, profile, hardware, true)(settings)).usable, false);
        const shortHost = { ...hardware, host: { totalBytes: GiB, availableBytes: GiB } };
        assert.equal(
          (await scenario(model, cache, shortHost, true)(settings)).reason,
          'kv_memory_insufficient',
        );
        assert.equal((await scenario(model, cache, hardware, false)(settings)).usable, false);
        await assert.rejects(
          async () =>
            await scenario(
              model,
              {
                ...cache,
                weight_memory: {
                  ...cache.weight_memory,
                  stream_vram_bytes: Number.MAX_SAFE_INTEGER + 1,
                },
              },
              hardware,
              true,
            )(settings),
          { code: 'weight_memory_unsupported' },
        );
      },
    );

    await t.test(
      'automatic CUDA context fits the RAM tier and the global GPU share independently',
      async () => {
        const device = { ...hardware, host: { totalBytes: 1000, availableBytes: 1000 } };
        const planner = scenario(inspection, profile, device, true);
        const plan = await planner({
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
        assert.equal((await planner({ ...reserved, prefixCache: false })).contextSize, 1000);
        assert.equal((await planner({ ...reserved, prefixCache: true })).contextSize, 500);
        assert.equal(plan.residentBytes, 2 ** 30 + 100);
        assert.equal(
          (await planner({ ...plan.settings, contextSize: 1001 })).reason,
          'kv_memory_insufficient',
        );
      },
    );

    await t.test(
      'QSA automatic context uses exact SSD images, block tails and volume headroom',
      async () => {
        const settings = {
          automaticContext: true,
          qsaMode: 'affine8' as const,
          kvPlacement: 'auto_ssd' as const,
          reservePercent: 0,
        };
        const tier = {
          gpuBudgetBytes: 34334720,
          ramRequiredBytes: 54790144,
          ramWorkingSetBytes: 54790144,
          ssdCapacityBytes: 11116544,
        };
        const disk = tier.ssdCapacityBytes + 64 * 2 ** 20;
        const planner = scenario(qsaInspection, profile, hardware, true, disk);
        const plan = await planner(settings);
        assert.equal(plan.usable, true);
        assert.equal(plan.contextSize, 8192);
        assert.equal(plan.gpuBudgetBytes, tier.gpuBudgetBytes);
        assert.equal(plan.ramRequiredBytes, tier.ramRequiredBytes);
        assert.equal(plan.ramWorkingSetBytes, tier.ramWorkingSetBytes);
        assert.equal(plan.ssdCapacityBytes, tier.ssdCapacityBytes);
        assert.equal(plan.ssdRequiredBytes, disk);
        assert.equal(
          (await planner({ ...settings, contextSize: 8193 })).reason,
          'kv_ssd_insufficient',
        );
        assert.equal(
          (
            await scenario(
              qsaInspection,
              profile,
              hardware,
              true,
            )({ ...settings, contextSize: 8192 })
          ).reason,
          'kv_ssd_unavailable',
        );
      },
    );

    await t.test(
      'QSA automatic context checks host working memory and unified GPU plus RAM residency',
      async () => {
        const settings = { automaticContext: true, qsaMode: 'tq4' as const, reservePercent: 0 };
        const tier = { gpuBudgetBytes: 34334720, ramRequiredBytes: 56469504 };
        const device = {
          ...hardware,
          host: { totalBytes: tier.ramRequiredBytes, availableBytes: tier.ramRequiredBytes },
        };
        const plan = await scenario(qsaInspection, profile, device, true)(settings);
        assert.equal(plan.contextSize, 8192);
        assert.equal(plan.usable, true);
        const capacity = 2 ** 30 + 100 + tier.gpuBudgetBytes + tier.ramRequiredBytes;
        const unified = {
          ...hardware,
          memoryArchitecture: 'unified' as const,
          host: { totalBytes: capacity, availableBytes: capacity },
        };
        const shared = await scenario(qsaInspection, profile, unified, true)(settings);
        assert.equal(shared.contextSize, 8192);
        assert.equal(shared.residentBytes, capacity);
        await assert.rejects(
          async () =>
            await scenario(
              { ...qsaInspection, qsa_cache_layout: undefined },
              profile,
              hardware,
              true,
            )(settings),
          { code: 'qsa_cache_unsupported' },
        );
      },
    );

    await t.test(
      'QSA estimates leave automatic runtime limits open and retain explicit limits',
      async () => {
        const planner = scenario(qsaInspection, profile, hardware, true);
        const settings = {
          contextSize: 8192,
          qsaMode: 'affine8' as const,
          maxConcurrentRequests: 4,
        };
        const automatic = await planner(settings);
        assert.equal(automatic.usable, true);
        assert.ok(automatic.gpuBudgetBytes! > 0);
        assert.ok(automatic.ramBudgetBytes! > 0);
        assert.equal(automatic.settings.kvGpuBudgetBytes, undefined);
        assert.equal(automatic.settings.kvRamBudgetBytes, undefined);
        const explicit = await planner({
          ...settings,
          kvGpuBudgetBytes: automatic.gpuBudgetBytes!,
          kvRamBudgetBytes: automatic.ramBudgetBytes!,
        });
        assert.equal(explicit.settings.kvGpuBudgetBytes, automatic.gpuBudgetBytes);
        assert.equal(explicit.settings.kvRamBudgetBytes, automatic.ramBudgetBytes);
        assert.equal(automatic.kvRamLimitBytes, undefined);
        assert.equal(
          explicit.kvRamLimitBytes,
          explicit.ramBudgetBytes! - explicit.ramWorkingSetBytes!,
        );
        assert.equal(
          (await planner({ ...settings, kvGpuBudgetBytes: 1 })).reason,
          'kv_budget_below_indexer',
        );
      },
    );

    await t.test(
      'legacy SSD distinguishes preallocated RAM from RAM that may release all cold blocks',
      async () => {
        const settings = {
          contextSize: 10000,
          kvPlacement: 'auto_ssd' as const,
          kvGpuBudgetBytes: 1000,
          kvRamBudgetBytes: 2000,
          reservePercent: 0,
        };
        const plan = await scenario(inspection, profile, hardware, true, 17000)(settings);
        assert.equal(plan.usable, true);
        assert.equal(plan.ramRequiredBytes, 9000);
        assert.equal(plan.ramWorkingSetBytes, 2000);
        assert.equal(plan.ssdCapacityBytes, 7000);
        assert.equal(plan.ssdRequiredBytes, 17000);
        const dynamicRam = await scenario(
          inspection,
          profile,
          hardware,
          true,
          17000,
        )({
          ...settings,
          kvRamPreallocated: false,
        });
        assert.equal(dynamicRam.ssdCapacityBytes, 9000);
        assert.equal(dynamicRam.ssdRequiredBytes, 19000);
        assert.equal(dynamicRam.reason, 'kv_ssd_insufficient');
      },
    );

    await t.test(
      'the native RAM limit uses available host memory when a requested SSD cap exceeds it',
      async () => {
        const limited = { ...hardware, host: { totalBytes: 2000, availableBytes: 2000 } };
        const plan = await scenario(
          inspection,
          profile,
          limited,
          true,
          17000,
        )({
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
      },
    );

    await t.test(
      'legacy automatic context finds the later feasible region of the nonmonotone GPU curve',
      async () => {
        const large = { ...profile, max_context: 300000 };
        const memory = {
          ...hardware,
          devices: [{ ...gpu, availableBytes: 2 ** 30 + 100 + 80000 }],
        };
        const planner = scenario(inspection, large, memory, true);
        const plan = await planner({ automaticContext: true, reservePercent: 0 });
        const expected = 271327;
        assert.equal(plan.contextSize, expected);
        assert.ok(expected > 260000);
        assert.equal(plan.usable, true);
        const manual = await planner({ contextSize: 260000, reservePercent: 0 });
        assert.equal(manual.usable, true);
        assert.equal(manual.maxContext, expected);
        assert.equal(
          (await planner({ contextSize: expected + 1, reservePercent: 0 })).reason,
          'memory_limit',
        );
      },
    );

    await t.test('curved-budget interval pruning allows cold RAM to spill to SSD', async () => {
      const large = { ...profile, max_context: 300000 };
      const memory = {
        ...hardware,
        host: { totalBytes: 0, availableBytes: 0 },
        devices: [{ ...gpu, availableBytes: 2 ** 30 + 100 + 80000 }],
      };
      const planner = scenario(inspection, large, memory, true, 1000000);
      const plan = await planner({
        automaticContext: true,
        kvPlacement: 'auto_ssd',
        reservePercent: 0,
      });
      assert.equal(plan.usable, true);
      assert.ok(plan.contextSize! > 260000);
      assert.equal(plan.ramBudgetBytes, 0);
      assert.equal(plan.ssdCapacityBytes, plan.ramRequiredBytes);
    });

    await t.test(
      'safe CUDA budgets all contexts without duplicating weights or streamed tables',
      async () => {
        const planner = scenario(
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
        const plan = await planner({ kvAllocation: 'safe', maxConcurrentRequests: 4 });
        assert.equal(plan.contextSize, 1000);
        assert.equal(plan.kvBytes, 4000);
        assert.equal(plan.gpuBudgetBytes, 4000);
        assert.equal(plan.weightsBytes, 120);
        assert.equal(plan.residentBytes, 2 ** 30 + 100 + 4000);
        assert.equal((await planner({ ...plan.settings, contextSize: 1000 })).gpuBudgetBytes, 4000);
        assert.equal(
          (await planner({ kvAllocation: 'streaming', maxConcurrentRequests: 4 })).kvBytes,
          1000,
        );
      },
    );

    await t.test(
      'automatic context only selects TurboQuant for GQA, leaving QSA precision to the QSA cache',
      async () => {
        const component = {
          ...rawKv,
          group: 'GQA',
          layers: 1,
          kv_heads: 2,
          head_dimension: 256,
          bytes_per_row: 2048,
        };
        const gqa = scenario(inspection, { ...profile, components: [component] }, hardware, true);
        assert.equal((await gqa({ automaticContext: true })).settings.kvQuantizationBits, 8);
        const qsa = scenario(
          qsaInspection,
          {
            ...profile,
            components: [{ ...component, group: 'QSA' }],
          },
          hardware,
          true,
        );
        const automatic = await qsa({ automaticContext: true });
        assert.equal(automatic.precision, 8);
        assert.equal(automatic.cacheMode, 'affine8');
        assert.equal(automatic.settings.qsaMode, undefined);
        assert.equal(automatic.settings.kvQuantizationBits, undefined);
        const raw = await qsa({ automaticContext: true, qsaMode: 'legacy' });
        assert.equal(raw.precision, 16);
        assert.equal(raw.settings.qsaMode, 'legacy');
        assert.equal(raw.settings.kvQuantizationBits, undefined);
        assert.equal(raw.kvBytes, profile.max_context * component.bytes_per_row);
        const encoded = await qsa({ automaticContext: true, qsaMode: 'affine8' });
        assert.equal(encoded.cacheMode, 'affine8');
        assert.equal(encoded.precision, 8);
        assert.equal(encoded.settings.kvQuantizationBits, undefined);
        assert.equal(automatic.kvBytes, encoded.kvBytes);
        assert.equal((await qsa({ kvPlacement: 'ram' })).cacheMode, 'affine8');
        assert.equal((await qsa({ qsaMode: 'fp16' })).precision, 16);
        assert.equal((await qsa({ qsaMode: 'auto' })).cacheMode, 'auto');
        const moe = scenario(
          {
            ...qsaInspection,
            config: { ...qsaInspection.config, model_type: 'qwen4_moe_text' },
          },
          profile,
          hardware,
          true,
        );
        assert.equal((await moe({ automaticContext: true, kvAllocation: 'safe' })).precision, 8);
        const noLayout = scenario(
          { ...qsaInspection, qsa_cache_layout: undefined },
          profile,
          hardware,
          true,
        );
        assert.equal((await noLayout({ automaticContext: true })).settings.qsaMode, undefined);
      },
    );

    await t.test(
      'packed latent KV keeps device state out of host spill and aligns partial GPU blocks',
      async () => {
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
        const planner = scenario(
          { ...inspection, config, sparse_attention: true },
          undefined,
          hardware,
          true,
        );
        const context = 257;
        const index = Math.ceil(context / 4) * (64 + 2) * 2;
        const fixed = context * 112 * 2 + 4 * 64 * 8;
        const stream = (bits: number) => (128 * bits) / 8 + (32 * bits) / 8 + 8;
        const input = {
          automaticContext: true,
          maxContextSize: context,
          kvPlacement: 'ram' as const,
        };
        const plan = await planner(input);
        assert.equal(plan.usable, true);
        assert.equal(plan.precision, 8);
        assert.equal(plan.settings.kvQuantizationBits, 8);
        assert.equal(plan.settings.kvGpuBudgetBytes, index);
        assert.equal(plan.ramRequiredBytes, 2 * context * stream(8));
        assert.equal(plan.kvBytes, fixed + index + plan.ramRequiredBytes);
        assert.equal(plan.residentBytes, 2 ** 30 + 100 + fixed + index);
        const native = scenario(
          { ...inspection, config, sparse_attention: true },
          undefined,
          { ...hardware, cudaWorkspace: { managedKvBytes: 4 * 2 ** 30, stagingBytes: 2 ** 30 } },
          true,
          null,
          {},
        );
        assert.equal((await native(input)).residentBytes, 4 * 2 ** 30 + 100 + fixed + index);
        assert.equal(
          plan.components.reduce((sum, item) => sum + item.bytes, 0),
          plan.kvBytes,
        );
        const multi = await planner({ ...input, kvAllocation: 'safe', maxConcurrentRequests: 3 });
        assert.equal(multi.ramRequiredBytes, plan.ramRequiredBytes * 3);
        assert.equal(multi.kvBytes, plan.kvBytes * 3);
        const partial = await planner({
          ...input,
          kvPlacement: 'auto',
          kvQuantizationBits: 4,
          kvGpuBudgetBytes: index + 5 * stream(4),
        });
        assert.equal(partial.ramRequiredBytes, (2 * context - 4) * stream(4));
        await assert.rejects(async () => await planner({ ...input, kvQuantizationBits: 3.5 }), {
          code: 'kv_quantization_unavailable',
        });
        const larger = await planner({ ...input, maxContextSize: 4096, kvQuantizationBits: 6 });
        assert.equal(
          larger.components.find((item) => item.name === 'MLA sliding_window')?.bytes,
          512 * 112 * 2,
        );
        assert.equal(larger.ramRequiredBytes, 2 * 4096 * stream(6));
      },
    );

    await t.test(
      'MoE counts GPU experts once and streams only checkpoint-backed overflow',
      async () => {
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
        const plan = await scenario(model, profile, memory, true)(settings);
        assert.equal(plan.usable, true);
        assert.equal(plan.expertRamBytes, 24 * GiB);
        assert.equal(plan.residentBytes, 21 * GiB);

        const checkpoint = { ...model, paths: ['model.tq'] };
        const options = { ...settings, reservePercent: 0, prefixCacheRamBytes: 10 * GiB };
        const streamed = await scenario(checkpoint, profile, memory, true)(options);
        assert.equal(streamed.usable, true);
        assert.equal(streamed.expertRamBytes, 22 * GiB - profile.max_context);
        assert.equal(streamed.expertSsdBytes, 2 * GiB + profile.max_context);
        assert.equal(streamed.ssdRequiredBytes, 0);
        const capped = await scenario(checkpoint, profile, memory, true, null, {
          moeHostCacheBytes: BigInt(8 * GiB),
        })(options);
        assert.equal(capped.expertRamBytes, 8 * GiB);
        assert.equal(capped.expertSsdBytes, 16 * GiB);
        const resident = scenario(checkpoint, profile, memory, true, null, {
          ssdStreaming: false,
        });
        assert.equal((await resident(options)).usable, false);
        assert.equal((await resident(settings)).usable, true);
      },
    );

    await t.test(
      'discrete MoE plans reserve offloaded experts before fitting KV and prefix cache into RAM',
      async () => {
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
        const planner = scenario(model, cache, memory, true);
        const settings = { kvPlacement: 'ram' as const, reservePercent: 0 };
        const plan = await planner(settings);
        assert.equal(plan.weightsBytes, 52 * GiB);
        assert.equal(plan.expertRamBytes, 48 * GiB);
        assert.equal(plan.ramRequiredBytes, 32 * GiB);
        assert.equal(plan.usable, false);
        assert.equal(plan.maxContext, 0);

        const withHost = (availableBytes: number | null) =>
          scenario(
            model,
            cache,
            {
              ...memory,
              host: { totalBytes: 50 * GiB, availableBytes },
            },
            true,
          );
        const automatic = await withHost(50 * GiB)({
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
        assert.equal((await planner(gpuKv)).usable, true);
        assert.equal((await planner({ ...gpuKv, prefixCacheRamBytes: 1 })).usable, false);
        assert.equal((await withHost(47 * GiB)(gpuKv)).reason, 'memory_limit');
        assert.equal((await withHost(null)(gpuKv)).reason, 'host_memory_unavailable');

        const shared = scenario(
          model,
          cache,
          {
            ...memory,
            memoryArchitecture: 'unified',
            host: { totalBytes: 56 * GiB, availableBytes: 56 * GiB },
          },
          true,
        );
        assert.equal((await shared({ ...settings, automaticContext: true })).contextSize, 6144);
      },
    );

    await t.test(
      'explicit CUDA workspace reserves are respected without changing planner defaults',
      async () => {
        const small = { ...hardware, devices: [{ ...gpu, availableBytes: 512 * 1024 ** 2 }] };
        const plan = async (workspaceBytes?: bigint) =>
          await scenario(inspection, profile, small, true, null, { workspaceBytes })({
            contextSize: 128,
            kvPlacement: 'vram',
          });
        assert.equal((await plan()).reason, 'memory_limit');
        assert.equal((await plan(128n << 20n)).usable, true);
        assert.equal((await plan(2n << 30n)).reason, 'memory_limit');
      },
    );

    await t.test(
      'native workspace floors follow the KV allocator and explicit worker settings',
      async () => {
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
        const estimate = async (cache: CacheProfile, workspaceBytes?: bigint) =>
          await scenario(qsaInspection, cache, machine, true, null, { workspaceBytes })(legacy);
        const managed = await estimate(raw);
        const ordinary = await estimate(profile);
        assert.equal(managed.residentBytes! - ordinary.residentBytes!, 3.5 * GiB);
        assert.equal((await estimate(raw, 512n << 20n)).residentBytes, ordinary.residentBytes);
        const encoded = await scenario(
          qsaInspection,
          raw,
          machine,
          true,
          null,
          {},
        )({
          contextSize: 128,
        });
        assert.equal(
          encoded.residentBytes,
          encoded.weightsBytes! + encoded.gpuBudgetBytes! + GiB / 2,
        );
        const bad = { ...machine, cudaWorkspace: { ...machine.cudaWorkspace, managedKvBytes: -1 } };
        await assert.rejects(async () => await scenario(qsaInspection, raw, bad, true)(legacy), {
          code: 'kv_memory_unsupported',
        });
      },
    );

    const request = planRequest({
      modelPath: '',
      companionPaths: [],
      settings: { contextSize: 32, reservePercent: 0, kvPlacement: 'vram' },
      hardware: { ...hardware, backend: 'cuda', devices: [gpu, { ...gpu, id: '1' }] },
      diskAvailableBytes: null,
    });
    const primary = inspectionFixture(inspection, profile);
    assert.ok(request.loadSpec);
    const loadSpec = {
      ...request.loadSpec,
      batching: { ...request.loadSpec.batching, workspaceBytes: 0n },
    };
    const snapshot = request.hardware;
    assert.ok(snapshot);

    await t.test('device splits honor in-flight reservations on every rank', async () => {
      const placement = {
        devices: [{ index: 0 }, { index: 1 }],
        cpuOffloadLayers: [],
        splitRatios: [1, 3],
      };
      const plan = (available: bigint) =>
        rpc.planModel({
          model: primary,
          loadSpec: { ...loadSpec, placement },
          hardware: {
            ...snapshot,
            devices: snapshot.devices.map((d, index) => ({
              ...d,
              freeVramBytes: index ? available + 10n : 60n,
              reservedByHostBytes: index ? 10n : 0n,
            })),
          },
        });
      const fit = await plan(75n);
      assert.equal(fit.feasible, true);
      assert.deepEqual(
        fit.perDevice.map((d) => d.weightBytes),
        [25n, 75n],
      );
      assert.deepEqual(
        fit.perDevice.map((d) => d.availableBytes),
        [60n, 75n],
      );
      for (const d of fit.perDevice)
        assert.equal(
          d.totalRequiredBytes,
          d.weightBytes + d.kvBytes + d.qsaBytes + d.workspaceBytes + d.overheadBytes,
        );
      assert.equal(
        fit.perDevice.reduce((sum, d) => sum + d.totalRequiredBytes, 0n),
        132n,
      );
      assert.deepEqual((await plan(74n)).blockingReasons, ['memory_limit']);
      await assert.rejects(
        rpc.planModel({
          ...request,
          model: primary,
          loadSpec: {
            ...loadSpec,
            placement: { ...placement, devices: [{ index: 0 }, { index: 0 }] },
          },
        }),
        { status: 400 },
      );
    });

    await t.test(
      'unified memory is counted once and reservations reduce free capacity',
      async () => {
        const shared = {
          ...snapshot,
          memoryArchitecture: 'unified',
          availableRamBytes: 142n,
          devices: snapshot.devices.slice(0, 1).map((d) => ({ ...d, unifiedMemory: true })),
        };
        const fit = await rpc.planModel({
          loadSpec,
          model: primary,
          hardware: shared,
          reservedRamBytes: 10n,
        });
        assert.equal(fit.feasible, true);
        assert.equal(fit.residentBytes, 132n);
        assert.equal(fit.availableBytes, 132n);
        assert.equal(fit.requiredRamBytes, 132n);
        const blocked = await rpc.planModel({
          loadSpec,
          model: primary,
          hardware: {
            ...shared,
            devices: shared.devices.map((d) => ({ ...d, reservedByHostBytes: 1n })),
          },
          reservedRamBytes: 10n,
        });
        assert.deepEqual(blocked.blockingReasons, ['memory_limit']);
      },
    );

    await t.test('draft and paired loads share the main admission decision', async () => {
      const spec = { ...loadSpec, pairedDecision: { context: { maxTokens: 8 } } };
      const response = await rpc.planModel({
        ...request,
        loadSpec: spec,
        model: primary,
        draft: primary,
        paired: primary,
      });
      assert.equal(response.feasible, true);
      assert.equal(response.projectedSpec?.effective?.pairedDecision?.context?.maxTokens, 8);
      assert.equal(response.perDevice[0]?.weightBytes, 300n);
      assert.equal(response.perDevice[0]?.kvBytes, 72n);
      assert.equal(response.residentBytes, 372n);
      const blocked = await rpc.planModel({
        ...request,
        loadSpec: { ...spec, batching: { ...spec.batching, residentBudgetBytes: 371n } },
        model: primary,
        draft: primary,
        paired: primary,
      });
      assert.deepEqual(blocked.blockingReasons, ['memory_limit']);
    });

    await t.test('YaRN expands only supported models and records effective limits', async () => {
      const context = { automatic: true, enableYarn: true, maxContextSize: 100000 };
      const spec = { ...loadSpec, context };
      const model = inspectionFixture(
        {
          ...inspection,
          config: { ...inspection.config, model_type: 'qwen3_5' },
        },
        profile,
      );
      const fit = await rpc.planModel({ ...request, model, loadSpec: spec });
      assert.equal(fit.feasible, true);
      assert.equal(fit.yarn?.native, 65536);
      assert.equal(fit.yarn?.maximum, 262144);
      assert.equal(fit.contextSize, 100000);
      assert.equal(fit.projectedSpec?.effective?.context?.maxTokens, 100000);
      assert.ok(
        fit.projectedSpec?.adjustments.some(
          (a) => a.fieldPath === 'context.max_tokens' && a.reason,
        ),
      );
      const pairedSpec = { ...loadSpec, pairedDecision: { context } };
      const paired = await rpc.planModel({
        ...request,
        paired: model,
        model: primary,
        loadSpec: pairedSpec,
      });
      assert.equal(paired.feasible, true);
      assert.equal(paired.projectedSpec?.effective?.pairedDecision?.context?.maxTokens, 100000);
      const invalidPair = await rpc.planModel({
        ...request,
        paired: primary,
        model,
        loadSpec: pairedSpec,
      });
      assert.deepEqual(invalidPair.blockingReasons, ['yarn_unsupported']);
      const unsupported = await rpc.planModel({ ...request, model: primary, loadSpec: spec });
      assert.equal(unsupported.feasible, false);
      assert.deepEqual(unsupported.blockingReasons, ['yarn_unsupported']);
    });

    await t.test('encoded QSA and checkpoint rows match the recorded Python oracle', async () => {
      type Case = {
        operation: string;
        context: number;
        mode?: LoadOptions['qsaMode'];
        settings?: LoadOptions;
        profile?: CacheProfile;
        inspection?: Metadata;
      };
      type Expected = {
        gpuBudgetBytes: number;
        ramRequiredBytes: number;
        ssdCapacityBytes: number;
        ramWorkingSetBytes: number;
        cacheMode: string;
        fraction: number;
        indexerBytes: number;
        rawBytes: number;
      };
      const fixture = new URL(
        '../../../server/tests/models-kv-budget.fixtures.json',
        import.meta.url,
      );
      const cases = JSON.parse(await readFile(fixture, 'utf8')) as Array<{
        case: Case;
        result: { value?: Expected };
      }>;
      let checked = 0;
      for (const { case: item, result } of cases) {
        if (!result.value || !['checkpoint', 'qsa'].includes(item.operation) || item.context <= 0)
          continue;
        const expected = result.value;
        const settings = {
          ...item.settings,
          contextSize: item.context,
          qsaMode: item.mode ?? ('legacy' as const),
        };
        const metadata = {
          ...inspection,
          ...item.inspection,
          tensors: { ...inspection.tensors, ...item.inspection?.tensors },
        };
        const input = {
          modelPath: '',
          companionPaths: [],
          settings,
          hardware: { ...hardware, backend: 'cuda' as const },
          diskAvailableBytes: 2 ** 45,
          reservations: {},
        };
        const request = planRequest(input);
        const response = await rpc.planModel({
          ...request,
          model: inspectionFixture(metadata, item.profile ?? profile),
        });
        const tier = response.tier;
        const label = JSON.stringify(item);
        assert.ok(tier, label);
        assert.equal(tier.indexerBytes, BigInt(expected.indexerBytes), label);
        assert.equal(tier.rawBytes, BigInt(expected.rawBytes), label);
        assert.equal(tier.gpuBudgetBytes, BigInt(expected.gpuBudgetBytes), label);
        assert.equal(tier.ramRequiredBytes, BigInt(expected.ramRequiredBytes), label);
        assert.ok(Math.abs(tier.fraction - expected.fraction) <= 4 * Number.EPSILON, label);
        if (item.operation === 'qsa') {
          assert.equal(tier.ssdCapacityBytes, BigInt(expected.ssdCapacityBytes), label);
          assert.equal(tier.ramWorkingSetBytes, BigInt(expected.ramWorkingSetBytes), label);
        }
        checked++;
      }
      assert.equal(checked, 250);
    });
  },
);
