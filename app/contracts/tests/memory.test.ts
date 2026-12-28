import { describe, expect, it } from 'vitest';
import {
  availableLoadMemory,
  contextCacheEstimate,
  estimateLoadMemory,
  memoryPressureRows,
  quantizedCacheProfile,
  streamingCacheEstimate,
} from '../rules/memory.ts';
import type { MemoryCacheProfile } from '../rules/memory.ts';

const profile: MemoryCacheProfile = {
  max_context: 4096,
  fixed_bytes: 100,
  fixed_components: [{ group: 'QSA', name: 'indexer_state', bytes: 100 }],
  components: [
    {
      group: 'QSA',
      name: 'raw_kv',
      bytes_per_row: 32,
      int8_bytes_per_row: 20,
      tokens_per_row: 1,
      allocation: 'exact',
      minimum_rows: 0,
      row_rounding: 'ceil',
      active_after: 0,
      head_dimension: 64,
      kv_heads: 2,
      layers: 1,
      max_read_rows_per_token: 4,
    },
  ],
};

describe('memory rules', () => {
  it('estimates context cache and quantized cache from one profile', () => {
    expect(contextCacheEstimate(profile, 10)).toEqual({ total: 420, raw: 320, indexer: 100 });
    const quantized = quantizedCacheProfile(profile, {
      enabled: true,
      bits: 8,
      algorithm: 'turboquant',
    });
    expect(quantized?.components[0]?.bytes_per_row).toBe(20);
  });

  it('reports only the cache that spills beyond a QSA RAM budget', () => {
    expect(streamingCacheEstimate(profile, 10, 200)).toEqual({
      indexerLimit: 100,
      rawFloor: 50,
      requiredIndexer: 100,
      indexerReadPerToken: 0,
      rawReadPerToken: 128,
    });
  });

  it('keeps unified and discrete available memory separate', () => {
    expect(
      availableLoadMemory({
        memory_architecture: 'unified',
        host_memory_available_bytes: 48,
        gpu_devices: [{ id: '0', memory_available_bytes: 12 }],
      }),
    ).toBe(48);
    expect(
      availableLoadMemory(
        {
          memory_architecture: 'discrete',
          host_memory_available_bytes: 40,
          gpu_devices: [
            { id: '0', memory_available_bytes: 3 },
            { id: '1', memory_available_bytes: 5 },
          ],
        },
        ['1'],
      ),
    ).toBe(45);
  });

  it('estimates weights and KV together without inventing missing values', () => {
    expect(
      estimateLoadMemory(
        { estimated_resident_weight_bytes: 100, context_capacity: 128 },
        { ...profile, max_context: 128 },
        {
          context_size: 64,
          automatic: false,
          kv_quantization: { enabled: false, bits: 8, algorithm: 'turboquant' },
        },
      ),
    ).toEqual({ total: 2248, weights: 100, caches: 2148, context: 64 });
    expect(
      estimateLoadMemory(
        { estimated_resident_weight_bytes: null, context_capacity: 128 },
        profile,
        {
          context_size: 64,
          automatic: false,
          kv_quantization: { enabled: false, bits: 8, algorithm: 'turboquant' },
        },
      ),
    ).toBeNull();
  });

  it('keeps MoE pressure split or combined by the selected policy', () => {
    const system = {
      memory_pools: [
        { kind: 'vram', capacity_bytes: 24 },
        { kind: 'ram', capacity_bytes: 64 },
      ],
    };
    expect(
      memoryPressureRows({
        weights: 83,
        roles: { dense: 2, experts: 80, embedding: 1 },
        system,
        cacheBytes: 4,
      }),
    ).toEqual([
      { kind: 'vram', required: 6, available: 24 },
      { kind: 'ram', required: 81, available: 64 },
    ]);
    expect(
      memoryPressureRows({
        weights: 83,
        roles: { dense: 2, experts: 80, embedding: 1 },
        system,
        cacheBytes: 4,
        combineMoe: true,
      }),
    ).toEqual([{ kind: 'combined', required: 87, available: 88 }]);
  });
});
