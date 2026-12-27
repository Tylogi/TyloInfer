import { expect, it } from 'vitest';
import {
  defaultContextSize,
  isLoadOptions,
  loadContextDefaults,
  MAX_CONCURRENT_REQUESTS,
  MAX_CONTEXT,
  MAX_PREFILL_CHUNK,
  MIN_MANUAL_CONTEXT,
  yarnLimits,
} from '../rules/load-context.ts';
import { nativeCacheOptions } from '../format/native.ts';
import { validateKvSettings } from '../rules/kv.ts';

it('bounds saved manual contexts separately from native load requests', () => {
  expect(defaultContextSize()).toBe(32768);
  expect(defaultContextSize(true)).toBe(262144);
  expect(loadContextDefaults({ context_size: MIN_MANUAL_CONTEXT - 1 }).context_size).toBeNull();
  expect(loadContextDefaults({ context_size: MIN_MANUAL_CONTEXT }).context_size).toBe(512);
  expect(
    loadContextDefaults({ kv_quantization: { enabled: true, bits: 5 } }).kv_quantization.bits,
  ).toBe(8);
  const settings = {
    contextSize: MAX_CONTEXT,
    prefillChunkSize: MAX_PREFILL_CHUNK,
    maxConcurrentRequests: MAX_CONCURRENT_REQUESTS,
  };
  expect(isLoadOptions(settings)).toBe(true);
  for (const [key, value] of Object.entries(settings)) {
    expect(isLoadOptions({ [key]: value + 1 })).toBe(false);
    expect(isLoadOptions({ [key]: 0 })).toBe(false);
  }
  expect(isLoadOptions({ kvQuantizationBits: 5 })).toBe(false);
  expect(isLoadOptions({ draftModelId: 'm' }, 'm')).toBe(false);
  expect(yarnLimits({ model_type: 'qwen4', max_position_embeddings: MAX_CONTEXT }).supported).toBe(
    false,
  );
});

it.each(['cuda', 'hip', 'metal'] as const)(
  'normalizes a saved CUDA preference for %s before validating',
  (backend) => {
    const saved = {
      kvQuantizationBits: 8,
      kvPlacement: 'auto_ssd',
      kvAllocation: 'streaming',
    } as const;
    const options = nativeCacheOptions(saved, true, 'qwen4', false, backend);
    expect(options.qsaMode).toBe(backend === 'cuda' ? 'affine8' : undefined);
    expect(options.kvPlacement).toBe(backend === 'cuda' ? 'auto_ssd' : 'auto');
    expect(() => validateKvSettings('qwen4', options, backend)).not.toThrow();
    expect(saved.kvPlacement).toBe('auto_ssd');
  },
);
