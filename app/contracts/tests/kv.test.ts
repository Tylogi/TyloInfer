import { describe, expect, it } from 'vitest';
import {
  KvBudget,
  KvRuleError,
  fixedKvBytes,
  nativeKvPrecisions,
  rawKvRowBytes,
  usesQsa,
  validateKvSettings,
} from '../rules/kv.ts';

describe('KV rules', () => {
  it('keeps backend-independent precision and architecture decisions deterministic', () => {
    expect(nativeKvPrecisions('hy_v4_flash')).toEqual([8, 6, 4, 3, 2]);
    expect(nativeKvPrecisions('inkling2_loop', false, 'metal')).toEqual([]);
    expect(nativeKvPrecisions('inkling2_loop', false, 'cuda')).toEqual([8]);
    expect(nativeKvPrecisions('lfm3', true, 'cuda')).toEqual([]);
    expect(usesQsa('qwen4_exp_32b')).toBe(true);
    expect(usesQsa('llama')).toBe(false);
  });

  it('validates placement and precision without a server dependency', () => {
    expect(validateKvSettings('llama', { kvQuantizationBits: 4 }, 'cuda')).toBe(false);
    expect(() => validateKvSettings('inkling2_loop', { kvQuantizationBits: 4 }, 'cuda')).toThrow(
      KvRuleError,
    );
    expect(() =>
      validateKvSettings('hy_v4_flash', { kvAllocation: 'dynamic', kvPlacement: 'ram' }, 'cuda'),
    ).toThrow(KvRuleError);
  });

  it.each(['cuda', 'metal', 'hip'] as const)(
    'requires preallocation for RAM-backed KV on %s',
    (backend) => {
      const settings = { kvAllocation: 'dynamic', kvPlacement: 'ram' } as const;
      const error: unknown = expect.objectContaining({ code: 'kv_dynamic_unavailable' });
      expect(() => validateKvSettings('llama', settings, backend)).toThrow(error);
      expect(() => new KvBudget({}, null).checkpoint(1024, settings)).toThrow(error);
      expect(() =>
        validateKvSettings('llama', { ...settings, kvPlacement: 'vram' }, backend),
      ).not.toThrow();
      expect(() =>
        validateKvSettings('llama', { ...settings, kvAllocation: 'preallocated' }, backend),
      ).not.toThrow();
    },
  );

  it('prices fixed and packed rows using the native layout', () => {
    expect(fixedKvBytes({ bytes: 100, int8_bytes: 64, group: 'GQA', name: 'window' }, 8)).toBe(64);
    expect(
      rawKvRowBytes(
        {
          name: 'raw_kv',
          bytes_per_row: 512,
          int8_bytes_per_row: 320,
          head_dimension: 64,
          kv_heads: 2,
          layers: 1,
        },
        8,
      ),
    ).toBe(320);
  });

  it('keeps the resident fraction and tier accounting pure', () => {
    const budget = new KvBudget({}, null);
    expect(budget.tier(131072, 8192, 100000).fraction).toBeCloseTo(0.6);
    expect(budget.tier(1, 8192, 100000, 8192)).toMatchObject({
      indexerBytes: 8192,
      rawBytes: 100000,
      gpuBudgetBytes: 8192,
      ramRequiredBytes: 100000,
    });
    expect(() => budget.tier(1, 100, 100, 99)).toThrow(KvRuleError);
  });
});

it.each(['metal', 'hip'] as const)(
  'restricts CUDA-only modes for %s while allowing packed KV',
  (backend) => {
    expect(() => validateKvSettings('llama', { kvQuantizationBits: 3.5 }, backend)).not.toThrow();
    for (const options of [
      { kvAllocation: 'streaming' },
      { kvPlacement: 'auto_ssd' },
      { qsaMode: 'affine8' },
    ] as const)
      expect(() => validateKvSettings('qwen4', options, backend)).toThrow(KvRuleError);
    expect(() =>
      validateKvSettings('qwen4', { qsaMode: 'affine8', kvPlacement: 'auto_ssd' }, 'cuda'),
    ).not.toThrow();
  },
);
