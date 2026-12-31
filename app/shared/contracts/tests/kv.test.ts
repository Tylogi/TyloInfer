import { expect, it } from 'vitest';
import { nativeKvPrecisions, supportsQsa } from '../rules/kv.ts';

it('exposes backend capabilities for settings controls', () => {
  expect(supportsQsa('cuda')).toBe(true);
  expect(supportsQsa('metal')).toBe(false);
});

it('reports native precision choices for the UI', () => {
  expect(nativeKvPrecisions('llama', false, 'cuda')).toContain(4);
  expect(nativeKvPrecisions('inkling2_loop', false, 'metal')).toEqual([]);
});
