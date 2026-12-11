import test from 'node:test';
import assert from 'node:assert/strict';
import { defaultLoadOptions, nativeLoadRequest, normalizeLoadOptions, loadModelDrafts, saveModelDrafts } from '../src/model-load-options.js';

test('leaves automatic context and KV selection to the native runtime', () => {
  assert.deepEqual(nativeLoadRequest({ id: 'a'.repeat(32) }, defaultLoadOptions()), {
    model: 'a'.repeat(32), pin: false,
  });
});
test('KV allocation and the concurrency limit do not require manual context settings', () => {
  const options = normalizeLoadOptions({ context: { automatic: true, kv_allocation: 'safe', continuous_batching: 4 } });
  assert.deepEqual(nativeLoadRequest({ id: 'a'.repeat(32) }, options), {
    model: 'a'.repeat(32), pin: false, kv_allocation: 'safe', continuous_batching: 4,
  });
  assert.equal(normalizeLoadOptions({ context: { continuous_batching: 33 } }).context.continuous_batching, undefined);
  assert.equal(normalizeLoadOptions({ context: { kv_allocation: 'unknown' } }).context.kv_allocation, undefined);
});
test('passes explicit context, KV, device and residency fields', () => {
  const options = defaultLoadOptions();
  options.context.context_size = 65536;
  options.context.automatic = false;
  options.context.kv_quantization = { enabled: true, bits: 4, algorithm: 'turboquant' };
  options.context.vram_preallocated = false;
  options.devices = ['0']; options.ttl = 900;
  const request = nativeLoadRequest({ id: 'a'.repeat(32) }, options);
  assert.equal(request.context_size, 65536);
  assert.deepEqual(request.context_management, { automatic: false, ssd_kv: false, ram_preallocated: true,
    vram_preallocated: false, kv_quantization: { enabled: true, bits: 4, algorithm: 'turboquant' }, qsa_mode: undefined });
  assert.deepEqual(request.device_ids, ['0']);
  assert.equal(request.idle_ttl_seconds, 900);
  assert.ok(!('jev_weights' in request));
  options.pin = true;
  assert.ok(!('idle_ttl_seconds' in nativeLoadRequest({ id: 'a'.repeat(32) }, options)));
});
test('keeps browser drafts per artifact and discards malformed saved values', () => {
  const map = new Map();
  const storage = () => ({ getItem: key => map.get(key), setItem: (key, value) => map.set(key, value) });
  const options = defaultLoadOptions(); options.context.context_size = 8192;
  saveModelDrafts(storage, { ['a'.repeat(32)]: options });
  assert.equal(loadModelDrafts(storage)['a'.repeat(32)].context.context_size, 8192);
  assert.equal(loadModelDrafts(storage)['b'.repeat(32)], undefined);
  assert.deepEqual(normalizeLoadOptions({ pin: 'false', context: { context_size: -1, kv_quantization: { enabled: true, bits: 99 } } }), defaultLoadOptions());
  assert.deepEqual(loadModelDrafts(() => { throw new Error('blocked'); }), {});
});

test('does not revive removed capacity presets from saved settings', () => {
  const value = normalizeLoadOptions({ context: { reserve_percent: 5, precision: 2, vram_preallocated: true } });
  assert.deepEqual(value, defaultLoadOptions());
  assert.equal(nativeLoadRequest({ id: 'a'.repeat(32) }, value).context_management, undefined);
});
