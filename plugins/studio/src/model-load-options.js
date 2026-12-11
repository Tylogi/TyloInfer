export const defaultLoadOptions = () => ({ context: { context_size: null, automatic: true, ssd_kv: false,
  ram_preallocated: true, vram_preallocated: true, jev_weights: 'stream',
  kv_quantization: { enabled: true, bits: 8, algorithm: 'turboquant' } }, pin: false, ttl: null, devices: [] });
export function normalizeLoadOptions(value) {
  const result = defaultLoadOptions();
  if (!value || typeof value !== 'object') return result;
  if (typeof value.pin === 'boolean') result.pin = value.pin;
  if (Number.isSafeInteger(value.ttl) && value.ttl > 0) result.ttl = value.ttl;
  if (Array.isArray(value.devices) && value.devices.every(id => typeof id === 'string')) result.devices = value.devices;
  const context = value.context;
  if (!context || typeof context !== 'object') return result;
  if (Number.isSafeInteger(context.context_size) && context.context_size >= 512 && context.context_size <= 2147483647) result.context.context_size = context.context_size;
  for (const field of ['automatic', 'ssd_kv', 'ram_preallocated', 'vram_preallocated'])
    if (typeof context[field] === 'boolean') result.context[field] = context[field];
  if (['stream', 'vram'].includes(context.jev_weights)) result.context.jev_weights = context.jev_weights;
  if (['safe', 'streaming'].includes(context.kv_allocation)) result.context.kv_allocation = context.kv_allocation;
  if (typeof context.kv_quantization?.enabled === 'boolean' && [2, 2.5, 3, 3.5, 4, 6, 8].includes(context.kv_quantization.bits))
    result.context.kv_quantization = { enabled: true, bits: context.kv_quantization.enabled ? context.kv_quantization.bits : 8, algorithm: 'turboquant' };
  if (['automatic', 'affine8', 'tq4', 'adaptive'].includes(context.qsa_mode)) result.context.qsa_mode = context.qsa_mode;
  if (typeof context.yarn_enabled === 'boolean') result.context.yarn_enabled = context.yarn_enabled;
  if (Number.isSafeInteger(context.continuous_batching) && context.continuous_batching >= 0 && context.continuous_batching <= 32)
    result.context.continuous_batching = Math.max(1, context.continuous_batching);
  if (!result.context.ssd_kv) result.context.ram_preallocated = true;
  return result;
}
export function loadModelDrafts(storage) {
  try {
    const values = JSON.parse(storage().getItem('tyloinfer.model-load-options.v1') || '{}');
    return Object.fromEntries(Object.entries(values).filter(([id]) => /^[a-f0-9]{32}$/.test(id)).map(([id, value]) => [id, normalizeLoadOptions(value)]));
  } catch { return {}; }
}
export function saveModelDrafts(storage, values) {
  try { storage().setItem('tyloinfer.model-load-options.v1', JSON.stringify(values)); } catch { /* Current-page load options remain available without browser storage. */ }
}
export function nativeLoadRequest(model, options) {
  const request = { model: model.id, pin: options.pin };
  const context = options.context;
  if (context.context_size != null) request.context_size = context.context_size;
  if (!context.automatic) request.context_management = { automatic: false, ssd_kv: context.ssd_kv,
    ram_preallocated: context.ram_preallocated, vram_preallocated: context.vram_preallocated,
    kv_quantization: context.kv_quantization, qsa_mode: context.qsa_mode };
  if (context.continuous_batching !== undefined) request.continuous_batching = context.continuous_batching;
  if (context.kv_allocation) request.kv_allocation = context.kv_allocation;
  if (context.yarn_enabled !== undefined) request.yarn_enabled = context.yarn_enabled;
  if (model.structured_decisions) request.jev_weights = context.jev_weights;
  if (options.devices.length) request.device_ids = options.devices;
  if (!options.pin && options.ttl != null) request.idle_ttl_seconds = options.ttl;
  return request;
}
