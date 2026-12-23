export const object = (value: any): value is Record<string, any> => value !== null && typeof value === 'object' && !Array.isArray(value);
export const fields = (value: any, allowed: string[], required: string[] = []) => object(value) && required.every(key => Object.hasOwn(value, key)) && Object.keys(value).every(key => allowed.includes(key));
export const text = (value: any, maximum = 4096): value is string => typeof value === 'string' && value.length > 0 && value.length <= maximum && !/[\x00-\x1f\x7f]/.test(value);
export const id = (value: any): value is string => text(value, 255) && !/[\\/]/.test(value) && value !== '.' && value !== '..';
export const integer = (value: any, min = 0, max = Number.MAX_SAFE_INTEGER) => Number.isSafeInteger(value) && value >= min && value <= max;
export const model = (value: any) => object(value) && id(value.id) && text(value.name) && ['local', 'remote'].includes(value.source) && ['unloaded', 'loading', 'loaded', 'unloading', 'failed', 'deleted'].includes(value.state) && integer(value.bytes) && integer(value.activeRequests) && object(value.settings);
export const validPayload = (value: any): boolean => {
  try { const encoded = JSON.stringify(value, (_key, item) => { if (typeof item === 'number' && !Number.isFinite(item) || ['function', 'symbol', 'bigint'].includes(typeof item)) throw new Error(); return item; }); return Buffer.byteLength(encoded) <= 65536; } catch { return false; }
};
const numericOptions = ['maxConcurrentRequests', 'contextSize', 'prefillChunkSize', 'kvQuantizationBits', 'kvGpuBudgetBytes', 'kvRamBudgetBytes', 'prefixCacheRamBytes', 'prefixCacheDiskBytes', 'qsaKvBudgetBytes', 'qsaKvRamBudgetBytes', 'idleTimeoutSeconds', 'residentMemoryBytes', 'maxContextSize', 'reservePercent'];
export function loadOptions(value: any): boolean {
  return fields(value, [...numericOptions, 'moeGpuCacheGb', 'yarn', 'prefixCache', 'pinned', 'deviceIds', 'kvPlacement', 'draftModelId', 'mtpModelId', 'draftEnabled', 'loadNativeMtp', 'deterministic', 'streamLayerWeights', 'jevModelId', 'jevPriority', 'kvAllocation', 'kvRamPreallocated', 'qsaMode', 'automaticContext', 'kvVramPreallocated', 'companionPaths']) && Object.entries(value).every(([key, entry]) => {
    if (entry === undefined) return true;
    if (key === 'kvQuantizationBits') return [0, 2, 2.5, 3, 3.5, 4, 6, 8].includes(Number(entry)) && typeof entry === 'number';
    if (key === 'maxConcurrentRequests') return integer(entry, 1, 32);
    if (numericOptions.includes(key)) return integer(entry);
    if (key === 'moeGpuCacheGb') return typeof entry === 'number' && Number.isFinite(entry) && entry >= 0;
    if (['yarn', 'prefixCache', 'pinned', 'kvRamPreallocated', 'automaticContext', 'kvVramPreallocated', 'draftEnabled', 'loadNativeMtp', 'deterministic', 'streamLayerWeights'].includes(key)) return typeof entry === 'boolean';
    if (key === 'deviceIds') return Array.isArray(entry) && entry.length <= 64 && entry.every(value => text(value, 128));
    if (key === 'companionPaths') return Array.isArray(entry) && entry.length <= 16 && entry.every(value => text(value, 4096) && /^(?:\/(?!\/)|[A-Za-z]:[\\/])/.test(value));
    if (key === 'jevPriority') return entry === 'primary' || entry === 'jev';
    if (key === 'draftModelId' || key === 'mtpModelId') return entry === null || id(entry);
    if (key === 'jevModelId') return id(entry);
    if (key === 'kvAllocation') return typeof entry === 'string' && ['dynamic', 'preallocated', 'safe', 'streaming'].includes(entry);
    if (key === 'qsaMode') return ['auto', 'legacy', 'fp16', 'affine8', 'tq4'].includes(String(entry));
    return ['auto', 'vram', 'ram', 'auto_ssd'].includes(String(entry));
  });
}
