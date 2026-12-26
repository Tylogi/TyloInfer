import { ServerError } from '../errors.ts';
import type { LoadOptions } from './types.ts';

// A form can remove saved manual fields. JSON omits undefined, so load must
// also discard those fields before merging the request with its saved row.
export function withoutManualKv(saved: LoadOptions): LoadOptions {
  const rest = { ...saved };
  for (const field of [
    'kvPlacement',
    'kvRamPreallocated',
    'kvVramPreallocated',
    'reservePercent',
    'kvAllocation',
    'qsaMode',
    'kvQuantizationBits',
  ] as const)
    delete rest[field];
  return rest;
}

export function validateLoadOptions(options: LoadOptions, modelId?: string): void {
  const allowed = new Set([
    'contextSize',
    'maxConcurrentRequests',
    'prefillChunkSize',
    'yarn',
    'deviceIds',
    'moeGpuCacheGb',
    'kvQuantizationBits',
    'kvPlacement',
    'kvGpuBudgetBytes',
    'kvRamBudgetBytes',
    'prefixCache',
    'prefixCacheRamBytes',
    'prefixCacheDiskBytes',
    'qsaKvBudgetBytes',
    'qsaKvRamBudgetBytes',
    'draftModelId',
    'mtpModelId',
    'draftEnabled',
    'loadNativeMtp',
    'deterministic',
    'jevModelId',
    'jevPriority',
    'pinned',
    'idleTimeoutSeconds',
    'residentMemoryBytes',
    'kvAllocation',
    'kvRamPreallocated',
    'qsaMode',
    'automaticContext',
    'resetKv',
    'maxContextSize',
    'reservePercent',
    'kvVramPreallocated',
    'companionPaths',
    'streamLayerWeights',
  ]);
  for (const [key, value] of Object.entries(options)) {
    if (!allowed.has(key))
      throw new ServerError(400, 'unknown_model_setting', `Unknown model setting: ${key}`);
    if (value === undefined) continue;
    if (
      ['contextSize', 'prefillChunkSize', 'maxContextSize', 'residentMemoryBytes'].includes(key) &&
      (!Number.isSafeInteger(value) || (value as number) < 1)
    )
      throw new ServerError(400, 'invalid_model_setting', `${key} must be a positive integer`);
    if (key === 'prefillChunkSize' && (value as number) > 8192)
      throw new ServerError(400, 'invalid_model_setting', 'Prefill chunk size must be 1-8192');
    if (
      key === 'reservePercent' &&
      (!Number.isSafeInteger(value) || (value as number) < 0 || (value as number) > 90)
    )
      throw new ServerError(400, 'invalid_model_setting', 'Memory reserve must be 0–90 percent');
    if (key.endsWith('Bytes') || key === 'idleTimeoutSeconds') {
      if (!Number.isSafeInteger(value) || (value as number) < 0)
        throw new ServerError(
          400,
          'invalid_model_setting',
          `${key} must be a non-negative integer`,
        );
    }
    if (
      [
        'yarn',
        'prefixCache',
        'pinned',
        'kvRamPreallocated',
        'kvVramPreallocated',
        'automaticContext',
        'resetKv',
        'draftEnabled',
        'loadNativeMtp',
        'deterministic',
        'streamLayerWeights',
      ].includes(key) &&
      typeof value !== 'boolean'
    )
      throw new ServerError(400, 'invalid_model_setting', `${key} must be boolean`);
    if (
      key === 'moeGpuCacheGb' &&
      (typeof value !== 'number' || !Number.isFinite(value) || value < 0)
    )
      throw new ServerError(400, 'invalid_model_setting', 'moeGpuCacheGb must be non-negative');
    if (key === 'kvQuantizationBits' && ![0, 2, 2.5, 3, 3.5, 4, 6, 8].includes(value as number))
      throw new ServerError(400, 'invalid_model_setting', 'Unsupported KV quantization precision');
    if (
      key === 'maxConcurrentRequests' &&
      (!Number.isSafeInteger(value) || (value as number) < 1 || (value as number) > 32)
    )
      throw new ServerError(400, 'invalid_model_setting', 'Concurrent request limit must be 1–32');
    if (
      key === 'kvAllocation' &&
      !['dynamic', 'preallocated', 'safe', 'streaming'].includes(value as string)
    )
      throw new ServerError(400, 'invalid_model_setting', 'Invalid KV allocation');
    if (
      key === 'qsaMode' &&
      !['auto', 'legacy', 'fp16', 'affine8', 'tq4'].includes(value as string)
    )
      throw new ServerError(400, 'invalid_model_setting', 'Invalid QSA mode');
    if (key === 'kvPlacement' && !['auto', 'vram', 'ram', 'auto_ssd'].includes(value as string))
      throw new ServerError(400, 'invalid_model_setting', 'Invalid KV placement');
    if (
      key === 'deviceIds' &&
      (!Array.isArray(value) ||
        new Set(value).size !== value.length ||
        !value.every((id) => typeof id === 'string' && /^[A-Za-z0-9_-]+$/.test(id)))
    )
      throw new ServerError(
        400,
        'invalid_model_setting',
        'deviceIds must contain distinct device identifiers',
      );
    if (key === 'jevModelId' && (typeof value !== 'string' || !value || value === modelId))
      throw new ServerError(400, 'invalid_model_setting', 'Jev requires another local model');
    if (key === 'jevPriority' && ((value !== 'primary' && value !== 'jev') || !options.jevModelId))
      throw new ServerError(
        400,
        'invalid_model_setting',
        'Jev priority requires a paired model and primary or jev',
      );
    if (
      ['draftModelId', 'mtpModelId'].includes(key) &&
      value !== null &&
      (typeof value !== 'string' || !value || value === modelId)
    )
      throw new ServerError(
        400,
        'invalid_model_setting',
        `${key} requires another registered model`,
      );
    if (
      key === 'companionPaths' &&
      (!Array.isArray(value) ||
        value.length > 64 ||
        !value.every(
          (path) =>
            typeof path === 'string' &&
            path.length <= 4096 &&
            !/[\p{ASCII}&&\p{Cc}]/v.test(path) &&
            /^(?:\/(?!\/)|[A-Za-z]:[\\/])/.test(path),
        ))
    )
      throw new ServerError(
        400,
        'invalid_model_setting',
        'Companions must be at most 64 absolute server paths',
      );
  }
  if (options.mtpModelId && options.draftModelId)
    throw new ServerError(
      400,
      'conflicting_drafts',
      'Select either native MTP or an external draft model',
    );
  if (options.mtpModelId && options.loadNativeMtp === false)
    throw new ServerError(
      400,
      'conflicting_drafts',
      'A native MTP head requires native MTP loading',
    );
}
