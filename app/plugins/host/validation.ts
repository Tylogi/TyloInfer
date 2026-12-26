import { validateLoadOptions } from '../../shared/inference/models/load-options.ts';

export const object = (value: any): value is Record<string, any> =>
  value !== null && typeof value === 'object' && !Array.isArray(value);
export const fields = (value: any, allowed: string[], required: string[] = []) =>
  object(value) &&
  required.every((key) => Object.hasOwn(value, key)) &&
  Object.keys(value).every((key) => allowed.includes(key));
export const text = (value: any, maximum = 4096): value is string =>
  typeof value === 'string' &&
  value.length > 0 &&
  value.length <= maximum &&
  !/[\p{ASCII}&&\p{Cc}]/v.test(value);
export const id = (value: any): value is string =>
  text(value, 255) && !/[\\/]/.test(value) && value !== '.' && value !== '..';
export const integer = (value: any, min = 0, max = Number.MAX_SAFE_INTEGER) =>
  Number.isSafeInteger(value) && value >= min && value <= max;
export const model = (value: any) =>
  object(value) &&
  id(value.id) &&
  text(value.name) &&
  ['local', 'remote'].includes(value.source) &&
  ['unloaded', 'loading', 'loaded', 'unloading', 'failed', 'deleted'].includes(value.state) &&
  integer(value.bytes) &&
  integer(value.activeRequests) &&
  object(value.settings);
export const validPayload = (value: any): boolean => {
  try {
    const encoded = JSON.stringify(value, (_key, item) => {
      if (
        (typeof item === 'number' && !Number.isFinite(item)) ||
        ['function', 'symbol', 'bigint'].includes(typeof item)
      )
        throw new Error();
      return item;
    });
    return Buffer.byteLength(encoded) <= 65536;
  } catch {
    return false;
  }
};
export function loadOptions(value: any): boolean {
  if (!object(value)) return false;
  try {
    validateLoadOptions(value);
  } catch {
    return false;
  }
  if (
    value.deviceIds &&
    (value.deviceIds.length > 64 || !value.deviceIds.every((item: string) => text(item, 128)))
  )
    return false;
  return ['draftModelId', 'mtpModelId', 'jevModelId'].every(
    (key) => value[key] == null || id(value[key]),
  );
}
