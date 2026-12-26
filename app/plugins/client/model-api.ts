import type { RpcValues } from '../host/rpc.ts';
import type { LoadOptions, ModelDescription } from '../../shared/inference/models/types.ts';
import type { RpcConnection, RpcPayload } from './types.ts';
export type { LoadOptions, ModelDescription };
export class RpcError extends Error {
  code: string;
  details: Record<string, any>;
  constructor(code: string, message: string, details: Record<string, any> = {}) {
    super(message);
    this.code = code;
    this.details = details;
  }
}
export const validModel = (value: any): value is ModelDescription =>
  value &&
  typeof value.id === 'string' &&
  typeof value.name === 'string' &&
  ['local', 'remote'].includes(value.source) &&
  ['unloaded', 'loading', 'loaded', 'unloading', 'failed', 'deleted'].includes(value.state) &&
  Number.isFinite(value.bytes) &&
  Number.isSafeInteger(value.activeRequests) &&
  value.settings &&
  typeof value.settings === 'object';
export function rpcCall(connection: RpcConnection) {
  return async <K extends keyof RpcValues>(
    method: K,
    payload: RpcPayload,
    signal?: AbortSignal,
    write = false,
  ) => {
    let reply;
    try {
      reply = await connection.rpc.call('/tyloinfer', method, payload, signal);
    } catch {
      throw new RpcError(
        write ? 'tyloinfer/outcome-unknown' : 'tyloinfer/core-unavailable',
        'Core request did not complete',
        { retryable: false },
      );
    }
    if (reply?.ok === false && typeof reply.error?.code === 'string')
      throw new RpcError(reply.error.code, reply.error.message, reply.error.details);
    if (reply?.ok !== true || reply.value === undefined || reply.value === null)
      throw new RpcError(
        write ? 'tyloinfer/outcome-unknown' : 'tyloinfer/core-invalid-response',
        'Invalid core response',
        { retryable: false },
      );
    return reply.value as RpcValues[K];
  };
}
export function createModelApi(connection: RpcConnection) {
  const call = rpcCall(connection);
  const description = async (
    endpoint: keyof RpcValues,
    payload: RpcPayload,
    signal?: AbortSignal,
    write = false,
  ) => {
    const value = await call(endpoint, payload, signal, write);
    if (!validModel(value) || (payload.id && value.id !== payload.id))
      throw new RpcError(
        write ? 'tyloinfer/outcome-unknown' : 'tyloinfer/core-invalid-response',
        'Invalid model response',
        { retryable: false },
      );
    return value;
  };
  return {
    list: async (signal?: AbortSignal): Promise<ModelDescription[]> => {
      const value = await call('core/read', { resource: 'models' }, signal);
      if (
        !value ||
        typeof value !== 'object' ||
        !('models' in value) ||
        !Array.isArray(value.models) ||
        !value.models.every(validModel)
      )
        throw new RpcError('tyloinfer/core-invalid-response', 'Invalid model list');
      return value.models;
    },
    get: (id: string, signal?: AbortSignal) => description('models/get', { id }, signal),
    load: (id: string, options: LoadOptions = {}, signal?: AbortSignal) =>
      description('models/load', { id, options }, signal, true),
    unload: (id: string, force = false, signal?: AbortSignal) =>
      description('models/unload', { id, force }, signal, true),
    configure: (id: string, options: LoadOptions, signal?: AbortSignal) =>
      description('models/configure', { id, options }, signal, true),
  };
}
