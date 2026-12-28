import { isRecord as object } from '../../contracts/api/protocol.ts';
import type { LoadOptions } from '../../contracts/api/native.ts';
import {
  rpcSchema,
  errorDetails,
  coreResources,
  type RpcMethod,
  type RpcInputs,
  type RpcValues,
} from '../../contracts/rpc/schema.ts';
import { incompleteWrite, type RpcErrorDetails } from '../../contracts/rpc/outcomes.ts';
import type { RpcConnection } from './types.ts';

export class RpcError extends Error {
  readonly code: string;
  readonly details: RpcErrorDetails;
  constructor(code: string, message: string, details: RpcErrorDetails = {}) {
    super(message);
    this.code = code;
    this.details = details;
  }
}

export function rpcCall(connection: RpcConnection) {
  return async <K extends RpcMethod>(
    method: K,
    payload: RpcInputs[K],
    signal?: AbortSignal,
  ): Promise<RpcValues[K]> => {
    const spec = rpcSchema[method];
    if (!spec.input(payload)) throw new RpcError('tyloinfer/bad-request', 'Invalid request');
    const failure = (invalid: boolean) => {
      if (spec.kind === 'write') {
        const error = incompleteWrite();
        return new RpcError(error.code, error.message, error.details);
      }
      return invalid
        ? new RpcError('tyloinfer/core-invalid-response', 'Invalid core response')
        : new RpcError('tyloinfer/core-unavailable', 'Core request did not complete');
    };
    let reply: unknown;
    try {
      reply = await connection.rpc.call('/tyloinfer', method, payload, signal);
    } catch {
      throw failure(false);
    }
    if (object(reply)) {
      const error = reply.error;
      if (
        reply.ok === false &&
        object(error) &&
        typeof error.code === 'string' &&
        typeof error.message === 'string' &&
        errorDetails(error.details)
      )
        throw new RpcError(error.code, error.message, error.details);
      if (reply.ok === true && spec.result(reply.value, payload)) return reply.value;
    }
    throw failure(true);
  };
}

export function createModelApi(connection: RpcConnection) {
  const call = rpcCall(connection);
  return {
    list: async (signal?: AbortSignal) => {
      const value = await call('core/read', { resource: 'models' }, signal);
      if (!coreResources.models(value))
        throw new RpcError('tyloinfer/core-invalid-response', 'Invalid model list');
      return value.models;
    },
    get: (id: string, signal?: AbortSignal) => call('models/get', { id }, signal),
    load: (id: string, options: LoadOptions = {}, signal?: AbortSignal) =>
      call('models/load', { id, options }, signal),
    unload: (id: string, force = false, signal?: AbortSignal) =>
      call('models/unload', { id, force }, signal),
    configure: (id: string, options: LoadOptions, signal?: AbortSignal) =>
      call('models/configure', { id, options }, signal),
  };
}
