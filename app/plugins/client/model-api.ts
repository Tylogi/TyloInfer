import { isRecord as object } from '../../shared/contracts/api/protocol.ts';
import type { LoadOptions } from '../../shared/contracts/api/native.ts';
import {
  resolveRpc,
  errorDetails,
  coreResources,
  type RpcMethod,
  type RpcInputs,
  type RpcValues,
} from '../../shared/contracts/rpc/schema.ts';
import { incompleteWrite, type RpcErrorDetails } from '../../shared/contracts/rpc/outcomes.ts';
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
    const spec = resolveRpc(method, payload);
    if (!spec) throw new RpcError('tyloinfer/bad-request', 'Invalid request');
    const failure = (invalid: boolean) => {
      if (spec.kind === 'write') {
        const error = incompleteWrite();
        return new RpcError(error.code, error.message, error.details);
      }
      return invalid
        ? new RpcError('tyloinfer/core-invalid-response', 'Invalid core response')
        : new RpcError('tyloinfer/core-unavailable', 'Core request did not complete');
    };
    // Leave the host's 5 s / 300 s deadlines room to deliver their own result.
    const controller = spec.kind === 'write' ? new AbortController() : undefined;
    const transport =
      controller && signal
        ? AbortSignal.any([signal, controller.signal])
        : (controller?.signal ?? signal);
    let timer: ReturnType<typeof setTimeout> | undefined;
    let reply: unknown;
    try {
      reply = await Promise.race([
        connection.rpc.call('/tyloinfer', method, payload, transport),
        new Promise<never>((_, reject) => {
          timer = setTimeout(
            () => {
              controller?.abort();
              reject(new Error('RPC deadline exceeded'));
            },
            spec.maintenance ? 305000 : 10000,
          );
        }),
      ]);
    } catch {
      throw failure(false);
    } finally {
      clearTimeout(timer);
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
      if (reply.ok === true && spec.validResult(reply.value)) return reply.value;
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
    load: (id: string, options: LoadOptions = {}, signal?: AbortSignal) =>
      call('models/load', { id, options }, signal),
    unload: (id: string, force = false, signal?: AbortSignal) =>
      call('models/unload', { id, force }, signal),
    configure: (id: string, options: LoadOptions, signal?: AbortSignal) =>
      call('models/configure', { id, options }, signal),
  };
}
