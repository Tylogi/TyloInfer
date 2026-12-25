import type { ConnectionHandle } from '@deepseek-ai/dsh-client-connection/client';

export type RpcPayload = Record<string, any>;
export type RpcConnection = Pick<ConnectionHandle, 'rpc'>;
