import type { ConnectionHandle } from '@deepseek-ai/dsh-client-connection/client';

export type RpcConnection = Pick<ConnectionHandle, 'rpc'>;
