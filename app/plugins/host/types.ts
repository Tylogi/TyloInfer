import type { RpcMethod, RpcValues } from '../../contracts/rpc/schema.ts';
import type { RpcResult } from '../../contracts/rpc/outcomes.ts';
export interface RpcPeer {
  principal?: { kind?: string };
}

export type RpcHandler = (
  endpoint: string,
  payload: unknown,
  signal: AbortSignal | undefined,
  peer: RpcPeer | undefined,
) => Promise<RpcResult<RpcValues[RpcMethod]>>;
