import type { RpcInputs, RpcMethod, RpcValues } from '../../shared/contracts/rpc/schema.ts';
import type { RpcResult } from '../../shared/contracts/rpc/outcomes.ts';

export interface Listener {
  start(): Promise<void>;
  snapshot(): RpcValues['service/get'];
  configure(input: RpcInputs['service/listen']): RpcValues['service/listen'];
  configureAuthentication(enabled: boolean, apiKey?: string): RpcValues['service/authentication'];
  close(): Promise<void>;
}

export interface RpcPeer {
  principal?: { kind?: string };
}

export type RpcHandler = (
  endpoint: string,
  payload: unknown,
  signal: AbortSignal | undefined,
  peer: RpcPeer | undefined,
) => Promise<RpcResult<RpcValues[RpcMethod]>>;
