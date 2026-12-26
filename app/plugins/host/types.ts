// shortcut: RPC payloads stay any; the request validators and validResult check their shapes.
export interface RpcCall {
  kind: 'read' | 'write' | 'query';
  resource?: string;
  maintenance?: boolean;
  validResult: (value: any) => boolean;
}

export type RpcResult =
  | { ok: true; value: any }
  | {
      ok: false;
      error: {
        code: string;
        message: string;
        details: Record<string, any>;
      };
    };

export interface RpcPeer {
  principal?: { kind?: string };
}

export type RpcHandler = (
  endpoint: string,
  payload: any,
  signal: AbortSignal | undefined,
  peer: RpcPeer | undefined,
) => Promise<RpcResult>;
