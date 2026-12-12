export interface RpcConnection { rpc: { call(channel: string, endpoint: string, payload?: any, signal?: AbortSignal): Promise<any> } }
export type RpcPayload = Record<string, any>;
export interface ResourceRead { value: any; error?: any }
export interface StorageLike { getItem(key: string): string | null; setItem?(key: string, value: string): void; removeItem?(key: string): void }
