// Generated from protocol/transport.json by scripts/proto.mjs. Do not edit.
export const messageLimitBytes = 67108864;
export const errorMetadataKey = 'tyloi-error-bin';
export const useLocalSubchannelPool = 1;
export const initialReconnectBackoffMs = 25;
export const maxReconnectBackoffMs = 1000;
export const keepaliveTimeMs = 30000;
export const keepaliveTimeoutMs = 10000;
export const keepaliveMinRecvPingIntervalWithoutDataMs = 15000;
export const clientKeepalivePermitWithoutCalls = 0;
export const serverKeepalivePermitWithoutCalls = 1;
export const http2MaxPingsWithoutData = 0;

export const channelOptions = {
  'grpc.use_local_subchannel_pool': useLocalSubchannelPool,
  'grpc.initial_reconnect_backoff_ms': initialReconnectBackoffMs,
  'grpc.max_reconnect_backoff_ms': maxReconnectBackoffMs,
  'grpc.max_receive_message_length': messageLimitBytes,
  'grpc.max_send_message_length': messageLimitBytes,
  'grpc.keepalive_time_ms': keepaliveTimeMs,
  'grpc.keepalive_timeout_ms': keepaliveTimeoutMs,
  'grpc.keepalive_permit_without_calls': clientKeepalivePermitWithoutCalls,
  'grpc.http2.max_pings_without_data': http2MaxPingsWithoutData,
} as const;
