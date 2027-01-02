// Generated from protocol/transport.json by scripts/proto.mjs. Do not edit.
#pragma once

namespace tyloi::rpc {
inline constexpr int message_limit_bytes = 67108864;
inline constexpr char error_metadata_key[] = "tyloi-error-bin";
inline constexpr int use_local_subchannel_pool = 1;
inline constexpr int initial_reconnect_backoff_ms = 25;
inline constexpr int max_reconnect_backoff_ms = 1000;
inline constexpr int keepalive_time_ms = 30000;
inline constexpr int keepalive_timeout_ms = 10000;
inline constexpr int keepalive_min_recv_ping_interval_without_data_ms = 15000;
inline constexpr int client_keepalive_permit_without_calls = 0;
inline constexpr int server_keepalive_permit_without_calls = 1;
inline constexpr int http2_max_pings_without_data = 0;
} // namespace tyloi::rpc
