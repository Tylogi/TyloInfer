#include "transport.h"
#include "config.h"

#include <grpc/impl/channel_arg_names.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

namespace tyloi::rpc {

Channels make_channels(const std::string& endpoint) {
    grpc::ChannelArguments options;
    options.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, use_local_subchannel_pool);
    options.SetInt(GRPC_ARG_INITIAL_RECONNECT_BACKOFF_MS, initial_reconnect_backoff_ms);
    options.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, max_reconnect_backoff_ms);
    options.SetMaxReceiveMessageSize(message_limit_bytes);
    options.SetMaxSendMessageSize(message_limit_bytes);
    options.SetInt(GRPC_ARG_KEEPALIVE_TIME_MS, keepalive_time_ms);
    options.SetInt(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, keepalive_timeout_ms);
    options.SetInt(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, client_keepalive_permit_without_calls);
    options.SetInt(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, http2_max_pings_without_data);
    const auto credentials = grpc::InsecureChannelCredentials();
    return {grpc::CreateCustomChannel(endpoint, credentials, options),
            grpc::CreateCustomChannel(endpoint, credentials, options)};
}

void configure_server(grpc::ServerBuilder& builder) {
    builder.SetMaxReceiveMessageSize(message_limit_bytes);
    builder.SetMaxSendMessageSize(message_limit_bytes);
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIME_MS, keepalive_time_ms);
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, keepalive_timeout_ms);
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, server_keepalive_permit_without_calls);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS,
                               keepalive_min_recv_ping_interval_without_data_ms);
}

grpc::Status failure(grpc::ServerContextBase& context, grpc::StatusCode status, const ErrorDetail& detail) {
    context.AddTrailingMetadata(error_metadata_key, detail.SerializeAsString());
    return {status, detail.message()};
}

std::optional<ErrorDetail> read_error(const grpc::ClientContext& context, const grpc::Status& status) {
    if (status.ok())
        return std::nullopt;
    const auto& metadata = context.GetServerTrailingMetadata();
    const auto entry = metadata.find(error_metadata_key);
    ErrorDetail detail;
    if (entry == metadata.end() || !detail.ParseFromArray(entry->second.data(), static_cast<int>(entry->second.size())))
        return std::nullopt;
    return detail;
}
} // namespace tyloi::rpc
