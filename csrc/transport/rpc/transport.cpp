#include "transport.h"

#include <grpc/impl/channel_arg_names.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>

namespace tyloi::rpc {
namespace {
constexpr int message_limit = 64 << 20;
constexpr int keepalive_ms = 30'000;
constexpr int timeout_ms = 10'000;
constexpr char error_key[] = "tyloi-error-bin";
} // namespace

Channels make_channels(const std::string& endpoint) {
    grpc::ChannelArguments options;
    options.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);
    options.SetMaxReceiveMessageSize(message_limit);
    options.SetMaxSendMessageSize(message_limit);
    options.SetInt(GRPC_ARG_KEEPALIVE_TIME_MS, keepalive_ms);
    options.SetInt(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, timeout_ms);
    const auto credentials = grpc::InsecureChannelCredentials();
    return {grpc::CreateCustomChannel(endpoint, credentials, options),
            grpc::CreateCustomChannel(endpoint, credentials, options)};
}

void configure_server(grpc::ServerBuilder& builder) {
    builder.SetMaxReceiveMessageSize(message_limit);
    builder.SetMaxSendMessageSize(message_limit);
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIME_MS, keepalive_ms);
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, timeout_ms);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, keepalive_ms / 2);
}

grpc::Status failure(grpc::ServerContextBase& context, grpc::StatusCode status, const ErrorDetail& detail) {
    context.AddTrailingMetadata(error_key, detail.SerializeAsString());
    return {status, detail.message()};
}

std::optional<ErrorDetail> read_error(const grpc::ClientContext& context, const grpc::Status& status) {
    if (status.ok())
        return std::nullopt;
    const auto& metadata = context.GetServerTrailingMetadata();
    const auto entry = metadata.find(error_key);
    ErrorDetail detail;
    if (entry == metadata.end() || !detail.ParseFromArray(entry->second.data(), static_cast<int>(entry->second.size())))
        return std::nullopt;
    return detail;
}
} // namespace tyloi::rpc
