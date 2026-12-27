#pragma once

#include "transport/protocol/profile.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine {
class ScheduledEngine;
}

struct MfqHttpRuntimeTransportConfig : MfqRuntimeTransportConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string api_key;
};

class MfqTransport {
  public:
    virtual ~MfqTransport() = default;
    virtual int run(const tyloi::engine::ScheduledEngine& engine) = 0;
};

std::unique_ptr<MfqTransport> make_mfq_http_transport(MfqHttpRuntimeTransportConfig config);

// Reserve the original stdout pipe for NDJSON and redirect ordinary process
// output to stderr. Call before loading a model so startup logs cannot corrupt
// the protocol stream.
struct MfqIpcSession {
    MfqIpcSession();
    MfqIpcSession(const MfqIpcSession&) = delete;
    MfqIpcSession& operator=(const MfqIpcSession&) = delete;
    ~MfqIpcSession();
};
void prepare_mfq_stdio_transport();
void report_stdio_load_progress(std::size_t completed, std::size_t total);
void report_stdio_expert_progress(std::size_t completed_bytes, std::size_t total_bytes);
std::unique_ptr<MfqTransport> make_mfq_stdio_transport(MfqRuntimeTransportConfig config,
                                                       const tyloi::engine::ScheduledEngine* jev = nullptr);
