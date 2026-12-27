#pragma once

#include "transport/protocol/profile.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine {
class ScheduledEngine;
}

namespace tyloi::ipc {

inline constexpr std::size_t frame_limit = 64u << 20;

// A frame is already serialized by the caller. The metadata keeps transport
// backpressure fair without making this low-level IPC layer depend on JSON.
struct Frame {
    std::string line;
    std::string id;
    std::string type;
    std::string event;
    std::string instance_id;
};

int receive(int fd, char* buffer, unsigned size);
bool write_line(int fd, std::string line);

class Reader {
    struct State;
    std::unique_ptr<State> state;

  public:
    explicit Reader(int fd);
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    ~Reader();

    void interrupt();
    bool next(std::string& line);
};

class Writer {
    struct State;
    std::unique_ptr<State> state;

  public:
    Writer(int fd, std::function<void()> disconnected);
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;
    ~Writer();

    bool send(Frame frame, bool throttle = false);
    void flush();
    void stop();
};

} // namespace tyloi::ipc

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
