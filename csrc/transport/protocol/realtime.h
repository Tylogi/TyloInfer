#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_set>

struct MfqRuntimeProfile;

namespace tyloi::engine {
class ScheduledEngine;
}

namespace tyloi::protocol {

// Serialized events are emitted synchronously. Returning false lets a transport
// report a closed sink; the protocol raises runtime_backpressure.
using RealtimeEventSink = std::function<bool(std::string_view)>;

class RealtimeSession {
  public:
    RealtimeSession(const MfqRuntimeProfile& profile, std::string backend_name);

    bool active() const noexcept { return !session_id_.empty(); }
    std::string_view id() const noexcept { return session_id_; }

    // Parses one session.init or input.append message and returns the transport
    // acknowledgement as serialized JSON. Protocol failures throw ApiError.
    std::string handle(const engine::ScheduledEngine& engine, std::string_view message, const RealtimeEventSink& emit);

    // Stop the engine session and clear local state. A non-empty expected_id
    // protects against closing a newer session after an old command races in.
    bool close(const engine::ScheduledEngine& engine, std::string_view expected_id = {});

  private:
    const MfqRuntimeProfile& profile_;
    std::string session_id_;
    std::string backend_name_;
    std::unordered_set<std::int64_t> control_tokens_;
};

std::string realtime_session_closed_json(std::string_view session_id, std::string_view reason,
                                         std::string_view diagnostic);

} // namespace tyloi::protocol
