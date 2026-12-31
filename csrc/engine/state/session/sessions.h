#pragma once
namespace tyloi {
class Residency;
}

#include "engine/control.h"
#include "engine/state/session/media.h"
#include "engine/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string_view>
#include <string>
#include <utility>
#include <vector>

struct TextSessionState;

namespace tyloi {
class Executor;
}

namespace tyloi::engine {
class Budget;
}
namespace tyloi::models {
class State;
struct Mtp;
} // namespace tyloi::models

namespace tyloi::state {

struct SessionRestore {
    std::size_t tokens = 0;
    tensor::Tensor mtp_last_target_hidden;
};

class Sessions {
  public:
    virtual ~Sessions() = default;
    virtual bool persistent_prefix_enabled() const noexcept = 0;
    virtual std::uint64_t revision() const noexcept { return 0; }
    virtual bool host_snapshots() const noexcept { return false; }
    // A live named session can continue even if no snapshot store is available.
    virtual bool snapshot_enabled() const noexcept { return !host_snapshots() || persistent_prefix_enabled(); }
    // Archive-only storage can consume CPU copies without retaining device snapshots.
    // Callers still check the State's host-capture capability.
    virtual bool prefer_host_capture() const noexcept { return host_snapshots(); }
    // A longer restored snapshot also reuses its shared prompt boundary.
    virtual void touch_prefix(std::span<const std::int64_t>, std::string_view) {}
    SessionRestore restore_best(models::State& state, Executor& executor, Residency& weights, engine::Budget& budget,
                                models::Mtp* mtp, const std::string& session, const std::vector<std::int64_t>& prompt,
                                std::size_t maximum_prefix, const std::string& input_key = {},
                                const std::function<void()>& before_restore = {},
                                std::span<const MediaSpan> media = {});
    using RestoreSnapshot = std::function<tensor::Tensor(TextSessionState)>;
    virtual SessionRestore restore_matching(models::State& state, const RestoreSnapshot& apply, models::Mtp* mtp,
                                            const std::string& session, const std::vector<std::int64_t>& prompt,
                                            std::size_t maximum_prefix, const std::string& input_key,
                                            const std::function<void()>& before_restore,
                                            std::span<const MediaSpan> media) = 0;
    virtual void store(const std::string& session, ::TextSessionState snapshot) = 0;
    virtual engine::SessionResult control(const engine::SessionCommand& command) = 0;
    virtual std::vector<std::pair<std::string, double>> metrics() const = 0;
    virtual std::map<int, std::size_t> device_hot_bytes() const = 0;
    virtual std::uint64_t trim_hot(std::uint64_t bytes) = 0;
    virtual void reserve_ram(std::uint64_t bytes) = 0;
};

tensor::Tensor restore(models::State& state, TextSessionState held, Executor& executor, Residency& weights,
                       engine::Budget& budget, models::Mtp* mtp);

} // namespace tyloi::state
