#pragma once

#include <cstddef>
#include <utility>

namespace tyloi::weights {

// Only the synchronous initial load may publish worker startup frames.
// Background residency changes and later reloads have no startup listener.
class ExpertLoadProgressScope {
  public:
    using Listener = void (*)(std::size_t completed_bytes, std::size_t total_bytes);
    explicit ExpertLoadProgressScope(Listener listener) : previous_(std::exchange(current_, listener)) {}
    ~ExpertLoadProgressScope() { current_ = previous_; }
    ExpertLoadProgressScope(const ExpertLoadProgressScope&) = delete;
    ExpertLoadProgressScope& operator=(const ExpertLoadProgressScope&) = delete;
    static Listener current() noexcept { return current_; }

  private:
    inline static thread_local Listener current_ = nullptr;
    Listener previous_;
};

} // namespace tyloi::weights
