#pragma once

#include <cstddef>
#include <exception>
#include <functional>
#include <utility>

namespace tyloi::weights {
using LoadProgress = std::function<void(std::size_t completed, std::size_t total)>;

/** Reports completed layers without counting a failed construction as complete. */
class LayerLoadProgress {
  public:
    LayerLoadProgress(LoadProgress report, std::size_t completed, std::size_t total)
        : report_(std::move(report)), completed_(completed), total_(total), exceptions_(std::uncaught_exceptions()) {
        notify(completed_);
    }
    LayerLoadProgress(const LayerLoadProgress&) = delete;
    LayerLoadProgress& operator=(const LayerLoadProgress&) = delete;
    ~LayerLoadProgress() {
        if (std::uncaught_exceptions() == exceptions_)
            notify(completed_ + 1);
    }

  private:
    void notify(std::size_t completed) const noexcept {
        if (!report_ || !total_ || completed > total_)
            return;
        // A reporting failure must not interrupt weight construction or its cleanup.
        try {
            report_(completed, total_);
        } catch (...) {
        }
    }
    LoadProgress report_;
    std::size_t completed_, total_;
    int exceptions_;
};
} // namespace tyloi::weights
