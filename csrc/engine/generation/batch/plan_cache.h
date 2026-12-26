#pragma once

#include "engine/models/replay_plan.h"
#include <utility>
#include <memory>
#include <vector>

namespace tyloi::engine {

// The engine owns plans between steps. A failed or interrupted execution never
// makes a plan reusable; adapters validate current backing before every replay.
class BatchPlanCache {
  public:
    models::Batch::Plan* reuse(std::span<const models::BatchRow> rows, bool greedy) {
        const bool ready = std::exchange(ready_, false);
        if (!ready || greedy != greedy_ || rows.size() != rows_.size())
            return nullptr;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& a = rows[i];
            const auto& b = rows_[i];
            if (a.state != b.state || a.eligible != b.eligible || a.greedy != b.greedy ||
                bool(a.raw_output) != bool(b.raw_output) || a.short_continuation != b.short_continuation ||
                a.maximum_verification_width != b.maximum_verification_width)
                return nullptr;
        }
        auto* replay = dynamic_cast<models::BatchPlanReplay*>(plan_.get());
        return replay && replay->refresh(rows, greedy) ? plan_.get() : nullptr;
    }
    models::Batch::Plan* replace(std::unique_ptr<models::Batch::Plan> plan, std::span<const models::BatchRow> rows,
                                 bool greedy) {
        ready_ = false;
        plan_ = std::move(plan);
        if (dynamic_cast<models::BatchPlanReplay*>(plan_.get()))
            rows_.assign(rows.begin(), rows.end());
        else
            rows_.clear();
        greedy_ = greedy;
        return plan_.get();
    }
    void completed() {
        if (auto* replay = dynamic_cast<models::BatchPlanReplay*>(plan_.get())) {
            replay->completed();
            ready_ = true;
        }
    }
    void reset() noexcept {
        ready_ = false;
        plan_.reset();
        rows_.clear();
    }

  private:
    std::unique_ptr<models::Batch::Plan> plan_;
    std::vector<models::BatchRow> rows_;
    bool greedy_ = false, ready_ = false;
};

} // namespace tyloi::engine
