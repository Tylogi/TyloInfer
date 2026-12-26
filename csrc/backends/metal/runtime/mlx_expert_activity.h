#pragma once

#include "engine/weights/cache/activity.h"
#include <mlx/array.h>

#include <array>
#include <cstdint>
#include <vector>

namespace tyloi::metal {

// Display-only history of executed routes. Never feeds admission, eviction or
// speculative acceptance. All access is under the owning Metal cache lock.
class ExpertHeat {
  public:
    void observe(const mlx::core::array& ids, int experts) {
        if (ids.ndim() != 2 || (ids.dtype() != mlx::core::int32 && ids.dtype() != mlx::core::uint32))
            return;
        const auto* values = ids.data<std::uint32_t>();
        for (int row = 0; row < ids.shape(0); ++row)
            for (int col = 0; col < ids.shape(1); ++col) {
                const auto id = values[row * ids.strides(0) + col * ids.strides(1)];
                // The native router appends the shared expert at id == experts.
                if (id >= static_cast<std::uint32_t>(experts))
                    continue;
                if (counts_.empty())
                    counts_.resize(experts);
                if (full_)
                    --counts_[recent_[next_]];
                ++counts_[id];
                recent_[next_++] = id;
                if (next_ == recent_.size()) {
                    next_ = 0;
                    full_ = true;
                }
            }
    }

    weights::ExpertActivity snapshot(int experts, bool resident = false) const {
        weights::ExpertActivity row;
        row.device = 0;
        row.sampled = !counts_.empty();
        row.heat = counts_;
        row.heat.resize(experts);
        row.resident.assign(experts, resident ? 255 : 0);
        return row;
    }

  private:
    // Keep recent hits, so a long prompt cannot dominate the entire decode.
    std::array<std::uint32_t, 1024> recent_{};
    std::size_t next_ = 0;
    bool full_ = false;
    std::vector<float> counts_;
};

} // namespace tyloi::metal
