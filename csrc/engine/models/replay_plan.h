#pragma once

#include "engine/models/batch.h"
#include <functional>

namespace tyloi::models {

// Optional replay contract. Existing Batch and Plan implementations keep their ABI.
class BatchPlanReplay {
public:
    virtual ~BatchPlanReplay() = default;
    virtual bool refresh(std::span<const BatchRow>, bool greedy) = 0;
    virtual void completed() = 0;
};

template<class Layout>
struct ReplayPlan final : Batch::Plan, BatchPlanReplay {
    Layout layout;
    std::function<bool(Layout&, std::span<const BatchRow>, bool)> refresh_layout;
    std::function<void(Layout&)> complete_layout;

    bool refresh(std::span<const BatchRow> rows, bool greedy) override {
        if (!refresh_layout || !refresh_layout(layout, rows, greedy)) return false;
        growth.clear();
        pinned_growth.clear();
        rebuild = restores_routed_on_install = false;
        return true;
    }
    void completed() override {
        if (complete_layout) complete_layout(layout);
    }
};

} // namespace tyloi::models
