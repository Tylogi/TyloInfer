#pragma once

#include "engine/models/batch.h"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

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

// Keep admission metadata for one verification cohort. The backend validates
// live backing and refreshes positions before the cached layout can be reused.
template<class Layout, class Request>
class VerificationPlanCache {
public:
    template<class Refresh>
    Layout* reuse(const std::vector<Request*>& requests, std::span<const std::int64_t> widths,
            std::span<const std::int64_t> maximum_widths, Refresh refresh) {
        if (!ready_ || !layout_ || requests_ != requests || !std::ranges::equal(widths_, widths) ||
                !std::ranges::equal(maximum_widths_, maximum_widths)) {
            reset();
            return nullptr;
        }
        ready_ = false;
        try {
            if (!refresh(*layout_)) { reset(); return nullptr; }
        } catch (...) { reset(); throw; }
        return &*layout_;
    }
    Layout* replace(Layout layout, const std::vector<Request*>& requests,
            std::span<const std::int64_t> widths, std::span<const std::int64_t> maximum_widths) {
        reset();
        requests_ = requests;
        widths_.assign(widths.begin(), widths.end());
        maximum_widths_.assign(maximum_widths.begin(), maximum_widths.end());
        layout_.emplace(std::move(layout));
        return &*layout_;
    }
    template<class Complete> void completed(Complete complete) {
        if (layout_) { complete(*layout_); ready_ = true; }
    }
    void reset() {
        ready_ = false;
        layout_.reset();
        requests_.clear(); widths_.clear(); maximum_widths_.clear();
    }
private:
    std::optional<Layout> layout_;
    std::vector<Request*> requests_;
    std::vector<std::int64_t> widths_, maximum_widths_;
    bool ready_ = false;
};

} // namespace tyloi::models
