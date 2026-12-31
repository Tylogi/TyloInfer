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

template <class Layout> struct ReplayPlan final : Batch::Plan, BatchPlanReplay {
    Layout layout;
    std::function<bool(Layout&, std::span<const BatchRow>, bool)> refresh_layout;
    std::function<void(Layout&)> complete_layout;

    bool refresh(std::span<const BatchRow> rows, bool greedy) override {
        if (!refresh_layout || !refresh_layout(layout, rows, greedy))
            return false;
        growth.clear();
        pinned_growth.clear();
        rebuild = restores_routed_on_install = false;
        return true;
    }
    void completed() override {
        if (complete_layout)
            complete_layout(layout);
    }
};

// Graph planners admit their own backing. Charging eager checkpoints before
// selecting a layout can evict the very programs needed for verification.
template <class Base> class PlannedVerificationBatch : public Base {
  public:
    template <class Model, class... Args>
    PlannedVerificationBatch(Model& model, const BatchConfig& config, Args&&... args)
        : Base(model, config, std::forward<Args>(args)...), planned_(config.graph), forward_(config.forward) {}

    BatchGrowth step_growth(std::span<const BatchGrowthRow> rows, const ForwardOptions& options) const override {
        if (planned_ && std::ranges::all_of(rows, [](const auto& row) { return row.verification_ids; }))
            return {};
        return Base::step_growth(rows, options);
    }

  protected:
    StepSequence<std::vector<Decoded>> verify_fallback(std::vector<BatchState*> states, std::vector<tensor::Tensor> ids,
                                                       std::span<const VerificationRow> verification) {
        if (planned_) {
            if (states.size() != ids.size() || states.size() != verification.size())
                throw std::invalid_argument("verification row count mismatch");
            std::vector<BatchGrowthRow> rows;
            rows.reserve(states.size());
            for (std::size_t i = 0; i < states.size(); ++i) {
                const auto width = ids[i].size(1);
                rows.push_back({states[i], width, &ids[i], width > 1 ? 1 : 0, !verification[i].parents.empty()});
            }
            auto growth = Base::step_growth(rows, forward_);
            if (!growth.empty())
                co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
        }
        auto job = Base::verify(std::move(states), std::move(ids), verification);
        while (auto step = job.next())
            co_yield std::move(step);
    }

  private:
    bool planned_;
    ForwardOptions forward_;
};

// Keep admission metadata for one verification cohort. The backend validates
// live backing and refreshes positions before the cached layout can be reused.
template <class Layout, class Request> class VerificationPlanCache {
  public:
    template <class Refresh>
    Layout* reuse(const std::vector<Request*>& requests, std::span<const std::int64_t> widths,
                  std::span<const std::int64_t> maximum_widths, Refresh refresh) {
        if (!ready_ || !layout_ || requests_ != requests || !std::ranges::equal(widths_, widths) ||
            !std::ranges::equal(maximum_widths_, maximum_widths)) {
            reset();
            return nullptr;
        }
        ready_ = false;
        try {
            if (!refresh(*layout_)) {
                reset();
                return nullptr;
            }
        } catch (...) {
            reset();
            throw;
        }
        return &*layout_;
    }
    Layout* replace(Layout layout, const std::vector<Request*>& requests, std::span<const std::int64_t> widths,
                    std::span<const std::int64_t> maximum_widths) {
        reset();
        requests_ = requests;
        widths_.assign(widths.begin(), widths.end());
        maximum_widths_.assign(maximum_widths.begin(), maximum_widths.end());
        layout_.emplace(std::move(layout));
        return &*layout_;
    }
    template <class Complete> void completed(Complete complete) {
        if (layout_) {
            complete(*layout_);
            ready_ = true;
        }
    }
    void reset() {
        ready_ = false;
        layout_.reset();
        requests_.clear();
        widths_.clear();
        maximum_widths_.clear();
    }

  private:
    std::optional<Layout> layout_;
    std::vector<Request*> requests_;
    std::vector<std::int64_t> widths_, maximum_widths_;
    bool ready_ = false;
};

} // namespace tyloi::models
