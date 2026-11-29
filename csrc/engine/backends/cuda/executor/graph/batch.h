#pragma once

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/generation/prefill/budget.h"
#include "engine/generation/sequence.h"
#include <algorithm>
#include <limits>
#include <iterator>
#include <type_traits>

namespace tyloi::cuda {

class BatchTokenLayout {
public:
    explicit BatchTokenLayout(std::vector<std::int64_t> widths = {})
        : widths_(std::move(widths)), offsets_(1, 0) {
        for (const auto width : widths_) offsets_.push_back(offsets_.back() + width);
        packed_ = !widths_.empty() && std::ranges::any_of(widths_,
            [first = widths_.front()](auto width) { return width != first; });
    }

    std::int64_t width(std::size_t row) const { return widths_[row]; }
    std::int64_t tokens() const { return offsets_.back(); }
    std::int64_t axis() const { return packed_ ? 1 : 0; }
    bool packed() const { return packed_; }
    std::int64_t batch() const { return packed_ ? 1 : static_cast<std::int64_t>(widths_.size()); }
    std::int64_t width() const { return packed_ || widths_.empty() ? tokens() : widths_.front(); }

    DenseTensor row(const DenseTensor& value, std::size_t index, std::int64_t token_axis = 1) const {
        return packed_ ? value.narrow(token_axis, offsets_[index], width(index))
                       : value.narrow(0, index, 1);
    }

private:
    std::vector<std::int64_t> widths_, offsets_;
    bool packed_ = false;
};

template<class States>
std::vector<Tensor> batch_graph_storage(const States& states) {
    std::vector<Tensor> result;
    for (const auto* state : states) {
        auto tensors = state->storage();
        result.insert(result.end(), std::make_move_iterator(tensors.begin()), std::make_move_iterator(tensors.end()));
    }
    return result;
}

inline auto batch_graph_fixed_growth(Device device, bool timings, std::size_t tokens,
        const RoutedGraphRequirements& experts) {
    constexpr auto bytes_per_token = 3 * sizeof(std::int64_t);
    if (tokens > std::numeric_limits<std::size_t>::max() / bytes_per_token)
        throw std::overflow_error("batch graph input capacity overflow");
    auto growth = DecodeWindow::fixed_growth(device, timings, false, 0);
    const auto bytes = engine::prefill_budget_add(tokens * bytes_per_token, experts.peak_images);
    growth.emplace_back(device, bytes);
    growth.emplace_back(Device{kCPU}, bytes);
    growth.insert(growth.end(), experts.tables.begin(), experts.tables.end());
    return growth;
}

template<class Output, class Forward, class Restore>
StepSequence<bool> record_batch_forward(DecodeWindow& window, DecodeStream& stream,
        std::unique_ptr<tyloi::Executor::Scope>& scope, Output& output, Forward forward, Restore restore,
        std::span<const std::int64_t> layout = {}, std::function<void()> release_warm = {}) {
    auto record = window.begin_capture(&stream, layout);
    try {
        bool warm = record->needs_admission();
        for (;;) {
            if (warm) {
                output = {};
                if (release_warm) release_warm();
                record->release_warm_outputs();
                const bool optional = record->needs_admission();
                bool admitted = true;
                record->pause();
                scope.reset();
                const auto phase = record->ready_to_record() ? GraphPhase::before_recording : GraphPhase::admit;
                co_yield GraphRequest{phase, optional ? &admitted : nullptr, record->growth()};
                scope = stream.enter();
                record->resume(admitted);
            }
            if (!record->next()) break;
            std::exception_ptr failure;
            try {
                if constexpr (std::is_void_v<std::invoke_result_t<Forward>>) forward();
                else output = forward();
                warm = record->finish();
            } catch (...) { failure = std::current_exception(); }
            if (failure) {
                if (!record->retry(failure)) std::rethrow_exception(failure);
                warm = true;
            }
            restore();
        }
        record->complete();
        if constexpr (std::is_same_v<Output, Tensor>) window.retain_result(output);
    } catch (...) {
        record.reset();
        restore();
        throw;
    }
    co_yield true;
}

} // namespace tyloi::cuda
