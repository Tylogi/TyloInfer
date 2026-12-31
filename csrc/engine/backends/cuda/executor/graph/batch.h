#pragma once

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/verification_readout.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/generation/prefill/budget.h"
#include "engine/generation/sequence.h"
#include "engine/ops/ops.h"
#include "engine/error.h"
#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <iterator>
#include <optional>
#include <type_traits>

namespace tyloi::cuda {

struct BatchGraphOutput {
    tensor::Tensor logits, raw;
};

// Called outside recording, after admission and before any row advances.
inline tensor::Tensor allocate_graph_output(const tensor::Tensor& source) {
    return ::tyloi::ops::empty(source.dense().sizes(), source.options());
}

inline void add_gdn_checkpoint_growth(std::vector<std::pair<tensor::Device, std::size_t>>& growth,
                                      tensor::Device layer_device, std::size_t batch, std::size_t width) {
    const auto bytes = engine::prefill_budget_mul(batch, engine::prefill_budget_mul(width, 2 * sizeof(int64_t)));
    add_graph_growth(growth, layer_device, bytes);
    add_graph_growth(growth, tensor::Device(tensor::kCPU), bytes);
}

class BatchTokenLayout {
  public:
    explicit BatchTokenLayout(std::vector<std::int64_t> widths = {}) : widths_(std::move(widths)), offsets_(1, 0) {
        for (const auto width : widths_)
            offsets_.push_back(offsets_.back() + width);
        packed_ = !widths_.empty() &&
                  std::ranges::any_of(widths_, [first = widths_.front()](auto width) { return width != first; });
    }

    std::int64_t width(std::size_t row) const { return widths_[row]; }
    std::int64_t tokens() const { return offsets_.back(); }
    std::int64_t axis() const { return packed_ ? 1 : 0; }
    bool packed() const { return packed_; }
    std::int64_t batch() const { return packed_ ? 1 : static_cast<std::int64_t>(widths_.size()); }
    std::int64_t width() const { return packed_ || widths_.empty() ? tokens() : widths_.front(); }

    tensor::DenseTensor row(const tensor::DenseTensor& value, std::size_t index, std::int64_t token_axis = 1) const {
        return packed_ ? value.narrow(token_axis, offsets_[index], width(index)) : value.narrow(0, index, 1);
    }

  private:
    std::vector<std::int64_t> widths_, offsets_;
    bool packed_ = false;
};

template <class States> std::vector<tensor::Tensor> batch_graph_storage(const States& states) {
    std::vector<tensor::Tensor> result;
    for (const auto* state : states) {
        auto tensors = state->storage();
        result.insert(result.end(), std::make_move_iterator(tensors.begin()), std::make_move_iterator(tensors.end()));
    }
    return result;
}

inline void add_routed_graph_growth(std::vector<std::pair<tensor::Device, std::size_t>>& growth, tensor::Device device,
                                    const RoutedGraphRequirements& experts, std::size_t upload_bytes,
                                    std::vector<std::pair<tensor::Device, std::size_t>>* pinned_growth = nullptr) {
    for (const auto& [target, bytes] : experts.tables)
        add_graph_growth(growth, target, bytes);
    for (const auto& [target, bytes] : experts.pinned_growth)
        add_graph_pinned_growth(pinned_growth, target, bytes);
    add_graph_growth(growth, device, upload_bytes);
    add_graph_growth(growth, tensor::Device{tensor::kCPU}, upload_bytes);
    add_graph_pinned_growth(pinned_growth, device, upload_bytes);
}

inline auto batch_graph_fixed_growth(tensor::Device device, bool timings, std::size_t tokens,
                                     const RoutedGraphRequirements& experts,
                                     std::vector<std::pair<tensor::Device, std::size_t>>* pinned_growth = nullptr,
                                     bool position_history = false, std::size_t row_signals = 0) {
    auto growth = DecodeWindow::fixed_growth(device, timings, false, row_signals, pinned_growth);
    add_graph_growth(growth, device, tokens, 3 * sizeof(std::int64_t));
    const auto host_stride = (position_history ? 4 : 3) * sizeof(std::int64_t);
    add_graph_growth(growth, tensor::Device{tensor::kCPU}, tokens, host_stride);
    add_graph_pinned_growth(pinned_growth, device, tokens, host_stride);
    add_routed_graph_growth(growth, device, experts, 0, pinned_growth);
    add_graph_growth(growth, device, experts.peak_images);
    add_graph_growth(growth, tensor::Device{tensor::kCPU}, experts.peak_images);
    // record_forward admits the actual new pinned packet after variants have
    // shared their upload storage. A retained packet needs no new pin quota.
    return growth;
}

class GraphStateSnapshots {
  public:
    void add(tensor::Tensor& state) {
        if (!state.defined())
            return;
        entries_.push_back({&state, {}, state.dense().data_ptr()});
        const auto at = std::ranges::find(growth_, state.device(), &std::pair<tensor::Device, std::size_t>::first);
        if (at == growth_.end())
            growth_.emplace_back(state.device(), state.nbytes());
        else
            at->second = engine::prefill_budget_add(at->second, state.nbytes());
    }

    bool empty() const noexcept { return entries_.empty(); }
    GraphRequest request() { return GraphRequest{GraphPhase::snapshot, &device_, std::move(growth_)}; }

    void save() {
        for (auto& entry : entries_) {
            const auto& value = entry.state->dense();
            entry.snapshot = device_ || !value.is_cuda() ? value.clone() : value.to(tensor::kCPU);
        }
    }

    void restore() const {
        for (const auto& entry : entries_) {
            if (entry.state->dense().data_ptr() != entry.address)
                throw std::runtime_error("graph capture changed recurrent storage");
            entry.state->dense().copy_(entry.snapshot);
        }
    }

    void clear() noexcept { entries_.clear(); }

  private:
    struct Entry {
        tensor::Tensor* state;
        tensor::DenseTensor snapshot;
        const void* address;
    };
    std::vector<Entry> entries_;
    std::vector<std::pair<tensor::Device, std::size_t>> growth_;
    bool device_ = true;
};

struct BatchGraphScope {
    DecodeStream& stream;
    std::unique_ptr<tyloi::Executor::Scope>& scope;
    std::span<const std::int64_t> layout;
};

template <class Output, class Forward, class Restore>
StepSequence<bool>
record_forward(DecodeWindow& window, Output& output, Forward forward, Restore restore,
               std::function<void()> release_warm = {}, std::function<void()> release_restored_state = {},
               std::size_t routed_upload_bytes = 0, std::optional<BatchGraphScope> batch = std::nullopt) {
    const tensor::Device device{tensor::kCUDA, current_stream().device_index()};
    std::vector<std::pair<tensor::Device, std::size_t>> pending;
    std::vector<std::pair<tensor::Device, std::size_t>> pinned;
    const auto* readout = batch ? VerificationReadout::current() : nullptr;
    const auto readout_rows = readout ? readout->rows() : 0;
    if (readout_rows) {
        pending.emplace_back(device, sizeof(std::int32_t));
        pending.emplace_back(tensor::Device{tensor::kCPU}, std::size_t(readout_rows) * 64 * sizeof(std::int64_t));
        add_graph_pinned_growth(&pinned, device, std::size_t(readout_rows) * 64 * sizeof(std::int64_t));
    }
    if (const auto bytes = window.routed_upload_growth(routed_upload_bytes)) {
        // Growing the packet keeps its old allocation live until replacement.
        pending.emplace_back(device, bytes);
        pending.emplace_back(tensor::Device{tensor::kCPU}, bytes);
        add_graph_pinned_growth(&pinned, device, bytes);
    }
    if (batch)
        batch->scope.reset();
    co_yield GraphRequest{GraphPhase::before_discovery, nullptr, std::move(pending), false, std::move(pinned)};
    if (batch)
        batch->scope = batch->stream.enter();
    if (readout_rows)
        window.prepare_verification_readout(readout_rows);
    std::unique_ptr<DecodeWindow::Capture> record;
    try {
        if (routed_upload_bytes)
            window.reserve_routed_upload(routed_upload_bytes, device);
        record = batch ? window.begin_capture(&batch->stream, batch->layout) : window.begin_capture();
        bool warm = record->needs_admission();
        for (;;) {
            if (warm) {
                output = {};
                if (release_warm)
                    release_warm();
                record->release_warm_outputs();
                const bool optional = record->needs_admission();
                bool admitted = true;
                record->pause();
                if (batch)
                    batch->scope.reset();
                const auto phase = record->admission_phase();
                // All executed passes have restored state. Final recording
                // only enqueues device work and no longer needs those copies.
                if (release_restored_state && record->prepare_recording())
                    release_restored_state();
                co_yield GraphRequest{phase, optional ? &admitted : nullptr, record->growth(), true};
                if (batch)
                    batch->scope = batch->stream.enter();
                record->resume(admitted);
            }
            if (!record->next())
                break;
            std::exception_ptr failure;
            try {
                if constexpr (std::is_void_v<std::invoke_result_t<Forward>>)
                    forward();
                else
                    output = forward();
                if (readout_rows) {
                    if constexpr (std::is_same_v<Output, tensor::Tensor> || std::is_same_v<Output, tensor::DenseTensor>)
                        window.record_verification_readout(tensor::Tensor{output});
                    else if constexpr (requires { output.decoded.logits; })
                        window.record_verification_readout(output.decoded.logits);
                    else if constexpr (requires { output.lanes; }) {
                        std::vector<tensor::Tensor> logits;
                        for (const auto& lane : output.lanes)
                            if (lane.logits)
                                logits.push_back(lane.logits);
                        if (!logits.empty()) {
                            std::vector<tensor::DenseTensor> rows;
                            for (const auto& values : logits)
                                rows.push_back(values.dense().reshape({-1, values.size(-1)}));
                            window.record_verification_readout(cuda::cat(rows, 0));
                        }
                    }
                }
                warm = record->finish();
            } catch (...) {
                failure = std::current_exception();
            }
            if (failure) {
                if (!record->retry(failure))
                    std::rethrow_exception(failure);
                warm = true;
            }
            restore();
        }
        record->complete();
        if constexpr (std::is_same_v<Output, tensor::Tensor>)
            window.retain_result(output);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            std::rethrow_exception(failure);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "runtime_decode_record_failure error=%s\n", error.what());
        } catch (...) {
            std::fprintf(stderr, "runtime_decode_record_failure error=unknown\n");
        }
        record.reset();
        try {
            restore();
        } catch (...) {
        }
        std::rethrow_exception(failure);
    }
    co_yield true;
}

template <class Output, class Forward, class Restore>
StepSequence<bool>
record_batch_forward(DecodeWindow& window, DecodeStream& stream, std::unique_ptr<tyloi::Executor::Scope>& scope,
                     Output& output, Forward forward, Restore restore, std::span<const std::int64_t> layout = {},
                     std::function<void()> release_warm = {}, std::function<void()> release_restored_state = {},
                     std::size_t routed_upload_bytes = 0) {
    return record_forward(window, output, std::move(forward), std::move(restore), std::move(release_warm),
                          std::move(release_restored_state), routed_upload_bytes,
                          BatchGraphScope{stream, scope, layout});
}

} // namespace tyloi::cuda
