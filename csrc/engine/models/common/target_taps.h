#pragma once

#include "engine/ops/ops.h"
#include "target_tap_plan.h"

#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace tyloi::models {

class TargetTaps {
  public:
    TargetTaps(std::span<const std::int64_t> layers, TargetTapStreams streams, tensor::Device device)
        : layers_(layers), streams_(streams), device_(device), values_(layers.size()) {}

    explicit operator bool() const noexcept { return !layers_.empty(); }

    bool contains(std::int64_t layer, TargetTapSource source = TargetTapSource::layer_output) const {
        return source == streams_.source && selected(layer);
    }

    bool selected(std::int64_t layer) const { return std::binary_search(layers_.begin(), layers_.end(), layer); }

    void capture(std::int64_t layer, const tensor::Tensor& hidden) {
        if (!selected(layer))
            return;
        const auto slot = std::lower_bound(layers_.begin(), layers_.end(), layer) - layers_.begin();
        ops::DeviceScope scope(device_);
        values_[slot] = ops::contiguous(ops::mean_groups(ops::copy(hidden, device_), streams_.count));
        ops::schedule(values_[slot]);
    }

    tensor::Tensor finish(tensor::Tensor fallback) {
        if (layers_.empty())
            return fallback;
        if (!(std::all_of(values_.begin(), values_.end(), [](const tensor::Tensor& value) { return value.defined(); })))
            throw std::runtime_error("draft target hidden states were not fully captured");
        ops::DeviceScope scope(device_);
        return ops::contiguous(ops::cat(values_, -1));
    }

  private:
    std::span<const std::int64_t> layers_;
    TargetTapStreams streams_;
    tensor::Device device_;
    std::vector<tensor::Tensor> values_;
};

// Prefill retains at most one context window per request. Verification
// retains every candidate until the accepted prefix is known.
class PackedTargetTaps {
  public:
    PackedTargetTaps(std::span<const std::int64_t> layers, TargetTapStreams streams, tensor::Device device,
                     std::span<const std::int64_t> offsets, std::int64_t tail,
                     std::span<const std::uint8_t> selected = {})
        : taps_(layers, streams, device), source_(offsets) {
        if (!taps_ || !tail)
            return;
        if (source_.size() < 2 || (!selected.empty() && selected.size() + 1 != source_.size()))
            throw std::invalid_argument("invalid packed target tap layout");
        offsets_.reserve(source_.size());
        offsets_.push_back(0);
        for (std::size_t row = 0; row + 1 < source_.size(); ++row) {
            const auto count = source_[row + 1] - source_[row];
            const bool keep = selected.empty() || selected[row];
            offsets_.push_back(offsets_.back() + (keep ? std::min(count, tail) : 0));
        }
        if (offsets_.back() == source_.back())
            offsets_.clear();
    }

    explicit operator bool() const noexcept { return bool(taps_); }
    bool contains(std::int64_t layer, TargetTapSource source = TargetTapSource::layer_output) const {
        return taps_.contains(layer, source);
    }

    void capture(std::int64_t layer, const tensor::Tensor& hidden) {
        if (!taps_.selected(layer))
            return;
        if (offsets_.empty()) {
            taps_.capture(layer, hidden);
            return;
        }
        std::vector<tensor::Tensor> rows;
        rows.reserve(offsets_.size() - 1);
        for (std::size_t row = 0; row + 1 < offsets_.size(); ++row) {
            const auto end = source_[row + 1];
            const auto count = offsets_[row + 1] - offsets_[row];
            if (count)
                rows.push_back(ops::slice(hidden, 1, end - count, end));
        }
        taps_.capture(layer, rows.size() == 1 ? rows.front() : ops::cat(rows, 1));
    }

    tensor::Tensor finish(tensor::Tensor fallback = {}) { return taps_.finish(std::move(fallback)); }
    tensor::Tensor row(const tensor::Tensor& packed, std::size_t index) const {
        const auto offsets = offsets_.empty() ? source_ : std::span<const std::int64_t>(offsets_);
        if (offsets[index] == offsets[index + 1])
            return {};
        return ops::slice(packed, 1, offsets[index], offsets[index + 1]);
    }

  private:
    TargetTaps taps_;
    std::span<const std::int64_t> source_;
    std::vector<std::int64_t> offsets_;
};

} // namespace tyloi::models
