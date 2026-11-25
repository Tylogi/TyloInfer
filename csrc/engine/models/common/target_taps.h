#pragma once

#include "engine/ops/ops.h"

#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace tyloi::models {

class TargetTaps {
public:
    TargetTaps(std::span<const std::int64_t> layers, std::int64_t streams, Device device)
        : layers_(layers), streams_(streams), device_(device), values_(layers.size()) {}

    bool contains(std::int64_t layer) const {
        return std::binary_search(layers_.begin(), layers_.end(), layer);
    }

    void capture(std::int64_t layer, const Tensor& hidden) {
        if (!contains(layer)) return;
        const auto slot = std::lower_bound(layers_.begin(), layers_.end(), layer) - layers_.begin();
        ops::DeviceScope scope(device_);
        auto value = ops::cast(ops::copy(hidden, device_), kFloat32);
        if (streams_ != 1)
            value = ops::mean(ops::reshape(value, {hidden.size(0), hidden.size(1), streams_, -1}), 2);
        values_[slot] = ops::contiguous(value);
    }

    Tensor finish(Tensor fallback) {
        if (layers_.empty()) return fallback;
        if (!(std::all_of(values_.begin(), values_.end(),
            [](const Tensor& value) { return value.defined(); })))
            throw std::runtime_error("draft target hidden states were not fully captured");
        ops::DeviceScope scope(device_);
        return ops::contiguous(ops::cat(values_, -1));
    }

private:
    std::span<const std::int64_t> layers_;
    std::int64_t streams_;
    Device device_;
    std::vector<Tensor> values_;
};

} // namespace tyloi::models
