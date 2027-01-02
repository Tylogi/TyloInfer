#pragma once

#include "engine/models/qwen4/variant.h"

#include "engine/tensor/tensor.h"

#include <cstdint>
#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace tyloi::state::qsa {
struct Session;
}

namespace tyloi::models::qwen4 {

struct LayerSnapshot {
    tensor::Tensor keys, values, index;
    tensor::Tensor convolution, recurrent, ple_convolution;
    // Paged host tensors retain their original accelerator device.
    std::array<std::optional<tensor::Device>, 6> devices{};
    int64_t ple_batch = 0;
    std::vector<int64_t> ple_tokens;
    std::shared_ptr<const tyloi::state::qsa::Session> ram;

    template <class Visit> void tensors(const Visit& visit) const {
        if (keys)
            visit(keys);
        if (values)
            visit(values);
        if (index)
            visit(index);
        if (convolution)
            visit(convolution);
        if (recurrent)
            visit(recurrent);
        if (ple_convolution)
            visit(ple_convolution);
    }
};

struct Snapshot {
    Variant variant = Variant::released;
    std::vector<LayerSnapshot> layers;
    tensor::Tensor positions;
    std::optional<tensor::Device> positions_device;

    template <class Visit> void tensors(const Visit& visit) const {
        if (positions)
            visit(positions);
        for (const auto& layer : layers)
            layer.tensors(visit);
    }
};

struct MtpSnapshot {
    Variant variant = Variant::released;
    std::vector<LayerSnapshot> layers;
    std::vector<tensor::Tensor> positions;
    std::vector<int64_t> lengths;
    std::vector<std::optional<tensor::Device>> positions_devices;
    std::optional<tensor::Device> hidden_device;

    template <class Visit> void tensors(const Visit& visit) const {
        for (const auto& layer : layers)
            layer.tensors(visit);
        for (const auto& position : positions)
            if (position)
                visit(position);
    }
};

} // namespace tyloi::models::qwen4
