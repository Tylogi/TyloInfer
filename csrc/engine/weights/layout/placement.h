#pragma once

#include "engine/tensor/tensor.h"
#include "engine/tensor/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::weights {

enum class TensorParallelAxis {
    Mirrored,
    Output,
    Input,
};

struct TensorParallelSlice {
    int device = 0;
    int64_t begin = 0;
    int64_t end = 0;

    int64_t size() const { return end - begin; }
};

inline void require_parallel_weight(const std::vector<int64_t>& shape, int axis, int out, int neuron_len,
                                    const char* format) {
    if (shape.size() != 2 || axis != 0 || shape[0] != out || shape[1] != neuron_len) {
        throw std::runtime_error(std::string(format) + " tensor parallelism requires a row-major rank-2 weight");
    }
}

inline size_t peer_first_parallel_launch_index(size_t launch_position, size_t rank_count, size_t primary_rank = 0) {
    if (rank_count == 0 || launch_position >= rank_count || primary_rank >= rank_count) {
        throw std::runtime_error("parallel launch position or primary rank is out of range");
    }
    if (rank_count == 1) {
        return 0;
    }
    if (launch_position == rank_count - 1) {
        return primary_rank;
    }
    return launch_position < primary_rank ? launch_position : launch_position + 1;
}

inline std::vector<TensorParallelSlice> plan_tensor_parallel_slices(int64_t extent, int64_t granularity,
                                                                    const std::vector<int>& devices,
                                                                    const std::vector<double>& weights) {
    if (extent <= 0) {
        throw std::runtime_error("tensor-parallel extent must be positive");
    }
    if (granularity <= 0) {
        throw std::runtime_error("tensor-parallel granularity must be positive");
    }
    if (devices.empty()) {
        throw std::runtime_error("tensor-parallel device list must not be empty");
    }
    if (!weights.empty() && weights.size() != devices.size()) {
        throw std::runtime_error("tensor-parallel split count must match device count");
    }
    if (extent < static_cast<int64_t>(devices.size()) * granularity) {
        throw std::runtime_error("tensor-parallel extent is too small for the device count");
    }

    std::vector<double> normalized(devices.size(), 1.0 / static_cast<double>(devices.size()));
    if (!weights.empty()) {
        double sum = 0.0;
        for (double value : weights) {
            if (!std::isfinite(value) || value <= 0.0) {
                throw std::runtime_error("tensor-parallel split weights must be finite and positive");
            }
            sum += value;
        }
        for (size_t index = 0; index < weights.size(); ++index) {
            normalized[index] = weights[index] / sum;
        }
    }

    const size_t count = devices.size();
    std::vector<int64_t> boundaries(count + 1, 0);
    boundaries.back() = extent;
    double cumulative = 0.0;
    for (size_t index = 1; index < count; ++index) {
        cumulative += normalized[index - 1];
        const double target = cumulative * static_cast<double>(extent);
        int64_t boundary = static_cast<int64_t>(std::llround(target / static_cast<double>(granularity))) * granularity;
        const int64_t minimum = boundaries[index - 1] + granularity;
        const int64_t maximum = extent - static_cast<int64_t>(count - index) * granularity;
        boundaries[index] = std::clamp(boundary, minimum, maximum);
    }

    std::vector<TensorParallelSlice> result;
    result.reserve(count);
    for (size_t index = 0; index < count; ++index) {
        result.push_back({devices[index], boundaries[index], boundaries[index + 1]});
    }
    return result;
}

inline void validate_tensor_parallel_slices(const std::vector<TensorParallelSlice>& slices, int64_t extent,
                                            int64_t granularity) {
    if (slices.empty() || slices.front().begin != 0 || slices.back().end != extent) {
        throw std::runtime_error("tensor-parallel slices do not cover the full extent");
    }
    for (size_t index = 0; index < slices.size(); ++index) {
        const auto& slice = slices[index];
        if (slice.begin >= slice.end) {
            throw std::runtime_error("tensor-parallel slice must not be empty");
        }
        if (index > 0 && slices[index - 1].end != slice.begin) {
            throw std::runtime_error("tensor-parallel slices must be contiguous");
        }
        if (index + 1 < slices.size() && (slice.begin % granularity != 0 || slice.end % granularity != 0)) {
            throw std::runtime_error("interior tensor-parallel boundaries are misaligned");
        }
    }
}

struct ParallelConfig {
    std::vector<int> devices;
    std::vector<double> split;
    bool allow_duplicate_devices = false;

    bool enabled() const { return devices.size() > 1; }

    int primary_device() const { return devices.empty() ? 0 : devices.front(); }
};

struct LayerPlacementConfig {
    std::vector<int> devices;
    std::vector<double> split;
    std::vector<int> layer_devices;

    bool enabled() const { return devices.size() > 1; }

    int primary_device() const { return devices.empty() ? 0 : devices.front(); }

    void prepare(int64_t layers) {
        layer_devices.assign(static_cast<std::size_t>(layers), primary_device());
        if (!enabled())
            return;
        const auto slices = plan_tensor_parallel_slices(layers, 1, devices, split);
        for (const auto& slice : slices)
            for (int64_t layer = slice.begin; layer < slice.end; ++layer)
                layer_devices.at(static_cast<std::size_t>(layer)) = slice.device;
    }
    int device_for_layer(int64_t layer) const {
        if (layer < 0 || layer >= static_cast<int64_t>(layer_devices.size()))
            throw std::runtime_error("layer-placement index is outside the model");
        return layer_devices.at(static_cast<std::size_t>(layer));
    }
};

/** Plan contiguous slices with a granularity supported by the configured ranks. */
inline std::vector<TensorParallelSlice> plan_slices(std::int64_t extent, std::int64_t preferred_granularity,
                                                    const ParallelConfig& config) {
    if (!config.enabled())
        throw std::runtime_error("parallel slice planning requires at least two ranks");
    auto granularity = std::max<std::int64_t>(
        1, std::min<std::int64_t>(preferred_granularity, extent / static_cast<std::int64_t>(config.devices.size())));
    while (granularity > 1 && extent < static_cast<std::int64_t>(config.devices.size()) * granularity)
        granularity /= 2;
    auto slices = plan_tensor_parallel_slices(extent, granularity, config.devices, config.split);
    validate_tensor_parallel_slices(slices, extent, granularity);
    return slices;
}

struct Shape {
    std::int64_t rows, cols;
};
struct Placement {
    // Fixed compute devices and an additional type selected by each operation call.
    // This describes execution, not residency or accepted input devices.
    std::vector<tensor::Device> devices;
    std::optional<tensor::DeviceType> caller;
};

inline void check_placement(const Placement& placement, tensor::Device device) {
    if (placement.caller && *placement.caller == device.type)
        return;
    for (const auto& place : placement.devices)
        if (device == place)
            return;
    throw std::invalid_argument("projection weight and input devices do not match");
}

class ShardedTensor final : public tensor::TensorImpl {
  public:
    struct Shard {
        int device = 0;
        int64_t input_begin = 0;
        int64_t input_end = 0;
        int64_t output_begin = 0;
        int64_t output_end = 0;
        tensor::Tensor weight;
    };

    ShardedTensor(int64_t out, int64_t in, tensor::ScalarType dtype, TensorParallelAxis axis, std::vector<Shard> shards)
        : axis(axis), shards(std::move(shards)),
          view_(tensor::make_contiguous_view(
              nullptr, std::array<int64_t, 2>{out, in}, dtype,
              tensor::Device(tensor::kCUDA, this->shards.empty() ? 0 : this->shards.front().device))) {
        if (out <= 0 || in <= 0 || this->shards.empty() ||
            (axis != TensorParallelAxis::Input && axis != TensorParallelAxis::Output))
            throw std::invalid_argument("invalid sharded tensor geometry");
        int64_t end = 0;
        for (const auto& shard : this->shards) {
            if (!shard.weight || shard.weight.dim() != 2 || shard.device < 0 || shard.input_begin < 0 ||
                shard.input_end <= shard.input_begin || shard.input_end > in || shard.output_begin < 0 ||
                shard.output_end <= shard.output_begin || shard.output_end > out ||
                shard.weight.size(0) != shard.output_end - shard.output_begin ||
                shard.weight.size(1) < shard.input_end - shard.input_begin)
                throw std::invalid_argument("invalid sharded tensor shard");
            if (axis == TensorParallelAxis::Input) {
                if (shard.input_begin != end || shard.output_begin != 0 || shard.output_end != out)
                    throw std::invalid_argument("invalid input-axis shards");
                end = shard.input_end;
            } else {
                if (shard.output_begin != end || shard.input_begin != 0 || shard.input_end != in)
                    throw std::invalid_argument("invalid output-axis shards");
                end = shard.output_end;
            }
        }
        if (end != (axis == TensorParallelAxis::Input ? in : out))
            throw std::invalid_argument("shards do not cover tensor extent");
    }

    bool defined() const noexcept override {
        for (const auto& shard : shards)
            if (!shard.weight || !shard.weight.defined())
                return false;
        return true;
    }
    int64_t dim() const noexcept override { return 2; }
    int64_t numel() const override { return view_.numel(); }
    std::size_t nbytes() const override { return view_.nbytes(); }
    std::size_t backing_nbytes() const override { return tensor::backing_bytes(backings()); }
    int64_t size(int64_t dimension) const override { return view_.size(dimension); }
    tensor::ScalarType scalar_type() const noexcept override { return view_.scalar_type; }
    const tensor::Device& device() const noexcept override { return view_.device; }
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    std::vector<const tensor::DenseTensor*> buffers() const override {
        std::vector<const tensor::DenseTensor*> result;
        for (const auto& shard : shards) {
            if (!shard.weight)
                continue;
            auto part = shard.weight.buffers();
            result.insert(result.end(), part.begin(), part.end());
        }
        return result;
    }
    std::vector<std::shared_ptr<tensor::TensorStorage>> backings() const override {
        std::vector<std::shared_ptr<tensor::TensorStorage>> result;
        for (const auto& shard : shards) {
            if (!shard.weight)
                continue;
            auto part = shard.weight.backings();
            result.insert(result.end(), part.begin(), part.end());
        }
        return result;
    }
    void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const override {
        for (const auto& shard : shards)
            if (!shard.weight || shard.device != shards.front().device)
                throw std::invalid_argument("cannot record one stream for multiple devices");
        for (const auto& shard : shards)
            shard.weight.record_stream(stream, lifetime);
    }
    std::shared_ptr<tensor::TensorImpl> relocated(tensor::Device target) const override {
        if (!target.is_cuda())
            throw std::invalid_argument("sharded tensor relocation requires its CUDA device");
        for (const auto& shard : shards)
            if (shard.device != target.index)
                throw std::invalid_argument("cannot relocate shards assigned to different devices");
        auto moved = shards;
        for (auto& shard : moved)
            shard.weight = shard.weight.relocated(target);
        return std::make_shared<ShardedTensor>(size(0), size(1), scalar_type(), axis, std::move(moved));
    }

    TensorParallelAxis axis;
    std::vector<Shard> shards;

  private:
    tensor::TensorView view_;
};

} // namespace tyloi::weights
