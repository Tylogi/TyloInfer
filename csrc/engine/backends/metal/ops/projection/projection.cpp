#include "projection.h"

#include "dense.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/tensor.h"
#include "engine/backends/metal/native/encoded.h"
#include "backends/metal/runtime/mlx_tensor.h"
#include "backends/metal/runtime/mlx_projection_batch.h"
#include "engine/backends/metal/ops/ffn/projection.h"
#include "engine/backends/metal/ops/norm/rms.h"
#include "engine/backends/metal/ops/gguf/native/mlx_native_gguf.h"

#include <mlx/mlx.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tyloi::metal {

struct PreparedProjectionGroup {
    MlxProjectionBatch batch;
    // The tensors own the plan. Weak identities avoid retaining model weights
    // through a global cache or forming a tensor/plan ownership cycle.
    std::vector<std::weak_ptr<TensorImpl>> sources;
    std::vector<std::uintptr_t> array_ids;

    explicit PreparedProjectionGroup(std::span<const Tensor> weights)
        : batch([&] {
              std::vector<MlxLinear> linears;
              linears.reserve(weights.size());
              for (const auto& weight : weights)
                  linears.push_back(ffn_projection(weight));
              std::vector<const MlxLinear*> refs;
              for (const auto& linear : linears)
                  refs.push_back(&linear);
              return MlxProjectionBatch(std::move(refs));
          }()) {}

    bool matches(std::span<const Tensor> weights) const {
        if (weights.size() != sources.size())
            return false;
        for (std::size_t i = 0; i < weights.size(); ++i)
            if (sources[i].lock() != weights[i].implementation() ||
                (!weights[i].is_encoded() && array_ids[i] != as_array(weights[i]).id()))
                return false;
        return true;
    }
};

namespace ops {
namespace {

const PreparedProjectionGroup* prepared(std::span<const Tensor> weights) {
    for (const auto& weight : weights) {
        const auto* encoded = weight.representation<encoding::MetalTensor>();
        const auto group = encoded ? encoded->projection_group() : metal::projection_group(weight);
        if (group && group->matches(weights))
            return group.get();
    }
    return nullptr;
}

const mlx::core::array& input(const Tensor& value) {
    if (!value.defined() || value.device() != Device{DeviceType::metal, 0} || value.is_encoded())
        throw std::invalid_argument("projection requires a defined, unencoded Metal 0 tensor");
    return metal::as_array(value);
}

bool floating(mlx::core::Dtype type) {
    return type == mlx::core::float16 || type == mlx::core::bfloat16 || type == mlx::core::float32;
}

mlx::core::Stream gpu_stream() { return mlx::core::default_stream(mlx::core::Device::gpu); }

} // namespace

Tensor project_swiglu(const Tensor& value, std::span<const Tensor> weights, double limit) {
    if (weights.size() != 2)
        throw std::invalid_argument("SwiGLU requires gate and up projections");
    if (const auto* group = prepared(weights))
        return metal::tensor(group->batch.swiglu(input(value), float(limit)));
    const auto gate = ffn_projection(weights[0]), up = ffn_projection(weights[1]);
    return metal::tensor(MlxProjectionBatch({&gate, &up}).swiglu(input(value), float(limit)));
}

std::optional<Tensor> project_ffn(const Tensor& value, std::span<const Tensor> weights, const Tensor& down,
                                  const Tensor& norm, double eps, double offset) {
    if (weights.size() != 2)
        return std::nullopt;
    std::array<const MlxNativeGgufWeight*, 3> native{};
    const std::array projections{weights[0], weights[1], down};
    for (std::size_t i = 0; i < projections.size(); ++i) {
        const auto* encoded = projections[i].representation<encoding::MetalTensor>();
        const auto* gguf = encoded ? encoded->linear().gguf_weight_ref() : nullptr;
        if (!gguf || gguf->has_hadamard() || !gguf->native_weight_ref())
            return std::nullopt;
        native[i] = gguf->native_weight_ref();
    }
    auto source = value;
    if (norm) {
        const auto rows = value.numel() / value.size(-1);
        const auto dtype = value.scalar_type() == kFloat16 && rows <= 8 ? kBFloat16 : value.scalar_type();
        source = rms_norm(value, norm, eps, offset, dtype);
    }
    return metal::tensor(mlx_native_gguf_ffn(*native[0], *native[1], *native[2], input(source),
                                             norm ? std::optional(input(value).dtype()) : std::nullopt));
}

std::vector<Tensor> project_group_rms(const Tensor& value, const Tensor& norm, std::span<const Tensor> weights,
                                      double eps, double offset, Tensor& normalized) {
    const auto* group = prepared(weights);
    if (!group)
        return {};
    const auto rows = value.numel() / value.size(-1);
    const bool bf16 = value.scalar_type() == kFloat16 && rows <= 8 && group->batch.bfloat_input();
    normalized = rms_norm(value, norm, eps, offset, bf16 ? kBFloat16 : value.scalar_type());
    std::vector<Tensor> result;
    for (auto& output :
         group->batch.project(input(normalized), bf16 ? std::optional(input(value).dtype()) : std::nullopt))
        result.push_back(metal::tensor(std::move(output)));
    return result;
}

Tensor project(const Tensor& value, const Tensor& weight) {
    if (const auto* encoded = weight.representation<encoding::MetalTensor>())
        return metal::tensor(encoded->linear()(input(value)));
    return dense_project(value, weight);
}

Tensor embedding(const Tensor& ids, const Tensor& weight, ScalarType dtype) {
    const auto target = metal::dtype(dtype);
    if (!floating(target))
        throw std::invalid_argument("Metal embedding output must be floating point");
    if (const auto* encoded = weight.representation<encoding::MetalTensor>()) {
        const auto selected = ids.is_cpu() ? metal::copy(ids, Device{DeviceType::metal, 0}) : ids;
        return metal::tensor(encoded->embedding()(input(selected), target));
    }
    if (!floating(input(weight).dtype()))
        throw std::invalid_argument("Metal embedding requires floating weights");
    return cast(dense_embedding(ids, weight), dtype);
}

Tensor linear(const Tensor& value, const Tensor& weight, const Tensor& bias) {
    const auto& source = input(value);
    auto projected = project(value, weight);
    auto output = input(projected);
    const auto stream = gpu_stream();
    if (bias.defined())
        output = mlx::core::add(output, mlx::core::astype(input(bias), output.dtype(), stream), stream);
    return metal::tensor(mlx::core::contiguous(mlx::core::astype(output, source.dtype(), stream), false, stream));
}

Tensor affine(const Tensor& value, const Tensor& weight, const Tensor& bias) {
    auto projected = project(value, weight);
    if (!bias.defined())
        return projected;
    const auto& output = input(projected);
    const auto stream = gpu_stream();
    return metal::tensor(mlx::core::add(output, mlx::core::astype(input(bias), output.dtype(), stream), stream));
}

Tensor project(const Tensor& value, const Tensor& weight, const Tensor& ids) {
    if (const auto* encoded = weight.representation<encoding::MetalTensor>()) {
        const auto* gguf = encoded->linear().gguf_weight_ref();
        if (!gguf)
            throw std::invalid_argument("routed encoded projection requires GGUF weights");
        return metal::tensor(gguf->routed_matmul(input(value), input(ids), value.dim() == 2));
    }
    const auto& x = input(value);
    const auto& w = input(weight);
    const auto& selected = input(ids);
    if (!floating(x.dtype()) || !floating(w.dtype()) || w.ndim() != 3 || selected.ndim() != 2 ||
        (selected.dtype() != mlx::core::int32 && selected.dtype() != mlx::core::int64) ||
        (x.ndim() != 2 && x.ndim() != 3) || x.shape(0) != selected.shape(0) || x.shape(x.ndim() - 1) != w.shape(2) ||
        (x.ndim() == 3 && x.shape(1) != selected.shape(1)))
        throw std::invalid_argument("invalid Metal routed projection geometry or dtype");
    const auto stream = gpu_stream();
    auto matrices = mlx::core::take(w, selected, 0, stream);
    auto source = mlx::core::astype(x, w.dtype(), stream);
    if (x.ndim() == 2)
        source = mlx::core::expand_dims(source, 1, stream);
    auto result = mlx::core::matmul(matrices, mlx::core::expand_dims(source, -1, stream), stream);
    return metal::tensor(mlx::core::squeeze(result, -1, stream));
}

Tensor head_project(const Tensor& value, const Tensor& weight) {
    const auto& x = input(value);
    const auto& w = input(weight);
    if (!floating(x.dtype()) || !floating(w.dtype()) || x.ndim() != 4 || w.ndim() != 3 || !x.size() ||
        x.shape(2) <= 0 || x.shape(3) <= 0 || x.shape(2) != w.shape(0) || x.shape(3) != w.shape(2))
        throw std::invalid_argument("invalid Metal head projection geometry or dtype");
    const auto stream = gpu_stream();
    auto source = mlx::core::expand_dims(mlx::core::astype(x, w.dtype(), stream), -1, stream);
    return metal::tensor(mlx::core::squeeze(mlx::core::matmul(w, source, stream), -1, stream));
}

std::vector<Tensor> prepare_projection_group(std::vector<Tensor> weights) {
    if (weights.size() < 2)
        return weights;
    auto group = std::make_shared<PreparedProjectionGroup>(weights);
    for (auto& weight : weights)
        if (const auto* encoded = weight.representation<encoding::MetalTensor>())
            weight = encoded->with_projection_group(group);
        else
            weight = metal::with_projection_group(weight, group);
    for (const auto& weight : weights) {
        group->sources.push_back(weight.implementation());
        group->array_ids.push_back(weight.is_encoded() ? 0 : as_array(weight).id());
    }
    return weights;
}

bool grouped(std::span<const Tensor> weights) {
    const auto* group = prepared(weights);
    return group && group->batch.grouped_projection_count() > 0;
}

std::vector<Tensor> project_group(const Tensor& value, std::span<const Tensor> weights) {
    if (weights.empty())
        throw std::invalid_argument("empty projection group");
    std::vector<Tensor> outputs;
    outputs.reserve(weights.size());
    if (const auto* group = prepared(weights)) {
        for (auto& output : group->batch(input(value)))
            outputs.push_back(metal::tensor(std::move(output)));
        return outputs;
    }
    for (const auto& weight : weights)
        outputs.push_back(project(value, weight));
    return outputs;
}

std::vector<Tensor> project_group(const Tensor& value, std::span<const Tensor> weights, std::size_t prefix) {
    if (!prefix || prefix > weights.size())
        throw std::invalid_argument("invalid grouped projection prefix");
    auto outputs = project_group(value, weights);
    if (prefix > 1) {
        for (std::size_t i = 1; i < prefix; ++i)
            if (outputs[i].scalar_type() != outputs[0].scalar_type())
                outputs[i] = cast(outputs[i], outputs[0].scalar_type());
        auto combined = cat(std::span<const Tensor>(outputs.data(), prefix), -1);
        outputs.erase(outputs.begin(), outputs.begin() + prefix);
        outputs.insert(outputs.begin(), std::move(combined));
    }
    return outputs;
}

} // namespace ops
} // namespace tyloi::metal
