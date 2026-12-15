#pragma once

#include "backend.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/attention/launch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda {

inline ::tyloi::DenseTensor vision_non_causal_attention(
        ::tyloi::DenseTensor query, ::tyloi::DenseTensor key,
        ::tyloi::DenseTensor value,
        MfqOptional<::tyloi::DenseTensor> additive_mask, double scale) {
    auto scores = ::tyloi::cuda::matmul(query, key.transpose(-2, -1)) * scale;
    if (additive_mask.has_value()) {
        scores = scores + additive_mask.value().to(scores.scalar_type());
    }
    auto probabilities = ::tyloi::cuda::softmax(scores, -1).to(value.scalar_type());
    return ::tyloi::cuda::matmul(probabilities, value).contiguous();
}

} // namespace tyloi::cuda

namespace tyloi::cuda::vision {

using DenseTensor = ::tyloi::DenseTensor;

inline DenseTensor apply_axial_rope(
    const DenseTensor& input,
    const std::vector<std::int32_t>& positions,
    double theta) {
    if (input.dim() != 3 || input.size(0) <= 0 ||
        input.size(2) <= 0 || input.size(2) % 4 != 0 ||
        positions.size() != static_cast<std::size_t>(input.size(0) * 2)) {
        throw std::runtime_error("vision axial RoPE geometry mismatch");
    }
    const std::int64_t tokens = input.size(0);
    const std::int64_t head_dim = input.size(2);
    const std::int64_t half = head_dim / 2;
    const std::int64_t frequencies = half / 2;
    std::vector<float> cosine(static_cast<std::size_t>(tokens * head_dim));
    std::vector<float> sine(cosine.size());
    for (std::int64_t token = 0; token < tokens; ++token) {
        for (int axis = 0; axis < 2; ++axis) {
            const float position = static_cast<float>(
                positions[static_cast<std::size_t>(token * 2 + axis)]);
            for (std::int64_t index = 0; index < frequencies; ++index) {
                const float inverse = std::pow(
                    static_cast<float>(theta),
                    -static_cast<float>(2 * index) /
                        static_cast<float>(half));
                const float angle = position * inverse;
                const std::int64_t column = axis * frequencies + index;
                for (int repeat = 0; repeat < 2; ++repeat) {
                    const auto offset = static_cast<std::size_t>(
                        token * head_dim + repeat * half + column);
                    cosine[offset] = std::cos(angle);
                    sine[offset] = std::sin(angle);
                }
            }
        }
    }
    const auto cpu = ::tyloi::TensorOptions()
                         .dtype(::tyloi::kFloat32)
                         .device(::tyloi::kCPU);
    auto cos = ::tyloi::cuda::tensor(cosine, cpu)
                   .reshape({tokens, 1, head_dim})
                   .to(input.device());
    auto sin = ::tyloi::cuda::tensor(sine, cpu)
                   .reshape({tokens, 1, head_dim})
                   .to(input.device());
    auto source = input.to(::tyloi::kFloat32);
    auto first = source.narrow(-1, 0, half);
    auto second = source.narrow(-1, half, half);
    auto rotated = ::tyloi::cuda::cat({-second, first}, -1);
    return (source * cos + rotated * sin)
        .to(input.scalar_type())
        .contiguous();
}

inline DenseTensor segmented_attention(
    const DenseTensor& query,
    const DenseTensor& key,
    const DenseTensor& value,
    const std::vector<std::int32_t>& lengths) {
    if (query.dim() != 3 || query.sizes() != key.sizes() || query.sizes() != value.sizes() ||
        query.size(1) <= 0 || query.size(2) <= 0)
        throw std::invalid_argument("vision attention requires matching [patches, heads, width] tensors");
    std::int64_t remaining = query.size(0);
    for (const auto length : lengths) {
        if (length <= 0 || length > remaining)
            throw std::invalid_argument("vision attention segment is invalid");
        remaining -= length;
    }
    if (lengths.empty() || remaining)
        throw std::invalid_argument("vision attention segments do not cover every patch");

    const auto context = default_context(query.get_device());
    const double scale = 1.0 / std::sqrt(static_cast<double>(query.size(2)));
    std::vector<DenseTensor> outputs;
    outputs.reserve(lengths.size());
    std::int64_t offset = 0;
    for (const auto length : lengths) {
        const auto segment = [offset, length](const DenseTensor& input) {
            return input.narrow(0, offset, length).transpose(0, 1).unsqueeze(0).contiguous().to(kFloat16);
        };
        auto q = segment(query);
        auto k = segment(key);
        auto v = segment(value);
        // Price one independent segment, including scores, softmax and scaling scratch.
        const auto rows = std::size_t(length) * query.size(1);
        const auto fits = [&] {
            if (rows > SIZE_MAX / sizeof(std::uint16_t) / length) return false;
            const auto bytes = rows * length * sizeof(std::uint16_t);
            const std::vector<std::size_t> allocations{bytes, bytes, bytes, q.nbytes()};
            // An idle pool can exceed the process limit after a budget change.
            const auto budget = context->memory_stats();
            const auto limit = budget.limit ? budget.limit - std::min(budget.limit, budget.allocated) : SIZE_MAX;
            const auto reusable = std::min(limit, context->reusable_workspace_bytes());
            return context->workspace_allocations_fit(allocations, reusable) ||
                   (reusable < limit && context->workspace_allocations_fit(
                       allocations, reusable + std::min(limit - reusable, context->available_memory())));
        };
        auto attended = fits() ? vision_non_causal_attention(q, k, v, mfq_nullopt, scale)
                               : attention_cuda(q, k, v, scale, false);
        outputs.push_back(attended.index({0}).transpose(0, 1).contiguous());
        offset += length;
    }
    return outputs.size() == 1
        ? outputs.front()
        : ::tyloi::cuda::cat(outputs, 0);
}

} // namespace tyloi::cuda::vision

namespace tyloi::cuda::ops {
inline tyloi::DenseTensor attention(tyloi::DenseTensor query, tyloi::DenseTensor key, tyloi::DenseTensor value,
                             const std::optional<tyloi::DenseTensor>& mask, double scale) {
    std::optional<MfqCudaGuard> guard;
    if (query.is_cuda()) guard.emplace(query.device().index);
    return vision_non_causal_attention(query, key, value, mask, scale);
}
inline tyloi::DenseTensor axial_rope(tyloi::DenseTensor input, const std::vector<std::int32_t>& positions, double theta) {
    MfqCudaGuard guard(input.device().index);
    return vision::apply_axial_rope(input, positions, theta);
}
inline tyloi::DenseTensor segmented_attention(tyloi::DenseTensor query, tyloi::DenseTensor key, tyloi::DenseTensor value,
                                       const std::vector<std::int32_t>& lengths) {
    MfqCudaGuard guard(query.device().index);
    return vision::segmented_attention(query, key,
                                       value, lengths);
}
}
