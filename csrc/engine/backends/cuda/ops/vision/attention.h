#pragma once

#include "backend.h"
#include "engine/tensor/indexing.h"
#include "engine/backends/cuda/ops/attention/launch.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tyloi::cuda::ops {

inline tensor::DenseTensor vision_attention(const tensor::DenseTensor& query, const tensor::DenseTensor& key,
                                            const tensor::DenseTensor& value, const tensor::DenseTensor* mask,
                                            double scale) {
    auto scores = cuda::matmul(query, key.transpose(-2, -1)) * scale;
    if (mask)
        scores = scores + mask->to(scores.scalar_type());
    auto probabilities = cuda::softmax(scores, -1).to(value.scalar_type());
    return cuda::matmul(probabilities, value).contiguous();
}

inline tensor::DenseTensor axial_rope(const tensor::DenseTensor& input, const std::vector<std::int32_t>& positions,
                                      double theta) {
    if (input.dim() != 3 || input.size(0) <= 0 || input.size(2) <= 0 || input.size(2) % 4 != 0 ||
        positions.size() != static_cast<std::size_t>(input.size(0) * 2)) {
        throw std::runtime_error("vision axial RoPE geometry mismatch");
    }
    MfqCudaGuard guard(input.device());
    const std::int64_t tokens = input.size(0);
    const std::int64_t head_dim = input.size(2);
    const std::int64_t half = head_dim / 2;
    const std::int64_t frequencies = half / 2;
    std::vector<float> cosine(static_cast<std::size_t>(tokens * head_dim));
    std::vector<float> sine(cosine.size());
    for (std::int64_t token = 0; token < tokens; ++token) {
        for (int axis = 0; axis < 2; ++axis) {
            const float position = static_cast<float>(positions[static_cast<std::size_t>(token * 2 + axis)]);
            for (std::int64_t index = 0; index < frequencies; ++index) {
                const float inverse =
                    std::pow(static_cast<float>(theta), -static_cast<float>(2 * index) / static_cast<float>(half));
                const float angle = position * inverse;
                const std::int64_t column = axis * frequencies + index;
                for (int repeat = 0; repeat < 2; ++repeat) {
                    const auto offset = static_cast<std::size_t>(token * head_dim + repeat * half + column);
                    cosine[offset] = std::cos(angle);
                    sine[offset] = std::sin(angle);
                }
            }
        }
    }
    const auto cpu = tensor::TensorOptions().dtype(tensor::kFloat32).device(tensor::kCPU);
    auto cos = ::tyloi::cuda::tensor(cosine, cpu).reshape({tokens, 1, head_dim}).to(input.device());
    auto sin = ::tyloi::cuda::tensor(sine, cpu).reshape({tokens, 1, head_dim}).to(input.device());
    auto source = input.to(tensor::kFloat32);
    auto first = source.narrow(-1, 0, half);
    auto second = source.narrow(-1, half, half);
    auto rotated = ::tyloi::cuda::cat({-second, first}, -1);
    return (source * cos + rotated * sin).to(input.scalar_type()).contiguous();
}

inline tensor::DenseTensor segmented_attention(const tensor::DenseTensor& query, const tensor::DenseTensor& key,
                                               const tensor::DenseTensor& value,
                                               const std::vector<std::int32_t>& lengths, bool mma_prefill) {
    if (query.dim() != 3 || query.sizes() != key.sizes() || query.sizes() != value.sizes() || query.size(1) <= 0 ||
        query.size(2) <= 0)
        throw std::invalid_argument("vision attention requires matching [patches, heads, width] tensors");
    std::int64_t remaining = query.size(0);
    for (const auto length : lengths) {
        if (length <= 0 || length > remaining)
            throw std::invalid_argument("vision attention segment is invalid");
        remaining -= length;
    }
    if (lengths.empty() || remaining)
        throw std::invalid_argument("vision attention segments do not cover every patch");

    MfqCudaGuard guard(query.device());
    const double scale = 1.0 / std::sqrt(static_cast<double>(query.size(2)));
    const auto width = query.size(2);
    const auto tile = attention_mma_bidirectional_width(width);
    int major = 0;
    if (mma_prefill && tile)
        TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, query.get_device()));
    const bool mma = major >= 7;
    std::vector<tensor::DenseTensor> outputs;
    outputs.reserve(lengths.size());
    std::int64_t offset = 0;
    for (const auto length : lengths) {
        const auto segment = [&](const tensor::DenseTensor& input) {
            auto view = input.narrow(0, offset, length).transpose(0, 1).unsqueeze(0);
            if (!mma || tile == width)
                return view.contiguous().to(tensor::kFloat16);
            auto padded = cuda::zeros({1, query.size(1), length, tile}, input.options().dtype(tensor::kFloat16));
            padded.narrow(-1, 0, width).copy_(view.to(tensor::kFloat16));
            return padded;
        };
        auto q = segment(query), k = segment(key), v = segment(value);
        if (mma) {
            // The kernel returns token-major output. Padding must not change the attention scale.
            auto output = attention_mma_bidirectional_cuda(q.to(tensor::kFloat32), k, v, scale);
            outputs.push_back(output.index({0}).narrow(-1, 0, width).to(tensor::kFloat16).contiguous());
        } else {
            auto attended = attention_cuda_supports_width(width) ? attention_cuda(q, k, v, scale, false)
                                                                 : vision_attention(q, k, v, nullptr, scale);
            outputs.push_back(attended.index({0}).transpose(0, 1).contiguous());
        }
        offset += length;
    }
    return outputs.size() == 1 ? outputs.front() : ::tyloi::cuda::cat(outputs, 0);
}

} // namespace tyloi::cuda::ops
