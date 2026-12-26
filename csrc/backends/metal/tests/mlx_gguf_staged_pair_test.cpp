#include "engine/backends/metal/native/kernel.h"
#include "engine/backends/metal/ops/gguf/mlx_gguf_prefill.h"
#include "engine/backends/metal/ops/gguf/mlx_gguf_staged.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace mlx::core;
using namespace tyloi::metal;

MlxGgufWeight make_weight(std::string_view name, ggml_type type, int experts, int outputs, int width, unsigned seed) {
    std::vector<std::uint8_t> bytes(ggml_row_size(type, width) * outputs * experts);
    std::mt19937 random(711 + int(type) + seed);
    for (auto& byte : bytes)
        byte = std::uint8_t(random());
    for (std::size_t offset = 0; offset < bytes.size(); offset += ggml_type_size(type)) {
        constexpr float scale = .00025f;
        const auto d = ggml_fp32_to_fp16(scale * (.75f + float(random() % 19) / 16.f));
        std::memcpy(bytes.data() + offset, &d, sizeof(d));
        if (type == GGML_TYPE_Q4_K) {
            const auto minimum = ggml_fp32_to_fp16(scale * (.5f + float(random() % 23) / 16.f));
            std::memcpy(bytes.data() + offset + sizeof(d), &minimum, sizeof(minimum));
        }
    }
    return MlxGgufWeight::from_bytes(name, bytes, {experts, outputs, width});
}

void check_pair(int width, int intermediate, int routes) {
    const int experts = 2 * routes;
    const std::array reference_weights{
        make_weight("GGUF_IQ2_XXS", GGML_TYPE_IQ2_XXS, experts, intermediate, width, 17),
        make_weight("GGUF_IQ2_XXS", GGML_TYPE_IQ2_XXS, experts, intermediate, width, 197),
        make_weight("GGUF_Q4_K", GGML_TYPE_Q4_K, experts, width, intermediate, 791),
    };
    auto weights = reference_weights;
    for (auto& weight : weights) {
        MlxGgufStagedPrefill::prepare(weight);
        if (!weight.has_staged_planes())
            throw std::runtime_error("paired FFN fixture requires staged weight planes");
    }
    const bool use_grouped_reference = gguf_expert_prefill_available(zeros({7, width}, float16));
    for (const auto dtype : {bfloat16, float16}) {
        const auto input = reshape(astype(sin(arange(2 * width, float32) * .013f), dtype), {2, width});
        for (const int offset : {0, routes / 2, routes}) {
            const auto ranks = arange(routes, int32);
            const auto ids = reshape(concatenate({ranks, array(offset + routes - 1, int32) - ranks}), {2, routes});
            const auto probabilities = softmax(reshape(arange(2 * routes, float32) * .037f, {2, routes}), -1);
            const auto grouped = [&]() -> std::optional<MlxGgufPrefillPlan> {
                if (!use_grouped_reference)
                    return std::nullopt;
                return MlxGgufPrefillPlan::from_topk(input, ids, experts, 8);
            }();
            for (const float limit : {0.f, .125f}) {
                const auto actual = gguf_routed_ffn(weights, input, ids, probabilities, limit, true);
                if (kernel_key(actual.primitive()).find("tinfer_gguf_planes_down_pair_reduce") == std::string::npos)
                    throw std::runtime_error("paired FFN fixture missed the pair kernel");
                const auto expected =
                    grouped
                        ? grouped->down(weights[2], grouped->gate_up(weights[0], weights[1], nullptr, nullptr, limit),
                                        probabilities)
                        : gguf_routed_ffn(reference_weights, input, ids, probabilities, limit);
                if (actual.shape() != expected.shape() || actual.dtype() != dtype)
                    throw std::runtime_error("paired FFN output shape or dtype mismatch");
                const float error = max(abs(astype(actual, float32) - astype(expected, float32))).item<float>();
                const float scale = max(abs(astype(expected, float32))).item<float>();
                const float tolerance = dtype == bfloat16 ? .025f : .003f;
                if (!std::isfinite(error) || error > tolerance * std::max(.01f, scale))
                    throw std::runtime_error("paired FFN numeric mismatch: " + std::to_string(error));
            }
        }
    }
}
} // namespace

int main() {
    try {
        set_default_device(Device::gpu);
        check_pair(1536, 1536, 16);
        check_pair(512, 768, 7);
        std::cout << "paired routed GGUF FFN passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
