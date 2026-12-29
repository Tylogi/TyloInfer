#include "mlx_transformer.h"
#include "mlx_hyper_connection.h"
#include "mlx_resident_budget.h"
#include "mlx_staged_attention.h"
#include "engine/backends/metal/native/kernel_prepare.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <mlx/mlx.h>
#include <mlx/fast_primitives.h>

namespace {

void require_close(float actual, float expected, float tolerance = 1e-4f) {
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error("transformer primitive mismatch: actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected));
    }
}

void require_array_close(const mlx::core::array& actual, const mlx::core::array& expected, float tolerance = 5e-4f) {
    using namespace mlx::core;
    if (actual.shape() != expected.shape()) {
        throw std::runtime_error("transformer array shape mismatch");
    }
    auto actual_f32 = contiguous(astype(actual, float32));
    auto expected_f32 = contiguous(astype(expected, float32));
    actual_f32.eval();
    expected_f32.eval();
    const auto* actual_values = actual_f32.data<float>();
    const auto* expected_values = expected_f32.data<float>();
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual_values[index]) || !std::isfinite(expected_values[index]) ||
            std::fabs(actual_values[index] - expected_values[index]) > tolerance)
            throw std::runtime_error("transformer array mismatch at " + std::to_string(index) +
                                     ": actual=" + std::to_string(actual_values[index]) +
                                     " expected=" + std::to_string(expected_values[index]));
        require_close(actual_values[index], expected_values[index], tolerance);
    }
}

int reference_mrope_axis(int pair, const std::vector<std::int64_t>& sections, bool interleaved) {
    if (sections.empty()) {
        return 0;
    }
    if (!interleaved) {
        if (pair < sections[0]) {
            return 0;
        }
        return pair < sections[0] + sections[1] ? 1 : 2;
    }
    const int residue = pair % 3;
    if (residue == 1 && pair < sections[1] * 3) {
        return 1;
    }
    if (residue == 2 && pair < sections[2] * 3) {
        return 2;
    }
    return 0;
}

std::vector<float> reference_mrope(const std::vector<float>& input, int tokens, int dimension,
                                   const std::vector<std::int32_t>& positions, int position_axes, int rotary_dimension,
                                   float base, const std::vector<std::int64_t>& sections, bool interleaved) {
    const int rows = static_cast<int>(input.size()) / dimension;
    const int half = rotary_dimension / 2;
    std::vector<float> output = input;
    for (int row = 0; row < rows; ++row) {
        const int token = row % tokens;
        for (int pair = 0; pair < half; ++pair) {
            const int axis = position_axes == 1 ? 0 : reference_mrope_axis(pair, sections, interleaved);
            const int position = positions[axis * tokens + token];
            const float frequency =
                std::pow(base, -2.0f * static_cast<float>(pair) / static_cast<float>(rotary_dimension));
            const float angle = static_cast<float>(position) * frequency;
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);
            const int first_index = row * dimension + pair;
            const int second_index = first_index + half;
            const float first = input[first_index];
            const float second = input[second_index];
            output[first_index] = first * cosine - second * sine;
            output[second_index] = second * cosine + first * sine;
        }
    }
    return output;
}

void test_runtime_rope_length_reuse() {
    using namespace mlx::core;
    std::optional<std::pair<std::string, std::string>> mrope_signature;
    std::optional<std::pair<std::string, std::string>> adjacent_signature;
    const auto check = [](const array& value, auto& previous) {
        const auto& primitive = value.primitive();
        if (std::string(primitive.name()) != "CustomKernel")
            throw std::runtime_error("RoPE must use a custom kernel");
        const auto state = static_cast<const fast::CustomKernel&>(primitive).state();
        const auto signature = std::pair{std::get<0>(state), std::get<1>(state)};
        if (previous && *previous != signature)
            throw std::runtime_error("RoPE recompiles for a different token count");
        previous = signature;
    };
    constexpr int heads = 3, dimension = 16, rotary = 12, pairs = rotary / 2;
    for (const int tokens : {17, 25, 30, 33, 43, 54, 69, 97}) {
        std::vector<float> values(tokens * heads * dimension);
        std::vector<std::int32_t> positions(tokens);
        for (std::size_t index = 0; index < values.size(); ++index)
            values[index] = float(int(index % 29) - 14) / 32.0f;
        for (int token = 0; token < tokens; ++token)
            positions[token] = 100 + token;
        const array input(values.begin(), Shape{1, heads, tokens, dimension});
        const auto rotated = tyloi::metal::apply_rope(input, array(positions.begin(), Shape{tokens}), rotary, 10000.0f);
        check(rotated, mrope_signature);
        const auto expected = reference_mrope(values, tokens, dimension, positions, 1, rotary, 10000.0f, {}, false);
        require_array_close(rotated, array(expected.begin(), input.shape()));
        std::vector<float> cosines(tokens * pairs), sines(tokens * pairs);
        for (int token = 0; token < tokens; ++token) {
            for (int pair = 0; pair < pairs; ++pair) {
                const float angle = float(positions[token]) * std::pow(10000.0f, -2.0f * float(pair) / float(rotary));
                cosines[token * pairs + pair] = std::cos(angle);
                sines[token * pairs + pair] = std::sin(angle);
            }
        }
        const array adjacent_input(values.begin(), Shape{1, tokens, heads, dimension});
        const array cosine(cosines.begin(), Shape{1, tokens, pairs});
        const array sine(sines.begin(), Shape{1, tokens, pairs});
        const auto adjacent = tyloi::metal::mlx_rope_adjacent(adjacent_input, rotary, cosine, sine);
        check(adjacent, adjacent_signature);
        auto adjacent_expected = values;
        for (int row = 0; row < tokens * heads; ++row) {
            const int token = row / heads;
            for (int pair = 0; pair < pairs; ++pair) {
                const int offset = row * dimension + dimension - rotary + 2 * pair;
                const float c = cosines[token * pairs + pair], s = sines[token * pairs + pair];
                adjacent_expected[offset] = values[offset] * c - values[offset + 1] * s;
                adjacent_expected[offset + 1] = values[offset] * s + values[offset + 1] * c;
            }
        }
        require_array_close(adjacent, array(adjacent_expected.begin(), adjacent_input.shape()));
    }
}

} // namespace

int main() {
    try {
        using namespace mlx::core;
        test_runtime_rope_length_reuse();
        for (int rows : {1, 6}) {
            auto residual = reshape(astype(sin(arange(0, rows * 12288, 1, float32)), bfloat16), {1, rows, 4, 3072});
            auto weight = reshape(cos(arange(0, 8 * 12288, 1, float32) * 0.013f) / 128.0f, {8, 12288});
            constexpr float eps = 1e-5f;
            auto expected =
                matmul(fast::rms_norm(reshape(astype(residual, float32), {1, rows, 12288}), std::nullopt, eps),
                       transpose(weight));
            auto fused = tyloi::metal::mlx_hyper_connection_decode_projection(residual, weight, eps);
            if (!fused)
                throw std::runtime_error("small Hy4 iHC projection was not fused");
            require_array_close(*fused, expected);
        }
        {
            const auto residual = reshape(astype(arange(0, 192, 1, float32) / 128.0f, bfloat16), {1, 3, 2, 32});
            const auto branch = astype(ones({1, 3, 32}), bfloat16);
            const auto gates = full({1, 3, 2}, array(0.25f));
            const auto mixing = broadcast_to(array({0.75f, 0.25f, 0.25f, 0.75f}, {1, 1, 2, 2}), {1, 3, 2, 2});
            const tyloi::metal::MlxHyperConnectionState state{branch, gates, mixing};
            const auto expected = matmul(astype(mixing, bfloat16), residual) +
                                  expand_dims(astype(gates, bfloat16), -1) * expand_dims(branch, -2);
            require_array_close(tyloi::metal::MlxHyperConnection::expand(residual, branch, state), expected);
        }
        for (const double factor : {2.0, 4.0}) {
            auto scaling = tyloi::metal::qwen_yarn_scaling({}, 262144, static_cast<int>(262144 * factor), 4.0);
            require_close(scaling.attention_factor, 1.0 + 0.1 * std::log(factor));
            for (const int tokens : {1, 2, 6, 17}) {
                constexpr int dimension = 96, rotary = 64;
                std::vector<float> source(tokens * dimension, 0.5f);
                std::vector<std::int32_t> positions(3 * tokens);
                for (int axis = 0; axis < 3; ++axis)
                    for (int token = 0; token < tokens; ++token)
                        positions[axis * tokens + token] = static_cast<int>(262144 * factor) - 32 + token - axis * 37;
                for (const bool interleaved : {false, true}) {
                    auto actual = tyloi::metal::apply_rope(array(source.begin(), Shape{1, 1, tokens, dimension}),
                                                           array(positions.begin(), Shape{3, tokens}), rotary, 1e7f,
                                                           {11, 11, 10}, interleaved, scaling);
                    actual.eval();
                    const auto* values = actual.data<float>();
                    const double low =
                        std::max(0.0, std::floor(rotary * std::log(262144.0 / (32 * 2 * std::acos(-1.0))) /
                                                 (2 * std::log(1e7))));
                    const double high =
                        std::min(double(rotary - 1),
                                 std::ceil(rotary * std::log(262144.0 / (2 * std::acos(-1.0))) / (2 * std::log(1e7))));
                    for (int token = 0; token < tokens; ++token)
                        for (int pair = 0; pair < rotary / 2; ++pair) {
                            const auto ramp = std::clamp((pair - low) / (high - low), 0.0, 1.0);
                            const float frequency = std::pow(1e7, -2.0 * pair / rotary) * (1 - ramp + ramp / factor);
                            const float angle =
                                positions[reference_mrope_axis(pair, {11, 11, 10}, interleaved) * tokens + token] *
                                frequency;
                            const auto cosine = std::cos(angle) * scaling.attention_factor;
                            const auto sine = std::sin(angle) * scaling.attention_factor;
                            require_close(values[token * dimension + pair], 0.5 * (cosine - sine), 5e-4f);
                            require_close(values[token * dimension + pair + rotary / 2], 0.5 * (cosine + sine), 5e-4f);
                        }
                    for (int token = 0; token < tokens; ++token)
                        for (int column = rotary; column < dimension; ++column)
                            require_close(values[token * dimension + column], 0.5f, 0.0f);
                }
            }
        }
        if (tyloi::metal::qwen_yarn_scaling({}, 262144, 262144, 4).enabled)
            throw std::runtime_error("native context unexpectedly enabled YaRN");
        bool limit_rejected = false;
        try {
            (void)tyloi::metal::qwen_yarn_scaling({}, 262144, 1048577, 4);
        } catch (const std::invalid_argument&) {
            limit_rejected = true;
        }
        if (!limit_rejected)
            throw std::runtime_error("YaRN context limit was not enforced");
        const auto empty_resources = tyloi::metal::MlxResourceTelemetry::snapshot();
        {
            tyloi::metal::MlxKvCache first(1, 2, 16, 4, 2, float16);
            first.reserve_append(1);
            tyloi::metal::MlxSequenceCache second(16, 4, float16);
            second.reset(1, 2);
            const auto bytes = first.key_storage().nbytes() + first.value_storage().nbytes() + second.storage_bytes();
            const auto live = tyloi::metal::MlxResourceTelemetry::snapshot();
            if (live.cache_bytes != empty_resources.cache_bytes + bytes || live.contexts != 1)
                throw std::runtime_error("shared cache resource accounting mismatch");
            auto saved = first.snapshot();
            auto checkpoint = first;
            first = checkpoint;
            auto moved = std::move(first);
            if (tyloi::metal::MlxResourceTelemetry::snapshot().cache_bytes != live.cache_bytes)
                throw std::runtime_error("snapshot or move duplicated resource accounting");
            second.clear();
            if (tyloi::metal::MlxResourceTelemetry::snapshot().cache_bytes !=
                live.cache_bytes - bytes + moved.key_storage().nbytes() + moved.value_storage().nbytes())
                throw std::runtime_error("cleared cache retained resource accounting");
        }
        if (tyloi::metal::MlxResourceTelemetry::snapshot().cache_bytes != empty_resources.cache_bytes)
            throw std::runtime_error("destroyed cache retained resource accounting");

        const tyloi::metal::MlxRmsNorm norm(array({0.0f, 0.0f}, Shape{2}), 1e-6f, 1.0f);
        if (!norm.weight().is_available())
            throw std::runtime_error("RMSNorm retained an unevaluated weight conversion");
        auto normalized = norm(array({3.0f, 4.0f}, Shape{1, 2}));
        normalized.eval();
        const auto* normalized_values = normalized.data<float>();
        const float inverse = 1.0f / std::sqrt(12.5f + 1e-6f);
        require_close(normalized_values[0], 3.0f * inverse);
        require_close(normalized_values[1], 4.0f * inverse);

        auto half_normalized = norm(astype(array({3.0f, 4.0f}, Shape{1, 2}), float16));
        if (half_normalized.dtype() != float16) {
            throw std::runtime_error("RMSNorm promoted FP16 activations to FP32");
        }
        auto half_normalized_f32 = astype(half_normalized, float32);
        half_normalized_f32.eval();
        const auto* half_normalized_values = half_normalized_f32.data<float>();
        require_close(half_normalized_values[0], 3.0f * inverse, 2e-3f);
        require_close(half_normalized_values[1], 4.0f * inverse, 2e-3f);

        std::vector<float> wide_input_values(4096);
        std::vector<float> wide_weight_values(4096);
        for (int index = 0; index < 4096; ++index) {
            wide_input_values[static_cast<std::size_t>(index)] = static_cast<float>((index * 37) % 257 - 128) / 31.0f;
            wide_weight_values[static_cast<std::size_t>(index)] = 0.75f + static_cast<float>((index * 13) % 41) / 97.0f;
        }
        const tyloi::metal::MlxRmsNorm wide_norm(array(wide_weight_values.begin(), Shape{4096}, float32), 1e-6f);
        const auto wide_input = astype(array(wide_input_values.begin(), Shape{1, 4096}, float32), float16);
        auto fused_wide = wide_norm(wide_input);
        auto reference_wide =
            astype(mlx::core::fast::rms_norm(wide_input, std::optional<array>(wide_norm.weight()), 1e-6f), float16);
        mlx::core::eval(fused_wide, reference_wide);
        const auto* fused_wide_bits = fused_wide.data<std::uint16_t>();
        const auto* reference_wide_bits = reference_wide.data<std::uint16_t>();
        for (int index = 0; index < 4096; ++index) {
            if (fused_wide_bits[index] != reference_wide_bits[index]) {
                throw std::runtime_error("fused FP16 RMSNorm changed element " + std::to_string(index));
            }
        }

        for (const int width : {1024, 1536, 3072, 5120, 6144, 7168, 8192})
            for (const float epsilon : {1e-6f, 1e-5f})
                for (const float amplitude : {0.f, .001f, 3.f}) {
                    const auto values =
                        astype(reshape(sin(arange(width, float32) * .017f) * amplitude, Shape{1, width}), float16);
                    const auto weights = cos(arange(width, float32) * .013f) * .1f + .9f;
                    const tyloi::metal::MlxRmsNorm norm(weights, epsilon);
                    const auto actual = norm(values);
                    const auto reference =
                        astype(fast::rms_norm(values, std::optional<array>(norm.weight()), epsilon), float16);
                    if (actual.dtype() != float16 || std::string(actual.primitive().name()) != "CustomKernel")
                        throw std::runtime_error("single-row FP16 RMSNorm missed the fused dispatch");
                    const auto converted = norm(values, bfloat16);
                    if (!all(view(converted, uint16) == view(astype(actual, bfloat16), uint16)).item<bool>())
                        throw std::runtime_error("fused RMSNorm BF16 output skipped FP16 rounding");
                    const float error =
                        sqrt(mean(square(astype(actual, float32) - astype(reference, float32)))).item<float>();
                    const float scale = sqrt(mean(square(astype(reference, float32)))).item<float>();
                    if (!std::isfinite(error) || error > 1e-4f * scale + 1e-7f)
                        throw std::runtime_error("generic fused FP16 RMSNorm differs from MLX");
                }
        {
            constexpr int width = 5120;
            const tyloi::metal::MlxRmsNorm norm(ones(Shape{width}, float32), 1e-6f);
            std::optional<std::pair<std::string, std::string>> previous;
            for (const int rows : {1, 2, 3, 4, 6, 8}) {
                const auto input =
                    astype(reshape(sin(arange(rows * width, float32) * .017f), Shape{1, rows, width}), float16);
                const auto actual = norm(input);
                const auto& primitive = static_cast<const fast::CustomKernel&>(actual.primitive());
                const auto state = primitive.state();
                const auto signature = std::pair{std::get<0>(state), std::get<1>(state)};
                if (previous && signature != *previous)
                    throw std::runtime_error("fused FP16 RMSNorm recompiles for row count");
                previous = signature;
                if (!all(view(norm(input, bfloat16), uint16) == view(astype(actual, bfloat16), uint16)).item<bool>())
                    throw std::runtime_error("fused RMSNorm BF16 rows changed bits");
                const auto reference =
                    astype(fast::rms_norm(input, std::optional<array>(norm.weight()), 1e-6f), float16);
                const float error =
                    sqrt(mean(square(astype(actual, float32) - astype(reference, float32)))).item<float>();
                if (!std::isfinite(error) || error > 1e-4f)
                    throw std::runtime_error("fused FP16 RMSNorm row dispatch differs");
                std::vector<array> separate;
                for (int row = 0; row < rows; ++row)
                    separate.push_back(norm(slice(input, Shape{0, row, 0}, Shape{1, row + 1, width})));
                if (!all(view(actual, uint16) == view(concatenate(separate, 1), uint16)).item<bool>())
                    throw std::runtime_error("fused FP16 RMSNorm changed independent row bits");
            }
        }

        for (const auto dtype : {float16, bfloat16, float32})
            for (const int width : {64, 513})
                for (const int rows : {1, 16}) {
                    const tyloi::metal::MlxRmsNorm norm(ones(Shape{width}, float32), 1e-5f);
                    const auto input =
                        astype(reshape(sin(arange(rows * width, float32) * .017f), Shape{rows, width}), dtype);
                    const auto reference = norm(input);
                    for (const auto output_dtype : {float16, bfloat16, float32}) {
                        const auto actual = norm(input, output_dtype);
                        const auto bits = output_dtype == float32 ? uint32 : uint16;
                        if (!all(view(actual, bits) == view(astype(reference, output_dtype), bits)).item<bool>())
                            throw std::runtime_error("RMSNorm fallback output cast changed bits");
                    }
                }

        const array rope_input({1.0f, 2.0f, 3.0f, 4.0f}, Shape{1, 1, 1, 4});
        auto rotated = tyloi::metal::apply_rope(rope_input, 4, 10000.0f, 0);
        rotated.eval();
        const auto* rotated_values = rotated.data<float>();
        for (int index = 0; index < 4; ++index) {
            require_close(rotated_values[index], index + 1.0f);
        }

        constexpr int mrope_tokens = 3;
        constexpr int mrope_dimension = 72;
        constexpr int mrope_rotary = 64;
        constexpr float mrope_base = 10000000.0f;
        const std::vector<std::int64_t> mrope_sections{
            11,
            11,
            10,
        };
        std::vector<float> mrope_input_values(mrope_tokens * mrope_dimension);
        for (std::size_t index = 0; index < mrope_input_values.size(); ++index) {
            mrope_input_values[index] = static_cast<float>(static_cast<int>(index % 13) - 6) * 0.125f;
        }
        const array mrope_input(mrope_input_values.begin(), Shape{1, 1, mrope_tokens, mrope_dimension});
        const std::vector<std::int32_t> text_positions{
            5,
            6,
            7,
        };
        const std::vector<std::int32_t> text_positions_3d{
            5, 6, 7, 5, 6, 7, 5, 6, 7,
        };
        const array text_position_array(text_positions.begin(), Shape{mrope_tokens});
        const array text_position_array_3d(text_positions_3d.begin(), Shape{3, mrope_tokens});
        auto text_fast = tyloi::metal::apply_rope(mrope_input, mrope_rotary, mrope_base, 5);
        auto text_explicit =
            tyloi::metal::apply_rope(mrope_input, text_position_array, mrope_rotary, mrope_base, mrope_sections, false);
        auto text_mrope_interleaved = tyloi::metal::apply_rope(mrope_input, text_position_array_3d, mrope_rotary,
                                                               mrope_base, mrope_sections, true);
        require_array_close(text_explicit, text_fast, 7e-4f);
        require_array_close(text_mrope_interleaved, text_fast, 7e-4f);

        const std::vector<std::int32_t> multimodal_positions{
            2, 7, 11, 13, 19, 23,
        };
        const array multimodal_position_array(multimodal_positions.begin(), Shape{3, 2});
        std::vector<float> multimodal_input_values(2 * mrope_dimension);
        for (std::size_t index = 0; index < multimodal_input_values.size(); ++index) {
            multimodal_input_values[index] = static_cast<float>(static_cast<int>(index % 11) - 5) * 0.2f;
        }
        const array multimodal_input(multimodal_input_values.begin(), Shape{1, 1, 2, mrope_dimension});
        auto contiguous_mrope = tyloi::metal::apply_rope(multimodal_input, multimodal_position_array, mrope_rotary,
                                                         mrope_base, mrope_sections, false);
        auto interleaved_mrope = tyloi::metal::apply_rope(multimodal_input, multimodal_position_array, mrope_rotary,
                                                          mrope_base, mrope_sections, true);
        const auto contiguous_expected_values =
            reference_mrope(multimodal_input_values, 2, mrope_dimension, multimodal_positions, 3, mrope_rotary,
                            mrope_base, mrope_sections, false);
        const auto interleaved_expected_values =
            reference_mrope(multimodal_input_values, 2, mrope_dimension, multimodal_positions, 3, mrope_rotary,
                            mrope_base, mrope_sections, true);
        require_array_close(contiguous_mrope,
                            array(contiguous_expected_values.begin(), Shape{1, 1, 2, mrope_dimension}), 7e-4f);
        require_array_close(interleaved_mrope,
                            array(interleaved_expected_values.begin(), Shape{1, 1, 2, mrope_dimension}), 7e-4f);
        bool layouts_differ = false;
        for (std::size_t index = 0; index < contiguous_expected_values.size(); ++index) {
            layouts_differ = layouts_differ ||
                             std::fabs(contiguous_expected_values[index] - interleaved_expected_values[index]) > 1e-3f;
        }
        if (!layouts_differ) {
            throw std::runtime_error("interleaved MRoPE did not differ from "
                                     "contiguous sections");
        }
        auto half_mrope = tyloi::metal::apply_rope(astype(multimodal_input, float16), multimodal_position_array,
                                                   mrope_rotary, mrope_base, mrope_sections, true);
        if (half_mrope.dtype() != float16) {
            throw std::runtime_error("MRoPE did not preserve FP16 activation dtype");
        }
        require_array_close(half_mrope, array(interleaved_expected_values.begin(), Shape{1, 1, 2, mrope_dimension}),
                            3e-3f);

        tyloi::metal::MlxKvCache cache(1, 1, 8, 2, 1, float32);
        cache.append(array({1.0f, 2.0f}, Shape{1, 1, 1, 2}), array({3.0f, 4.0f}, Shape{1, 1, 1, 2}));
        auto cached = cache.append(array({5.0f, 6.0f, 7.0f, 8.0f}, Shape{1, 1, 2, 2}),
                                   array({9.0f, 10.0f, 11.0f, 12.0f}, Shape{1, 1, 2, 2}));
        cached.first.eval();
        cached.second.eval();
        if (cache.position() != 3 || cache.capacity() < 3) {
            throw std::runtime_error("KV cache position/capacity mismatch");
        }
        const auto* cached_keys = cached.first.data<float>();
        const auto* cached_values = cached.second.data<float>();
        const float expected_cached_keys[] = {
            1.0f, 2.0f, 5.0f, 6.0f, 7.0f, 8.0f,
        };
        for (int index = 0; index < 6; ++index) {
            require_close(cached_keys[index], expected_cached_keys[index]);
        }
        const float expected_cached_values[] = {
            3.0f, 4.0f, 9.0f, 10.0f, 11.0f, 12.0f,
        };
        for (int index = 0; index < 6; ++index) {
            require_close(cached_values[index], expected_cached_values[index]);
        }
        cache.trim(1);
        auto rewritten =
            cache.append(array({13.0f, 14.0f}, Shape{1, 1, 1, 2}), array({15.0f, 16.0f}, Shape{1, 1, 1, 2}));
        rewritten.first.eval();
        rewritten.second.eval();
        if (cache.position() != 3) {
            throw std::runtime_error("KV cache trim did not rewind position");
        }
        require_close(rewritten.first.data<float>()[4], 13.0f);
        require_close(rewritten.first.data<float>()[5], 14.0f);
        require_close(rewritten.second.data<float>()[4], 15.0f);
        require_close(rewritten.second.data<float>()[5], 16.0f);
        {
            const auto position = cache.position();
            const auto capacity = cache.capacity();
            bool denied = false;
            tyloi::metal::MlxResidentBudgetScope scope([&](std::size_t bytes) {
                if (bytes == 0)
                    throw std::runtime_error("missing reservation size");
                throw std::runtime_error("test budget exhausted");
            });
            try {
                cache.append(zeros(Shape{1, 1, 4, 2}, float32), zeros(Shape{1, 1, 4, 2}, float32));
            } catch (const std::runtime_error&) {
                denied = true;
            }
            if (!denied || cache.position() != position || cache.capacity() != capacity)
                throw std::runtime_error("rejected KV growth mutated the live cache");
        }

        tyloi::metal::MlxSequenceCache sequence_cache(8, 2, float32);
        sequence_cache.reset(1, 1);
        sequence_cache.append(array({1.0f, 2.0f}, Shape{1, 1, 2}));
        auto sequence = sequence_cache.append(array({3.0f, 4.0f, 5.0f, 6.0f}, Shape{1, 2, 2}));
        sequence.first.eval();
        if (sequence.second != 1 || sequence_cache.position() != 3 || sequence.first.shape() != Shape{1, 3, 2}) {
            throw std::runtime_error("sequence cache append/growth mismatch");
        }
        const float expected_sequence[] = {
            1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
        };
        for (int index = 0; index < 6; ++index) {
            require_close(sequence.first.data<float>()[index], expected_sequence[index]);
        }
        auto sequence_view = sequence_cache.view();
        sequence_view.eval();
        if (sequence_view.shape() != Shape{1, 3, 2}) {
            throw std::runtime_error("sequence cache view mismatch");
        }
        tyloi::metal::MlxSequenceCache packed_cache(8, 2, uint32);
        packed_cache.reset(1, 1);
        const auto packed_rows = array({0xfe123456u, 0u, 0x80000000u, 0xffffffffu}, {1, 2, 2}, uint32);
        packed_cache.append(packed_rows);
        if (packed_cache.view().dtype() != uint32 || !all(packed_cache.view() == packed_rows).item<bool>())
            throw std::runtime_error("packed sequence-cache growth changed its bits");
        sequence_cache.trim(1);
        auto trimmed_sequence = sequence_cache.view();
        trimmed_sequence.eval();
        if (trimmed_sequence.shape() != Shape{1, 2, 2}) {
            throw std::runtime_error("sequence cache trimmed view mismatch");
        }
        sequence_cache.clear();
        if (sequence_cache.position() != 0) {
            throw std::runtime_error("sequence cache clear mismatch");
        }

        const auto relative = reshape(arange(0, 120, 1, float32), {2, 5, 3, 4});
        const auto sink_logits = reshape(astype(arange(0, 30, 1, float32) / 4.0f, bfloat16), {2, 5, 3});
        const std::vector<std::int32_t> positions{19, 20, 21, 12, 14, 18};
        const array key_positions(positions.begin(), {static_cast<int>(positions.size())}, int32);
        for (const int window : {0, 3}) {
            std::vector<float> expected;
            for (int head = 0; head < 6; ++head) {
                for (int row = 0; row < 3; ++row) {
                    for (const int key : positions) {
                        const int distance = 18 + row - key;
                        const auto index = (head / 3 * 5 + 1 + row) * 3 + head % 3;
                        const auto bias = distance < 4 ? index * 4 + distance : 0;
                        expected.push_back(distance >= 0 && (!window || distance < window)
                                               ? static_cast<float>(bias) - index / 4.0f
                                               : -std::numeric_limits<float>::infinity());
                    }
                }
            }
            const auto actual = tyloi::metal::mlx_attention_relative_bias(relative, sink_logits, key_positions, 1, 3,
                                                                          18, window, bfloat16);
            const auto reference = array(expected.begin(), {2, 3, 3, 6}, bfloat16);
            if (!all(actual == reference).item<bool>())
                throw std::runtime_error("relative attention bias differs with rotated KV positions");
        }

        const array circular_cache(
            {
                4.0f,
                40.0f,
                5.0f,
                50.0f,
                2.0f,
                20.0f,
                3.0f,
                30.0f,
            },
            Shape{1, 4, 2});
        auto circular_history = tyloi::metal::mlx_circular_cache_history(circular_cache, 6);
        require_array_close(circular_history, array(
                                                  {
                                                      2.0f,
                                                      20.0f,
                                                      3.0f,
                                                      30.0f,
                                                      4.0f,
                                                      40.0f,
                                                      5.0f,
                                                      50.0f,
                                                  },
                                                  Shape{1, 4, 2}));
        auto partial_circular_history = tyloi::metal::mlx_circular_cache_history(circular_cache, 2);
        require_array_close(partial_circular_history, array(
                                                          {
                                                              4.0f,
                                                              40.0f,
                                                              5.0f,
                                                              50.0f,
                                                          },
                                                          Shape{1, 2, 2}));

        const array appended({60.0f, 61.0f, 70.0f, 71.0f, 80.0f, 81.0f, 90.0f, 91.0f, 100.0f, 101.0f}, Shape{1, 5, 2});
        auto latest = tyloi::metal::mlx_circular_cache_append(circular_cache, appended, 6, circular_history);
        require_array_close(tyloi::metal::mlx_circular_cache_history(latest, 11),
                            array({70.0f, 71.0f, 80.0f, 81.0f, 90.0f, 91.0f, 100.0f, 101.0f}, Shape{1, 4, 2}));
        auto decoded = tyloi::metal::mlx_circular_cache_append(latest, array({110.0f, 111.0f}, Shape{1, 1, 2}), 11);
        require_array_close(tyloi::metal::mlx_circular_cache_history(decoded, 12),
                            array({80.0f, 81.0f, 90.0f, 91.0f, 100.0f, 101.0f, 110.0f, 111.0f}, Shape{1, 4, 2}));

        const array query({0.0f, 0.0f, 0.0f, 0.0f}, Shape{1, 1, 2, 2});
        const array keys({0.0f, 0.0f, 0.0f, 0.0f}, Shape{1, 1, 2, 2});
        const array values({2.0f, 4.0f, 6.0f, 8.0f}, Shape{1, 1, 2, 2});
        auto attended = tyloi::metal::scaled_dot_product_attention(query, keys, values, true);
        attended.eval();
        const auto* attention_values = attended.data<float>();
        require_close(attention_values[0], 2.0f);
        require_close(attention_values[1], 4.0f);
        require_close(attention_values[2], 4.0f);
        require_close(attention_values[3], 6.0f);

        int staged_attention_fixtures = 0;
        for (const auto dtype : {float16, bfloat16})
            for (const int kv_heads : {2, 4})
                for (const int group : {6, 8})
                    for (const int tokens : {5, 6, 7, 8})
                        for (const bool dense_values : {false, true}) {
                            constexpr int history = 121, capacity = 160, dimension = 256;
                            const int length = history + tokens, query_heads = kv_heads * group;
                            auto q = zeros({1, query_heads, tokens, dimension}, dtype);
                            auto k = zeros({1, kv_heads, capacity, dimension}, dtype);
                            auto positions = reshape(arange(capacity, float32), {1, 1, capacity, 1});
                            auto head_values = reshape(arange(kv_heads, float32) / 32.f, {1, kv_heads, 1, 1});
                            auto v = astype(
                                broadcast_to(where(positions < array(float(length)), positions / 128.f + head_values,
                                                   array(std::numeric_limits<float>::quiet_NaN())),
                                             {1, kv_heads, capacity, dimension}),
                                dtype);
                            if (dense_values)
                                v = contiguous(v);
                            auto live_k = slice(k, {0, 0, 0, 0}, {1, kv_heads, length, dimension});
                            auto live_v = slice(v, {0, 0, 0, 0}, {1, kv_heads, length, dimension});
                            auto staged =
                                tyloi::metal::mlx_staged_attention(q, live_k, live_v, true, 1.f / 16.f, std::nullopt);
                            if (!staged)
                                continue;
                            ++staged_attention_fixtures;
                            auto query_head_values = reshape(floor(arange(query_heads, float32) / float(group)) / 32.f,
                                                             {1, query_heads, 1, 1});
                            auto expected =
                                astype(broadcast_to(reshape(arange(history, history + tokens, float32) / 256.f,
                                                            {1, 1, tokens, 1}) +
                                                        query_head_values,
                                                    q.shape()),
                                       dtype);
                            const float tolerance = dtype == bfloat16 ? .002f : .0005f;
                            require_array_close(*staged, expected, tolerance);
                            require_array_close(tyloi::metal::scaled_dot_product_attention(q, live_k, live_v, true),
                                                expected, tolerance);
                            if (tyloi::metal::mlx_staged_attention(q, live_k, live_v, false, 1.f / 16.f,
                                                                   std::nullopt) ||
                                tyloi::metal::mlx_staged_attention(q, live_k, live_v, true, 1.f / 8.f, std::nullopt) ||
                                tyloi::metal::mlx_staged_attention(q, live_k, live_v, true, 1.f / 16.f,
                                                                   ones({tokens, length}, bool_)))
                                throw std::runtime_error("staged attention accepted unsupported mask or scale");
                        }
        std::cout << "staged_attention_fixtures=" << staged_attention_fixtures << std::endl;
        if (!staged_attention_fixtures)
            throw std::runtime_error("no staged attention geometry ran");
        {
            tyloi::metal::MlxKernelPreparation preparation(128, 128);
            preparation.collect([&] {
                const auto q = zeros({1, 24, 8, 256}, float16);
                const auto kv = zeros({1, 4, 32, 256}, float16);
                auto staged = tyloi::metal::mlx_staged_attention(q, kv, kv, true, 1.f / 16.f, std::nullopt);
                if (!staged)
                    throw std::runtime_error("staged attention preparation did not dispatch");
                preparation.add(*staged);
            });
            if (preparation.size() != 3)
                throw std::runtime_error("staged attention must prepare three kernels");
            preparation.finish();
        }

        for (const auto dtype : {float16, bfloat16, float32}) {
            for (const int tokens : {1, 2, 6}) {
                for (const int dimension : {64, 96, 128, 192, 256})
                    for (const int stride : {1, 2}) {
                        constexpr int batch = 2, query_heads = 24, kv_heads = 4;
                        constexpr int capacity = 64, length = 33;
                        auto query_storage =
                            astype(reshape(sin(arange(batch * tokens * query_heads * dimension * 2, float32) * .013f),
                                           Shape{batch, tokens, query_heads, dimension * 2}),
                                   dtype);
                        auto key_storage = astype(
                            reshape(sin(arange(batch * kv_heads * capacity * dimension * stride, float32) * .021f),
                                    Shape{batch, kv_heads, capacity, dimension * stride}),
                            dtype);
                        auto value_storage = astype(
                            reshape(cos(arange(batch * kv_heads * capacity * dimension * stride, float32) * .017f),
                                    Shape{batch, kv_heads, capacity, dimension * stride}),
                            dtype);
                        eval(query_storage, key_storage, value_storage);
                        auto q = transpose(
                            slice(query_storage, Shape{0, 0, 0, 0}, Shape{batch, tokens, query_heads, dimension}),
                            {0, 2, 1, 3});
                        auto k = slice(key_storage, Shape{0, 0, 0, 0},
                                       Shape{batch, kv_heads, length, dimension * stride}, Shape{1, 1, 1, stride});
                        auto v = slice(value_storage, Shape{0, 0, 0, 0},
                                       Shape{batch, kv_heads, length, dimension * stride}, Shape{1, 1, 1, stride});
                        eval(q, k, v);
                        if (k.flags().row_contiguous || v.flags().row_contiguous)
                            throw std::runtime_error("GQA cache fixture lost its capacity strides");
                        for (const bool causal : {false, true}) {
                            const auto expected = mlx::core::fast::scaled_dot_product_attention(
                                contiguous(q), contiguous(k), contiguous(v), 1.f / std::sqrt(float(dimension)),
                                causal ? "causal" : "");
                            const auto actual = tyloi::metal::scaled_dot_product_attention(q, k, v, causal);
                            const float tolerance = stride == 1         ? 0.f
                                                    : dtype == bfloat16 ? .004f
                                                    : dtype == float16  ? .0005f
                                                                        : 1e-5f;
                            require_array_close(actual, expected, tolerance);
                        }
                    }
            }
        }

        for (const double bits : {2.0, 2.5, 3.0, 3.5, 4.0, 6.0, 8.0}) {
            const auto setting = std::to_string(bits);
            setenv("TYLOINFER_KV_TURBOQUANT_BITS", setting.c_str(), 1);
            tyloi::metal::MlxKvCache quantized(1, 2, 64, 256, 2, float16, true);
            std::vector<float> data(2 * 9 * 256);
            for (std::size_t i = 0; i < data.size(); ++i)
                data[i] = std::sin(i * 1.71f) + std::cos(i * 0.53f);
            const array original(data.begin(), Shape{1, 2, 9, 256});
            quantized.append_only(original, original * 2);
            auto snapshot = quantized.snapshot();
            if (snapshot.dtype != uint32 || snapshot.quantization.bits != bits ||
                snapshot.nbytes() >= original.nbytes() ||
                snapshot.key.shape(3) != tyloi::metal::mlx_kv_packed_width(256, std::floor(bits)) ||
                snapshot.value.shape(3) != tyloi::metal::mlx_kv_packed_width(256, std::ceil(bits)))
                throw std::runtime_error("TurboQuant packed storage mismatch");
            auto decoded = quantized.view();
            const float error = mean(square(astype(decoded.first, float32) - original)).item<float>();
            const float limit = bits < 3 ? 0.20f : bits < 4 ? 0.08f : bits < 6 ? 0.025f : bits < 8 ? 0.002f : 0.0003f;
            if (!std::isfinite(error) || error > limit)
                throw std::runtime_error("TurboQuant KV reconstruction error: " + std::to_string(error));
            tyloi::metal::MlxKvCache restored(1, 2, 64, 256, 1, float16, true);
            restored.restore_snapshot(snapshot);
            require_array_close(restored.view().first, decoded.first, 0);
            quantized.trim(3);
            quantized.append_only(slice(original, {0, 0, 6, 0}, {1, 2, 9, 256}),
                                  slice(original * 2, {0, 0, 6, 0}, {1, 2, 9, 256}));
            require_array_close(quantized.view().first, restored.view().first, 0);
            const auto q = zeros(Shape{1, 4, 2, 256}, float16);
            auto sparse = restored.sparse_attention(q, std::nullopt, 7, 4, 16);
            auto reference = tyloi::metal::scaled_dot_product_attention(q, decoded.first, decoded.second, true);
            require_array_close(sparse, transpose(reference, {0, 2, 1, 3}), 0.002f);
            require_array_close(restored.attention(q), reference, 0.002f);
            require_array_close(
                tyloi::metal::mlx_kv_decode(tyloi::metal::mlx_kv_encode(zeros(Shape{2, 256}), std::floor(bits), false),
                                            256, std::floor(bits), false, float32),
                zeros(Shape{2, 256}), 0);
        }
        unsetenv("TYLOINFER_KV_TURBOQUANT_BITS");
        std::cout << "MFQ C++ Transformer primitives Metal tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
