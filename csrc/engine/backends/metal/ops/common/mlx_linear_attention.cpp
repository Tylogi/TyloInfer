#include "mlx_linear_attention.h"
#include "engine/backends/metal/native/kernel.h"
#include "engine/backends/metal/native/device.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <mlx/allocator.h>
#include <mlx/backend/metal/device.h>
#include <mlx/backend/metal/utils.h>
#include <mlx/compile.h>
#include <mlx/primitives.h>

namespace tyloi::metal {
namespace {

using mlx::core::CompileOptions;
using mlx::core::Dtype;
using mlx::core::MathMode;
using mlx::core::Shape;
using mlx::core::array;

const mlx::core::fast::CustomKernelFunction& gdn_output_norm_kernel() {
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Safe;
        return mlx::core::fast::metal_kernel(
            "mfq_cpp_gated_delta_output_norm",
            {"recurrent", "gate", "weight", "epsilon"},
            {"output"},
            R"METAL(
                const uint TOKENS = uint(recurrent_shape[2]);
                uint task = threadgroup_position_in_grid.x * 4u +
                    simdgroup_index_in_threadgroup;
                if (task >= uint(B * TOKENS * HEADS)) return;
                uint lane = thread_index_in_simdgroup;
                uint head = task % uint(HEADS);
                uint row = task / uint(HEADS);
                uint token = row % uint(TOKENS);
                uint batch = row / uint(TOKENS);
                uint source = ((batch * uint(HEADS) + head) *
                    uint(TOKENS) + token) * uint(D);
                float values[uint(D) / 32u];
                float squares = 0.0f;
                for (uint item = 0u; item < uint(D) / 32u; ++item) {
                    float value = float(recurrent[source + item * 32u + lane]);
                    values[item] = value;
                    squares += value * value;
                }
                float inverse = rsqrt(simd_sum(squares) / float(D) + epsilon[0]);
                for (uint item = 0u; item < uint(D) / 32u; ++item) {
                    uint feature = item * 32u + lane;
                    uint destination = task * uint(D) + feature;
                    float z = float(gate[destination]);
                    float activation = 1.0f / (1.0f + metal::precise::exp(-z));
                    if (SILU_GATE != 0) activation = z * activation;
                    float normalized = values[item] * inverse * weight[feature];
                    output[destination] = T(normalized * activation);
                }
            )METAL",
            "",
            true,
            false,
            options);
    }();
    return kernel;
}

const mlx::core::fast::CustomKernelFunction& gdn_gates_kernel() {
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Safe;
        return mlx::core::fast::metal_kernel(
            "mfq_cpp_gated_delta_gates",
            {"alpha", "beta", "bias", "decay"},
            {"gate_out", "beta_out"},
            R"METAL(
                const uint TOKENS = uint(alpha_shape[1]);
                uint index = thread_position_in_grid.x;
                if (index >= uint(BATCH * TOKENS * HEADS)) return;
                uint head = index % uint(HEADS);
                uint token = (index / uint(HEADS)) % uint(TOKENS);
                uint batch = index / uint(TOKENS * HEADS);
                uint output_index = (batch * uint(HEADS) + head) *
                    uint(TOKENS) + token;
                float x = float(alpha[index]) + float(bias[head]);
                // Match MLX's precise unary exp/log path, including log1p's
                // correction when 1 + exp_term rounds to one. The generic
                // custom-kernel log1p helper uses an approximate log.
                float exp_term = metal::precise::exp(-metal::abs(x));
                float plus_one = 1.0f + exp_term;
                float log_term = plus_one == 1.0f ? exp_term :
                    exp_term * (metal::precise::log(plus_one) / (plus_one - 1.0f));
                float softplus = metal::max(x, 0.0f) + log_term;
                gate_out[output_index] = float(decay[head]) * softplus;
                float b = float(beta[index]);
                float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(b)));
                beta_out[output_index] = b < 0.0f ? tail : 1.0f - tail;
            )METAL",
            "",
            true,
            false,
            options);
    }();
    return kernel;
}

// The one-token layout follows oMLX's Qwen4 decode-step scheduling (see
// NOTICE), while retaining MFQ's FP32 convolution/recurrent state, its
// [value,key] transposed cache contract, and the arithmetic order of the
// existing generic operators. A head uses sixteen simdgroups, or four per
// quarter with a separate output norm when there are too few heads.
constexpr const char* kGatedDeltaOutputNormSource = R"METAL(
template<class Input, class Gate, class Output>
inline void gated_delta_output_norm(Input recurrent_output, Gate output_gate, device Output* output,
    device const float* norm_weight, constant float* params, uint lane, uint value_head, uint token) {
    float values[4];
    float square_sum = 0.0f;
    for (uint item = 0u; item < 4u; ++item) {
        const uint dimension = lane + item * 32u;
        values[item] = recurrent_output[dimension];
        square_sum += values[item] * values[item];
    }
    square_sum = simd_sum(square_sum);
    const float inverse = metal::precise::rsqrt(square_sum / float(D) + params[1]);
    const uint output_base = token * uint(HV * D) + value_head * uint(D);
    for (uint item = 0u; item < 4u; ++item) {
        const uint dimension = lane + item * 32u;
        const float normalized = values[item] * inverse * norm_weight[dimension];
        const float z = float(output_gate[output_base + dimension]);
        const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
        const float sigmoid = z < 0.0f ? tail : 1.0f - tail;
        const float gate = OUTPUT_GATE_SILU != 0 ? z * sigmoid : sigmoid;
        if constexpr (TYLOINFER_GDN_ROUND_FP16)
            output[output_base + dimension] = Output(half(normalized * gate));
        else output[output_base + dimension] = Output(normalized * gate);
    }
}
)METAL";

constexpr const char* kGatedDeltaDecodeStepSource = R"METAL(
    const uint lane = thread_index_in_simdgroup;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint value_head = threadgroup_position_in_grid.z / uint(TYLOINFER_GDN_HEAD_SPLITS);
    const uint head_part = threadgroup_position_in_grid.z % uint(TYLOINFER_GDN_HEAD_SPLITS);
    const uint column_base = head_part * uint(D / TYLOINFER_GDN_HEAD_SPLITS);
    const uint key_head = TYLOINFER_GDN_TILED_HEADS
        ? value_head % uint(HK) : value_head / uint(HV / HK);
    const auto state_offset = [](uint column, uint row) {
        return TYLOINFER_GDN_TRANSPOSED_STATE ? column * uint(D) + row : row * uint(D) + column;
    };

    threadgroup float query_values[D];
    threadgroup float key_values[D];
    threadgroup float value_values[D];
    threadgroup float recurrent_output[D];
    threadgroup float recurrent_decay[1];
    threadgroup float recurrent_beta[1];

#if TYLOINFER_GDN_SEQUENCE
    constexpr uint COLUMNS_PER_SIMDGROUP = uint(D) / 16u;
    const uint state_head = value_head * uint(D * D);
#if TYLOINFER_GDN_TRANSPOSED_STATE
    float saved_state[COLUMNS_PER_SIMDGROUP][4];
    for (uint item = 0u; item < COLUMNS_PER_SIMDGROUP; ++item)
        for (uint row = 0u; row < 4u; ++row)
            saved_state[item][row] = recurrent_state[state_head +
                state_offset(column_base + simd_group * COLUMNS_PER_SIMDGROUP + item, lane + row * 32u)];
#else
    float4 saved_vectors[COLUMNS_PER_SIMDGROUP / 4u][4];
    for (uint item = 0u; item < COLUMNS_PER_SIMDGROUP / 4u; ++item)
        for (uint row = 0u; row < 4u; ++row)
            saved_vectors[item][row] = *reinterpret_cast<device const float4*>(recurrent_state +
                state_head + (lane + row * 32u) * uint(D) + column_base + simd_group * COLUMNS_PER_SIMDGROUP + item * 4u);
#endif
    for (uint token = 0u; token < tokens; ++token) {
#else
    const uint token = 0u;
#endif
    if (simd_group < 3u) {
        const bool is_query = simd_group == 0u;
        const bool is_key = simd_group == 1u;
        const uint head = is_query || is_key ? key_head : value_head;
        const uint channel_base = is_query
            ? head * uint(D)
            : (is_key
                   ? uint(HK * D) + head * uint(D)
                   : uint(2 * HK * D) + head * uint(D));
        const bool write_shared_state =
            !(is_query || is_key) || (TYLOINFER_GDN_TILED_HEADS
                ? value_head < uint(HK) : value_head % uint(HV / HK) == 0u);

        float activated[4];
        float square_sum = 0.0f;
        for (uint item = 0u; item < 4u; ++item) {
            const uint dimension = lane + item * 32u;
            const uint channel = channel_base + dimension;
            float convolution = 0.0f;
            for (uint tap = 0u; tap < 3u; ++tap) {
#if TYLOINFER_GDN_SEQUENCE
                uint combined = token + tap;
                float past = combined < 3u
                    ? convolution_state[combined * uint(C) + channel]
                    : (is_query || is_key
                        ? float(qk[(combined - 3u) * uint(2 * HK * D) + channel])
                        : float(value[(combined - 3u) * uint(HV * D) + channel - uint(2 * HK * D)]));
                convolution += past * convolution_weight[channel * 4u + tap];
#else
                convolution += convolution_state[tap * uint(C) + channel] *
                    convolution_weight[channel * 4u + tap];
#endif
            }
            const float source = is_query || is_key
                ? float(qk[token * uint(2 * HK * D) + channel])
                : float(value[token * uint(HV * D) + channel - uint(2 * HK * D)]);
            convolution += source * convolution_weight[channel * 4u + 3u];
            const float activated_value =
                convolution / (1.0f + exp(-convolution));
            activated[item] = activated_value;
            square_sum += activated_value * activated_value;

            if (write_shared_state && head_part == 0u) {
#if TYLOINFER_GDN_SEQUENCE
                if (token + 1u == tokens) {
                    for (uint tap = 0u; tap < 3u; ++tap) {
                        uint combined = tokens + tap;
                        convolution_out[tap * uint(C) + channel] = combined < 3u
                            ? convolution_state[combined * uint(C) + channel]
                            : (is_query || is_key
                                ? float(qk[(combined - 3u) * uint(2 * HK * D) + channel])
                                : float(value[(combined - 3u) * uint(HV * D) + channel - uint(2 * HK * D)]));
                    }
                }
#else
                convolution_out[channel] =
                    convolution_state[uint(C) + channel];
                convolution_out[uint(C) + channel] =
                    convolution_state[2u * uint(C) + channel];
                convolution_out[2u * uint(C) + channel] = source;
#endif
            }
        }

        if (is_query || is_key) {
            square_sum = simd_sum(square_sum);
            const float inverse =
                1.0f / max(sqrt(square_sum), params[0]);
            for (uint item = 0u; item < 4u; ++item) {
                const uint dimension = lane + item * 32u;
                if (is_query) {
                    query_values[dimension] = activated[item] * inverse;
                } else {
                    key_values[dimension] = activated[item] * inverse;
                }
            }
        } else {
            for (uint item = 0u; item < 4u; ++item) {
                value_values[lane + item * 32u] = activated[item];
            }
        }
    } else if (simd_group == 3u && lane == 0u) {
        const float gate_input =
            float(alpha[token * uint(HV) + value_head]) + float(dt_bias[value_head]);
        const float exp_term = metal::precise::exp(-metal::abs(gate_input));
        const float plus_one = 1.0f + exp_term;
        const float log_term = plus_one == 1.0f
            ? exp_term
            : exp_term *
                  (metal::precise::log(plus_one) / (plus_one - 1.0f));
        const float softplus = max(gate_input, 0.0f) + log_term;
        const float gate_log = decay_scale[value_head] * softplus;
        recurrent_decay[0] = exp(gate_log);

        const float beta_input = float(beta[token * uint(HV) + value_head]);
        const float tail =
            1.0f / (1.0f + metal::precise::exp(metal::abs(beta_input)));
        recurrent_beta[0] = beta_input < 0.0f ? tail : 1.0f - tail;
#if TYLOINFER_GDN_SEQUENCE
        if (head_part == 0u) {
            gate_out[value_head * tokens + token] = gate_log;
            beta_out[value_head * tokens + token] = recurrent_beta[0];
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each simdgroup owns eight output columns. For every column all 32 lanes
    // retain the generic kernel's four interleaved key rows and simd_sum
    // reduction order, while q/k are reused from threadgroup memory.
#if !TYLOINFER_GDN_SEQUENCE
    constexpr uint COLUMNS_PER_SIMDGROUP = uint(D) / 16u;
    const uint state_head = value_head * uint(D * D);
#endif
    const float decay = recurrent_decay[0];
    const float beta_value = recurrent_beta[0];
#if !TYLOINFER_GDN_TRANSPOSED_STATE
    for (uint item = 0u; item < COLUMNS_PER_SIMDGROUP; item += 4u) {
        const uint column = column_base + simd_group * COLUMNS_PER_SIMDGROUP + item;
#if TYLOINFER_GDN_SEQUENCE
        thread float4* state_values = saved_vectors[item / 4u];
#else
        float4 state_values[4];
#endif
        float4 projected_key(0.0f);
        for (uint row = 0u; row < 4u; ++row) {
            const uint key_row = lane + row * 32u;
#if !TYLOINFER_GDN_SEQUENCE
            state_values[row] = *reinterpret_cast<device const float4*>(
                recurrent_state + state_head + key_row * uint(D) + column);
#endif
            projected_key += state_values[row] * key_values[key_row];
        }
        projected_key = simd_sum(projected_key);
        const float4 values(value_values[column], value_values[column + 1u],
            value_values[column + 2u], value_values[column + 3u]);
        const float4 delta = (values - decay * projected_key) * beta_value;
        float4 result(0.0f);
        for (uint row = 0u; row < 4u; ++row) {
            const uint key_row = lane + row * 32u;
            state_values[row] = decay * state_values[row] + key_values[key_row] * delta;
            result += state_values[row] * query_values[key_row];
#if !TYLOINFER_GDN_SEQUENCE
            *reinterpret_cast<device float4*>(recurrent_out + state_head + key_row * uint(D) + column) = state_values[row];
#endif
        }
        result = simd_sum(result);
        if (lane == 0u) for (uint offset = 0u; offset < 4u; ++offset)
            recurrent_output[column + offset] = result[offset] * rsqrt(float(D));
    }
#else
    for (uint item = 0u; item < COLUMNS_PER_SIMDGROUP; ++item) {
        const uint column = column_base + simd_group * COLUMNS_PER_SIMDGROUP + item;
        float state_values[4];
        float projected_key = 0.0f;
        for (uint row = 0u; row < 4u; ++row) {
            const uint key_row = lane + row * 32u;
            state_values[row] =
#if TYLOINFER_GDN_SEQUENCE
                saved_state[item][row];
#else
                recurrent_state[state_head + state_offset(column, key_row)];
#endif
            projected_key += state_values[row] * key_values[key_row];
        }
        projected_key = simd_sum(projected_key);
        const float delta =
            (value_values[column] - decay * projected_key) * beta_value;

        float result = 0.0f;
        for (uint row = 0u; row < 4u; ++row) {
            const uint key_row = lane + row * 32u;
            state_values[row] = decay * state_values[row] +
                key_values[key_row] * delta;
            result += state_values[row] * query_values[key_row];
#if TYLOINFER_GDN_SEQUENCE
            saved_state[item][row] = state_values[row];
#else
            recurrent_out[state_head + state_offset(column, key_row)] = state_values[row];
#endif
        }
        result = simd_sum(result);
        if (lane == 0u) {
            recurrent_output[column] = result * rsqrt(float(D));
        }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0u) {
#if TYLOINFER_GDN_HEAD_SPLITS > 1
        output[(token * uint(HV) + value_head) * uint(D) + column_base + lane] = recurrent_output[column_base + lane];
#else
        gated_delta_output_norm(recurrent_output, output_gate, output, norm_weight, params, lane, value_head, token);
#endif
    }
#if TYLOINFER_GDN_SEQUENCE
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#if TYLOINFER_GDN_TRANSPOSED_STATE
    for (uint item = 0u; item < COLUMNS_PER_SIMDGROUP; ++item)
        for (uint row = 0u; row < 4u; ++row)
            recurrent_out[state_head + state_offset(column_base + simd_group * COLUMNS_PER_SIMDGROUP + item,
                lane + row * 32u)] = saved_state[item][row];
#else
    for (uint item = 0u; item < COLUMNS_PER_SIMDGROUP / 4u; ++item)
        for (uint row = 0u; row < 4u; ++row)
            *reinterpret_cast<device float4*>(recurrent_out + state_head +
                (lane + row * 32u) * uint(D) + column_base + simd_group * COLUMNS_PER_SIMDGROUP + item * 4u) = saved_vectors[item][row];
#endif
#endif
)METAL";

struct GdnStepConfig {
    std::array<Dtype, 5> projection_types;
    int key_heads;
    int value_heads;
    bool silu;
    std::array<float, 2> eps;
    bool sequence;
    bool tiled_heads;
    Dtype output_dtype;
    bool transposed_state;
    int head_splits = 1;
    bool round_fp16 = false;
    int batch_size = 1;
};

std::string gdn_step_source(
    const GdnStepConfig& config,
    const std::string& kernel_name, int lanes) {
    const auto metal_type = [](Dtype dtype) {
        if (dtype == mlx::core::float16) return "half";
        if (dtype == mlx::core::bfloat16) return "bfloat";
        if (dtype == mlx::core::float32) return "float";
        throw std::invalid_argument("GDN requires floating projections");
    };
    std::string source = "#include <metal_stdlib>\nusing namespace metal;\n";
    source += "#define HK " + std::to_string(config.key_heads) + "\n";
    source += "#define HV " + std::to_string(config.value_heads) + "\n";
    source += "#define D 128\n#define C " +
        std::to_string((2 * config.key_heads + config.value_heads) * 128) + "\n";
    source += "#define OUTPUT_GATE_SILU " +
        std::to_string(static_cast<int>(config.silu)) + "\n";
    source += "#define TYLOINFER_GDN_SEQUENCE " + std::to_string(static_cast<int>(config.sequence)) + "\n";
    source += "#define TYLOINFER_GDN_TILED_HEADS " + std::to_string(static_cast<int>(config.tiled_heads)) + "\n";
    source += "#define TYLOINFER_GDN_TRANSPOSED_STATE " + std::to_string(static_cast<int>(config.transposed_state)) + "\n";
    source += "#define TYLOINFER_GDN_HEAD_SPLITS " + std::to_string(config.head_splits) + "\n";
    source += "#define OUTPUT_TYPE " + std::string(metal_type(config.output_dtype)) + "\n";
    source += "#define TYLOINFER_GDN_ROUND_FP16 " + std::to_string(config.round_fp16) + "\n";
    source += kGatedDeltaOutputNormSource;
    source += "kernel void " + kernel_name + "(";
    const std::array<const char*, 5> projection_names{
        "qk", "value", "output_gate", "alpha", "beta"};
    for (int index = 0; index < 5; ++index) {
        source += "device const " +
            std::string(metal_type(config.projection_types[index])) + "* " +
            projection_names[index] + " [[buffer(" +
            std::to_string(index) + ")]], ";
    }
    const std::array<const char*, 6> state_names{
        "convolution_state", "recurrent_state", "convolution_weight",
        "dt_bias", "decay_scale", "norm_weight"};
    for (int index = 0; index < 6; ++index) {
        source += "device const float* " + std::string(state_names[index]) +
            (lanes > 1 && index < 2 ? "0" : "") +
            " [[buffer(" + std::to_string(index + 5) + ")]], ";
    }
    source +=
        "constant float* params [[buffer(11)]], ";
    source += "device " + std::string(config.head_splits > 1 ? "float" : metal_type(config.output_dtype)) + "* output [[buffer(12)]], ";
    const std::string state_suffix = lanes > 1 ? "0" : "";
    source += "device float* convolution_out" + state_suffix + " [[buffer(13)]], ";
    source += "device float* recurrent_out" + state_suffix + " [[buffer(14)]], ";
    if (lanes > 1) for (int lane = 1; lane < lanes; ++lane) {
        const auto suffix = std::to_string(lane);
        const int slot = 15 + 4 * (lane - 1);
        source += "device const float* convolution_state" + suffix + " [[buffer(" + std::to_string(slot) + ")]], ";
        source += "device const float* recurrent_state" + suffix + " [[buffer(" + std::to_string(slot + 1) + ")]], ";
        source += "device float* convolution_out" + suffix + " [[buffer(" + std::to_string(slot + 2) + ")]], ";
        source += "device float* recurrent_out" + suffix + " [[buffer(" + std::to_string(slot + 3) + ")]], ";
    }
    if (config.sequence) source +=
        "constant uint& tokens [[buffer(15)]], "
        "device float* gate_out [[buffer(16)]], "
        "device float* beta_out [[buffer(17)]], ";
    if (lanes > 1) source += "constant uint* projection_strides [[buffer(27)]], ";
    source +=
        "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], "
        "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]], "
        "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {\n";
    if (lanes > 1) {
        source += R"METAL(
const uint row = threadgroup_position_in_grid.y;
qk += ulong(row) * projection_strides[0];
value += ulong(row) * projection_strides[1];
output_gate += ulong(row) * projection_strides[2];
alpha += ulong(row) * projection_strides[3];
beta += ulong(row) * projection_strides[4];
output += row * uint(HV * D);
)METAL";
        for (const auto* name : {"convolution_state", "recurrent_state", "convolution_out", "recurrent_out"}) {
            const bool read_only = std::string_view(name).ends_with("_state");
            source += (read_only ? "device const float* " : "device float* ") + std::string(name) + " = ";
            for (int lane = 1; lane < lanes; ++lane)
                source += "row == " + std::to_string(lane) + "u ? " + name + std::to_string(lane) + " : ";
            source += std::string(name) + "0;\n";
        }
    }
    source += kGatedDeltaDecodeStepSource;
    source += "}\n";
    if (config.head_splits > 1) {
        source += "kernel void " + kernel_name + "_norm(device const float* values [[buffer(0)]], device const " +
            std::string(metal_type(config.projection_types[2])) + "* gate [[buffer(1)]], "
            "device const float* weight [[buffer(2)]], constant float* params [[buffer(3)]], device " +
            std::string(metal_type(config.output_dtype)) + "* output [[buffer(4)]], "
            "uint lane [[thread_index_in_simdgroup]], uint3 group [[threadgroup_position_in_grid]]) {\n"
            "gated_delta_output_norm(values + (group.y * uint(HV) + group.z) * uint(D), gate, output, weight, params, lane, group.z, group.y);\n}\n";
    }
    return source;
}

class GdnStepPrimitive final : public mlx::core::Primitive, public tyloi::metal::PreparableKernel {
public:
    GdnStepPrimitive(mlx::core::Stream stream, GdnStepConfig config)
        : Primitive(stream), config_(config),
          kernel_name_("mfq_gated_delta_decode_step") {
        for (auto dtype : config_.projection_types) {
            kernel_name_ += "_" + mlx::core::type_to_name(dtype);
        }
        kernel_name_ += "_" + std::to_string(config_.key_heads) +
            "_" + std::to_string(config_.value_heads) +
            "_" + std::to_string(static_cast<int>(config_.silu));
        if (config_.sequence) kernel_name_ += "_sequence";
        if (config_.tiled_heads) kernel_name_ += "_tiled";
        if (!config_.transposed_state) kernel_name_ += "_key_value";
        if (config_.head_splits > 1) kernel_name_ += "_split4";
        if (config_.output_dtype != mlx::core::float32)
            kernel_name_ += "_out_" + mlx::core::type_to_name(config_.output_dtype);
        if (config_.round_fp16) kernel_name_ += "_round_f16";
    }

    std::string preparation_key() const override {
        if (config_.batch_size == 1) return kernel_name_;
        auto key = kernel_name_;
        for (int remaining = config_.batch_size; remaining; remaining -= batch_lanes(remaining))
            key += "_rows" + std::to_string(batch_lanes(remaining));
        return key;
    }
    void prepare_gpu() override {
        if (config_.batch_size > 1) {
            for (int remaining = config_.batch_size; remaining; remaining -= batch_lanes(remaining))
                (void)prepared_kernel(false, batch_lanes(remaining));
        } else {
            (void)prepared_kernel();
            if (config_.head_splits > 1) (void)prepared_kernel(true);
        }
    }

    MTL::ComputePipelineState* prepared_kernel(bool normalize = false, int lanes = 1) {
        auto& device = kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        const auto name = lanes > 1 ? kernel_name_ + "_rows" + std::to_string(lanes) : kernel_name_;
        auto* library = device.get_library(name, options, [&] { return gdn_step_source(config_, name, lanes); });
        return device.get_kernel(normalize ? name + "_norm" : name, library);
    }

    void eval_cpu(
        const std::vector<array>&,
        std::vector<array>&) override {
        throw std::runtime_error("GDN decode step requires Metal");
    }

    void eval_gpu(
        const std::vector<array>& inputs,
        std::vector<array>& outputs) override {
        for (auto& output : outputs) {
            output.set_data(mlx::core::allocator::malloc(output.nbytes()));
        }
        if (config_.batch_size > 1) {
            eval_batch(inputs, outputs);
            return;
        }
        auto* kernel = prepared_kernel();
        auto* norm_kernel = config_.head_splits > 1 ? prepared_kernel(true) : nullptr;
        auto& encoder = mlx::core::metal::get_command_encoder(stream());
        encoder.set_compute_pipeline_state(kernel);
        for (int index = 0; index < 4; ++index)
            encoder.set_input_array(inputs[index], index + 7);
        encoder.set_bytes(config_.eps, 11);
        const int fields = config_.sequence ? 5 : 3;
        std::vector<array> temporaries;
        for (int row = 0; row < static_cast<int>(outputs.size()) / fields; ++row) {
            encoder.set_compute_pipeline_state(kernel);
            for (int index = 0; index < 7; ++index)
                encoder.set_input_array(inputs[4 + row * 7 + index], index);
            if (norm_kernel) {
                temporaries.emplace_back(mlx::core::allocator::malloc(outputs[row * fields].size() * sizeof(float)),
                    outputs[row * fields].shape(), mlx::core::float32);
                encoder.set_output_array(temporaries.back(), 12);
            } else encoder.set_output_array(outputs[row * fields], 12);
            for (int index = 1; index < 3; ++index)
                encoder.set_output_array(outputs[row * fields + index], index + 12);
            if (config_.sequence) {
                encoder.set_bytes(inputs[4 + row * 7].shape(1), 15);
                encoder.set_output_array(outputs[row * fields + 3], 16);
                encoder.set_output_array(outputs[row * fields + 4], 17);
            }
            encoder.dispatch_threadgroups(
                MTL::Size(1, 1, config_.value_heads * config_.head_splits),
                MTL::Size(32, 16 / config_.head_splits, 1));
            if (norm_kernel) {
                encoder.set_compute_pipeline_state(norm_kernel);
                encoder.set_input_array(temporaries.back(), 0);
                encoder.set_input_array(inputs[4 + row * 7 + 2], 1);
                encoder.set_input_array(inputs[3], 2);
                encoder.set_bytes(config_.eps, 3);
                encoder.set_output_array(outputs[row * fields], 4);
                encoder.dispatch_threadgroups(MTL::Size(1, inputs[4 + row * 7].shape(1), config_.value_heads), MTL::Size(32, 1, 1));
            }
        }
        if (!temporaries.empty()) encoder.add_temporaries(std::move(temporaries));
    }

    const char* name() const override { return "GatedDeltaDecodeStep"; }

private:
    static int batch_lanes(int remaining) {
        // The fixed Metal buffer bindings fit four requests. Use groups of three
        // and two when five requests remain to avoid a singleton dispatch.
        return remaining == 5 ? 3 : std::min(4, remaining);
    }

    void eval_batch(const std::vector<array>& inputs, std::vector<array>& outputs) {
        auto& encoder = mlx::core::metal::get_command_encoder(stream());
        auto concurrent = encoder.start_concurrent();
        const auto row_bytes = [](const array& value) { return value.shape(-1) * value.itemsize(); };
        for (int first = 0; first < config_.batch_size;) {
            const int lanes = batch_lanes(config_.batch_size - first);
            encoder.set_compute_pipeline_state(prepared_kernel(false, lanes));
            for (int index = 0; index < 4; ++index)
                encoder.set_input_array(inputs[index], index + 7);
            encoder.set_bytes(config_.eps, 11);
            std::array<uint32_t, 5> projection_strides{};
            for (int index = 0; index < 5; ++index) {
                const auto& projection = inputs[4 + index];
                const auto stride = projection.strides()[1];
                projection_strides[index] = static_cast<uint32_t>(stride);
                encoder.set_input_array(projection, index, first * stride * projection.itemsize());
            }
            encoder.set_bytes(projection_strides, 27);
            encoder.set_output_array(outputs[0], 12, first * row_bytes(outputs[0]));
            for (int row = 0; row < lanes; ++row) {
                const int in = 9 + 2 * (first + row), out = 1 + 2 * (first + row);
                const int slot = row == 0 ? 5 : 15 + 4 * (row - 1);
                const int result = row == 0 ? 13 : slot + 2;
                encoder.set_input_array(inputs[in], slot);
                encoder.set_input_array(inputs[in + 1], slot + 1);
                encoder.set_output_array(outputs[out], result);
                encoder.set_output_array(outputs[out + 1], result + 1);
            }
            encoder.dispatch_threadgroups(MTL::Size(1, lanes, config_.value_heads), MTL::Size(32, 16, 1));
            first += lanes;
        }
    }

    GdnStepConfig config_;
    std::string kernel_name_;
};

// Grouped input projections often share a buffer with padded rows. Resolve
// their strides after MLX has materialized the lazy projection views.
class GdnProjectionRows final : public mlx::core::Primitive {
public:
    GdnProjectionRows(const array& input, mlx::core::Stream stream)
        : Primitive(stream), copy_(mlx::core::contiguous(input, false, stream).primitive_ptr()) {}
    const char* name() const override { return "GdnProjectionRows"; }
    void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        if (has_feature_rows(inputs.front())) outputs.front().copy_shared_buffer(inputs.front());
        else copy_->eval_cpu(inputs, outputs);
    }
    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        if (has_feature_rows(inputs.front())) outputs.front().copy_shared_buffer(inputs.front());
        else copy_->eval_gpu(inputs, outputs);
    }
private:
    static bool has_feature_rows(const array& input) {
        const auto& strides = input.strides();
        return strides[2] == 1 && strides[1] >= 0 &&
            strides[1] <= std::numeric_limits<uint32_t>::max();
    }
    std::shared_ptr<mlx::core::Primitive> copy_;
};

constexpr const char* kCachedDepthwiseConvHeader = R"METAL(
template <typename T>
inline float mfq_cached_depthwise_input_value(
    const device T* input,
    uint batch,
    uint token,
    uint channel,
    uint tokens,
    uint channels,
    const constant int64_t* strides) {
    int64_t offset = strides != nullptr
        ? int64_t(batch) * strides[0] + int64_t(token) * strides[1] +
            int64_t(channel) * strides[2]
        : int64_t(batch * tokens + token) * channels + channel;
    return float(input[offset]);
}

template <
    typename StateT,
    typename FirstT,
    typename SecondT,
    typename WeightT,
    typename BiasT>
inline float mfq_cached_depthwise_conv_value(
    const device StateT* state,
    const device FirstT* first,
    const device SecondT* second,
    const device WeightT* weight,
    const device BiasT* bias,
    uint batch,
    uint token,
    uint channel,
    uint tokens,
    uint channels,
    uint first_channels,
    uint kernel_size,
    uint dilation,
    uint state_length,
    bool has_bias,
    const constant int64_t* first_strides = nullptr,
    const constant int64_t* second_strides = nullptr) {
    float value = has_bias ? float(bias[channel]) : 0.0f;
    for (uint tap = 0u; tap < kernel_size; ++tap) {
        int source_token = int(token) + int(tap * dilation) -
            int(state_length);
        float source;
        if (source_token < 0) {
            uint state_row = uint(source_token + int(state_length));
            source = float(state[
                (batch * state_length + state_row) * channels + channel]);
        } else if (channel < first_channels) {
            source = mfq_cached_depthwise_input_value(
                first, batch, uint(source_token), channel, tokens,
                first_channels, first_strides);
        } else {
            uint second_channels = channels - first_channels;
            source = mfq_cached_depthwise_input_value(
                second, batch, uint(source_token), channel - first_channels,
                tokens, second_channels, second_strides);
        }
        value += source * float(weight[channel * kernel_size + tap]);
    }
    return value;
}

template <typename StateT, typename FirstT, typename SecondT>
inline float mfq_cached_depthwise_state_value(
    const device StateT* state,
    const device FirstT* first,
    const device SecondT* second,
    uint batch,
    uint state_row,
    uint channel,
    uint tokens,
    uint channels,
    uint first_channels,
    uint state_length,
    const constant int64_t* first_strides = nullptr,
    const constant int64_t* second_strides = nullptr) {
    uint combined = tokens + state_row;
    if (combined < state_length) {
        return float(state[
            (batch * state_length + combined) * channels + channel]);
    }
    uint source_token = combined - state_length;
    if (channel < first_channels) {
        return mfq_cached_depthwise_input_value(
            first, batch, source_token, channel, tokens,
            first_channels, first_strides);
    }
    uint second_channels = channels - first_channels;
    return mfq_cached_depthwise_input_value(
        second, batch, source_token, channel - first_channels,
        tokens, second_channels, second_strides);
}
)METAL";

constexpr const char* kGatedDeltaNetSource = R"METAL(
    const uint TOKENS = uint(v_shape[2]);
    constexpr uint SIMD_WIDTH = 32u;
    constexpr uint SIMD_GROUPS = 4u;
    constexpr uint ROWS = (uint(D) + SIMD_WIDTH - 1u) / SIMD_WIDTH;
    constexpr uint COLUMN_TILES = (uint(D) + SIMD_GROUPS - 1u) / SIMD_GROUPS;

    uint lane = thread_index_in_simdgroup;
    uint simd_group = simdgroup_index_in_threadgroup;
    uint workgroup = threadgroup_position_in_grid.x;
    uint bh = workgroup / COLUMN_TILES;
    uint column = (workgroup - bh * COLUMN_TILES) * SIMD_GROUPS + simd_group;
    if (bh >= uint(B * HV) || column >= uint(D)) {
        return;
    }

    uint batch = bh / uint(HV);
    uint value_head = bh - batch * uint(HV);
    uint query_head = TILED_HEADS != 0
        ? value_head % uint(HQ)
        : value_head / uint(HV / HQ);
    uint state_offset = bh * uint(D * D);
    uint query_sequence = (batch * uint(HQ) + query_head) * uint(TOKENS);
    uint value_sequence = bh * uint(TOKENS);

    float state_values[ROWS];
    for (uint row = 0u; row < ROWS; ++row) {
        uint state_row = row * SIMD_WIDTH + lane;
        uint state_index = TRANSPOSED_STATE != 0
            ? column * uint(D) + state_row
            : state_row * uint(D) + column;
        state_values[row] = state_row < uint(D)
            ? state_in[state_offset + state_index]
            : 0.0f;
    }

    const float scale = 1.0f / sqrt(float(D));
    for (uint token = 0u; token < uint(TOKENS); ++token) {
        uint query_offset = (query_sequence + token) * uint(D);
        uint value_offset = (value_sequence + token) * uint(D);
        float key_values[ROWS];
#if !TYLOINFER_GDN_STATE_ONLY
        float query_values[ROWS];
#endif
        for (uint row = 0u; row < ROWS; ++row) {
            uint state_row = row * SIMD_WIDTH + lane;
            key_values[row] = state_row < uint(D)
                ? k[query_offset + state_row]
                : 0.0f;
#if !TYLOINFER_GDN_STATE_ONLY
            query_values[row] = state_row < uint(D)
                ? q[query_offset + state_row]
                : 0.0f;
#endif
        }

        float projected_key = 0.0f;
        if (KDA != 0) {
            for (uint row = 0u; row < ROWS; ++row) {
                uint state_row = row * SIMD_WIDTH + lane;
                float decay = state_row < uint(D)
                    ? exp(g[value_offset + state_row])
                    : 0.0f;
                projected_key +=
                    decay * state_values[row] * key_values[row];
            }
        } else {
            for (uint row = 0u; row < ROWS; ++row) {
                projected_key += state_values[row] * key_values[row];
            }
        }
        projected_key = simd_sum(projected_key);

        float beta_value = beta[value_sequence + token];
        float delta;
        if (KDA != 0) {
            delta =
                (v[value_offset + column] - projected_key) * beta_value;
        } else {
            float decay = exp(g[value_sequence + token]);
            delta =
                (v[value_offset + column] - decay * projected_key) *
                beta_value;
        }

#if !TYLOINFER_GDN_STATE_ONLY
        float result = 0.0f;
#endif
        if (KDA != 0) {
            for (uint row = 0u; row < ROWS; ++row) {
                uint state_row = row * SIMD_WIDTH + lane;
                float decay = state_row < uint(D)
                    ? exp(g[value_offset + state_row])
                    : 0.0f;
                state_values[row] =
                    decay * state_values[row] + key_values[row] * delta;
#if !TYLOINFER_GDN_STATE_ONLY
                result += state_values[row] * query_values[row];
#endif
            }
        } else {
            float decay = exp(g[value_sequence + token]);
            for (uint row = 0u; row < ROWS; ++row) {
                state_values[row] =
                    decay * state_values[row] + key_values[row] * delta;
#if !TYLOINFER_GDN_STATE_ONLY
                result += state_values[row] * query_values[row];
#endif
            }
        }
#if !TYLOINFER_GDN_STATE_ONLY
        result = simd_sum(result);
        if (lane == 0u) {
            out[value_offset + column] = result * scale;
        }
#endif
    }

    for (uint row = 0u; row < ROWS; ++row) {
        uint state_row = row * SIMD_WIDTH + lane;
        if (state_row < uint(D)) {
            uint state_index = TRANSPOSED_STATE != 0
                ? column * uint(D) + state_row
                : state_row * uint(D) + column;
            state_out[state_offset + state_index] = state_values[row];
        }
    }
)METAL";

#include "../../kernels/common/mfq_gdn_prefill_pipelined.inc"

constexpr const char* kSsmConvSiluSource = R"METAL(
    const uint TOKENS = uint(x_shape[1]) - uint(K - 1);
    uint index = thread_position_in_grid.x;
    if (index >= uint(B * TOKENS * C)) {
        return;
    }
    uint channel = index % uint(C);
    uint row = index / uint(C);
    uint token = row % uint(TOKENS);
    uint batch = row / uint(TOKENS);
    uint input_offset =
        (batch * uint(TOKENS + K - 1) + token) * uint(C) + channel;
    float value = HAS_BIAS != 0 ? bias[channel] : 0.0f;
    for (uint tap = 0u; tap < uint(K); ++tap) {
        value += float(x[input_offset + tap * uint(C)])
            * weight[channel * uint(K) + tap];
    }
    out[index] = value / (1.0f + exp(-value));
)METAL";

constexpr const char* kCachedDepthwiseConvDecodeSource = R"METAL(
    uint index = thread_position_in_grid.x;
    uint total = uint(B) * uint(C);
    if (index >= total) return;
    uint batch = index / uint(C);
    uint channel = index % uint(C);
    uint state_base =
        (batch * uint(STATE_LENGTH)) * uint(C) + channel;
    uint input_index = batch * uint(C) + channel;

    float convolution = mfq_cached_depthwise_conv_value(
        state_in,
        input,
        input,
        weight,
        bias,
        batch,
        0u,
        channel,
        1u,
        uint(C),
        uint(C),
        uint(K),
        uint(DILATION),
        uint(STATE_LENGTH),
        HAS_BIAS != 0);
    float tail = 1.0f /
        (1.0f + metal::exp(metal::abs(convolution)));
    float gate = convolution < 0.0f ? tail : 1.0f - tail;
    output[input_index] = T(convolution * gate);

    for (uint position = 0u;
         position < uint(STATE_LENGTH);
         ++position) {
        state_out[state_base + position * uint(C)] = T(
            mfq_cached_depthwise_state_value(
                state_in,
                input,
                input,
                batch,
                position,
                channel,
                1u,
                uint(C),
                uint(C),
                uint(STATE_LENGTH)));
    }
)METAL";

constexpr const char* kLinearConvQkvSource = R"METAL(
    const uint TOKENS = uint(qk_shape[1]);
    const uint QK_TASKS = uint(B * TOKENS * 2 * NK);
    constexpr uint V_GROUPS = (uint(NV * DV) + 31u) / 32u;
    const uint V_TASKS = uint(B * TOKENS) * V_GROUPS;
    constexpr uint STATE_SIZE = uint(B * (K - 1) * C);
    constexpr uint STATE_TASKS = (STATE_SIZE + 31u) / 32u;

    uint lane = thread_index_in_simdgroup;
    uint task = threadgroup_position_in_grid.x * uint(SIMD_GROUPS) +
        simdgroup_index_in_threadgroup;

    if (task < QK_TASKS) {
        uint head = task % uint(NK);
        uint row = task / uint(NK);
        uint which = row & 1u;
        uint batch_token = row >> 1u;
        uint token = batch_token % uint(TOKENS);
        uint batch = batch_token / uint(TOKENS);
        uint channel_base = (which * uint(NK) + head) * uint(DK);
        float square_sum = 0.0f;
        float values[(uint(DK) + 31u) / 32u];

        uint local = 0u;
        for (uint dimension = lane;
             dimension < uint(DK);
             dimension += 32u) {
            uint channel = channel_base + dimension;
            float value = mfq_cached_depthwise_conv_value(
                state_in,
                qk,
                v_in,
                weight,
                bias,
                batch,
                token,
                channel,
                uint(TOKENS),
                uint(C),
                uint(QKC),
                uint(K),
                1u,
                uint(K - 1),
                HAS_BIAS != 0,
                qk_strides, v_in_strides);
            value = value / (1.0f + exp(-value));
            values[local++] = value;
            square_sum += value * value;
        }
        square_sum = simd_sum(square_sum);
        float inverse = 1.0f / max(sqrt(square_sum), params[0]);
        local = 0u;
        for (uint dimension = lane;
             dimension < uint(DK);
             dimension += 32u) {
            uint output_index =
                (((batch * uint(NK) + head) * uint(TOKENS) + token) *
                     uint(DK) +
                 dimension);
            if (which == 0u) {
                q_out[output_index] = values[local++] * inverse;
            } else {
                k_out[output_index] = values[local++] * inverse;
            }
        }
        return;
    }

    task -= QK_TASKS;
    if (task < V_TASKS) {
        uint value_group = task % V_GROUPS;
        uint batch_token = task / V_GROUPS;
        uint token = batch_token % uint(TOKENS);
        uint batch = batch_token / uint(TOKENS);
        uint value_index = value_group * 32u + lane;
        if (value_index < uint(NV * DV)) {
            uint channel = uint(QKC) + value_index;
            float value = mfq_cached_depthwise_conv_value(
                state_in,
                qk,
                v_in,
                weight,
                bias,
                batch,
                token,
                channel,
                uint(TOKENS),
                uint(C),
                uint(QKC),
                uint(K),
                1u,
                uint(K - 1),
                HAS_BIAS != 0,
                qk_strides, v_in_strides);
            value = value / (1.0f + exp(-value));
            uint head = value_index / uint(DV);
            uint dimension = value_index - head * uint(DV);
            v_out[
                (((batch * uint(NV) + head) * uint(TOKENS) + token) *
                     uint(DV) +
                 dimension)
            ] = value;
        }
        return;
    }

    task -= V_TASKS;
    if (task < STATE_TASKS) {
        uint index = task * 32u + lane;
        if (index < STATE_SIZE) {
            uint channel = index % uint(C);
            uint row = index / uint(C);
            uint state_row = row % uint(K - 1);
            uint batch = row / uint(K - 1);
            state_out[index] = mfq_cached_depthwise_state_value(
                state_in,
                qk,
                v_in,
                batch,
                state_row,
                channel,
                uint(TOKENS),
                uint(C),
                uint(QKC),
                uint(K - 1),
                qk_strides, v_in_strides);
        }
    }
)METAL";

mlx::core::fast::CustomKernelFunction make_gdn_kernel(bool state_only = false) {
    CompileOptions options;
    options.math_mode = MathMode::Fast;
    std::string source = state_only
        ? "#define TYLOINFER_GDN_STATE_ONLY 1\n"
        : "#define TYLOINFER_GDN_STATE_ONLY 0\n";
    source += kGatedDeltaNetSource;
    return mlx::core::fast::metal_kernel(
        state_only ? "mfq_cpp_gated_delta_net_state" : "mfq_cpp_gated_delta_net",
        state_only ? std::vector<std::string>{"k", "v", "g", "beta", "state_in"}
            : std::vector<std::string>{"q", "k", "v", "g", "beta", "state_in"},
        state_only ? std::vector<std::string>{"state_out"}
            : std::vector<std::string>{"out", "state_out"},
        source,
        "",
        true,
        false,
        options);
}

const mlx::core::fast::CustomKernelFunction& gdn_kernel() {
    static const auto kernel = make_gdn_kernel();
    return kernel;
}

const mlx::core::fast::CustomKernelFunction& gdn_state_kernel() {
    static const auto kernel = make_gdn_kernel(true);
    return kernel;
}

const mlx::core::fast::CustomKernelFunction& gdn_blocked_kernel() {
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        return mlx::core::fast::metal_kernel(
            "mfq_cpp_gated_delta_net_pipelined_v1",
            {"q", "k", "v", "g", "beta", "state_in"},
            {"out", "state_out"},
            gdn_pipeline_source(),
            "",
            true,
            false,
            options);
    }();
    return kernel;
}

mlx::core::fast::CustomKernelFunction make_ssm_conv_kernel() {
    CompileOptions options;
    options.math_mode = MathMode::Fast;
    return mlx::core::fast::metal_kernel(
        "mfq_cpp_ssm_conv_silu",
        {"x", "weight", "bias"},
        {"out"},
        kSsmConvSiluSource,
        "",
        true,
        false,
        options);
}

const mlx::core::fast::CustomKernelFunction& ssm_conv_kernel() {
    static const auto kernel = make_ssm_conv_kernel();
    return kernel;
}

const mlx::core::fast::CustomKernelFunction&
cached_depthwise_conv_decode_kernel() {
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Safe;
        return mlx::core::fast::metal_kernel(
            "mfq_cpp_cached_depthwise_conv_decode",
            {"input", "weight", "bias", "state_in"},
            {"output", "state_out"},
            kCachedDepthwiseConvDecodeSource,
            kCachedDepthwiseConvHeader,
            true,
            false,
            options);
    }();
    return kernel;
}

mlx::core::fast::CustomKernelFunction make_linear_conv_kernel() {
    CompileOptions options;
    options.math_mode = MathMode::Fast;
    return mlx::core::fast::metal_kernel(
        "mfq_cpp_linear_conv_qkv",
        {"state_in", "qk", "v_in", "weight", "bias", "params"},
        {"q_out", "k_out", "v_out", "state_out"},
        kLinearConvQkvSource,
        kCachedDepthwiseConvHeader,
        false,
        false,
        options);
}

const mlx::core::fast::CustomKernelFunction& linear_conv_kernel() {
    static const auto kernel = make_linear_conv_kernel();
    return kernel;
}

const mlx::core::fast::CustomKernelFunction& linear_conv_head_prefill_kernel() {
    static const auto kernel = [] {
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        return mlx::core::fast::metal_kernel("tinfer_linear_conv_head_prefill",
            {"state_in", "qk", "v_in", "weight", "bias", "params"},
            {"q_out", "k_out", "v_out", "state_out"}, R"METAL(
const uint tokens = uint(qk_shape[1]), task = threadgroup_position_in_grid.x;
const uint head = task % NK, token = task / NK % tokens, batch = task / (NK * tokens);
const uint local = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
auto qrow = qk + int64_t(batch) * qk_strides[0] + int64_t(token) * qk_strides[1];
auto vrow = v_in + int64_t(batch) * v_in_strides[0] + int64_t(token) * v_in_strides[1];
threadgroup float sums[8];
const auto run = [&](auto layout) __attribute__((always_inline)) {
constexpr bool FEATURE_CONTIGUOUS = decltype(layout)::value;
const auto convolve = [&](device const T* input, int64_t stride, int64_t feature_stride, uint feature, uint channel) {
    float value = HAS_BIAS ? bias[channel] : 0.f;
    const int64_t column = FEATURE_CONTIGUOUS ? int64_t(feature) : int64_t(feature) * feature_stride;
#pragma clang loop unroll(full)
    for (uint tap = 0u; tap < 4u; ++tap) {
        float x;
        const uint position = token + tap;
        if (position < 3u) x = state_in[(ulong(batch) * 3u + position) * C + channel];
        else x = float(input[(int64_t(tap) - 3) * stride + column]);
        value += x * weight[channel * 4u + tap];
    }
    return value / (1.f + fast::exp2(-1.44269504089f * value));
};
const uint qc = head * 128u + local, kc = uint(NK) * 128u + qc;
const float q = convolve(qrow, qk_strides[1], qk_strides[2], qc, qc);
const float k = convolve(qrow, qk_strides[1], qk_strides[2], kc, kc);
const float qs = simd_sum(q * q), ks = simd_sum(k * k);
if (lane == 0u) { sums[sg] = qs; sums[sg + 4u] = ks; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (local == 0u) {
    sums[0] = 1.f / max(sqrt(sums[0] + sums[1] + sums[2] + sums[3]), params[0]);
    sums[4] = 1.f / max(sqrt(sums[4] + sums[5] + sums[6] + sums[7]), params[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const ulong out = ((ulong(batch) * NK + head) * tokens + token) * 128u + local;
q_out[out] = q * sums[0]; k_out[out] = k * sums[4];
constexpr uint per_key = NV / NK;
for (uint i = 0u; i < per_key; ++i) {
    const uint feature = (head * per_key + i) * 128u + local;
    v_out[((ulong(batch) * NV + head * per_key + i) * tokens + token) * 128u + local] =
        convolve(vrow, v_in_strides[1], v_in_strides[2], feature, uint(QKC) + feature);
}
if (token == 0u) for (uint row = 0u; row < 3u; ++row) {
    const ulong destination = (ulong(batch) * 3u + row) * C;
    const int64_t position = int64_t(tokens - 3u + row);
    state_out[destination + qc] = float(qrow[position * qk_strides[1] + (FEATURE_CONTIGUOUS ? int64_t(qc) : int64_t(qc) * qk_strides[2])]);
    state_out[destination + kc] = float(qrow[position * qk_strides[1] + (FEATURE_CONTIGUOUS ? int64_t(kc) : int64_t(kc) * qk_strides[2])]);
    for (uint i = 0u; i < per_key; ++i) {
        const uint feature = (head * per_key + i) * 128u + local;
        state_out[destination + QKC + feature] = float(vrow[position * v_in_strides[1] + (FEATURE_CONTIGUOUS ? int64_t(feature) : int64_t(feature) * v_in_strides[2])]);
    }
}
};
if (qk_strides[2] == 1 && v_in_strides[2] == 1) run(integral_constant<bool, true>{});
else run(integral_constant<bool, false>{});
)METAL", "", false, false, options);
    }();
    return kernel;
}

array projection_contiguous(const array& value) {
    if (value.ndim() > 0 && value.size() == std::size_t(value.shape(-1)))
        return tyloi::metal::row_contiguous_view(value, mlx::core::default_stream(mlx::core::default_device()));
    return mlx::core::contiguous(value);
}

array float32_contiguous(const array& value) {
    auto result = value;
    if (result.dtype() != mlx::core::float32) {
        result = mlx::core::astype(result, mlx::core::float32);
    }
    return projection_contiguous(result);
}

array floating_contiguous(const array& value) {
    auto result = value;
    if (result.dtype() != mlx::core::float16 &&
        result.dtype() != mlx::core::float32) {
        result = mlx::core::astype(result, mlx::core::float16);
    }
    return projection_contiguous(result);
}

array floating_strided(const array& value) {
    auto result = value;
    if (result.dtype() != mlx::core::float16 &&
        result.dtype() != mlx::core::bfloat16 &&
        result.dtype() != mlx::core::float32) {
        result = mlx::core::astype(result, mlx::core::float16);
    }
    return result;
}

array real_contiguous(const array& value) {
    auto result = value;
    if (result.dtype() != mlx::core::float16 &&
        result.dtype() != mlx::core::bfloat16 &&
        result.dtype() != mlx::core::float32) {
        result = mlx::core::astype(result, mlx::core::float16);
    }
    return projection_contiguous(result);
}

int checked_int(std::int64_t value, const char* name) {
    if (value < 0 || value > std::numeric_limits<int>::max()) {
        throw std::runtime_error(
            std::string(name) + " exceeds MLX Metal grid limits");
    }
    return static_cast<int>(value);
}

struct ConvWeight {
    array values;
    int kernel;
};

ConvWeight normalize_conv_weight(
    const array& weight,
    int channels) {
    auto source = float32_contiguous(weight);
    int kernel = 0;
    if (source.ndim() == 3 &&
        source.shape(0) == channels &&
        source.shape(1) == 1) {
        kernel = source.shape(2);
        source = mlx::core::reshape(
            source,
            Shape{channels, kernel});
    } else if (source.ndim() == 2 &&
               source.shape(0) == channels) {
        kernel = source.shape(1);
    } else if (source.ndim() == 2 &&
               source.shape(1) == channels) {
        kernel = source.shape(0);
        source = mlx::core::transpose(source);
    } else {
        throw std::runtime_error(
            "SSM convolution weight must have [C,1,K], [C,K], "
            "or [K,C] shape");
    }
    if (kernel <= 0) {
        throw std::runtime_error(
            "SSM convolution kernel width must be positive");
    }
    return {
        mlx::core::contiguous(source),
        kernel,
    };
}

ConvWeight normalize_cached_conv_weight(
    const array& weight,
    int channels) {
    auto source = real_contiguous(weight);
    int kernel = 0;
    if (source.ndim() == 3 &&
        source.shape(0) == channels &&
        source.shape(1) == 1) {
        kernel = source.shape(2);
        source = mlx::core::reshape(source, Shape{channels, kernel});
    } else if (source.ndim() == 2 &&
               source.shape(0) == channels) {
        kernel = source.shape(1);
    } else if (source.ndim() == 2 &&
               source.shape(1) == channels) {
        kernel = source.shape(0);
        source = mlx::core::transpose(source);
    } else {
        throw std::runtime_error(
            "cached depthwise convolution weight must have [C,1,K], "
            "[C,K], or [K,C] shape");
    }
    if (kernel <= 0) {
        throw std::runtime_error(
            "cached depthwise convolution kernel width must be positive");
    }
    return {mlx::core::contiguous(source), kernel};
}

struct ConvBias {
    array values;
    bool present;
};

ConvBias normalize_conv_bias(
    const std::optional<array>& bias,
    int channels) {
    if (!bias.has_value()) {
        return {
            mlx::core::zeros(Shape{channels}, mlx::core::float32),
            false,
        };
    }
    auto result = float32_contiguous(*bias);
    if (result.ndim() != 1 || result.shape(0) != channels) {
        throw std::runtime_error(
            "SSM convolution bias width mismatch");
    }
    return {std::move(result), true};
}

bool cached_depthwise_conv_fast_path_enabled() noexcept {
    static const bool enabled = [] {
        const char* setting =
            std::getenv("TYLOINFER_METAL_CACHED_DEPTHWISE_CONV_FAST");
        return setting == nullptr || std::atoi(setting) != 0;
    }();
    return enabled;
}

bool gdn_blocked_prefill_enabled() noexcept {
    static const bool enabled = [] {
        const char* setting =
            std::getenv("TYLOINFER_METAL_GDN_BLOCKED_PREFILL");
        return setting == nullptr || std::atoi(setting) != 0;
    }();
    return enabled;
}

std::vector<std::pair<std::string, mlx::core::fast::TemplateArg>>
gdn_templates(
    int batch,
    int query_heads,
    int value_heads,
    int dimension,
    bool key_decay_attention,
    bool transposed_state,
    bool tiled_heads) {
    return {
        {"B", batch},
        {"HQ", query_heads},
        {"HV", value_heads},
        {"D", dimension},
        {"KDA", static_cast<int>(key_decay_attention)},
        {"TRANSPOSED_STATE", static_cast<int>(transposed_state)},
        {"TILED_HEADS", static_cast<int>(tiled_heads)},
    };
}

} // namespace

MlxGatedDeltaGates gated_delta_gates(
    const array& alpha,
    const array& beta,
    const array& dt_bias,
    const array& decay_scale) {
    const auto floating = [](Dtype dtype) {
        return dtype == mlx::core::float32 ||
            dtype == mlx::core::float16 || dtype == mlx::core::bfloat16;
    };
    if (alpha.ndim() != 3 || alpha.shape(0) <= 0 ||
        alpha.shape(1) <= 0 || alpha.shape(2) <= 0 ||
        beta.shape() != alpha.shape() || dt_bias.ndim() != 1 ||
        decay_scale.ndim() != 1 || dt_bias.shape(0) != alpha.shape(2) ||
        decay_scale.shape(0) != alpha.shape(2) ||
        !floating(alpha.dtype()) || !floating(beta.dtype()) ||
        !floating(dt_bias.dtype()) || !floating(decay_scale.dtype())) {
        throw std::invalid_argument("Gated DeltaNet gate geometry/dtype mismatch");
    }
    const char* setting = std::getenv("TYLOINFER_METAL_GDN_GATES");
    if (setting != nullptr && std::string(setting) == "0") {
        auto input = mlx::core::astype(alpha, mlx::core::float32) +
            mlx::core::astype(dt_bias, mlx::core::float32);
        auto softplus = mlx::core::maximum(input, array(0.0f)) +
            mlx::core::log1p(mlx::core::exp(-mlx::core::abs(input)));
        return {
            mlx::core::transpose(
                mlx::core::astype(decay_scale, mlx::core::float32) * softplus,
                {0, 2, 1}),
            mlx::core::transpose(
                mlx::core::sigmoid(mlx::core::astype(beta, mlx::core::float32)),
                {0, 2, 1}),
        };
    }
    const Shape output_shape{alpha.shape(0), alpha.shape(2), alpha.shape(1)};
    auto outputs = gdn_gates_kernel()(
        {alpha, beta, dt_bias, decay_scale},
        {output_shape, output_shape},
        {mlx::core::float32, mlx::core::float32},
        {checked_int(alpha.size(), "Gated DeltaNet gate grid"), 1, 1},
        {256, 1, 1},
        {
            {"BATCH", alpha.shape(0)},
            {"HEADS", alpha.shape(2)},
        },
        std::nullopt,
        false,
        {});
    return {std::move(outputs.at(0)), std::move(outputs.at(1))};
}

array gated_delta_output_norm(
    const array& recurrent,
    const array& gate,
    const array& norm_weight,
    float eps,
    bool silu_gate,
    Dtype output_dtype) {
    const auto floating = [](Dtype dtype) {
        return dtype == mlx::core::float16 || dtype == mlx::core::bfloat16 ||
            dtype == mlx::core::float32;
    };
    if (recurrent.ndim() != 4 || recurrent.shape(0) <= 0 ||
        recurrent.shape(1) <= 0 || recurrent.shape(2) <= 0 ||
        (recurrent.shape(3) != 32 && recurrent.shape(3) != 64 && recurrent.shape(3) != 128) ||
        gate.shape() != Shape{recurrent.shape(0), recurrent.shape(2),
            recurrent.shape(1) * recurrent.shape(3)} ||
        norm_weight.shape() != Shape{recurrent.shape(3)} ||
        !floating(recurrent.dtype()) || !floating(gate.dtype()) ||
        !floating(norm_weight.dtype()) || !floating(output_dtype) ||
        !std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument("Gated DeltaNet output norm geometry/dtype mismatch");
    }
    const std::int64_t rows = static_cast<std::int64_t>(recurrent.shape(0)) *
        recurrent.shape(1) * recurrent.shape(2);
    return gdn_output_norm_kernel()(
        {mlx::core::contiguous(recurrent), mlx::core::contiguous(gate),
         float32_contiguous(norm_weight), array({eps}, Shape{1})},
        {gate.shape()},
        {output_dtype},
        {checked_int(((rows + 3) / 4) * 128, "GDN output norm grid"), 1, 1},
        {128, 1, 1},
        {{"T", output_dtype}, {"B", recurrent.shape(0)},
         {"HEADS", recurrent.shape(1)},
         {"D", recurrent.shape(3)}, {"SILU_GATE", static_cast<int>(silu_gate)}},
        std::nullopt,
        false,
        {}).front();
}

MlxGatedDeltaDecodeResult gated_delta_decode_step(
    const array& qk,
    const array& value,
    const array& output_gate,
    const array& alpha,
    const array& beta,
    const array& convolution_state,
    const array& recurrent_state,
    const array& convolution_weight,
    const array& dt_bias,
    const array& decay_scale,
    const array& norm_weight,
    int key_heads,
    int value_heads,
    int dimension,
    float convolution_eps,
    float norm_eps,
    bool output_gate_silu, bool tiled_heads, Dtype output_dtype, bool transposed_state, bool round_fp16) {
    return gated_delta_decode_steps({{qk, value, output_gate, alpha, beta,
        convolution_state, recurrent_state}}, convolution_weight, dt_bias,
        decay_scale, norm_weight, key_heads, value_heads, dimension,
        convolution_eps, norm_eps, output_gate_silu, tiled_heads, output_dtype, transposed_state, round_fp16).front();
}

namespace {
// Adapted from Splash 1.8.1 runtime/metal/kernels/common/gdn_decode.h.
// A row is raw QKV, normalized K, V, decay and beta, all FP32. The lazy
// standalone fold and the next verification use identical arithmetic.
constexpr auto fold_prologue = R"METAL(
constexpr uint K = uint(HK * 128), S = C + K + V + 2u * uint(HV);
const uint taken = layout[path];
alignas(16) threadgroup float fk[8 * 128], fv[8 * 128];
threadgroup float fdecay[8], fbeta[8];
if (group < taken) {
    const uint p = layout[path + 1u + group] * S + C;
    for (uint t = lane; t < 128u; t += 32u) {
        fk[group * 128u + t] = prev[p + kh * 128u + t];
        fv[group * 128u + t] = prev[p + K + head * 128u + t];
    }
    if (lane == 0u) {
        fdecay[group] = prev[p + K + V + head];
        fbeta[group] = prev[p + K + V + uint(HV) + head];
    }
}
if (group < 3u) {
    const uint old = taken + group;
    const uint raw = old < 3u ? 0u : layout[path + old - 2u] * S;
    for (uint i = lane; i < 128u; i += 32u) {
        for (uint j = key_writer ? 0u : 2u; j < 3u; ++j) {
            const uint c = (j == 2u ? QK + head * 128u : j * K + kh * 128u) + i;
            conv_out[(3u * request + group) * C + c] = old < 3u ? history[old * C + c] : prev[raw + c];
        }
    }
}
)METAL";

constexpr auto fold_scan = R"METAL(
    float4 committed[4];
#pragma unroll
    for (uint c = 0; c < 4; ++c)
        committed[c] = float4(reinterpret_cast<device const packed_float4*>(state)[(head * 128u + base + c) * 32u + lane]);
    for (uint t = 0; t < taken; ++t) {
        const float4 k = reinterpret_cast<threadgroup float4*>(fk)[t * 32u + lane];
        float4 sums = 0.f;
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
            committed[c] *= fdecay[t];
#pragma unroll
            for (uint i = 0; i < 4; ++i) sums[c] += committed[c][i] * k[i];
        }
        const float4 v = reinterpret_cast<threadgroup float4*>(fv)[t * 32u + base / 4u];
        const float4 delta = (v - simd_sum(sums)) * fbeta[t];
#pragma unroll
        for (uint c = 0; c < 4; ++c) committed[c] += k * delta[c];
    }
#pragma unroll
    for (uint c = 0; c < 4; ++c)
        reinterpret_cast<device float4*>(state_out)[((request * uint(HV) + head) * 128u + base + c) * 32u + lane] = committed[c];
)METAL";
} // namespace

MlxGatedDeltaDecodeState fold_packed_gated_delta_tree(const MlxGatedDeltaDecodeState& state,
    const MlxGatedDeltaPending& pending, int key_heads, int value_heads, bool tiled_heads) {
    if (pending.path.empty() || pending.path.size() > 8 || key_heads <= 0 || value_heads <= 0 ||
            value_heads % key_heads || pending.tape.ndim() != 2 || pending.tape.dtype() != mlx::core::float32 ||
            pending.tape.shape(1) != (3 * key_heads + 2 * value_heads) * 128 + 2 * value_heads ||
            state.convolution.ndim() != 3 || pending.slot < 0 || pending.slot >= state.convolution.shape(0) ||
            state.convolution.shape(1) != 3 || state.convolution.shape(2) != (2 * key_heads + value_heads) * 128 ||
            state.recurrent.shape() != Shape{state.convolution.shape(0), value_heads, 128, 128})
        throw std::invalid_argument("invalid GDN packed tree fold");
    for (const auto* a : {&state.convolution, &state.recurrent, &pending.tape})
        if (a->dtype() != mlx::core::float32 || !a->flags().row_contiguous)
            throw std::invalid_argument("GDN fold requires contiguous FP32 state");
    std::array<int, 10> indices{int(pending.path.size())};
    for (std::size_t i = 0; i < pending.path.size(); ++i) {
        if (pending.first < 0 || pending.path[i] < 0 || pending.path[i] >= pending.tape.shape(0) - pending.first)
            throw std::invalid_argument("invalid GDN packed tree node");
        indices[i + 1] = pending.first + pending.path[i];
    }
    indices[9] = pending.slot;
    static const auto fold = tyloi::metal::custom_kernel("tyloinfer_gdn_fold_packed_tree",
        {"histories", "states", "prev", "layout"}, {"conv_out", "state_out"}, std::string(R"METAL(
const uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
const uint head = threadgroup_position_in_grid.x, request = 0u, path = 0u;
const uint kh = TILED ? head % uint(HK) : head / uint(HV / HK);
const bool key_writer = TILED ? head < uint(HK) : head % uint(HV / HK) == 0u;
constexpr uint QK = uint(2 * HK * 128), V = uint(HV * 128), C = QK + V;
const device float* history = histories + uint(layout[9]) * 3u * C;
const device float* state = states + uint(layout[9]) * uint(HV) * 128u * 128u;
)METAL") + fold_prologue + R"METAL(
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint base = group * 16u; base < (group + 1u) * 16u; base += 4u) {
)METAL" + fold_scan + "}\n", "", false);
    // The first three inputs are recovered only while both outputs still
    // refer to this unscheduled operation.
    auto result = fold({state.convolution, state.recurrent, pending.tape,
        array(indices.data(), {10}, mlx::core::int32)},
        {{1, 3, state.convolution.shape(2)}, {1, value_heads, 128, 128}},
        {mlx::core::float32, mlx::core::float32},
        {value_heads * 256, 1, 1}, {256, 1, 1},
        {{"HK", key_heads}, {"HV", value_heads}, {"TILED", static_cast<int>(tiled_heads)}}, std::nullopt, false, {});
    return {std::move(result[0]), std::move(result[1])};
}

MlxGatedDeltaBlocks gated_delta_blocks(std::span<const MlxGatedDeltaTreeLane> lanes,
        std::span<const MlxGatedDeltaPending> pending) {
    MlxGatedDeltaBlocks result;
    if (lanes.empty() || lanes.size() > result.block.size() ||
            (!pending.empty() && pending.size() != lanes.size()))
        throw std::invalid_argument("invalid GDN block count");
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto block = result.count;
        if (!pending.empty()) {
            for (std::size_t k = 0; k < result.count; ++k) {
                const auto j = result.first_lane[k];
                if (lanes[i].convolution.id() == lanes[j].convolution.id() &&
                        lanes[i].recurrent.id() == lanes[j].recurrent.id() &&
                        pending[i].tape.id() == pending[j].tape.id()) {
                    block = k;
                    break;
                }
            }
        }
        if (block == result.count) result.first_lane[result.count++] = i;
        result.block[i] = block;
    }
    return result;
}

MlxGatedDeltaPackedTreeResult gated_delta_decode_packed_trees(
    const std::vector<array>& projections, std::span<const MlxGatedDeltaTreeLane> lanes,
    const array& convolution_weight, const array& dt_bias, const array& decay_scale,
    const array& norm_weight, int key_heads, int value_heads,
    float norm_eps, bool silu_gate, bool tiled_heads, Dtype output_dtype,
    std::span<const MlxGatedDeltaPending> pending) {
    const bool combined = !pending.empty();
    constexpr int dimension = 128;
    if (lanes.empty() || lanes.size() > (combined ? 8u : 4u) || projections.size() != (combined ? 4u : 5u) ||
        key_heads < 1 || value_heads < 1 || value_heads % key_heads)
        throw std::invalid_argument("invalid GDN verification tree geometry");
    const int key_width = key_heads * dimension, value_width = value_heads * dimension;
    const int channels = 2 * key_width + value_width;
    const auto weight = normalize_conv_weight(convolution_weight, channels);
    if (weight.kernel != 4) throw std::invalid_argument("GDN verification tree requires four convolution taps");

    std::vector<std::uint32_t> paths, layout;
    std::vector<int> taps;
    paths.reserve(16 * lanes.size());
    taps.reserve(64 * lanes.size());
    layout.reserve((combined ? 13 : 2) * lanes.size() + 2);
    const auto blocks = gated_delta_blocks(lanes, pending);
    if (blocks.count > 4) throw std::invalid_argument("too many independent GDN tree blocks");
    if (combined) layout.push_back(static_cast<std::uint32_t>(lanes.size()));
    int longest = 0;
    for (const auto& lane : lanes) {
        const int rows = static_cast<int>(lane.parents.size());
        if (rows < 1 || rows > 16 || lane.parents.front() != -1 ||
            lane.convolution.ndim() != 3 || (!combined && lane.convolution.shape(0) != 1) ||
            lane.convolution.shape(1) != 3 || lane.convolution.shape(2) != channels ||
            lane.recurrent.shape() != Shape{lane.convolution.shape(0), value_heads, dimension, dimension})
            throw std::invalid_argument("invalid GDN verification tree geometry");
        const auto begin = paths.size();
        layout.push_back(static_cast<std::uint32_t>(begin));
        layout.push_back(static_cast<std::uint32_t>(rows));
        longest = std::max(longest, rows);
        paths.push_back(1);
        taps.resize(4 * (begin + rows));
        for (int node = 0; node < rows; ++node) {
            if (node) {
                const int parent = lane.parents[node];
                if (parent < 0 || parent >= node)
                    throw std::invalid_argument("invalid GDN verification tree parent");
                paths.push_back(paths[begin + parent] | (1u << node));
            }
            int parent = node;
            int history = 2;
            for (int tap = 3; tap >= 0; --tap) {
                taps[4 * (begin + node) + tap] = parent >= 0 ? 3 + parent : history--;
                if (parent >= 0) parent = lane.parents[parent];
            }
        }
    }
    const int total_rows = static_cast<int>(paths.size());
    layout.push_back(static_cast<std::uint32_t>(total_rows));
    // Combined execution consumes the unsplit QKV projection. The tape
    // stores raw convolution inputs, normalized K/V and both gates per row.
    const int stride = channels + key_width + value_width + 2 * value_heads;
    if (combined) {
        if (pending.size() != lanes.size() || longest > 8 ||
            projections[0].shape() != Shape{1, total_rows, channels} ||
            projections[1].shape() != Shape{1, total_rows, value_width} ||
            projections[2].shape() != Shape{1, total_rows, value_heads} ||
            projections[3].shape() != projections[2].shape())
            throw std::invalid_argument("invalid GDN pending tree geometry");
        for (std::size_t i = 0; i < pending.size(); ++i) {
            const auto& row = pending[i];
            if (row.slot < 0 || row.slot >= lanes[i].convolution.shape(0) || row.first < 0)
                throw std::invalid_argument("invalid GDN block slot");
            layout.push_back(static_cast<std::uint32_t>(blocks.block[i]));
            layout.push_back(static_cast<std::uint32_t>(row.slot));
            if (row.path.size() > 8 || (!row.path.empty() && (row.tape.dtype() != mlx::core::float32 ||
                    row.tape.ndim() != 2 || row.tape.shape(1) != stride)))
                throw std::invalid_argument("invalid GDN pending tape");
            layout.push_back(static_cast<std::uint32_t>(row.path.size()));
            for (int node : row.path) {
                if (node < 0 || node >= row.tape.shape(0) - row.first)
                    throw std::invalid_argument("invalid GDN pending node");
                layout.push_back(static_cast<std::uint32_t>(row.first + node));
            }
            layout.insert(layout.end(), 8 - row.path.size(), 0);
        }
    } else if (projections[0].shape() != Shape{1, total_rows, 2 * key_width} ||
        projections[1].shape() != Shape{1, total_rows, value_width} ||
        projections[2].shape() != projections[1].shape() ||
        projections[3].shape() != Shape{1, total_rows, value_heads} ||
        projections[4].shape() != projections[3].shape())
        throw std::invalid_argument("invalid GDN verification tree projections");
    const char* gates_setting = std::getenv("TYLOINFER_METAL_GDN_GATES");
    const bool allow_gates = !gates_setting || std::string_view(gates_setting) != "0";
    // One tree has only one workgroup per value head. Give each group
    // twice as many SIMD groups to cover the recurrent state columns.
    const bool single = !combined && lanes.size() == 1 && allow_gates && key_heads == 16 && value_heads == 32 &&
        metal_apple_gpu_core_count() >= 32;
    const bool fuse_gates = combined || single || (lanes.size() > 1 && allow_gates);
    const int threads = single ? 512 : 256;
    auto gates = fuse_gates
        ? MlxGatedDeltaGates{real_contiguous(projections[combined ? 2 : 3]), real_contiguous(projections[combined ? 3 : 4])}
        : gated_delta_gates(projections[3], projections[4], dt_bias, decay_scale);
    auto decay = fuse_gates ? gates.gate : mlx::core::exp(gates.gate);
    // As in Splash, a threadgroup verifies one value head of one request.
    // Keep its projected key/value and gate rows for the accepted-path fold.
    static const auto kernels = [] {
        const auto make_decode = [](bool wide, bool fold) {
            std::vector<std::string> inputs = fold ? std::vector<std::string>{"qkv"} : std::vector<std::string>{"qk", "value"};
            inputs.insert(inputs.end(), {"history0", "state0", "history1", "state1"});
            if (wide) inputs.insert(inputs.end(), {"history2", "state2", "history3", "state3"});
            inputs.insert(inputs.end(), {"weight", "taps", "paths", "alpha", "beta", "gate", "norm", "eps", "layout", "bias", "scale"});
            if (fold) {
                inputs.insert(inputs.end(), {"tape0", "tape1"});
                if (wide) inputs.insert(inputs.end(), {"tape2", "tape3"});
            }
            const auto previous = !fold ? "" : wide
                ? "const device float* prev = which == 0 ? tape0 : which == 1 ? tape1 : which == 2 ? tape2 : tape3;\n"
                : "const device float* prev = which == 0 ? tape0 : tape1;\n";
            const auto state_select = wide ? R"METAL(const device float* histBlock = which < 2u ? (which == 0u ? history0 : history1)
    : (which == 2u ? history2 : history3);
const device float* stateBlock = which < 2u ? (which == 0u ? state0 : state1)
    : (which == 2u ? state2 : state3);
)METAL" : R"METAL(const device float* histBlock = which == 0u ? history0 : history1;
const device float* stateBlock = which == 0u ? state0 : state1;
)METAL";
            const auto source = std::string(R"METAL(
const uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
const uint request = threadgroup_position_in_grid.y;
// A combined kernel reads the live width from the layout, so request
// arrivals and departures reuse the same pipelines as at load time.
const uint start = LANES == 0 ? 1u : 0u;
const uint count = LANES == 0 ? layout[0] : uint(LANES);
const uint begin = layout[start + 2u * request], rows = layout[start + 2u * request + 1u];
const uint head = threadgroup_position_in_grid.x, total = layout[start + 2u * count];
const uint index = start + 2u * count + 1u + request * 11u;
const uint which = LANES == 0 ? layout[index] : request;
)METAL") + previous + state_select + R"METAL(const uint kh = TILED ? head % uint(HK) : head / uint(HV / HK);
const bool key_writer = TILED ? head < uint(HK) : head % uint(HV / HK) == 0u;
constexpr uint QK = uint(2 * HK * 128), V = uint(HV * 128), C = QK + V;
)METAL" + (fold ? std::string(R"METAL(
const uint path = index + 2u;
const uint slot = layout[index + 1u];
const device float* history = histBlock + 3u * C * slot;
const device float* state = stateBlock + slot * uint(HV) * 128u * 128u;
)METAL") + fold_prologue + "alignas(16) " : R"METAL(
const device float* history = histBlock;
const device float* state = stateBlock;
)METAL") + R"METAL(threadgroup float query[CAP * 128], key[CAP * 128], val[CAP * 128], coef[CAP * CAP];
threadgroup float decay_cache[CAP], beta_cache[CAP];
constexpr uint groups = uint(GROUPS);
const auto load_gate = [&](uint row) {
    if (FUSE_GATES) {
        // Match gated_delta_gates' FP32 softplus and sigmoid.
        const uint src = (begin + row) * uint(HV) + head;
        const float x = float(alpha[src]) + bias[head];
        const float exp_term = metal::precise::exp(-abs(x));
        const float plus_one = 1.f + exp_term;
        const float log_term = plus_one == 1.f ? exp_term :
            exp_term * (metal::precise::log(plus_one) / (plus_one - 1.f));
        const float log_decay = scale[head] * (max(x, 0.f) + log_term);
        const float b = float(beta[src]), tail = 1.f / (1.f + metal::precise::exp(abs(b)));
        decay_cache[row] = metal::precise::exp(log_decay);
        beta_cache[row] = b < 0.f ? tail : 1.f - tail;
)METAL" + (fold ? R"METAL(
        const uint dst = (begin + row) * S + C + K + V + head;
        current[dst] = decay_cache[row];
        current[dst + uint(HV)] = beta_cache[row];
)METAL" : R"METAL(
        const uint dst = begin * uint(HV) + head * rows + row;
        decays[dst] = decay_cache[row];
        betas[dst] = beta_cache[row];
)METAL") + R"METAL(
    } else {
        decay_cache[row] = float(alpha[head * total + begin + row]);
        beta_cache[row] = float(beta[head * total + begin + row]);
    }
};
if (groups == 16u && group == groups - 1u && lane < rows) load_gate(lane);
for (uint row = group; row < rows; row += groups) {
    if (groups == 8u && lane == 0u) load_gate(row);
    float vector[3][4], square[2] = {0.f, 0.f};
    for (uint component = 0; component < 3; ++component) {
        const uint base = component == 0u ? kh * 128u : component == 1u ? (uint(HK) + kh) * 128u : QK + head * 128u;
        for (uint i = 0; i < 4; ++i) {
            const uint c = base + lane + i * 32u;
            float sum = 0.f;
            for (uint tap = 0; tap < 4; ++tap) {
                const uint src = uint(taps[(begin + row) * 4u + tap]);
)METAL" + (fold ? R"METAL(
                const uint old = taken + src;
                const float x = src >= 3u ? float(qkv[(begin + src - 3u) * C + c]) :
                    old < 3u ? history[old * C + c] : prev[layout[path + old - 2u] * S + c];
)METAL" : R"METAL(
                const float x = src < 3u ? history[src * C + c] : c < QK ?
                    float(qk[(begin + src - 3u) * QK + c]) : float(value[(begin + src - 3u) * V + c - QK]);
)METAL") + R"METAL(
                sum += x * weight[c * 4u + tap];
            }
            vector[component][i] = sum / (1.f + exp(-sum));
            if (component < 2u) square[component] += vector[component][i] * vector[component][i];
        }
    }
    const float q_norm = 1.f / max(sqrt(simd_sum(square[0])), 1.e-6f);
    const float k_norm = 1.f / max(sqrt(simd_sum(square[1])), 1.e-6f);
    for (uint i = 0; i < 4; ++i) {
        const uint dim = lane + i * 32u, at = row * 128u + dim;
        query[at] = vector[0][i] * q_norm;
        key[at] = vector[1][i] * k_norm;
        val[at] = vector[2][i];
)METAL" + (fold ? R"METAL(
        const uint dst = (begin + row) * S, src = (begin + row) * C;
        const uint k = kh * 128u + dim, v = head * 128u + dim;
        if (key_writer) {
            current[dst + k] = float(qkv[src + k]);
            current[dst + K + k] = float(qkv[src + K + k]);
            current[dst + C + k] = key[at];
        }
        current[dst + QK + v] = float(qkv[src + QK + v]);
        current[dst + C + K + v] = val[at];
)METAL" : R"METAL(
        if (key_writer) keys[(begin * uint(HK) + kh * rows + row) * 128u + dim] = key[at];
        values[(begin * uint(HV) + head * rows + row) * 128u + dim] = val[at];
)METAL") + R"METAL(
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint row = group; row < rows; row += groups) {
    const uint at = row * 128u + lane * 4u;
    float z[4], a = 0.f;
    for (uint i = 0; i < 4; ++i) z[i] = query[at + i];
    for (uint up = paths[begin + row]; up;) {
        const uint parent = 31 - clz(up);
        up &= ~(1u << parent);
        const uint from = parent * 128u + lane * 4u;
        float sum = 0.f;
        for (uint i = 0; i < 4; ++i) sum += key[from + i] * z[i];
        const float c = beta_cache[parent] * simd_sum(sum);
        const float d = decay_cache[parent];
        for (uint i = 0; i < 4; ++i) z[i] = d * (z[i] - c * key[from + i]);
        if (lane == parent) a = c;
    }
    for (uint i = 0; i < 4; ++i) query[at + i] = z[i];
    if (lane < uint(CAP)) coef[row * uint(CAP) + lane] = a;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint base = group * (128u / groups); base < (group + 1u) * (128u / groups); base += 4u) {
)METAL" + (fold ? std::string(fold_scan) + R"METAL(
    for (uint row = 0; row < rows; ++row) {
        const float4 q = reinterpret_cast<threadgroup float4*>(query)[row * 32u + lane];
        float4 sums = lane < rows ? coef[row * uint(CAP) + lane] *
            reinterpret_cast<threadgroup float4*>(val)[lane * 32u + base / 4u] : 0.f;
#pragma unroll
        for (uint c = 0; c < 4; ++c) {
#pragma unroll
            for (uint i = 0; i < 4; ++i) sums[c] += committed[c][i] * q[i];
        }
        sums = simd_sum(sums);
        if (lane == 0u) reinterpret_cast<threadgroup float4*>(key)[row * 32u + base / 4u] = sums * rsqrt(128.f);
    }
)METAL" : R"METAL(
    float committed[4][4];
    for (uint c = 0; c < 4; ++c)
        for (uint i = 0; i < 4; ++i)
            committed[c][i] = state[(head * 128u + base + c) * 128u + lane * 4u + i];
    for (uint row = 0; row < rows; ++row) {
        const float a = lane < rows ? coef[row * uint(CAP) + lane] : 0.f;
        for (uint c = 0; c < 4; ++c) {
            float sum = lane < rows ? a * val[lane * 128u + base + c] : 0.f;
            for (uint i = 0; i < 4; ++i) sum += committed[c][i] * query[row * 128u + lane * 4u + i];
            sum = simd_sum(sum);
            if (lane == 0u) key[row * 128u + base + c] = sum * rsqrt(128.f);
        }
    }
)METAL") + R"METAL(
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint row = group; row < rows; row += groups) {
    float normalized[4], square = 0.f;
    for (uint i = 0; i < 4; ++i) {
        normalized[i] = key[row * 128u + lane + i * 32u];
        square += normalized[i] * normalized[i];
    }
    const float inv = metal::precise::rsqrt(simd_sum(square) / 128.f + eps[0]);
    for (uint i = 0; i < 4; ++i) {
        const uint c = lane + i * 32u, out = (begin + row) * V + head * 128u + c;
        const float z = float(gate[out]), tail = 1.f / (1.f + metal::precise::exp(abs(z)));
        const float sigmoid = z < 0.f ? tail : 1.f - tail;
        output[out] = T(normalized[i] * inv * norm[c] * (SILU ? z * sigmoid : sigmoid));
    }
}
)METAL";
            if (fold) return tyloi::metal::custom_kernel("tyloinfer_gdn_tree_update", inputs,
                {"output", "conv_out", "state_out", "current"}, source);
            return tyloi::metal::custom_kernel("tyloinfer_gdn_tree_decode", inputs,
                {"output", "keys", "values", "decays", "betas"}, source);
        };
        return std::array{make_decode(false, false), make_decode(true, false),
                          make_decode(false, true), make_decode(true, true)};
    }();
    const bool wide = blocks.count > 2;
    const auto source_lane = [&](std::size_t i) {
        return blocks.first_lane[std::min(i, blocks.count - 1)];
    };
    const Shape gate_tape{fuse_gates ? total_rows * value_heads : 1};
    std::vector<array> inputs{real_contiguous(projections[0])};
    inputs.reserve(wide ? 24 : 18);
    if (!combined) inputs.push_back(real_contiguous(projections[1]));
    for (std::size_t i = 0; i < (wide ? 4u : 2u); ++i) {
        const auto& lane = lanes[source_lane(i)];
        inputs.push_back(float32_contiguous(lane.convolution));
        inputs.push_back(float32_contiguous(lane.recurrent));
    }
    inputs.insert(inputs.end(), {weight.values, array(taps.begin(), {total_rows, 4}, mlx::core::int32),
        array(paths.begin(), {total_rows}, mlx::core::uint32), decay, gates.beta,
        real_contiguous(projections[combined ? 1 : 2]), float32_contiguous(norm_weight), array({norm_eps}),
        array(layout.begin(), {static_cast<int>(layout.size())}, mlx::core::uint32),
        float32_contiguous(dt_bias), float32_contiguous(decay_scale)});
    if (combined) {
        for (std::size_t i = 0; i < (wide ? 4u : 2u); ++i)
            inputs.push_back(float32_contiguous(pending[source_lane(i)].tape));
        const int n = static_cast<int>(lanes.size());
        auto result = kernels[2 + wide](inputs,
            {projections[1].shape(), {n, 3, channels}, {n, value_heads, 128, 128}, {total_rows, stride}},
            {output_dtype, mlx::core::float32, mlx::core::float32, mlx::core::float32},
            {value_heads * 256, n, 1}, {256, 1, 1},
            {{"HK", key_heads}, {"HV", value_heads}, {"TILED", static_cast<int>(tiled_heads)},
             {"GROUPS", 8}, {"CAP", 8}, {"SILU", static_cast<int>(silu_gate)}, {"LANES", 0},
             {"FUSE_GATES", 1}, {"T", output_dtype}}, std::nullopt, false, {});
        return {std::move(result[0]), {}, MlxGatedDeltaTreeState{
            std::move(result[1]), std::move(result[2]), std::move(result[3])}};
    }
    auto result = kernels[wide](inputs,
        {projections[2].shape(), {total_rows * key_width}, {total_rows * value_width}, gate_tape, gate_tape},
        {output_dtype, mlx::core::float32, mlx::core::float32, mlx::core::float32, mlx::core::float32},
        {value_heads * threads, static_cast<int>(lanes.size()), 1}, {threads, 1, 1},
        {{"HK", key_heads}, {"HV", value_heads}, {"TILED", static_cast<int>(tiled_heads)},
         {"GROUPS", threads / 32}, {"CAP", longest <= 8 ? 8 : 16}, {"SILU", static_cast<int>(silu_gate)}, {"LANES", static_cast<int>(lanes.size())},
         {"FUSE_GATES", static_cast<int>(fuse_gates)}, {"T", output_dtype}},
        std::nullopt, false, {});
    std::vector<MlxGatedDeltaTreeResult> tapes;
    tapes.reserve(lanes.size());
    int begin = 0;
    for (const auto& lane : lanes) {
        const int rows = static_cast<int>(lane.parents.size()), end = begin + rows;
        const auto kv = [&](const array& tape, int heads, int width) {
            return mlx::core::reshape(mlx::core::slice(tape, {begin * width}, {end * width}),
                {1, heads, rows, dimension});
        };
        const auto gate = [&](const array& tape) {
            return projection_contiguous(mlx::core::slice(tape, {0, 0, begin}, {1, value_heads, end}));
        };
        const auto gate_rows = [&](const array& fused, const array& separate) {
            return fuse_gates
                ? mlx::core::reshape(mlx::core::slice(fused, {begin * value_heads}, {end * value_heads}),
                    {1, value_heads, rows})
                : gate(separate);
        };
        tapes.push_back({mlx::core::slice(result[0], {0, begin, 0}, {1, end, value_width}),
            kv(result[1], key_heads, key_width), kv(result[2], value_heads, value_width),
            gate_rows(result[3], decay), gate_rows(result[4], gates.beta)});
        begin = end;
    }
    return {std::move(result[0]), std::move(tapes), std::nullopt};
}

MlxGatedDeltaTreeResult gated_delta_decode_tree(const MlxGatedDeltaDecodeInput& input,
    std::span<const int> parents, const array& convolution_weight, const array& dt_bias,
    const array& decay_scale, const array& norm_weight, int key_heads, int value_heads,
    float norm_eps, bool silu_gate, bool tiled_heads, Dtype output_dtype) {
    const MlxGatedDeltaTreeLane lane{parents, input.convolution_state, input.recurrent_state};
    return std::move(gated_delta_decode_packed_trees(
        {input.qk, input.value, input.output_gate, input.alpha, input.beta}, std::span(&lane, 1),
        convolution_weight, dt_bias, decay_scale, norm_weight, key_heads, value_heads,
        norm_eps, silu_gate, tiled_heads, output_dtype).tapes.front());
}

MlxGatedDeltaDecodeState fold_gated_delta_tree(const MlxGatedDeltaDecodeState& state,
    const array& qk, const array& value, const array& keys, const array& values,
    const array& decay, const array& beta, const array& retained, bool tiled_heads) {
    const int rows = qk.shape(1), key_heads = keys.shape(1), value_heads = values.shape(1);
    const int count = static_cast<int>(retained.size());
    // The accepted path folds the normalized tape in order and copies the
    // last three raw convolution rows. The rejected siblings are never read.
    static const auto fold = tyloi::metal::custom_kernel("tyloinfer_gdn_tree_fold",
        {"history", "state", "qk", "value", "keys", "values", "decay", "beta", "retained", "width"},
        {"history_out", "state_out"}, R"METAL(
const uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
const uint head = threadgroup_position_in_grid.x, rows = width[0], count = width[1];
const uint kh = TILED ? head % uint(HK) : head / uint(HV / HK);
constexpr uint QK = uint(2 * HK * 128), V = uint(HV * 128), C = QK + V;
if (group < 3u) {
    const uint src = count + group;
    const uint row = src < 3u ? 0u : uint(retained[src - 3u]);
    const bool writer = TILED ? head < uint(HK) : head % uint(HV / HK) == 0u;
    for (uint i = 0; i < 4; ++i) {
        const uint d = lane + i * 32u, q = kh * 128u + d, k = q + uint(HK) * 128u, v = head * 128u + d;
        if (writer) {
            history_out[group * C + q] = src < 3u ? history[src * C + q] : float(qk[row * QK + q]);
            history_out[group * C + k] = src < 3u ? history[src * C + k] : float(qk[row * QK + k]);
        }
        history_out[group * C + QK + v] = src < 3u ? history[src * C + QK + v] : float(value[row * V + v]);
    }
}
for (uint base = group * 16u; base < (group + 1u) * 16u; base += 4u) {
    float carry[4][4];
    for (uint v = 0; v < 4; ++v)
        for (uint i = 0; i < 4; ++i)
            carry[v][i] = state[(head * 128u + base + v) * 128u + lane * 4u + i];
    for (uint t = 0; t < count; ++t) {
        const uint row = uint(retained[t]), key = (kh * rows + row) * 128u + lane * 4u;
        const uint at = head * rows + row;
        const float d = decay[at], b = beta[at];
        for (uint v = 0; v < 4; ++v) {
            float memory = 0.f;
            for (uint i = 0; i < 4; ++i) { carry[v][i] *= d; memory += carry[v][i] * keys[key + i]; }
            const float delta = (values[at * 128u + base + v] - simd_sum(memory)) * b;
            for (uint i = 0; i < 4; ++i) carry[v][i] += keys[key + i] * delta;
        }
    }
    for (uint v = 0; v < 4; ++v)
        for (uint i = 0; i < 4; ++i)
            state_out[(head * 128u + base + v) * 128u + lane * 4u + i] = carry[v][i];
}
)METAL");
    auto result = fold({float32_contiguous(state.convolution), float32_contiguous(state.recurrent),
        real_contiguous(qk), real_contiguous(value), keys, values, decay, beta, retained,
        array({static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(count)})},
        {state.convolution.shape(), state.recurrent.shape()}, {mlx::core::float32, mlx::core::float32},
        {value_heads * 256, 1, 1}, {256, 1, 1},
        {{"HK", key_heads}, {"HV", value_heads}, {"TILED", static_cast<int>(tiled_heads)}}, std::nullopt, false, {});
    return {std::move(result[0]), std::move(result[1])};
}

std::vector<MlxGatedDeltaDecodeResult> gated_delta_decode_steps(
    const std::vector<MlxGatedDeltaDecodeInput>& requests,
    const array& convolution_weight, const array& dt_bias,
    const array& decay_scale, const array& norm_weight,
    int key_heads, int value_heads, int dimension,
    float convolution_eps, float norm_eps, bool output_gate_silu, bool tiled_heads, Dtype output_dtype,
    bool transposed_state, bool round_fp16) {
    auto bias_values = float32_contiguous(dt_bias);
    auto decay_values = float32_contiguous(decay_scale);
    auto norm_values = float32_contiguous(norm_weight);

    if (requests.empty() || key_heads <= 0 || value_heads <= 0 ||
        value_heads % key_heads != 0 || dimension != 128 ||
        !std::isfinite(convolution_eps) || convolution_eps <= 0.0f ||
        !std::isfinite(norm_eps) || norm_eps <= 0.0f ||
        (output_dtype != mlx::core::float16 && output_dtype != mlx::core::bfloat16 && output_dtype != mlx::core::float32) ||
        (round_fp16 && output_dtype != mlx::core::bfloat16)) {
        throw std::invalid_argument(
            "Gated DeltaNet decode-step geometry is unsupported");
    }
    const int qk_width = 2 * key_heads * dimension;
    const int value_width = value_heads * dimension;
    const int channels = qk_width + value_width;
    if (bias_values.shape() != Shape{value_heads} ||
        decay_values.shape() != Shape{value_heads} ||
        norm_values.shape() != Shape{dimension}) {
        throw std::invalid_argument(
            "Gated DeltaNet decode-step tensors disagree with geometry");
    }
    const auto packed_weight =
        normalize_conv_weight(convolution_weight, channels);
    if (packed_weight.kernel != 4) {
        throw std::invalid_argument(
            "Gated DeltaNet decode-step requires four convolution taps");
    }

    std::vector<array> inputs{packed_weight.values, bias_values, decay_values, norm_values};
    inputs.reserve(4 + requests.size() * 7);
    std::vector<Shape> shapes;
    const bool sequence = std::any_of(requests.begin(), requests.end(), [](const auto& request) {
        return request.qk.ndim() == 3 && request.qk.shape(1) > 1;
    });
    const int fields = sequence ? 5 : 3;
    shapes.reserve(requests.size() * fields);
    GdnStepConfig config{{mlx::core::float32, mlx::core::float32, mlx::core::float32,
        mlx::core::float32, mlx::core::float32}, key_heads, value_heads, output_gate_silu,
        {convolution_eps, norm_eps}, sequence, tiled_heads, output_dtype, transposed_state};
    const int cores = metal_apple_gpu_core_count();
    config.round_fp16 = round_fp16;
    if (sequence && !transposed_state && cores > 0 && value_heads < cores * 2) config.head_splits = 4;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        const auto& request = requests[row];
        const int tokens = request.qk.ndim() == 3 ? request.qk.shape(1) : 0;
        if (tokens < 1 || tokens > 8)
            throw std::invalid_argument("Gated DeltaNet fused decode requires one to eight tokens per request");
        const std::array<Shape, 7> expected{Shape{1, tokens, qk_width}, Shape{1, tokens, value_width},
            Shape{1, tokens, value_width}, Shape{1, tokens, value_heads}, Shape{1, tokens, value_heads},
            Shape{1, 3, channels}, Shape{1, value_heads, dimension, dimension}};
        std::array<array, 7> values{real_contiguous(request.qk), real_contiguous(request.value),
            real_contiguous(request.output_gate), real_contiguous(request.alpha),
            real_contiguous(request.beta), float32_contiguous(request.convolution_state),
            float32_contiguous(request.recurrent_state)};
        for (int index = 0; index < 7; ++index) {
            if (values[index].shape() != expected[index] ||
                (row && index < 5 && values[index].dtype() != config.projection_types[index]))
                throw std::invalid_argument("Gated DeltaNet decode-step tensors disagree with geometry");
            if (!row && index < 5) config.projection_types[index] = values[index].dtype();
            inputs.push_back(std::move(values[index]));
        }
        shapes.insert(shapes.end(), {Shape{1, tokens, value_width}, expected[5], expected[6]});
        if (sequence) shapes.insert(shapes.end(), {Shape{1, value_heads, tokens}, Shape{1, value_heads, tokens}});
    }
    std::vector<Dtype> output_types(shapes.size(), mlx::core::float32);
    for (std::size_t row = 0; row < requests.size(); ++row) output_types[row * fields] = output_dtype;
    auto outputs = array::make_arrays(shapes, output_types,
        std::make_shared<GdnStepPrimitive>(
            mlx::core::default_stream(mlx::core::default_device()), config),
        std::move(inputs));
    std::vector<MlxGatedDeltaDecodeResult> result;
    result.reserve(requests.size());
    for (std::size_t row = 0; row < requests.size(); ++row)
        result.push_back({std::move(outputs[row * fields]), std::move(outputs[row * fields + 1]),
            std::move(outputs[row * fields + 2]),
            sequence ? std::optional<array>(std::move(outputs[row * fields + 3])) : std::nullopt,
            sequence ? std::optional<array>(std::move(outputs[row * fields + 4])) : std::nullopt});
    return result;
}

MlxGatedDeltaBatchDecodeResult gated_delta_decode_batch(
    const std::vector<array>& projections, const std::vector<MlxGatedDeltaDecodeState>& states,
    const array& convolution_weight, const array& dt_bias, const array& decay_scale, const array& norm_weight,
    int key_heads, int value_heads, float convolution_eps, float norm_eps,
    bool output_gate_silu, bool tiled_heads, Dtype output_dtype) {
    if (states.size() < 2 || states.size() > 8 || projections.size() != 5 ||
        key_heads <= 0 || value_heads <= 0 || value_heads % key_heads ||
        !std::isfinite(convolution_eps) || convolution_eps <= 0.f || !std::isfinite(norm_eps) || norm_eps <= 0.f ||
        (output_dtype != mlx::core::float16 && output_dtype != mlx::core::bfloat16 && output_dtype != mlx::core::float32))
        throw std::invalid_argument("invalid Gated DeltaNet decode batch geometry");
    constexpr int dimension = 128;
    const int rows = static_cast<int>(states.size());
    const int qk_width = 2 * key_heads * dimension, value_width = value_heads * dimension;
    const int channels = qk_width + value_width;
    auto bias = float32_contiguous(dt_bias);
    auto decay = float32_contiguous(decay_scale);
    auto norm = float32_contiguous(norm_weight);
    const auto weight = normalize_conv_weight(convolution_weight, channels);
    if (bias.shape() != Shape{value_heads} || decay.shape() != Shape{value_heads} ||
        norm.shape() != Shape{dimension} || weight.kernel != 4)
        throw std::invalid_argument("invalid Gated DeltaNet decode batch weights");

    GdnStepConfig config{{mlx::core::float32, mlx::core::float32, mlx::core::float32,
        mlx::core::float32, mlx::core::float32}, key_heads, value_heads, output_gate_silu, {convolution_eps, norm_eps},
        false, tiled_heads, output_dtype, true};
    config.batch_size = rows;
    std::vector<array> inputs{weight.values, std::move(bias), std::move(decay), std::move(norm)};
    inputs.reserve(9 + 2 * rows);
    const std::array widths{qk_width, value_width, value_width, value_heads, value_heads};
    const auto stream = mlx::core::default_stream(mlx::core::default_device());
    for (int index = 0; index < 5; ++index) {
        auto value = floating_strided(projections[index]);
        if (value.shape() != Shape{1, rows, widths[index]})
            throw std::invalid_argument("invalid Gated DeltaNet decode batch projection");
        config.projection_types[index] = value.dtype();
        inputs.emplace_back(value.shape(), value.dtype(), std::make_shared<GdnProjectionRows>(value, stream),
            std::vector<array>{value});
    }
    const Shape convolution{1, 3, channels}, recurrent{1, value_heads, dimension, dimension};
    std::vector<Shape> shapes{{1, rows, value_width}};
    shapes.reserve(1 + 2 * rows);
    for (const auto& state : states) {
        if (state.convolution.shape() != convolution || state.recurrent.shape() != recurrent)
            throw std::invalid_argument("invalid Gated DeltaNet decode batch state");
        inputs.push_back(float32_contiguous(state.convolution));
        inputs.push_back(float32_contiguous(state.recurrent));
        shapes.insert(shapes.end(), {convolution, recurrent});
    }
    std::vector<Dtype> dtypes(shapes.size(), mlx::core::float32);
    dtypes.front() = output_dtype;
    auto outputs = array::make_arrays(shapes, dtypes,
        std::make_shared<GdnStepPrimitive>(stream, config), std::move(inputs));
    MlxGatedDeltaBatchDecodeResult result{std::move(outputs[0]), {}};
    result.states.reserve(rows);
    for (int row = 0; row < rows; ++row)
        result.states.push_back({std::move(outputs[1 + 2 * row]), std::move(outputs[2 + 2 * row])});
    return result;
}

namespace {

MlxGatedDeltaNetResult gated_delta_net_impl(
    const array& query,
    const array& key,
    const array& value,
    const array& gate,
    const array& beta,
    const std::optional<array>& state,
    bool transposed_state,
    bool tiled_heads,
    bool state_only) {
    auto q = float32_contiguous(query);
    auto k = float32_contiguous(key);
    auto v = float32_contiguous(value);
    auto g = float32_contiguous(gate);
    auto beta_values = float32_contiguous(beta);
    if (q.ndim() != 4) {
        throw std::runtime_error(
            "GDN query must have [B,Hq,T,D] shape");
    }
    const int batch = q.shape(0);
    const int query_heads = q.shape(1);
    const int tokens = q.shape(2);
    const int dimension = q.shape(3);
    if (batch <= 0 || query_heads <= 0 || tokens < 0 ||
        (dimension != 32 && dimension != 64 && dimension != 128)) {
        throw std::runtime_error(
            "GDN dimensions are invalid or unsupported");
    }
    if (k.shape() != q.shape() || v.ndim() != 4) {
        throw std::runtime_error("GDN key/value shape mismatch");
    }
    const int value_heads = v.shape(1);
    if (v.shape(0) != batch ||
        v.shape(2) != tokens ||
        v.shape(3) != dimension ||
        value_heads <= 0 ||
        value_heads % query_heads != 0) {
        throw std::runtime_error(
            "GDN value heads must be a multiple of query heads");
    }

    const bool key_decay_attention = g.ndim() == 4;
    const Shape scalar_gate_shape{
        batch,
        value_heads,
        tokens,
    };
    const Shape vector_gate_shape{
        batch,
        value_heads,
        tokens,
        dimension,
    };
    if (g.shape() !=
        (key_decay_attention ? vector_gate_shape : scalar_gate_shape)) {
        throw std::runtime_error("GDN gate shape mismatch");
    }
    if (beta_values.shape() != scalar_gate_shape) {
        throw std::runtime_error("GDN beta shape mismatch");
    }

    const Shape state_shape{
        batch,
        value_heads,
        dimension,
        dimension,
    };
    auto state_values = state.has_value()
        ? float32_contiguous(*state)
        : mlx::core::zeros(state_shape, mlx::core::float32);
    if (state_values.shape() != state_shape) {
        throw std::runtime_error("GDN state shape mismatch");
    }
    if (tokens == 0) {
        return {
            mlx::core::zeros(v.shape(), mlx::core::float32),
            std::move(state_values),
        };
    }

    // The blocked kernel stores each value row's key-vector contiguously in
    // registers.  Convert the legacy [key,value] state orientation only at
    // the operation boundary; callers and cache serialization retain the
    // existing public contract.  The two tiny state transposes are amortized
    // over a long prefill and avoid repeatedly streaming q/k/state per value
    // column in the old kernel.
    const bool use_blocked_prefill =
        gdn_blocked_prefill_enabled() &&
        !key_decay_attention && tokens >= 64 && dimension == 128;
    if (use_blocked_prefill) {
        auto blocked_state = transposed_state
            ? state_values
            : mlx::core::contiguous(mlx::core::transpose(
                  state_values, {0, 1, 3, 2}));
        const int cores = metal_apple_gpu_core_count();
        const int value_rows = cores > 0 &&
            std::int64_t(batch) * value_heads * (dimension / 32) >= std::int64_t(cores) * 2 ? 32 : 16;
        const int threads = value_rows * 8, value_blocks = dimension / value_rows;
        auto outputs = gdn_blocked_kernel()(
            {q, k, v, g, beta_values, blocked_state},
            {v.shape(), state_shape},
            {mlx::core::float32, mlx::core::float32},
            {checked_int(
                 static_cast<std::int64_t>(value_blocks) * threads,
                 "blocked GDN grid"),
             value_heads,
             batch},
            {threads, 1, 1},
            {
                {"B", batch},
                {"HQ", query_heads},
                {"HV", value_heads},
                {"D", dimension},
                {"TILED_HEADS", static_cast<int>(tiled_heads)},
                {"VALUE_ROWS", value_rows},
            },
            std::nullopt,
            false,
            {});
        auto next_state = transposed_state
            ? std::move(outputs.at(1))
            : mlx::core::contiguous(mlx::core::transpose(
                  outputs.at(1), {0, 1, 3, 2}));
        return {
            std::move(outputs.at(0)),
            std::move(next_state),
        };
    }

    const int column_tiles = (dimension + 3) / 4;
    const std::int64_t workgroups =
        static_cast<std::int64_t>(batch) *
        value_heads *
        column_tiles;
    const auto& kernel = state_only ? gdn_state_kernel() : gdn_kernel();
    auto outputs = kernel(
        state_only ? std::vector<array>{k, v, g, beta_values, state_values}
            : std::vector<array>{q, k, v, g, beta_values, state_values},
        state_only ? std::vector<Shape>{state_shape}
            : std::vector<Shape>{v.shape(), state_shape},
        state_only ? std::vector<Dtype>{mlx::core::float32}
            : std::vector<Dtype>{mlx::core::float32, mlx::core::float32},
        {checked_int(workgroups * 128, "GDN grid"), 1, 1},
        {128, 1, 1},
        gdn_templates(
            batch,
            query_heads,
            value_heads,
            dimension,
            key_decay_attention,
            transposed_state,
            tiled_heads),
        std::nullopt,
        false,
        {});
    return {
        state_only ? mlx::core::zeros(Shape{0}, mlx::core::float32)
            : std::move(outputs.at(0)),
        std::move(outputs.at(state_only ? 0 : 1)),
    };
}

} // namespace

MlxGatedDeltaNetResult gated_delta_net(
    const array& query,
    const array& key,
    const array& value,
    const array& gate,
    const array& beta,
    const std::optional<array>& state,
    bool transposed_state,
    bool tiled_heads) {
    return gated_delta_net_impl(query, key, value, gate, beta, state,
        transposed_state, tiled_heads, false);
}

array gated_delta_net_state(
    const array& key,
    const array& value,
    const array& gate,
    const array& beta,
    const std::optional<array>& state,
    bool transposed_state,
    bool tiled_heads) {
    return gated_delta_net_impl(key, key, value, gate, beta, state,
        transposed_state, tiled_heads, true).state;
}

array ssm_conv_silu(
    const array& input,
    const array& weight,
    int tokens,
    const std::optional<array>& bias) {
    auto source = floating_contiguous(input);
    if (source.ndim() != 3) {
        throw std::runtime_error(
            "SSM convolution input must have [B,K-1+T,C] shape");
    }
    const int batch = source.shape(0);
    const int length = source.shape(1);
    const int channels = source.shape(2);
    const auto packed_weight =
        normalize_conv_weight(weight, channels);
    const auto bias_values =
        normalize_conv_bias(bias, channels);
    if (batch <= 0 || tokens <= 0 || channels <= 0 ||
        length != tokens + packed_weight.kernel - 1) {
        throw std::runtime_error(
            "SSM convolution input length must equal T+K-1");
    }
    const std::int64_t size =
        static_cast<std::int64_t>(batch) *
        tokens *
        channels;
    std::vector<std::pair<std::string, mlx::core::fast::TemplateArg>>
        templates{
            {"T", source.dtype()},
            {"B", batch},
            {"C", channels},
            {"K", packed_weight.kernel},
            {"HAS_BIAS", static_cast<int>(bias_values.present)},
        };
    auto outputs = ssm_conv_kernel()(
        {source, packed_weight.values, bias_values.values},
        {Shape{batch, tokens, channels}},
        {mlx::core::float32},
        {checked_int(size, "SSM convolution grid"), 1, 1},
        {checked_int(std::min<std::int64_t>(256, size),
                     "SSM convolution threadgroup"),
         1,
         1},
        std::move(templates),
        std::nullopt,
        false,
        {});
    return std::move(outputs.front());
}

MlxCachedDepthwiseConvResult cached_depthwise_conv_silu(
    const array& input,
    const array& weight,
    const std::optional<array>& state,
    int dilation,
    const std::optional<array>& bias) {
    auto source = real_contiguous(input);
    if (source.ndim() != 3) {
        throw std::runtime_error(
            "cached depthwise convolution input must have [B,T,C] shape");
    }
    const int batch = source.shape(0);
    const int tokens = source.shape(1);
    const int channels = source.shape(2);
    if (batch <= 0 || tokens <= 0 || channels <= 0 || dilation <= 0) {
        throw std::runtime_error(
            "cached depthwise convolution dimensions are invalid");
    }
    const auto packed_weight =
        normalize_cached_conv_weight(weight, channels);
    const auto bias_values = normalize_conv_bias(bias, channels);
    const std::int64_t state_length_wide =
        static_cast<std::int64_t>(packed_weight.kernel - 1) * dilation;
    if (state_length_wide < 0 ||
        state_length_wide > std::numeric_limits<int>::max()) {
        throw std::runtime_error(
            "cached depthwise convolution state length is invalid");
    }
    const int state_length = static_cast<int>(state_length_wide);
    const Shape state_shape{batch, state_length, channels};
    auto state_values = state
        ? (state->dtype() == source.dtype()
               ? mlx::core::contiguous(*state)
               : mlx::core::contiguous(
                     mlx::core::astype(*state, source.dtype())))
        : mlx::core::zeros(state_shape, source.dtype());
    if (state_values.shape() != state_shape) {
        throw std::runtime_error(
            "cached depthwise convolution state shape mismatch");
    }

    const bool fast_decode =
        cached_depthwise_conv_fast_path_enabled() &&
        tokens == 1 && packed_weight.kernel >= 2 &&
        packed_weight.kernel <= 16 && state_length <= 64;
    if (fast_decode) {
        const std::int64_t size =
            static_cast<std::int64_t>(batch) * channels;
        auto outputs = cached_depthwise_conv_decode_kernel()(
            {
                source,
                packed_weight.values,
                bias_values.values,
                state_values,
            },
            {source.shape(), state_shape},
            {source.dtype(), source.dtype()},
            {checked_int(size, "cached depthwise convolution grid"), 1, 1},
            {
                checked_int(
                    std::min<std::int64_t>(256, size),
                    "cached depthwise convolution threadgroup"),
                1,
                1,
            },
            {
                {"T", source.dtype()},
                {"B", batch},
                {"C", channels},
                {"K", packed_weight.kernel},
                {"DILATION", dilation},
                {"STATE_LENGTH", state_length},
                {"HAS_BIAS", static_cast<int>(bias_values.present)},
            },
            std::nullopt,
            false,
            {});
        return {
            std::move(outputs.at(0)),
            std::move(outputs.at(1)),
        };
    }

    auto combined = mlx::core::concatenate({state_values, source}, 1);
    array output = bias_values.present
        ? mlx::core::broadcast_to(
              mlx::core::reshape(
                  bias_values.values, Shape{1, 1, channels}),
              Shape{batch, tokens, channels})
        : mlx::core::zeros(
              Shape{batch, tokens, channels}, mlx::core::float32);
    auto weight_float = mlx::core::astype(
        packed_weight.values, mlx::core::float32);
    for (int tap = 0; tap < packed_weight.kernel; ++tap) {
        auto tap_source = mlx::core::slice(
            combined,
            Shape{0, tap * dilation, 0},
            Shape{batch, tap * dilation + tokens, channels});
        auto coefficient = mlx::core::reshape(
            mlx::core::slice(
                weight_float,
                Shape{0, tap},
                Shape{channels, tap + 1}),
            Shape{1, 1, channels});
        output = output +
            mlx::core::astype(tap_source, mlx::core::float32) * coefficient;
    }
    output = output * mlx::core::sigmoid(output);
    auto next_state = state_length == 0
        ? mlx::core::slice(
              combined, Shape{0, 0, 0}, Shape{batch, 0, channels})
        : mlx::core::slice(
              combined,
              Shape{0, combined.shape(1) - state_length, 0},
              Shape{batch, combined.shape(1), channels});
    return {
        mlx::core::astype(output, source.dtype()),
        mlx::core::contiguous(next_state),
    };
}

array tree_depthwise_conv_silu(const array& input, const array& weight,
    const array& history, const array& taps) {
    const int channels = input.shape(2), rows = input.shape(1);
    const auto packed = normalize_cached_conv_weight(weight, channels);
    if (taps.shape() != Shape{rows, packed.kernel} || history.shape(2) != channels)
        throw std::invalid_argument("Qwen4 PLE tree convolution geometry disagrees");
    // Adapted from Splash's dilated ancestor convolution in ngram_embedding.metal.
    static const auto kernel = tyloi::metal::custom_kernel("tyloinfer_ple_tree_conv",
        {"input", "weight", "history", "taps", "count"}, {"output"}, R"METAL(
const uint i = thread_position_in_grid.x;
if (i >= count[0]) return;
const uint node = i / uint(C), channel = i % uint(C);
float sum = 0.0f;
for (uint tap = 0; tap < uint(K); ++tap) {
    const int row = taps[node * uint(K) + tap];
    const float value = row < 0 ? float(history[uint(-1 - row) * uint(C) + channel])
                                 : float(input[uint(row) * uint(C) + channel]);
    sum += value * float(weight[channel * uint(K) + tap]);
}
output[i] = T(sum / (1.0f + exp(-sum)));
)METAL");
    const auto count = checked_int(static_cast<std::int64_t>(rows) * channels, "Qwen4 PLE tree grid");
    return kernel({real_contiguous(input), packed.values, real_contiguous(history), taps,
        array({static_cast<std::uint32_t>(count)})}, {input.shape()}, {input.dtype()},
        {count, 1, 1}, {std::min(256, count), 1, 1}, {{"C", channels}, {"K", packed.kernel}, {"T", input.dtype()}},
        std::nullopt, false, {})[0];
}

MlxLinearConvQkvResult linear_conv_qkv(
    const array& state,
    const array& qk,
    const array& value,
    const array& weight,
    int key_heads,
    int value_heads,
    int key_head_dimension,
    int value_head_dimension,
    const std::optional<array>& bias,
    float eps) {
    auto qk_values = floating_strided(qk);
    auto value_values = floating_strided(value);
    auto state_values = float32_contiguous(state);
    if (qk_values.ndim() != 3 ||
        value_values.ndim() != 3 ||
        state_values.ndim() != 3) {
        throw std::runtime_error(
            "linear_conv_qkv requires rank-three state, qk, and value");
    }
    const int batch = qk_values.shape(0);
    const int tokens = qk_values.shape(1);
    if (batch <= 0 || tokens <= 0 ||
        key_heads <= 0 || value_heads <= 0 ||
        key_head_dimension <= 0 ||
        value_head_dimension <= 0 ||
        value_heads % key_heads != 0) {
        throw std::runtime_error(
            "linear_conv_qkv dimensions are invalid");
    }
    const int expected_qk =
        2 * key_heads * key_head_dimension;
    const int expected_value =
        value_heads * value_head_dimension;
    if (qk_values.shape(2) != expected_qk ||
        value_values.shape() !=
            Shape{batch, tokens, expected_value}) {
        throw std::runtime_error(
            "linear_conv_qkv projection width mismatch");
    }
    if (value_values.dtype() != qk_values.dtype()) {
        const auto dtype = mlx::core::promote_types(
            value_values.dtype(), qk_values.dtype());
        qk_values = mlx::core::astype(qk_values, dtype);
        value_values = mlx::core::astype(value_values, dtype);
    }

    const int channels = expected_qk + expected_value;
    if (state_values.shape(0) != batch ||
        state_values.shape(2) != channels) {
        throw std::runtime_error(
            "linear_conv_qkv state width mismatch");
    }
    const int kernel = state_values.shape(1) + 1;
    if (kernel <= 1) {
        throw std::runtime_error(
            "linear_conv_qkv requires convolution width at least two");
    }
    const auto packed_weight =
        normalize_conv_weight(weight, channels);
    if (packed_weight.kernel != kernel) {
        throw std::runtime_error(
            "linear_conv_qkv state and weight kernel widths differ");
    }
    const auto bias_values =
        normalize_conv_bias(bias, channels);
    if (!std::isfinite(eps) || eps <= 0.0f) {
        throw std::runtime_error(
            "linear_conv_qkv epsilon must be finite and positive");
    }

    const std::int64_t qk_tasks =
        static_cast<std::int64_t>(batch) *
        tokens *
        2 *
        key_heads;
    const int value_groups = (expected_value + 31) / 32;
    const std::int64_t value_tasks =
        static_cast<std::int64_t>(batch) *
        tokens *
        value_groups;
    const std::int64_t state_tasks =
        (static_cast<std::int64_t>(state_values.size()) + 31) / 32;
    const int simd_groups = tokens >= 64 ? 4 : 1;
    const int threads = simd_groups * 32;
    const std::int64_t workgroups =
        (qk_tasks + value_tasks + state_tasks + simd_groups - 1) / simd_groups;
    const array parameters({eps}, Shape{1});
    const bool head_prefill = tokens >= 64 && kernel == 4 && key_head_dimension == 128 && value_head_dimension == 128;
    std::vector<std::pair<std::string, mlx::core::fast::TemplateArg>>
        templates{
            {"T", qk_values.dtype()},
            {"B", batch},
            {"NK", key_heads},
            {"NV", value_heads},
            {"DK", key_head_dimension},
            {"DV", value_head_dimension},
            {"QKC", expected_qk},
            {"C", channels},
            {"K", kernel},
            {"HAS_BIAS", static_cast<int>(bias_values.present)},
            {"SIMD_GROUPS", simd_groups},
        };
    auto outputs = (head_prefill ? linear_conv_head_prefill_kernel() : linear_conv_kernel())(
        {
            state_values,
            qk_values,
            value_values,
            packed_weight.values,
            bias_values.values,
            parameters,
        },
        {
            Shape{batch, key_heads, tokens, key_head_dimension},
            Shape{batch, key_heads, tokens, key_head_dimension},
            Shape{batch, value_heads, tokens, value_head_dimension},
            state_values.shape(),
        },
        {
            mlx::core::float32,
            mlx::core::float32,
            mlx::core::float32,
            mlx::core::float32,
        },
        {head_prefill ? checked_int(std::int64_t(batch) * tokens * key_heads * 128, "linear_conv_head grid")
                         : checked_int(workgroups * threads, "linear_conv_qkv grid"), 1, 1},
        {head_prefill ? 128 : threads, 1, 1},
        std::move(templates),
        std::nullopt,
        false,
        {});
    return {
        std::move(outputs.at(0)),
        std::move(outputs.at(1)),
        std::move(outputs.at(2)),
        std::move(outputs.at(3)),
    };
}

namespace {

using GatedDeltaCacheStep = std::function<std::vector<array>(const std::vector<array>&)>;

const mlx::core::fast::CustomKernelFunction& fused_gdn_cache_replay_kernel() {
    static const auto kernel = tyloi::metal::custom_kernel("mfq_cpp_gdn_cache_replay_fused_v1",
        {"qk", "value", "convolution", "recurrent", "weight", "gate", "beta", "params"},
        {"convolution_out", "recurrent_out"}, R"METAL(
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint head = threadgroup_position_in_grid.x;
const uint kh = TILED ? head % HK : head / (HV / HK);
const uint tokens = qk_shape[1];
constexpr uint C = (2 * HK + HV) * 128;
threadgroup float keys[8 * 128], vals[8 * 128], decays[8], betas[8];
if (sg < tokens) {
    float k[4], v[4], sum = 0.f;
    for (uint i = 0; i < 4; ++i) {
        const uint d = lane + i * 32, kc = (HK + kh) * 128 + d, vc = (2 * HK + head) * 128 + d;
        float ks = 0.f, vs = 0.f;
        for (uint tap = 0; tap < 4; ++tap) {
            const uint p = sg + tap;
            const float ki = p < 3 ? convolution[p * C + kc] : float(qk[(p - 3) * qk_strides[1] + kc * qk_strides[2]]);
            const float vi = p < 3 ? convolution[p * C + vc] : float(value[(p - 3) * value_strides[1] + (head * 128 + d) * value_strides[2]]);
            ks += ki * float(weight[kc * 4 + tap]);
            vs += vi * float(weight[vc * 4 + tap]);
        }
        k[i] = ks / (1.f + exp(-ks)); v[i] = vs / (1.f + exp(-vs));
        sum += k[i] * k[i];
    }
    const float inverse = 1.f / max(sqrt(simd_sum(sum)), params[0]);
    for (uint i = 0; i < 4; ++i) {
        keys[sg * 128 + lane + i * 32] = k[i] * inverse;
        vals[sg * 128 + lane + i * 32] = v[i];
    }
    if (!lane) {
        decays[sg] = exp(float(gate[head * gate_strides[1] + sg * gate_strides[2]]));
        betas[sg] = float(beta[head * beta_strides[1] + sg * beta_strides[2]]);
    }
}
if (sg < 3) {
    const bool writer = TILED ? head < HK : head % (HV / HK) == 0;
    const uint p = tokens + sg;
    for (uint i = 0; i < 4; ++i) {
        const uint d = lane + i * 32, qc = kh * 128 + d, kc = (HK + kh) * 128 + d, vc = (2 * HK + head) * 128 + d;
        if (writer) {
            convolution_out[sg * C + qc] = p < 3 ? convolution[p * C + qc] : float(qk[(p - 3) * qk_strides[1] + qc * qk_strides[2]]);
            convolution_out[sg * C + kc] = p < 3 ? convolution[p * C + kc] : float(qk[(p - 3) * qk_strides[1] + kc * qk_strides[2]]);
        }
        convolution_out[sg * C + vc] = p < 3 ? convolution[p * C + vc] : float(value[(p - 3) * value_strides[1] + (head * 128 + d) * value_strides[2]]);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const auto offset = [&](uint col, uint row) { return head * 128 * 128 + (TRANSPOSED ? col * 128 + row : row * 128 + col); };
float state[8][4];
for (uint j = 0; j < 8; ++j)
    for (uint i = 0; i < 4; ++i) state[j][i] = recurrent[offset(sg * 8 + j, lane + i * 32)];
for (uint token = 0; token < tokens; ++token) {
    const float decay = decays[token], b = betas[token];
    for (uint j = 0; j < 8; ++j) {
        const uint col = sg * 8 + j;
        float projected = 0.f;
        for (uint i = 0; i < 4; ++i) projected += state[j][i] * keys[token * 128 + lane + i * 32];
        projected = simd_sum(projected);
        const float delta = (vals[token * 128 + col] - decay * projected) * b;
        for (uint i = 0; i < 4; ++i) state[j][i] = decay * state[j][i] + keys[token * 128 + lane + i * 32] * delta;
    }
}
for (uint j = 0; j < 8; ++j)
    for (uint i = 0; i < 4; ++i) recurrent_out[offset(sg * 8 + j, lane + i * 32)] = state[j][i];
)METAL", "", false, false, CompileOptions(static_cast<int>(MathMode::Fast)));
    return kernel;
}

std::vector<array> gated_delta_cache_step(
    const std::vector<array>& inputs,
    const array& convolution_weight,
    int key_heads,
    int value_heads,
    int key_head_dimension,
    int value_head_dimension,
    const std::optional<array>& convolution_bias,
    float eps,
    bool transposed_state,
    bool tiled_heads) {
    const int tokens = inputs[2].shape(1);
    const std::int64_t channels = (std::int64_t(key_heads) * 2 + value_heads) * 128;
    if (!convolution_bias && key_head_dimension == 128 && value_head_dimension == 128 &&
        key_heads > 0 && value_heads > 0 && value_heads % key_heads == 0 &&
        channels <= std::numeric_limits<int>::max() && tokens >= 1 && tokens <= 8 &&
        inputs[0].shape() == Shape{1, 3, int(channels)} &&
        inputs[1].shape() == Shape{1, value_heads, 128, 128} &&
        inputs[2].shape() == Shape{1, tokens, key_heads * 256} &&
        inputs[3].shape() == Shape{1, tokens, value_heads * 128} &&
        inputs[4].shape() == Shape{1, value_heads, tokens} && inputs[5].shape() == inputs[4].shape() &&
        std::isfinite(eps) && eps > 0) {
        const auto packed_weight = normalize_conv_weight(convolution_weight, int(channels));
        if (packed_weight.kernel == 4)
            return fused_gdn_cache_replay_kernel()(
                {floating_strided(inputs[2]), floating_strided(inputs[3]), float32_contiguous(inputs[0]), float32_contiguous(inputs[1]),
                 packed_weight.values, inputs[4], inputs[5], array({eps})},
                {inputs[0].shape(), inputs[1].shape()}, {mlx::core::float32, mlx::core::float32},
                {checked_int(std::int64_t(value_heads) * 512, "GDN replay grid"), 1, 1}, {512, 1, 1},
                {{"HK", key_heads}, {"HV", value_heads}, {"TILED", int(tiled_heads)},
                 {"TRANSPOSED", int(transposed_state)}}, std::nullopt, false, {});
    }
    auto convolved = linear_conv_qkv(
        inputs[0], inputs[2], inputs[3], convolution_weight,
        key_heads, value_heads, key_head_dimension, value_head_dimension,
        convolution_bias, eps);
    auto recurrent = gated_delta_net_state(
        convolved.key, convolved.value, inputs[4], inputs[5],
        inputs[1], transposed_state, tiled_heads);
    return {std::move(convolved.state), std::move(recurrent)};
}

MlxGatedDeltaCacheState replay_gated_delta_speculative_prefix_impl(
    const MlxGatedDeltaSpeculativeState& transaction,
    int accepted_tokens,
    const array& convolution_weight,
    int key_heads,
    int value_heads,
    int key_head_dimension,
    int value_head_dimension,
    const std::optional<array>& convolution_bias,
    float eps,
    bool transposed_state,
    bool tiled_heads,
    const GatedDeltaCacheStep* cached_step) {
    const int speculative_tokens =
        transaction.total_tokens - transaction.confirmed_tokens;
    if (transaction.batch <= 0 || transaction.position < 0 ||
        transaction.confirmed_tokens <= 0 || speculative_tokens <= 0 ||
        accepted_tokens < 0 || accepted_tokens > speculative_tokens ||
        !transaction.qk || !transaction.value || !transaction.gate ||
        !transaction.beta) {
        throw std::runtime_error(
            "Gated DeltaNet speculative replay transaction is invalid");
    }
    const int keep = transaction.confirmed_tokens + accepted_tokens;
    const auto& qk_source = *transaction.qk;
    const auto& value_source = *transaction.value;
    const auto& gate_source = *transaction.gate;
    const auto& beta_source = *transaction.beta;
    if (qk_source.ndim() != 3 || value_source.ndim() != 3 ||
        gate_source.ndim() < 3 || gate_source.ndim() > 4 ||
        beta_source.ndim() != 3 ||
        qk_source.shape(0) != transaction.batch ||
        value_source.shape(0) != transaction.batch ||
        gate_source.shape(0) != transaction.batch ||
        beta_source.shape(0) != transaction.batch ||
        qk_source.shape(1) != transaction.total_tokens ||
        value_source.shape(1) != transaction.total_tokens ||
        gate_source.shape(2) != transaction.total_tokens ||
        beta_source.shape(2) != transaction.total_tokens) {
        throw std::runtime_error(
            "Gated DeltaNet speculative replay tensors disagree");
    }
    auto qk = mlx::core::slice(
        qk_source,
        Shape{0, 0, 0},
        Shape{transaction.batch, keep, qk_source.shape(2)});
    auto value = mlx::core::slice(
        value_source,
        Shape{0, 0, 0},
        Shape{transaction.batch, keep, value_source.shape(2)});
    auto gate = gate_source.ndim() == 3
        ? mlx::core::slice(
              gate_source,
              Shape{0, 0, 0},
              Shape{transaction.batch, gate_source.shape(1), keep})
        : mlx::core::slice(
              gate_source,
              Shape{0, 0, 0, 0},
              Shape{
                  transaction.batch,
                  gate_source.shape(1),
                  keep,
                  gate_source.shape(3),
              });
    auto beta = mlx::core::slice(
        beta_source,
        Shape{0, 0, 0},
        Shape{transaction.batch, beta_source.shape(1), keep});
    const std::vector<array> inputs{
        transaction.convolution_state, transaction.recurrent_state,
        std::move(qk), std::move(value), std::move(gate), std::move(beta)};
    auto output = cached_step ? (*cached_step)(inputs)
        : gated_delta_cache_step(inputs, convolution_weight, key_heads, value_heads,
            key_head_dimension, value_head_dimension, convolution_bias, eps,
            transposed_state, tiled_heads);
    return {
        std::move(output[0]),
        std::move(output[1]),
        transaction.position + keep,
    };
}

} // namespace

MlxGatedDeltaCacheState replay_gated_delta_speculative_prefix(
    const MlxGatedDeltaSpeculativeState& transaction,
    int accepted_tokens,
    const array& convolution_weight,
    int key_heads,
    int value_heads,
    int key_head_dimension,
    int value_head_dimension,
    const std::optional<array>& convolution_bias,
    float eps,
    bool transposed_state,
    bool tiled_heads) {
    return replay_gated_delta_speculative_prefix_impl(transaction, accepted_tokens,
        convolution_weight, key_heads, value_heads, key_head_dimension,
        value_head_dimension, convolution_bias, eps, transposed_state, tiled_heads, nullptr);
}

MlxGatedDeltaReplay compile_gated_delta_speculative_replay(
    const array& convolution_weight,
    int key_heads,
    int value_heads,
    int key_head_dimension,
    int value_head_dimension,
    const std::optional<array>& convolution_bias,
    float eps,
    bool transposed_state,
    bool tiled_heads) {
    auto step = mlx::core::compile([=](const std::vector<array>& inputs) {
        return gated_delta_cache_step(inputs, convolution_weight, key_heads, value_heads,
            key_head_dimension, value_head_dimension, convolution_bias, eps,
            transposed_state, tiled_heads);
    });
    return [=, step = std::move(step)](const MlxGatedDeltaSpeculativeState& transaction,
        int accepted_tokens) {
        return replay_gated_delta_speculative_prefix_impl(transaction, accepted_tokens,
            convolution_weight, key_heads, value_heads, key_head_dimension,
            value_head_dimension, convolution_bias, eps, transposed_state, tiled_heads, &step);
    };
}

} // namespace tyloi::metal
