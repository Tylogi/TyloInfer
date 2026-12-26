#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/weights/memory.h"
#include "mlx_gguf.h"
#include "mlx_gguf_internal.h"
#include "engine/backends/metal/native/kernel.h"
#include "mfq_mlx_utils_embedded.h"
#include "mlx_gguf_prefill.h"
#include "mlx_gguf_staged.h"
#include "mlx_gguf_rotation.h"
#include "native/mlx_native_gguf.h"

#include "gguf_embedded.h"
#include "engine/backends/metal/native/resident_allocations.h"
#include "engine/backends/metal/native/allocation.h"
#include "engine/backends/metal/native/indirect.h"
#include "engine/backends/metal/native/tensor/buffer.h"
#include "engine/backends/metal/native/device.h"
#include "engine/backends/metal/native/env.h"
#include "mlx_moe_ops.h"

#include <mlx/allocator.h>
#include <mlx/backend/metal/utils.h>
#include <mlx/primitives.h>
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tyloi::metal {
namespace {
using namespace mlx::core;
struct Format {
    const char* name;
    int id, block, bytes;
};
constexpr Format formats[]{
    {"GGUF_Q4_0", 2, 32, 18},     {"GGUF_Q4_1", 3, 32, 20},      {"GGUF_Q5_0", 6, 32, 22},
    {"GGUF_Q5_1", 7, 32, 24},     {"GGUF_Q8_0", 8, 32, 34},      {"GGUF_Q2_K", 10, 256, 84},
    {"GGUF_Q3_K", 11, 256, 110},  {"GGUF_Q4_K", 12, 256, 144},   {"GGUF_Q5_K", 13, 256, 176},
    {"GGUF_Q6_K", 14, 256, 210},  {"GGUF_Q8_K", 15, 256, 292},   {"GGUF_IQ2_XXS", 16, 256, 66},
    {"GGUF_IQ2_XS", 17, 256, 74}, {"GGUF_IQ3_XXS", 18, 256, 98}, {"GGUF_IQ1_S", 19, 256, 50},
    {"GGUF_IQ1_M", 29, 256, 56},  {"GGUF_IQ4_NL", 20, 32, 18},   {"GGUF_IQ3_S", 21, 256, 110},
    {"GGUF_IQ2_S", 22, 256, 82},  {"GGUF_IQ4_XS", 23, 256, 136}, {"GGUF_MXFP4", 39, 32, 17},
    {"GGUF_Q2_0", 42, 64, 18},    {"GGUF_PTQ1_0", 143, 128, 28}, {"GGUF_TQ2_T", 144, 128, 34},
    {"GGUF_TQK6", 145, 128, 26},  {"GGUF_TQK7", 146, 128, 30},   {"GGUF_TQP5", 147, 128, 42},
    {"GGUF_TQP6", 148, 128, 50},  {"GGUF_TQP7", 149, 128, 58},   {"GGUF_TQK5", 150, 128, 22},
    {"GGUF_TQK4", 151, 128, 18},
};

constexpr const char* project_source = R"METAL(
uint lane = thread_index_in_simdgroup;
uint local = lane % L;
uint row = thread_position_in_grid.x / L;
uint route = thread_position_in_grid.y;
uint K = params[0], N = params[1], M = params[2], stride = params[3];
if (row >= N) return;
int expert = GROUPED ? int(route) : ROUTED ? ids[route] : 0;
float acc[GROUPED ? 8 : 6] = {};
uint count = ROUTED ? 1u : M;
auto source_row = [&](uint m) { return GROUPED ? m * params[4] + route
    : ROUTED ? (params[6] ? route / params[5] : route) : m; };
if (expert >= 0 && uint(expert) < params[4]) {
    auto matrix = gguf_matrix<INDIRECT>(packed, uint(expert), N, stride);
    auto weight = matrix ? matrix + ulong(row) * stride : nullptr;
    for (uint k = local * V; weight && k < K; k += L * V) {
        if constexpr (F == 143) {
            for (uint m = 0u; m < count; ++m) {
                const uint token = source_row(m);
                acc[m] += gguf_ptq_dot128<8>(weight, x + ulong(token) * K, k - local * V, local);
            }
        } else if constexpr (F == 8 || F == 15) {
            for (uint m = 0u; m < count; ++m) {
                const uint token = source_row(m);
                acc[m] += gguf_q8_dot32<F>(weight, x + ulong(token) * K, k);
            }
        } else if constexpr (F == 7) {
            auto block = reinterpret_cast<device const block_q5_1*>(weight) + k / 32u;
            uint high = 0u;
            for (uint j = 0u; j < 4u; ++j) high |= uint(block->qh[j]) << (8u * j);
            for (uint m = 0u; m < count; ++m) {
                const uint token = source_row(m);
                auto source = x + ulong(token) * K + k;
                float dot_value = 0.f, sum = 0.f;
                for (uint j = 0u; j < 32u; j += 4u) {
                    float4 codes;
                    for (uint item = 0u; item < 4u; ++item) {
                        const uint c = j + item;
                        codes[item] = float(((block->qs[c % 16u] >> (4u * (c / 16u))) & 15u) |
                            (((high >> c) & 1u) << 4u));
                    }
                    const float4 values(source[j], source[j + 1u], source[j + 2u], source[j + 3u]);
                    dot_value += dot(codes, values);
                    sum += values.x + values.y + values.z + values.w;
                }
                acc[m] += float(block->d) * dot_value + float(block->m) * sum;
            }
        } else if constexpr (F == 12 || F == 13) {
            for (uint m = 0u; m < count; ++m) {
                const uint token = source_row(m);
                acc[m] += gguf_dot32<F>(weight, x + ulong(token) * K, k);
            }
        } else if constexpr ((F == 10 || F == 11) && V >= 16) {
            for (uint m = 0u; m < count; ++m) {
                const uint token = source_row(m);
                acc[m] += gguf_low_k_dot16<F>(weight, x + ulong(token) * K, k);
            }
        } else if constexpr (F == 14) {
            for (uint m = 0u; m < count; ++m) {
                const uint token = source_row(m);
                acc[m] += gguf_q6_dot16(weight, x + ulong(token) * K, k);
            }
        } else if constexpr (V == 1) {
            float w = gguf_value<F>(weight, k);
            for (uint m = 0u; m < count; ++m) {
                uint token = source_row(m);
                acc[m] += w * float(x[ulong(token) * K + k]);
            }
        } else {
            if constexpr (F >= 144 && F <= 151) {
                if (count == 1u) {
                    const uint token = source_row(0u);
                    acc[0] += gguf_gyro_dot<F, V>(weight, x + ulong(token) * K, k);
                    continue;
                }
            }
            if constexpr (F == 20 || F == 23) {
                if (count == 1u) {
                    const uint token = source_row(0u);
                    acc[0] += gguf_iq4_dot32<F>(weight, x + ulong(token) * K, k);
                    continue;
                }
            }
            if constexpr (F == 16 || F == 17 || F == 18 || F == 21 || F == 22) {
                if (count == 1u) {
                    const uint token = source_row(0u);
                    acc[0] += gguf_iq_dot16<F>(weight, x + ulong(token) * K, k, GgufConstantLookup<F>{});
                    continue;
                }
            }
            for (uint block = 0u; block < V / 4u; ++block) {
                float4 weights = gguf_values4<F>(weight, k + block * 4u);
                for (uint m = 0u; m < count; ++m) {
                    uint token = source_row(m);
                    auto source = x + ulong(token) * K + k + block * 4u;
                    acc[m] += dot(weights, float4(source[0], source[1], source[2], source[3]));
                }
            }
        }
    }
}
for (uint m = 0u; m < count; ++m) {
    float value = acc[m];
    if constexpr (L == 32) value = simd_sum(value);
    else for (ushort shift = L / 2; shift > 0; shift /= 2) value += simd_shuffle_xor(value, shift);
    if (local == 0u) {
        y[(GROUPED ? ulong(m) * params[4] + route : ROUTED ? ulong(route) : ulong(m)) * N + row] = T(value);
    }
}
)METAL";

constexpr const char* embedding_source = R"METAL(
uint col = thread_position_in_grid.x * 4u, token = thread_position_in_grid.y;
uint K = params[0], ROWS = params[1], stride = params[3];
if (col >= K) return;
int row = ids[token];
float4 values = row >= 0 && uint(row) < ROWS ? gguf_values4<F>(packed + ulong(row) * stride, col) : float4(0.f);
for (uint j = 0u; j < 4u; ++j) y[ulong(token) * K + col + j] = T(values[j]);
)METAL";

constexpr const char* prefill_source = R"METAL(
threadgroup W a_tile[16 * 32];
threadgroup W b_tile[32 * 32];
threadgroup float result[16 * 32];
uint t = thread_index_in_threadgroup;
uint sg = simdgroup_index_in_threadgroup;
uint K = params[0], N = params[1], M = params[2], stride = params[3];
uint base_n = threadgroup_position_in_grid.x * 32u;
uint base_m = threadgroup_position_in_grid.y * 16u;
simdgroup_float8x8 c0(0.f), c1(0.f);
for (uint base_k = 0u; base_k < K; base_k += 32u) {
    for (uint i = t; i < 16u * 32u; i += 128u) {
        uint m = base_m + i / 32u, k = base_k + i % 32u;
        a_tile[i] = m < M && k < K ? W(x[ulong(m) * K + k]) : W(0);
    }
    for (uint i = t; i < 32u * 32u; i += 128u) {
        uint k = base_k + i / 32u, n = base_n + i % 32u;
        b_tile[i] = n < N && k < K ? W(gguf_value<F>(packed + ulong(n) * stride, k)) : W(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 32u; k += 8u) {
        simdgroup_matrix<W, 8, 8> a, b0, b1;
        simdgroup_load(a, a_tile + (sg / 2u) * 8u * 32u + k, 32);
        simdgroup_load(b0, b_tile + k * 32u + (sg % 2u) * 16u, 32);
        simdgroup_load(b1, b_tile + k * 32u + (sg % 2u) * 16u + 8u, 32);
        simdgroup_multiply_accumulate(c0, a, b0, c0);
        simdgroup_multiply_accumulate(c1, a, b1, c1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
simdgroup_store(c0, result + (sg / 2u) * 8u * 32u + (sg % 2u) * 16u, 32);
simdgroup_store(c1, result + (sg / 2u) * 8u * 32u + (sg % 2u) * 16u + 8u, 32);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = t; i < 16u * 32u; i += 128u) {
    uint m = base_m + i / 32u, n = base_n + i % 32u;
    if (m < M && n < N) y[ulong(m) * N + n] = T(result[i]);
}
)METAL";

const std::string& indirect_decode_header() {
    static const auto source = std::string(kGgufDecode) + R"METAL(
template<bool INDIRECT, typename P>
device const uchar* gguf_matrix(P packed, uint expert, uint rows, uint stride) {
    if constexpr (INDIRECT) return reinterpret_cast<device const uchar*>(packed[expert]);
    else return reinterpret_cast<device const uchar*>(packed) + ulong(expert) * rows * stride;
}
template<int F, int BM, typename T, class InputRow, class OutputRow>
void gguf_sparse_rows(device const uchar* matrix, device const T* x, device T* y,
    uint K, uint N, uint stride, uint rows, uint first, uint base_n,
    uint lane, uint group, InputRow input_row, OutputRow output_row) {
    const uint local = lane % 8u, column = lane / 8u;
    for (uint j = 0u; j < 8u; ++j) {
        uint n = base_n + group * 32u + j * 4u + column;
        if (n >= N) continue;
        auto weight = matrix + ulong(n) * stride;
        for (uint r = first; r < min(rows, first + uint(BM)); ++r) {
            auto source = x + ulong(input_row(r)) * K;
            float sum = 0.f;
            for (uint k = local * 4u; k < K; k += 32u)
                sum += dot(float4(half4(gguf_values4<F>(weight, k))),
                    float4(half4(half(source[k]), half(source[k + 1u]), half(source[k + 2u]), half(source[k + 3u]))));
            sum += simd_shuffle_xor(sum, 4u);
            sum += simd_shuffle_xor(sum, 2u);
            sum += simd_shuffle_xor(sum, 1u);
            if (!local) y[ulong(output_row(r)) * N + n] = T(sum);
        }
    }
}
)METAL";
    return source;
}
class GgufProjection final : public Primitive, public tyloi::metal::PreparableKernel {
  public:
    GgufProjection(Stream stream, std::array<std::uint32_t, 7> params, int format, Dtype dtype, int values, int lanes,
                   bool routed, bool indirect, const array& packed, bool grouped = false)
        : Primitive(stream), params_(params), format_(format), dtype_(dtype), values_(values), lanes_(lanes),
          routed_(routed), indirect_(indirect), grouped_(grouped),
          key_("tinfer_gguf_project_fast_" + std::to_string(format) + "_" + type_to_name(dtype) + "_" +
               std::to_string(values) + "_" + std::to_string(lanes) + (routed ? "_routed" : "") +
               (indirect ? "_indirect" : "") + (grouped ? "_grouped" : "")) {
        if (indirect) {
            auto& registry = indirect_weight_registry();
            std::lock_guard lock(registry.mutex);
            const auto found = registry.entries.find(packed.data_shared_ptr().get());
            if (found != registry.entries.end())
                residency_ = found->second.residency.lock();
        }
    }
    const char* name() const override { return "GgufProjection"; }
    std::string preparation_key() const override { return key_; }
    void prepare_gpu() override { (void)pipeline(); }
    MTL::ComputePipelineState* pipeline() {
        auto& device = tyloi::metal::kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        auto* library = device.get_library(key_, options, [this] {
            const std::string type = dtype_ == float16 ? "half" : dtype_ == bfloat16 ? "bfloat16_t" : "float";
            auto source = std::string(detail::kMlxUtilsSource) + indirect_decode_header();
            source += "\nusing T = " + type + ";\n";
            source += "constant constexpr int F=" + std::to_string(format_) + ", V=" + std::to_string(values_) +
                      ", L=" + std::to_string(lanes_) + ";\n";
            source += "constant constexpr bool ROUTED=" + std::to_string(routed_) +
                      ", INDIRECT=" + std::to_string(indirect_) + ", GROUPED=" + std::to_string(grouped_) + ";\n";
            source += "kernel void " + key_ + "(device const " + (indirect_ ? "ulong" : "uchar") +
                      R"METAL(* packed [[buffer(0)]],
    device const T* x [[buffer(1)]], device const int* ids [[buffer(2)]],
    device T* y [[buffer(3)]], constant uint* params [[buffer(4)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint3 thread_position_in_grid [[thread_position_in_grid]]) {
)METAL";
            source += project_source;
            source += "}\n";
            return source;
        });
        return device.get_kernel(key_, library);
    }
    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("GGUF projection requires Metal");
    }
    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        auto& output = outputs.front();
        output.set_data(allocator::malloc(output.nbytes()));
        auto& encoder = mlx::core::metal::get_command_encoder(stream());
        if (residency_) {
            auto* command = encoder.get_command_buffer();
            residency_->use_command_buffer(command);
            command->addCompletedHandler([owner = residency_](MTL::CommandBuffer*) {});
        }
        encoder.set_compute_pipeline_state(pipeline());
        encoder.set_input_array(inputs[0], 0);
        encoder.set_input_array(inputs[1], 1);
        encoder.set_input_array(inputs[routed_ ? 2 : 0], 2);
        encoder.set_output_array(output, 3);
        encoder.set_bytes(params_, 4);
        const auto rows = 128u / lanes_;
        encoder.dispatch_threads(MTL::Size(((params_[1] + rows - 1) / rows) * 128,
                                           grouped_  ? params_[4]
                                           : routed_ ? params_[2] * params_[5]
                                                     : 1,
                                           1),
                                 MTL::Size(128, 1, 1));
    }
    bool is_equivalent(const Primitive& other) const override {
        const auto& value = static_cast<const GgufProjection&>(other);
        return key_ == value.key_ && params_ == value.params_;
    }

  private:
    std::array<std::uint32_t, 7> params_;
    int format_;
    Dtype dtype_;
    int values_, lanes_;
    bool routed_, indirect_, grouped_;
    std::string key_;
    std::shared_ptr<tyloi::metal::ResidentAllocations> residency_;
};
constexpr const char* swiglu_source = R"METAL(
uint lane = thread_index_in_simdgroup;
uint local = lane % L;
uint row = thread_position_in_grid.x / L, route = thread_position_in_grid.y;
uint K = params[0], N = params[1], gate_stride = params[3], up_stride = params[7];
constexpr bool SG = SIGNED_IQ3 && (FG == 18 || (FG == 21 && (FU != 18 || COMPACT_IQ3S)));
constexpr bool SU = SIGNED_IQ3 && (FU == 18 || (FU == 21 && (FG != 18 || COMPACT_IQ3S)));
constexpr bool CG = SG || (CONSTANT_IQ2 && (FG == 16 || FG == 17 || FG == 22));
constexpr bool CU = SU || (CONSTANT_IQ2 && (FU == 16 || FU == 17 || FU == 22));
threadgroup uint gate_table[CG ? 1u : GgufConstantLookup<FG>::storage_size];
threadgroup uint up_table[FG == FU || CU ? 1u : GgufConstantLookup<FU>::storage_size];
if constexpr (!CG) gguf_load_lookup<FG>(gate_table, thread_index_in_threadgroup, 128u);
if constexpr (FG != FU && !CU) gguf_load_lookup<FU>(up_table, thread_index_in_threadgroup, 128u);
if constexpr ((!CG && GgufConstantLookup<FG>::words) || (!CU && GgufConstantLookup<FU>::words))
    threadgroup_barrier(mem_flags::mem_threadgroup);
const auto gate_lookup = [&] {
    if constexpr (SG) return GgufSignedIq3Lookup<FG>{};
    else if constexpr (CG) return GgufConstantLookup<FG>{};
    else return GgufThreadgroupLookup<FG>{gate_table};
}();
const auto up_lookup = [&] {
    if constexpr (SU) return GgufSignedIq3Lookup<FU>{};
    else if constexpr (CU) return GgufConstantLookup<FU>{};
    else return GgufThreadgroupLookup<FU>{FG == FU ? gate_table : up_table};
}();
if (row >= N) return;
int expert = ROUTED ? ids[route] : 0;
float g = 0.f, u = 0.f;
if (expert >= 0 && uint(expert) < params[4]) {
    auto wg = gguf_matrix<IG>(gate, uint(expert), N, gate_stride);
    auto wu = gguf_matrix<IU>(up, uint(expert), N, up_stride);
    if (wg && wu) {
        wg += ulong(row) * gate_stride; wu += ulong(row) * up_stride;
        auto input = x + ulong(ROUTED ? route / params[5] : route) * K;
        auto up_input = (SEPARATE_INPUT ? x_up : x) + ulong(ROUTED ? route / params[5] : route) * K;
        for (uint k = local * V; k < K; k += L * V) {
            if constexpr (FG == 143 && FU == 143) {
                g += gguf_ptq_dot128<8>(wg, input, k - local * V, local);
                u += gguf_ptq_dot128<8>(wu, up_input, k - local * V, local);
            } else if constexpr ((FG == 8 || FG == 15) && (FU == 8 || FU == 15)) {
                g += gguf_q8_dot32<FG>(wg, input, k);
                u += gguf_q8_dot32<FU>(wu, up_input, k);
            } else if constexpr ((FG == 12 || FG == 13) && (FU == 12 || FU == 13)) {
                g += gguf_dot32<FG>(wg, input, k);
                u += gguf_dot32<FU>(wu, up_input, k);
            } else if constexpr ((FG == 20 || FG == 23) && (FU == 20 || FU == 23)) {
                g += gguf_iq4_dot32<FG>(wg, input, k);
                u += gguf_iq4_dot32<FU>(wu, up_input, k);
            } else if constexpr ((FG == 16 || FG == 17 || FG == 18 || FG == 21 || FG == 22)
                && (FU == 16 || FU == 17 || FU == 18 || FU == 21 || FU == 22)) {
                g += gguf_iq_dot_values<FG, V>(wg, input, k, gate_lookup);
                u += gguf_iq_dot_values<FU, V>(wu, up_input, k, up_lookup);
            } else {
                if constexpr (FG == 8 || FG == 15) g += gguf_q8_dot32<FG>(wg, input, k);
                else if constexpr (V == 32 && (FG == 12 || FG == 13)) g += gguf_dot32<FG>(wg, input, k);
                else if constexpr (V >= 16 && (FG == 10 || FG == 11)) {
                    for (uint offset = 0u; offset < V; offset += 16u) g += gguf_low_k_dot16<FG>(wg, input, k + offset);
                }
                else if constexpr (V == 32 && (FG == 20 || FG == 23)) g += gguf_iq4_dot32<FG>(wg, input, k);
                else if constexpr (V >= 16 && (FG == 14 || FG == 16 || FG == 17 || FG == 18 || FG == 21 || FG == 22)) {
                    for (uint offset = 0u; offset < V; offset += 16u) {
                        if constexpr (FG == 14) g += gguf_q6_dot16(wg, input, k + offset);
                        else g += gguf_iq_dot16<FG>(wg, input, k + offset, gate_lookup);
                    }
                } else if constexpr (FG >= 144 && FG <= 151) g += gguf_gyro_dot<FG, V>(wg, input, k);
                else for (uint offset = 0u; offset < V; offset += 4u) {
                    float4 gate_value = gguf_values4<FG>(wg, k + offset, gate_lookup);
                    const float4 value(input[k + offset], input[k + offset + 1u], input[k + offset + 2u], input[k + offset + 3u]);
                    g += dot(gate_value, value);
                }
                if constexpr (FU == 8 || FU == 15) u += gguf_q8_dot32<FU>(wu, up_input, k);
                else if constexpr (V == 32 && (FU == 12 || FU == 13)) u += gguf_dot32<FU>(wu, up_input, k);
                else if constexpr (V >= 16 && (FU == 10 || FU == 11)) {
                    for (uint offset = 0u; offset < V; offset += 16u) u += gguf_low_k_dot16<FU>(wu, up_input, k + offset);
                }
                else if constexpr (V == 32 && (FU == 20 || FU == 23)) u += gguf_iq4_dot32<FU>(wu, up_input, k);
                else if constexpr (V >= 16 && (FU == 14 || FU == 16 || FU == 17 || FU == 18 || FU == 21 || FU == 22)) {
                    for (uint offset = 0u; offset < V; offset += 16u) {
                        if constexpr (FU == 14) u += gguf_q6_dot16(wu, up_input, k + offset);
                        else u += gguf_iq_dot16<FU>(wu, up_input, k + offset, up_lookup);
                    }
                } else if constexpr (FU >= 144 && FU <= 151) u += gguf_gyro_dot<FU, V>(wu, up_input, k);
                else for (uint offset = 0u; offset < V; offset += 4u) {
                    float4 up_value = gguf_values4<FU>(wu, k + offset, up_lookup);
                    const float4 value(up_input[k + offset], up_input[k + offset + 1u], up_input[k + offset + 2u], up_input[k + offset + 3u]);
                    u += dot(up_value, value);
                }
            }
        }
    }
}
if constexpr (L == 32) { g = simd_sum(g); u = simd_sum(u); }
else for (ushort shift = L / 2; shift > 0; shift /= 2) {
    g += simd_shuffle_xor(g, shift); u += simd_shuffle_xor(u, shift);
}
g = float(T(g)); u = float(T(u));
if (params[9]) { const float value = g; g = u; u = value; }
if (params[8]) { float limit = as_type<float>(params[8]); g = min(g, limit); u = clamp(u, -limit, limit); }
if (!local) y[ulong(route) * N + row] = T((g / (1.f + exp(-g))) * u);
)METAL";

constexpr const char* swiglu_independent_source = R"METAL(
const uint lane = thread_index_in_simdgroup, local = lane % 8u;
const uint group = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.x * 4u + lane / 8u;
const uint route = threadgroup_position_in_grid.y, K = params[0], N = params[1];
const int expert = ROUTED ? ids[route] : 0;
float sum = 0.f;
if (row < N && expert >= 0 && uint(expert) < params[4]) {
    auto gate_matrix = gguf_matrix<IG>(gate, uint(expert), N, params[3]);
    auto up_matrix = gguf_matrix<IU>(up, uint(expert), N, params[7]);
    if (gate_matrix && up_matrix && group == 0u) {
        auto matrix = gate_matrix;
        auto source = x + ulong(ROUTED ? route / params[5] : route) * K;
        if (matrix) {
            auto weight = matrix + ulong(row) * params[3];
            constexpr uint step = FG == 8 || FG == 12 || FG == 13 || FG == 15 || FG == 20 || FG == 23 ? 32u : 16u;
            for (uint k = local * step; k < K; k += 8u * step) {
                if constexpr (FG == 8 || FG == 15) sum += gguf_q8_dot32<FG>(weight, source, k);
                else if constexpr (FG == 14) sum += gguf_q6_dot16(weight, source, k);
                else if constexpr (FG == 12 || FG == 13) sum += gguf_dot32<FG>(weight, source, k);
                else if constexpr (FG == 10 || FG == 11) sum += gguf_low_k_dot16<FG>(weight, source, k);
                else if constexpr (FG == 16 || FG == 17 || FG == 22) sum += gguf_iq_dot16<FG>(weight, source, k, GgufConstantLookup<FG>{});
                else sum += gguf_iq4_dot32<FG>(weight, source, k);
            }
        }
    } else if (gate_matrix && up_matrix) {
        auto matrix = up_matrix;
        auto source = (SEPARATE_INPUT ? x_up : x) + ulong(ROUTED ? route / params[5] : route) * K;
        if (matrix) {
            auto weight = matrix + ulong(row) * params[7];
            constexpr uint step = FU == 8 || FU == 12 || FU == 13 || FU == 15 || FU == 20 || FU == 23 ? 32u : 16u;
            for (uint k = local * step; k < K; k += 8u * step) {
                if constexpr (FU == 8 || FU == 15) sum += gguf_q8_dot32<FU>(weight, source, k);
                else if constexpr (FU == 14) sum += gguf_q6_dot16(weight, source, k);
                else if constexpr (FU == 12 || FU == 13) sum += gguf_dot32<FU>(weight, source, k);
                else if constexpr (FU == 10 || FU == 11) sum += gguf_low_k_dot16<FU>(weight, source, k);
                else if constexpr (FU == 16 || FU == 17 || FU == 22) sum += gguf_iq_dot16<FU>(weight, source, k, GgufConstantLookup<FU>{});
                else sum += gguf_iq4_dot32<FU>(weight, source, k);
            }
        }
    }
}
for (ushort shift = 4; shift; shift /= 2) sum += simd_shuffle_xor(sum, shift);
threadgroup T gates[4];
if (group == 0u && !local) gates[lane / 8u] = T(sum);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (group == 1u && !local && row < N) {
    float g = float(gates[lane / 8u]), u = float(T(sum));
    if (params[9]) { const float value = g; g = u; u = value; }
    if (params[8]) { const float limit = as_type<float>(params[8]); g = min(g, limit); u = clamp(u, -limit, limit); }
    y[ulong(route) * N + row] = T((g / (1.f + exp(-g))) * u);
}
)METAL";

class GgufSwiGLU final : public Primitive, public tyloi::metal::PreparableKernel {
  public:
    GgufSwiGLU(Stream stream, std::array<std::uint32_t, 10> params, int gate_format, int up_format, Dtype dtype,
               int lanes, int values, bool indirect_gate, bool indirect_up, const array& gate, const array& up,
               bool routed = true, bool separate_input = false)
        : Primitive(stream), params_(params), gate_format_(gate_format), up_format_(up_format), dtype_(dtype),
          lanes_(lanes), values_(values), indirect_gate_(indirect_gate), indirect_up_(indirect_up), routed_(routed),
          separate_input_(separate_input),
          constant_iq2_((gate_format != up_format || gate_format == 22) && params[0] <= 4096 &&
                        (gate_format == 16 || gate_format == 17 || gate_format == 22 || up_format == 16 ||
                         up_format == 17 || up_format == 22)),
          compact_iq3s_(params[0] <= 4096 && params[2] > 1 &&
                        ((gate_format == 18 && up_format == 21) || (gate_format == 21 && up_format == 18))),
          signed_iq3_(values >= 16 && params[0] <= 4096 &&
                      (compact_iq3s_ || (gate_format == 18 && up_format == 18) ||
                       ((gate_format == 18 && (up_format == 16 || up_format == 17 || up_format == 22)) ||
                        (up_format == 18 && (gate_format == 16 || gate_format == 17 || gate_format == 22))) ||
                       (params[2] == 1 && gate_format != up_format &&
                        (gate_format == 18 || gate_format == 21 || up_format == 18 || up_format == 21) &&
                        !(gate_format >= 144 && gate_format <= 151) && !(up_format >= 144 && up_format <= 151)))),
          independent_(params[0] > params[1] &&
                       independent_formats(gate_format, up_format, constant_iq2_ && params[2] == 1)),
          key_("tinfer_gguf_swiglu_fast_v6_" + std::to_string(gate_format) + "_" + std::to_string(up_format) + "_" +
               type_to_name(dtype) + "_" + std::to_string(lanes) + "_" + std::to_string(values) + "_" +
               std::to_string(indirect_gate) + std::to_string(indirect_up) + (routed ? "_routed" : "_dense") +
               (separate_input ? "_separate_input" : "") + (constant_iq2_ ? "_constant_iq2" : "") +
               (signed_iq3_ ? "_signed_iq3" : "") + (compact_iq3s_ ? "_compact_iq3s" : "") +
               (independent_ ? "_independent" : "")) {
        if (indirect_gate || indirect_up) {
            auto& registry = indirect_weight_registry();
            std::lock_guard lock(registry.mutex);
            for (const auto* weight : {indirect_gate ? &gate : nullptr, indirect_up ? &up : nullptr}) {
                if (!weight)
                    continue;
                const auto found = registry.entries.find(weight->data_shared_ptr().get());
                if (found != registry.entries.end()) {
                    if (auto owner = found->second.residency.lock();
                        owner && std::find(owners_.begin(), owners_.end(), owner) == owners_.end())
                        owners_.push_back(std::move(owner));
                }
            }
        }
    }
    const char* name() const override { return "GgufSwiGLU"; }
    std::string preparation_key() const override { return key_; }
    void prepare_gpu() override { (void)pipeline(); }
    MTL::ComputePipelineState* pipeline() {
        auto& device = tyloi::metal::kernel_device(stream().device);
        CompileOptions options;
        options.math_mode = MathMode::Fast;
        auto* library = device.get_library(key_, options, [this] {
            const std::string type = dtype_ == float16 ? "half" : dtype_ == bfloat16 ? "bfloat16_t" : "float";
            auto source = std::string(detail::kMlxUtilsSource) + indirect_decode_header();
            source += "\nconstant constexpr bool COMPACT_IQ3S=" + std::to_string(compact_iq3s_) + ";\n";
            if (signed_iq3_) {
                source += kGgufStagedCodebooks;
                source += R"METAL(
template<int F> struct GgufSignedIq3Lookup {
    enum { signed_values = 1 };
    uint sign(uint index) const { return gguf_sign_mask(index); }
    uint word(uint index, uint part) const { return GgufConstantLookup<F>{}.word(index, part); }
    float4 values(uint index, uint signs, uint shift) const {
        if constexpr (F == 18) return float4(gguf_iq3_vectors[index | (((signs >> shift) & 15u) << 8u)]);
        else if constexpr (COMPACT_IQ3S) {
            const ushort4 mask = (ushort4(signs >> shift) & ushort4(1u, 2u, 4u, 8u)) << ushort4(15u, 14u, 13u, 12u);
            return float4(as_type<half4>(as_type<ushort4>(gguf_iq3s_vectors[index]) ^ mask));
        } else return float4(gguf_iq3s_vectors[index | (((signs >> shift) & 15u) << 9u)]);
    }
};
)METAL";
            } else
                source += "\ntemplate<int F> using GgufSignedIq3Lookup = GgufConstantLookup<F>;\n";
            source += "\nusing T = " + type + ";\n";
            source += "constant constexpr int FG=" + std::to_string(gate_format_) +
                      ", FU=" + std::to_string(up_format_) + ", L=" + std::to_string(lanes_) +
                      ", V=" + std::to_string(values_) + ";\n";
            source += "constant constexpr bool IG=" + std::to_string(indirect_gate_) +
                      ", IU=" + std::to_string(indirect_up_) + ", ROUTED=" + std::to_string(routed_) +
                      ", SEPARATE_INPUT=" + std::to_string(separate_input_) +
                      ", CONSTANT_IQ2=" + std::to_string(constant_iq2_) +
                      ", SIGNED_IQ3=" + std::to_string(signed_iq3_) + ";\n";
            source += "kernel void " + key_ + "(device const " + (indirect_gate_ ? "ulong" : "uchar") +
                      "* gate [[buffer(0)]], device const " + (indirect_up_ ? "ulong" : "uchar") +
                      R"METAL(* up [[buffer(1)]],
    device const T* x [[buffer(2)]], device const int* ids [[buffer(3)]], device const T* x_up [[buffer(4)]], device T* y [[buffer(5)]],
    constant uint* params [[buffer(6)]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_grid [[thread_position_in_grid]]) {
)METAL";
            source += independent_ ? swiglu_independent_source : swiglu_source;
            source += "}\n";
            return source;
        });
        return device.get_kernel(key_, library);
    }
    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("GGUF Gate/Up requires Metal");
    }
    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
        auto& output = outputs.front();
        output.set_data(allocator::malloc(output.nbytes()));
        auto& encoder = mlx::core::metal::get_command_encoder(stream());
        if (!owners_.empty()) {
            auto* command = encoder.get_command_buffer();
            for (const auto& owner : owners_)
                owner->use_command_buffer(command);
            command->addCompletedHandler([owners = owners_](MTL::CommandBuffer*) {});
        }
        encoder.set_compute_pipeline_state(pipeline());
        for (int index = 0; index < 5; ++index)
            encoder.set_input_array(inputs[index], index);
        encoder.set_output_array(output, 5);
        encoder.set_bytes(params_, 6);
        if (independent_) {
            encoder.dispatch_threadgroups(MTL::Size((params_[1] + 3) / 4, params_[2] * params_[5], 1),
                                          MTL::Size(64, 1, 1));
            return;
        }
        const auto rows = 128u / lanes_;
        encoder.dispatch_threads(MTL::Size(((params_[1] + rows - 1) / rows) * 128, params_[2] * params_[5], 1),
                                 MTL::Size(128, 1, 1));
    }
    bool is_equivalent(const Primitive& other) const override {
        const auto& value = static_cast<const GgufSwiGLU&>(other);
        return key_ == value.key_ && params_ == value.params_;
    }

  private:
    static bool independent_formats(int gate, int up, bool single_iq2) {
        const auto native32 = [](int format) { return format == 12 || format == 13 || format == 20 || format == 23; };
        const auto low_grid = [](int low, int grid) {
            return (low == 10 && grid == 22) || (low == 11 && (grid == 17 || grid == 22));
        };
        return ((gate == 8 || gate == 14 || gate == 15) && native32(up)) ||
               ((up == 8 || up == 14 || up == 15) && native32(gate)) ||
               (single_iq2 && (low_grid(gate, up) || low_grid(up, gate)));
    }
    std::array<std::uint32_t, 10> params_;
    int gate_format_, up_format_;
    Dtype dtype_;
    int lanes_, values_;
    bool indirect_gate_, indirect_up_, routed_, separate_input_, constant_iq2_, compact_iq3s_, signed_iq3_,
        independent_;
    std::string key_;
    std::vector<std::shared_ptr<tyloi::metal::ResidentAllocations>> owners_;
};
const fast::CustomKernelFunction& embedding_kernel() {
    static const auto kernel =
        fast::metal_kernel("tinfer_gguf_embedding", {"packed", "ids", "params"}, {"y"}, embedding_source, kGgufDecode);
    return kernel;
}
const fast::CustomKernelFunction& dequantize_kernel() {
    static const auto kernel = fast::metal_kernel("tinfer_gguf_dequantize_rows32", {"packed", "params"}, {"y"}, R"METAL(
uint block = thread_position_in_grid.x;
uint K = params[0], ROWS = params[1], stride = params[3];
uint blocks_per_row = K / 32u;
uint row = block / blocks_per_row, col = (block % blocks_per_row) * 32u;
if (row >= ROWS) return;
auto source = packed + ulong(row) * stride;
auto destination = y + ulong(row) * K + col;
for (uint offset = 0u; offset < 32u; offset += 4u) {
    const float4 values = gguf_values4<F>(source, col + offset);
    for (uint j = 0u; j < 4u; ++j) destination[offset + j] = T(values[j]);
}
)METAL",
                                                  kGgufDecode);
    return kernel;
}
const fast::CustomKernelFunction& prefill_kernel() {
    static const auto kernel =
        fast::metal_kernel("tinfer_gguf_prefill", {"packed", "x", "params"}, {"y"}, prefill_source,
                           std::string("#include <metal_simdgroup_matrix>\n") + kGgufDecode);
    return kernel;
}
const fast::CustomKernelFunction& routed_prefill_kernel() {
    static const auto kernel = indirect_weight_metal_kernel(
        "tinfer_gguf_routed_prefill", {"packed", "x", "order", "bounds", "tile_offsets", "params"}, {"y"}, R"METAL(
uint block = threadgroup_position_in_grid.y;
if (block >= uint(tile_offsets[params[4]])) return;
uint low = 0u, high = params[4];
while (low < high) {
    uint mid = low + (high - low) / 2u;
    if (uint(tile_offsets[mid + 1u]) <= block) low = mid + 1u; else high = mid;
}
uint expert = low;
uint first = uint(bounds[expert * 2u]) + (block - uint(tile_offsets[expert])) * 16u;
uint end = uint(bounds[expert * 2u + 1u]);
uint K = params[0], N = params[1], stride = params[3];
auto matrix = gguf_matrix<INDIRECT>(packed, expert, N, stride);
if (!matrix) return;
threadgroup half a_tile[16 * 32];
threadgroup half b_tile[32 * 32];
threadgroup float result[16 * 32];
uint t = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
uint base_n = threadgroup_position_in_grid.x * 32u;
simdgroup_float8x8 c0(0.f), c1(0.f);
for (uint base_k = 0u; base_k < K; base_k += 32u) {
    for (uint i = t; i < 16u * 32u; i += 128u) {
        uint route_index = first + i / 32u, k = base_k + i % 32u;
        uint route = route_index < end ? uint(order[route_index]) : 0u;
        uint row = params[6] ? route / params[5] : route;
        a_tile[i] = route_index < end && k < K ? half(x[ulong(row) * K + k]) : half(0);
    }
    for (uint i = t; i < 32u * 32u; i += 128u) {
        uint k = base_k + i / 32u, n = base_n + i % 32u;
        b_tile[i] = n < N && k < K ? half(gguf_value<F>(matrix + ulong(n) * stride, k)) : half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 32u; k += 8u) {
        simdgroup_half8x8 a, b0, b1;
        simdgroup_load(a, a_tile + (sg / 2u) * 8u * 32u + k, 32);
        simdgroup_load(b0, b_tile + k * 32u + (sg % 2u) * 16u, 32);
        simdgroup_load(b1, b_tile + k * 32u + (sg % 2u) * 16u + 8u, 32);
        simdgroup_multiply_accumulate(c0, a, b0, c0);
        simdgroup_multiply_accumulate(c1, a, b1, c1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
simdgroup_store(c0, result + (sg / 2u) * 8u * 32u + (sg % 2u) * 16u, 32);
simdgroup_store(c1, result + (sg / 2u) * 8u * 32u + (sg % 2u) * 16u + 8u, 32);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = t; i < 16u * 32u; i += 128u) {
    uint route_index = first + i / 32u, n = base_n + i % 32u;
    if (route_index < end && n < N) y[ulong(order[route_index]) * N + n] = T(result[i]);
}
)METAL",
        std::string("#include <metal_simdgroup_matrix>\n") + indirect_decode_header());
    return kernel;
}
const fast::CustomKernelFunction& nax_prefill_kernel(bool routed) {
    static const auto ordinary =
        fast::metal_kernel("tinfer_gguf_prefill_nax", {"packed", "x", "params"}, {"y"}, R"METAL(
uint K = params[0], N = params[1], M = params[2], stride = params[3];
uint n0 = threadgroup_position_in_grid.x * 128u + simdgroup_index_in_threadgroup * 32u;
uint m0 = threadgroup_position_in_grid.y * BM;
auto identity = [](uint row) { return row; };
gguf_matmul<F, BM>(packed, x, y, K, N, stride, M, m0, n0, identity, identity);
)METAL",
                           std::string(kGgufDecode) + kGgufNax, true, false);
    static const auto experts = indirect_weight_metal_kernel(
        "tinfer_gguf_routed_prefill_nax", {"packed", "x", "order", "bounds", "tile_offsets", "params"}, {"y"}, R"METAL(
uint block = threadgroup_position_in_grid.y;
if (block >= uint(tile_offsets[params[4]])) return;
uint low = 0u, high = params[4];
while (low < high) {
    uint mid = low + (high - low) / 2u;
    if (uint(tile_offsets[mid + 1u]) <= block) low = mid + 1u; else high = mid;
}
uint expert = low;
uint begin = uint(bounds[expert * 2u]);
uint rows = uint(bounds[expert * 2u + 1u]) - begin;
uint m0 = (block - uint(tile_offsets[expert])) * BM;
uint n0 = threadgroup_position_in_grid.x * 128u + simdgroup_index_in_threadgroup * 32u;
uint K = params[0], N = params[1], stride = params[3];
auto matrix = gguf_matrix<INDIRECT>(packed, expert, N, stride);
if (!matrix) return;
auto input_row = [&](uint row) { uint route = uint(order[begin + row]); return params[6] ? route / params[5] : route; };
auto output_row = [&](uint row) { return uint(order[begin + row]); };
if (SPARSE && rows <= 2u) {
    gguf_sparse_rows<F, BM>(matrix, x, y, K, N, stride, rows, m0,
        threadgroup_position_in_grid.x * 128u, thread_index_in_simdgroup,
        simdgroup_index_in_threadgroup, input_row, output_row);
    return;
}
gguf_matmul<F, BM>(matrix, x, y, K, N, stride, rows, m0, n0, input_row, output_row);
)METAL",
        indirect_decode_header() + kGgufNax, true, false);
    return routed ? experts : ordinary;
}
const fast::CustomKernelFunction& q8_bf16_nax_kernel() {
    static const auto kernel =
        fast::metal_kernel("tinfer_gguf_prefill_q8_bf16_nax", {"packed", "x", "params"}, {"y"}, R"METAL(
const uint m0 = threadgroup_position_in_grid.y * BM;
const uint n0 = threadgroup_position_in_grid.x * 128u + simdgroup_index_in_threadgroup * 32u;
auto identity = [](uint row) { return row; };
gguf_matmul<8, BM, bfloat, bfloat>(packed, x, y, params[0], params[1], params[3], params[2],
    m0, n0, identity, identity);
)METAL",
                           std::string(kGgufDecode) + kGgufNax, true, false);
    return kernel;
}

bool use_nax() { return !mlx_metal_nax_disabled() && metal_supports_nax(); }
int checked_int(std::size_t value) {
    if (value > INT_MAX)
        throw std::overflow_error("GGUF tensor dimension exceeds runtime limits");
    return static_cast<int>(value);
}
struct PackedGeometry {
    int format, rows, row_bytes;
};
PackedGeometry packed_geometry(std::string_view dtype, const Shape& shape, std::size_t bytes) {
    const auto format =
        std::find_if(std::begin(formats), std::end(formats), [&](const Format& f) { return dtype == f.name; });
    if (format == std::end(formats))
        throw std::invalid_argument("unsupported native GGUF format: " + std::string(dtype));
    if ((shape.size() != 2 && shape.size() != 3) ||
        std::any_of(shape.begin(), shape.end(), [](int d) { return d <= 0; }) || shape.back() % format->block)
        throw std::invalid_argument("invalid GGUF matrix shape or block alignment");
    const auto row_bytes = checked_int(std::size_t(shape.back() / format->block) * format->bytes);
    const auto rows = std::size_t(shape[shape.size() - 2]) * (shape.size() == 3 ? shape[0] : 1);
    if (rows > SIZE_MAX / row_bytes || rows * row_bytes != bytes)
        throw std::invalid_argument("GGUF packed tensor length mismatch");
    return {format->id, checked_int(rows), row_bytes};
}
array parameters(int k, int n, int m, int stride, int experts, int routes = 1, bool shared = false) {
    return array({uint32_t(k), uint32_t(n), uint32_t(m), uint32_t(stride), uint32_t(experts), uint32_t(routes),
                  uint32_t(shared)});
}
void check_input(const array& input, int width) {
    if (input.ndim() == 0 || input.shape(-1) != width ||
        (input.dtype() != float16 && input.dtype() != bfloat16 && input.dtype() != float32))
        throw std::invalid_argument("GGUF projection requires matching floating-point input");
}
int projection_values(int format, int rows = 1) {
    if ((format == 10 || format == 11) && rows > 1)
        return 1;
    if (format == 39)
        return 32;
    if (format >= 144 && format <= 151)
        return 16;
    if (format == 8 || format == 15 || format == 7 || format == 12 || format == 13 || format == 20 || format == 23)
        return 32;
    if (format == 10 || format == 11 || format == 14 || format == 16 || format == 17 || format == 18 || format == 21 ||
        format == 22 || format == 42 || format == 143)
        return 16;
    return 1;
}
int projection_lanes(int format, int width, int outputs, int rows = 1) {
    if ((format == 10 || format == 11) && rows > 1)
        return 32;
    if (format == 39)
        return width > outputs ? 8 : 4;
    if (format >= 147 && format <= 149)
        return 8;
    if (format >= 144 && format <= 151)
        return width > outputs ? 8 : 4;
    if (format == 143)
        return 8;
    if (format == 7 || format == 10 || format == 11 || format == 12 || format == 13 || format == 14 || format == 15 ||
        format == 20 || format == 23)
        return width > outputs ? 8 : 4;
    if (format == 16 || format == 17 || format == 18 || format == 21 || format == 22 || format == 42 || format == 143)
        return width <= 1024 ? 4 : 8;
    return format == 8 ? (width <= 512 ? 4 : 8) : 32;
}
std::pair<int, int> swiglu_geometry(int gate, int up, int width, int outputs) {
    if (gate == 39 && up == 39)
        return {4, 32};
    if (gate == 143 && up == 143)
        return {8, 16};
    const auto q8 = [](int format) { return format == 8 || format == 15; };
    if (q8(gate) || q8(up))
        return {width > outputs ? 8 : 4, 32};
    const auto iq = [](int format) {
        return format == 16 || format == 17 || format == 18 || format == 21 || format == 22;
    };
    const auto kquant = [](int format) { return format == 12 || format == 13; };
    if (kquant(gate) && kquant(up))
        return {width > outputs ? 8 : 4, 32};
    if ((gate == 20 || gate == 23) && (up == 20 || up == 23))
        return {width > outputs ? 8 : 4, 32};
    if (iq(gate) && iq(up))
        return {8, gate == 18 || up == 18 ? 32 : 16};
    const auto blocked = [&](int format) {
        return iq(format) || kquant(format) || format == 10 || format == 11 || format == 14 || format == 20 ||
               format == 23;
    };
    const auto gyro = [](int format) { return format >= 144 && format <= 151; };
    if (gyro(gate) && gyro(up))
        return {8, 16};
    if ((blocked(gate) && (blocked(up) || gyro(up))) || (gyro(gate) && blocked(up))) {
        const bool full_block = kquant(gate) || kquant(up) || gate == 20 || gate == 23 || up == 20 || up == 23;
        return {8, full_block ? 32 : 16};
    }
    return {32, 4};
}
} // namespace

int gguf_format_id(std::string_view dtype) noexcept {
    const auto found =
        std::find_if(std::begin(formats), std::end(formats), [&](const Format& f) { return dtype == f.name; });
    return found == std::end(formats) ? -1 : found->id;
}
bool gguf_staged_enabled() { return use_nax(); }

bool is_gguf_dtype(std::string_view dtype) noexcept { return dtype.substr(0, 5) == "GGUF_"; }
std::size_t gguf_packed_row_bytes(std::string_view dtype, int width) {
    const auto format =
        std::find_if(std::begin(formats), std::end(formats), [&](const Format& f) { return dtype == f.name; });
    if (format == std::end(formats) || width <= 0 || width % format->block)
        throw std::invalid_argument("unsupported GGUF row format or block alignment");
    return std::size_t(width / format->block) * format->bytes;
}
MlxGgufRoutePlan gguf_route_plan(const array& ids, int experts, bool wide_mixed) {
    if (wide_mixed && use_nax() && experts > 0 && ids.size() / experts >= 64)
        return mlx_expert_route_tiles(ids, experts, 64);
    return mlx_expert_route_tiles(ids, experts, use_nax() && experts > 0 && ids.size() / experts >= 32 ? 32 : 16);
}
MlxGgufWeight::MlxGgufWeight(array bytes, Shape shape, int format, int row_bytes, bool indirect, bool observe_weight)
    : bytes_(tyloi::metal::tensor(std::move(bytes))), shape_(std::move(shape)), format_(format), row_bytes_(row_bytes),
      indirect_(indirect), observe_weight_(observe_weight) {
    if (observe_weight_)
        tyloi::weights::observe_weight(bytes_);
}

void MlxGgufWeight::prepare_native() {
    if (native_ || planes_ || rotation_ || shape_.size() != 2 ||
        !mlx_native_gguf_supported(format_, output_size(), input_size()))
        return;
    auto prepared =
        mlx_native_gguf_pack(tyloi::metal::as_array(bytes_), format_, output_size(), input_size(), row_bytes_);
    eval(std::vector<array>(prepared.planes.begin(), prepared.planes.end()));
    for (const auto& plane : prepared.planes) {
        tyloi::metal::AllocationScope::record(plane);
        tyloi::weights::observe_weight(tyloi::metal::tensor(plane));
    }
    native_ = std::make_shared<MlxNativeGgufWeight>(std::move(prepared));
}

void MlxGgufWeight::prepare_grouped() {
    if (native_ || mixed_layout_ || rotation_ || !use_nax())
        return;
    MlxGgufStagedPrefill::prepare(*this);
    if (planes_) {
        tyloi::metal::AllocationScope::record(tyloi::metal::as_array(bytes_));
        for (const auto& plane : *planes_) {
            tyloi::metal::AllocationScope::record(tyloi::metal::as_array(plane));
            tyloi::weights::observe_weight(plane);
        }
    }
}

MlxGgufWeight MlxGgufWeight::allocate_packed(std::string_view dtype, Shape shape, std::size_t bytes) {
    const auto geometry = packed_geometry(dtype, shape, bytes);
    auto packed = array(allocator::malloc(bytes), Shape{geometry.rows, geometry.row_bytes}, uint8);
    return MlxGgufWeight(std::move(packed), std::move(shape), geometry.format, geometry.row_bytes);
}
MlxGgufWeight MlxGgufWeight::from_bytes(std::string_view dtype, std::span<const std::uint8_t> bytes, Shape shape,
                                        bool stage) {
    return from_bytes_impl(dtype, bytes, std::move(shape), nullptr, {}, false, stage);
}
MlxGgufWeight MlxGgufWeight::from_bytes(std::string_view dtype, std::span<const std::uint8_t> bytes, Shape shape,
                                        const tyloi::source::Source& source, const std::string& name,
                                        bool native_projection) {
    return from_bytes_impl(dtype, bytes, std::move(shape), &source, name, native_projection);
}
MlxGgufWeight MlxGgufWeight::from_bytes_impl(std::string_view dtype, std::span<const std::uint8_t> bytes, Shape shape,
                                             const tyloi::source::Source* source, const std::string& name,
                                             bool native_projection, bool stage) {
    const auto geometry = packed_geometry(dtype, shape, bytes.size());
    const std::int64_t packed_shape[]{geometry.rows, geometry.row_bytes};
    const auto tensor = tyloi::metal::copy_from_host(bytes.data(), packed_shape, tyloi::metal::scalar_type(uint8));
    auto result = MlxGgufWeight(tyloi::metal::as_array(tensor), std::move(shape), geometry.format, geometry.row_bytes);
    if (source)
        result.configure_hadamard(*source, name);
    if (native_projection)
        result.prepare_native();
    if (stage && !result.native_ && use_nax() && result.expert_count() <= 512)
        MlxGgufStagedPrefill::prepare(result);
    tyloi::metal::AllocationScope::record(tyloi::metal::as_array(result.bytes_));
    if (result.planes_)
        for (const auto& plane : *result.planes_) {
            tyloi::metal::AllocationScope::record(tyloi::metal::as_array(plane));
            tyloi::weights::observe_weight(plane);
        }
    return result;
}
MlxGgufWeight MlxGgufWeight::from_experts(std::string_view dtype, Shape shape, const std::vector<std::int32_t>& ids,
                                          const std::vector<array>& packed,
                                          std::shared_ptr<tyloi::metal::ResidentAllocations> residency) {
    if (shape.size() != 3 || shape[0] <= 0 || shape[1] <= 0 || ids.empty() || ids.size() != packed.size())
        throw std::invalid_argument("invalid GGUF resident expert table");
    const auto stride = gguf_packed_row_bytes(dtype, shape[2]);
    std::vector<std::uint64_t> addresses(shape[0], 0);
    std::size_t allocated = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto& value = packed[i];
        if (ids[i] < 0 || ids[i] >= shape[0] || addresses[ids[i]] || value.dtype() != uint8 ||
            value.nbytes() != std::size_t(shape[1]) * stride || !value.flags().row_contiguous)
            throw std::invalid_argument("invalid GGUF resident expert allocation");
        const auto* buffer = static_cast<const MTL::Buffer*>(value.buffer().ptr());
        addresses[ids[i]] = buffer->gpuAddress() + value.offset();
        allocated += buffer->allocatedSize();
    }
    struct Lifetime {
        std::vector<array> experts;
        array table;
        std::shared_ptr<tyloi::metal::ResidentAllocations> residency;
    };
    auto lifetime = std::make_shared<Lifetime>(Lifetime{
        packed, array(addresses.begin(), Shape{shape[0]}, uint64),
        residency ? std::move(residency) : tyloi::metal::ResidentAllocations::retain_arrays(packed, allocated, true)});
    auto table = mlx_buffer_view(lifetime->table.buffer(), lifetime->table.shape(), uint64, lifetime);
    register_indirect_weight_pool(table, lifetime->residency);
    const auto format =
        std::find_if(std::begin(formats), std::end(formats), [&](const Format& f) { return dtype == f.name; });
    return MlxGgufWeight(std::move(table), std::move(shape), format->id, checked_int(stride), true);
}
MlxGgufWeight MlxGgufWeight::from_address_table(std::string_view dtype, Shape shape, array table,
                                                std::shared_ptr<tyloi::metal::ResidentAllocations> residency) {
    if (shape.size() != 3 || shape[0] <= 0 || shape[1] <= 0 || table.dtype() != uint64 ||
        table.shape() != Shape{shape[0]} || !table.flags().row_contiguous || !residency)
        throw std::invalid_argument("invalid GGUF pooled expert address table");
    const auto stride = gguf_packed_row_bytes(dtype, shape[2]);
    table.eval();
    struct Lifetime {
        array table;
        std::shared_ptr<tyloi::metal::ResidentAllocations> residency;
    };
    auto owner = std::make_shared<Lifetime>(Lifetime{table, std::move(residency)});
    auto handle = mlx_buffer_view(table.buffer(), table.shape(), uint64, owner);
    register_indirect_weight_pool(handle, owner->residency);
    const auto format =
        std::find_if(std::begin(formats), std::end(formats), [&](const Format& f) { return dtype == f.name; });
    return MlxGgufWeight(std::move(handle), std::move(shape), format->id, checked_int(stride), true, false);
}
std::size_t MlxGgufWeight::packed_nbytes() const noexcept {
    const auto transform_bytes = rotation_ ? rotation_->signs.nbytes() : 0;
    if (mixed_layout_)
        return mixed_payload_bytes_ + bytes_.nbytes() + mixed_layout_->nbytes() + transform_bytes;
    std::size_t bytes =
        bytes_.numel() + transform_bytes +
        (planes_ ? tyloi::metal::as_array((*planes_)[0]).nbytes() + tyloi::metal::as_array((*planes_)[1]).nbytes() : 0);
    if (native_)
        for (const auto& plane : native_->planes)
            bytes += plane.nbytes();
    return bytes;
}

array MlxGgufWeight::matmul(const array& input) const {
    check_input(input, input_size());
    if (shape_.size() != 2)
        throw std::invalid_argument("GGUF expert weights require routed_matmul");
    const auto m = checked_int(input.size() / input_size());
    auto shape = input.shape();
    shape.back() = output_size();
    if (!m)
        return zeros(shape, input.dtype());
    if (rotation_) {
        auto plain = *this;
        plain.rotation_.reset();
        return plain.matmul(rotate_input(input));
    }
    if (native_)
        return mlx_native_gguf_project(std::span(native_.get(), 1), input)[0];
    const auto x = contiguous(input);
    const auto dense_prefill_fits = [&] {
        if (m < 64 || !use_nax())
            return false;
        const auto bytes = std::size_t(input_size()) * output_size() * sizeof(float16_t);
        const auto active = get_active_memory(), limit = get_memory_limit();
        return bytes <= (256u << 20) && active < limit && bytes <= (limit - active) / 2;
    };
    if (planes_) {
        if (m >= 7 && m <= 8 && use_nax() && MlxGgufStagedPrefill::prefers_small_matrix(*this))
            return MlxGgufStagedPrefill::dense_small(*this, x);
        if (m <= 8)
            return MlxGgufStagedPrefill::project(*this, x);
        if (format_ >= 144 && format_ <= 151 && dense_prefill_fits())
            return gguf_dense_prefill(x, dequantize(float16));
        if (input_size() % 64 == 0)
            return MlxGgufStagedPrefill::dense(*this, x);
        auto expert = *this;
        expert.shape_.insert(expert.shape_.begin(), 1);
        const MlxGgufPrefillPlan grouped(reshape(x, {m, input_size()}), zeros({m, 1}, int32), 1, m == 1 ? 8 : 32);
        return reshape(grouped.project(expert), shape);
    }
    if (m <= 6)
        return array(shape, input.dtype(),
                     std::make_shared<GgufProjection>(default_stream(mlx::core::Device::gpu),
                                                      std::array<std::uint32_t, 7>{uint32_t(input_size()),
                                                                                   uint32_t(output_size()), uint32_t(m),
                                                                                   uint32_t(row_bytes_), 1, 1, 0},
                                                      format_, input.dtype(), projection_values(format_, m),
                                                      projection_lanes(format_, input_size(), output_size(), m), false,
                                                      false, tyloi::metal::as_array(bytes_)),
                     std::vector<array>{tyloi::metal::as_array(bytes_), x});
    if (m >= 64 && use_nax() && input_size() % 64 == 0 && MlxGgufStagedPrefill::supports(*this))
        return MlxGgufStagedPrefill::dense(*this, x);
    if (dense_prefill_fits())
        return gguf_dense_prefill(x, dequantize(float16));
    const auto params = parameters(input_size(), output_size(), m, row_bytes_, 1);
    if (use_nax()) {
        const int tile_rows = m >= 32 ? 32 : 16;
        return nax_prefill_kernel(false)({tyloi::metal::as_array(bytes_), x, params}, {shape}, {input.dtype()},
                                         {((output_size() + 127) / 128) * 128, (m + tile_rows - 1) / tile_rows, 1},
                                         {128, 1, 1}, {{"F", format_}, {"T", input.dtype()}, {"BM", tile_rows}},
                                         std::nullopt, false, {})
            .front();
    }
    return prefill_kernel()({tyloi::metal::as_array(bytes_), x, params}, {shape}, {input.dtype()},
                            {((output_size() + 31) / 32) * 128, (m + 15) / 16, 1}, {128, 1, 1},
                            {{"F", format_}, {"T", input.dtype()}, {"W", float16}}, std::nullopt, false, {})
        .front();
}

array MlxGgufWeight::matmul_q8_bf16(const array& input) const {
    check_input(input, input_size());
    if (format_ != 8 || input.dtype() != bfloat16 || shape_.size() != 2 || planes_ || rotation_ || native_)
        throw std::invalid_argument("BF16 packed projection requires row-major Q8_0 weights");
    const int rows = checked_int(input.size() / input_size());
    auto shape = input.shape();
    shape.back() = output_size();
    if (!rows)
        return zeros(shape, bfloat16);
    auto x = contiguous(input);
    auto params = parameters(input_size(), output_size(), rows, row_bytes_, 1);
    if (rows >= 16 && use_nax()) {
        const int tile_rows = rows >= 32 ? 32 : 16;
        return q8_bf16_nax_kernel()({tyloi::metal::as_array(bytes_), x, params}, {shape}, {bfloat16},
                                    {((output_size() + 127) / 128) * 128, (rows + tile_rows - 1) / tile_rows, 1},
                                    {128, 1, 1}, {{"BM", tile_rows}}, std::nullopt, false, {})
            .front();
    }
    return prefill_kernel()({tyloi::metal::as_array(bytes_), x, params}, {shape}, {bfloat16},
                            {((output_size() + 31) / 32) * 128, (rows + 15) / 16, 1}, {128, 1, 1},
                            {{"F", format_}, {"T", bfloat16}, {"W", bfloat16}}, std::nullopt, false, {})
        .front();
}
array MlxGgufWeight::embedding(const array& ids, Dtype dtype) const {
    if (shape_.size() != 2 || (dtype != float16 && dtype != bfloat16 && dtype != float32))
        throw std::invalid_argument("GGUF embedding requires a matrix and floating output");
    auto shape = ids.shape();
    shape.push_back(input_size());
    if (!ids.size())
        return zeros(shape, dtype);
    if (rotation_) {
        auto plain = *this;
        plain.rotation_.reset();
        return unrotate_rows(plain.embedding(ids, float32), dtype);
    }
    if (!bytes_.numel())
        throw std::logic_error("GGUF projection has no row-major weights");
    if (planes_)
        return MlxGgufStagedPrefill::embedding(*this, ids, dtype);
    return embedding_kernel()({tyloi::metal::as_array(bytes_), contiguous(astype(ids, int32)),
                               parameters(input_size(), output_size(), checked_int(ids.size()), row_bytes_, 1)},
                              {shape}, {dtype}, {((input_size() / 4 + 127) / 128) * 128, checked_int(ids.size()), 1},
                              {128, 1, 1}, {{"F", format_}, {"T", dtype}}, std::nullopt, false, {})
        .front();
}
array MlxGgufWeight::swiglu(const MlxGgufWeight& up, const array& input) const {
    check_input(input, input_size());
    if (shape_.size() != 2 || up.shape_ != shape_ || indirect_ || up.indirect_)
        throw std::invalid_argument("GGUF dense Gate/Up requires matching matrices");
    const auto rows = checked_int(input.size() / input_size());
    auto shape = input.shape();
    shape.back() = output_size();
    if (!rows)
        return zeros(shape, input.dtype());
    if (rotation_ || up.rotation_) {
        if (!same_rotation(up))
            return moe_swiglu_pair(matmul(input), up.matmul(input));
        auto gate_plain = *this, up_plain = up;
        gate_plain.rotation_.reset();
        up_plain.rotation_.reset();
        return gate_plain.swiglu(up_plain, rotate_input(input));
    }
    if (native_ && up.native_)
        return mlx_native_gguf_swiglu(*native_, *up.native_, input);
    if (planes_ && up.planes_ && rows <= 6) {
        const std::array weights{*this, up};
        auto values = MlxGgufStagedPrefill::project_many(weights, input);
        return moe_swiglu_pair(values[0], values[1]);
    }
    if (planes_ || up.planes_)
        return moe_swiglu_pair(matmul(input), up.matmul(input));
    if (rows > 6 || !bytes_.numel() || !up.bytes_.numel())
        return moe_swiglu_pair(matmul(input), up.matmul(input));
    const auto [lanes, values] = swiglu_geometry(format_, up.format_, input_size(), output_size());
    return array(shape, input.dtype(),
                 std::make_shared<GgufSwiGLU>(
                     default_stream(mlx::core::Device::gpu),
                     std::array<std::uint32_t, 10>{uint32_t(input_size()), uint32_t(output_size()), uint32_t(rows),
                                                   uint32_t(row_bytes_), 1, 1, 1, uint32_t(up.row_bytes_), 0, 0},
                     format_, up.format_, input.dtype(), lanes, values, false, false, tyloi::metal::as_array(bytes_),
                     tyloi::metal::as_array(up.bytes_), false),
                 std::vector<array>{tyloi::metal::as_array(bytes_), tyloi::metal::as_array(up.bytes_),
                                    contiguous(input), tyloi::metal::as_array(bytes_), contiguous(input)});
}
array MlxGgufWeight::dequantize(Dtype dtype) const {
    if (indirect_)
        throw std::invalid_argument("GGUF streamed expert tables cannot be expanded as one dense tensor");
    if (dtype != float16 && dtype != bfloat16 && dtype != float32)
        throw std::invalid_argument("GGUF dequantization requires floating output");
    if (rotation_) {
        auto plain = *this;
        plain.rotation_.reset();
        return unrotate_rows(plain.dequantize(float32), dtype);
    }
    if (!bytes_.numel())
        throw std::logic_error("GGUF projection has no row-major weights");
    if (planes_)
        return MlxGgufStagedPrefill::dequantize(*this, dtype);
    const auto rows = checked_int(std::size_t(output_size()) * expert_count());
    const auto blocks = std::size_t(rows) * input_size() / 32;
    return dequantize_kernel()({tyloi::metal::as_array(bytes_), parameters(input_size(), rows, 1, row_bytes_, 1)},
                               {shape_}, {dtype}, {checked_int((blocks + 127) / 128 * 128), 1, 1}, {128, 1, 1},
                               {{"F", format_}, {"T", dtype}}, std::nullopt, false, {})
        .front();
}
array MlxGgufWeight::grouped_row_matmul(const array& input, int groups) const {
    check_input(input, input_size());
    if (shape_.size() != 2 || indirect_ || groups < 1 || output_size() % groups || input.ndim() < 2 ||
        input.shape(-2) != groups)
        throw std::invalid_argument("GGUF grouped-row projection geometry differs");
    const int rows = checked_int(input.size() / input_size() / groups);
    auto shape = input.shape();
    shape.back() = output_size() / groups;
    if (!rows)
        return zeros(shape, input.dtype());
    if (rotation_) {
        auto plain = *this;
        plain.rotation_.reset();
        return plain.grouped_row_matmul(rotate_input(input), groups);
    }
    if (!bytes_.numel())
        throw std::logic_error("GGUF projection has no row-major weights");
    if (planes_ && (rows <= 8 || (output_size() / groups) % 64))
        return MlxGgufStagedPrefill::project(*this, input, groups);
    if (rows <= 8 && !planes_) {
        return array(shape, input.dtype(),
                     std::make_shared<GgufProjection>(
                         default_stream(mlx::core::Device::gpu),
                         std::array<std::uint32_t, 7>{uint32_t(input_size()), uint32_t(output_size() / groups),
                                                      uint32_t(rows), uint32_t(row_bytes_), uint32_t(groups), 1, 0},
                         format_, input.dtype(), projection_values(format_, rows),
                         projection_lanes(format_, input_size(), output_size() / groups, rows), false, false,
                         tyloi::metal::as_array(bytes_), true),
                     std::vector<array>{tyloi::metal::as_array(bytes_), contiguous(input)});
    }
    auto grouped = *this;
    grouped.shape_ = Shape{groups, output_size() / groups, input_size()};
    const auto ids = broadcast_to(arange(groups, int32), {rows, groups});
    auto output = grouped.routed_matmul(reshape(input, {rows, groups, input_size()}), ids, false);
    return reshape(output, shape);
}
array MlxGgufWeight::routed_matmul(const array& input, const array& expert_ids, bool shared_input,
                                   const MlxGgufRoutePlan* plan) const {
    check_input(input, input_size());
    if (shape_.size() != 3 || expert_ids.ndim() != 2 || (expert_ids.dtype() != int32 && expert_ids.dtype() != uint32))
        throw std::invalid_argument("GGUF routed projection requires [E,N,K] weights and integer [M,R] routes");
    const auto tokens = expert_ids.shape(0), routes = expert_ids.shape(1);
    if (input.size() / input_size() != std::size_t(tokens) * (shared_input ? 1 : routes))
        throw std::invalid_argument("GGUF routed projection input/route mismatch");
    Shape shape{tokens, routes, output_size()};
    if (!expert_ids.size())
        return zeros(shape, input.dtype());
    if (rotation_) {
        auto plain = *this;
        plain.rotation_.reset();
        return plain.routed_matmul(rotate_input(input), expert_ids, shared_input, plan);
    }
    if (mixed_layout_)
        return mixed_matmul(input, expert_ids, shared_input, plan);
    if (planes_) {
        const MlxGgufPrefillPlan grouped(input, expert_ids, expert_count(),
                                         expert_ids.size() <= std::size_t(expert_count())
                                             ? 8
                                             : gguf_prefill_tile_rows(*this, *this, *this, expert_ids),
                                         shared_input);
        return grouped.project(*this);
    }
    if (tokens > 8 && use_nax() && MlxGgufStagedPrefill::supports_grouped(*this)) {
        const MlxGgufPrefillPlan grouped(input, expert_ids, expert_count(),
                                         expert_ids.size() <= std::size_t(expert_count()) ? 8 : 32, shared_input);
        return grouped.project(*this);
    }
    if (tokens > 6) {
        std::optional<MlxGgufRoutePlan> owned;
        if (!plan) {
            owned = gguf_route_plan(expert_ids, expert_count());
            plan = &*owned;
        }
        const bool sparse = gguf_short_sparse_routes(expert_ids, expert_count());
        if (use_nax())
            return nax_prefill_kernel(true)({tyloi::metal::as_array(bytes_), contiguous(input), plan->order,
                                             plan->bounds, plan->tile_offsets,
                                             parameters(input_size(), output_size(), tokens, row_bytes_, expert_count(),
                                                        routes, shared_input)},
                                            {shape}, {input.dtype()},
                                            {((output_size() + 127) / 128) * 128, plan->tiles, 1}, {128, 1, 1},
                                            {{"F", format_},
                                             {"T", input.dtype()},
                                             {"INDIRECT", indirect_},
                                             {"BM", plan->tile_rows},
                                             {"SPARSE", sparse}},
                                            0.f, false, {})
                .front();
        return routed_prefill_kernel()(
                   {tyloi::metal::as_array(bytes_), contiguous(input), plan->order, plan->bounds, plan->tile_offsets,
                    parameters(input_size(), output_size(), tokens, row_bytes_, expert_count(), routes, shared_input)},
                   {shape}, {input.dtype()}, {((output_size() + 31) / 32) * 128, plan->tiles, 1}, {128, 1, 1},
                   {{"F", format_}, {"T", input.dtype()}, {"INDIRECT", indirect_}}, 0.f, false, {})
            .front();
    }
    return array(
        shape, input.dtype(),
        std::make_shared<GgufProjection>(
            default_stream(mlx::core::Device::gpu),
            std::array<std::uint32_t, 7>{uint32_t(input_size()), uint32_t(output_size()), uint32_t(tokens),
                                         uint32_t(row_bytes_), uint32_t(expert_count()), uint32_t(routes),
                                         uint32_t(shared_input)},
            format_, input.dtype(), projection_values(format_), projection_lanes(format_, input_size(), output_size()),
            true, indirect_, tyloi::metal::as_array(bytes_)),
        std::vector<array>{tyloi::metal::as_array(bytes_), contiguous(input), contiguous(astype(expert_ids, int32))});
}
array MlxGgufWeight::routed_swiglu(const MlxGgufWeight& up, const array& input, const array& expert_ids,
                                   const MlxGgufRoutePlan* plan, float limit) const {
    check_input(input, input_size());
    if (shape_.size() != 3 || up.shape_ != shape_ || expert_ids.ndim() != 2 ||
        (expert_ids.dtype() != int32 && expert_ids.dtype() != uint32) ||
        input.size() / input_size() != std::size_t(expert_ids.shape(0)))
        throw std::invalid_argument("GGUF Gate/Up inputs and routes disagree");
    if (!std::isfinite(limit) || limit < 0.f)
        throw std::invalid_argument("invalid GGUF SwiGLU limit");
    const auto activate = [&](const array& g, const array& u) {
        return limit > 0.f ? moe_limited_swiglu_pair(g, u, limit) : moe_swiglu_pair(g, u);
    };
    const auto tokens = expert_ids.shape(0), routes = expert_ids.shape(1);
    const Shape shape{tokens, routes, output_size()};
    if (!expert_ids.size())
        return zeros(shape, input.dtype());
    if (use_nax() && (!same_rotation(up) || bool(planes_) != bool(up.planes_) || limit > 0.f) &&
        (planes_ || up.planes_ || tokens > 8) && MlxGgufStagedPrefill::supports_grouped(*this) &&
        MlxGgufStagedPrefill::supports_grouped(up)) {
        const MlxGgufPrefillPlan grouped(input, expert_ids, expert_count(),
                                         expert_ids.size() <= std::size_t(expert_count())
                                             ? 8
                                             : gguf_prefill_tile_rows(*this, up, *this, expert_ids));
        return grouped.restore(grouped.gate_up(*this, up, nullptr, nullptr, limit));
    }
    if (rotation_ || up.rotation_) {
        if (!same_rotation(up) && tokens <= 6 && !planes_ && !up.planes_ && !mixed_layout_ && !up.mixed_layout_)
            return routed_swiglu_inputs(up, rotation_ ? rotate_input(input) : input,
                                        up.rotation_ ? up.rotate_input(input) : input, expert_ids, limit, true);
        if (!same_rotation(up))
            return activate(routed_matmul(input, expert_ids, true, plan),
                            up.routed_matmul(input, expert_ids, true, plan));
        auto gate_plain = *this, up_plain = up;
        gate_plain.rotation_.reset();
        up_plain.rotation_.reset();
        return gate_plain.routed_swiglu(up_plain, rotate_input(input), expert_ids, plan, limit);
    }
    if ((mixed_layout_ && up.mixed_layout_) ||
        ((mixed_layout_ || up.mixed_layout_) && (tokens == 1 || (tokens <= 4 && use_nax()))))
        return mixed_swiglu(up, input, expert_ids, limit, plan);
    if (mixed_layout_ || up.mixed_layout_)
        return activate(routed_matmul(input, expert_ids, true, plan), up.routed_matmul(input, expert_ids, true, plan));
    if (planes_ && up.planes_) {
        const MlxGgufPrefillPlan grouped(input, expert_ids, expert_count(),
                                         expert_ids.size() <= std::size_t(expert_count())
                                             ? 8
                                             : gguf_prefill_tile_rows(*this, up, *this, expert_ids));
        return grouped.restore(grouped.gate_up(*this, up, nullptr, nullptr, limit));
    }
    if (planes_ || up.planes_)
        return activate(routed_matmul(input, expert_ids, true, plan), up.routed_matmul(input, expert_ids, true, plan));
    if (tokens > 8 && use_nax() && MlxGgufStagedPrefill::supports_grouped(*this) &&
        MlxGgufStagedPrefill::supports_grouped(up)) {
        const MlxGgufPrefillPlan grouped(input, expert_ids, expert_count(),
                                         expert_ids.size() <= std::size_t(expert_count()) ? 8 : 32);
        return grouped.restore(grouped.gate_up(*this, up, nullptr, nullptr, limit));
    }
    if (tokens > 6) {
        std::optional<MlxGgufRoutePlan> owned;
        if (!plan) {
            owned = gguf_route_plan(expert_ids, expert_count());
            plan = &*owned;
        }
        return activate(routed_matmul(input, expert_ids, true, plan), up.routed_matmul(input, expert_ids, true, plan));
    }
    return routed_swiglu_inputs(up, input, input, expert_ids, limit, false);
}

array MlxGgufWeight::routed_swiglu_inputs(const MlxGgufWeight& up, const array& input, const array& up_input,
                                          const array& expert_ids, float limit, bool separate_input) const {
    const auto tokens = expert_ids.shape(0), routes = expert_ids.shape(1);
    const bool reverse = gguf_gate_up_reversed(format_, up.format_);
    const auto& first = reverse ? up : *this;
    const auto& second = reverse ? *this : up;
    const auto [lanes, values] = swiglu_geometry(first.format_, second.format_, input_size(), output_size());
    return array(Shape{tokens, routes, output_size()}, input.dtype(),
                 std::make_shared<GgufSwiGLU>(
                     default_stream(mlx::core::Device::gpu),
                     std::array<std::uint32_t, 10>{
                         uint32_t(input_size()), uint32_t(output_size()), uint32_t(tokens), uint32_t(first.row_bytes_),
                         uint32_t(expert_count()), uint32_t(routes), 1, uint32_t(second.row_bytes_),
                         limit > 0.f ? std::bit_cast<uint32_t>(limit) : 0u, uint32_t(reverse)},
                     first.format_, second.format_, input.dtype(), lanes, values, first.indirect_, second.indirect_,
                     tyloi::metal::as_array(first.bytes_), tyloi::metal::as_array(second.bytes_), true, separate_input),
                 std::vector<array>{tyloi::metal::as_array(first.bytes_), tyloi::metal::as_array(second.bytes_),
                                    contiguous(reverse ? up_input : input), contiguous(astype(expert_ids, int32)),
                                    contiguous(reverse ? input : up_input)});
}
} // namespace tyloi::metal
