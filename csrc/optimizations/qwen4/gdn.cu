#include "dependent.cuh"
// Exact singleton specialization. Core retains state ownership and checkpoints.
#include "plugins/cuda/qwen4/gdn.h"
#include "engine/backends/cuda/kernels/recurrent/gdn/decode_columns.cuh"
#include "engine/backends/cuda/kernels/recurrent/gdn/input.cuh"
#include "engine/backends/cuda/kernels/reduce.cuh"
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#include "engine/tensor/encoding/ggml/src/ggml-common.h"
#include "engine/backends/cuda/kernels/projection/gguf/quantize.cuh"
#include <cuda/atomic>
namespace tyloi::optimizations::qwen4 {
namespace {
template <int tiles, class Gate, class Output, int FixedWidth = 0, int FixedTaps = 0, bool InplaceConv = false,
          int BroadcastNorm = 0, bool Snapshot = false>
__global__ void
gdn_static_kernel(const void* qkv, const Gate* output_gate, const Gate* alpha, const Gate* beta,
                  const float* convolution_state, const float* recurrent_state, const float* convolution_weight,
                  const float* dt_bias, const float* a_log, const float* norm_weight, Output* output,
                  block_q8_1* quantized_output, float* convolution_out, float* recurrent_out, int key_heads,
                  int value_heads, int width, int taps, int layout, float convolution_eps, double norm_eps,
                  bool silu_gate, bool transposed_state, int64_t as0, int64_t as2, int64_t bs0, int64_t bs2,
                  float* workspace, const int64_t* state_addresses, int64_t qkv_stride, int64_t gate_stride,
                  bool warp_reductions, float* checkpoint_convolution, float* checkpoint_recurrent, bool qkv_float,
                  bool tiled_heads, GdnHeadDivisors divisors, bool position_major) {
    static_assert(FixedWidth == 128 && FixedTaps == 4, "singleton convolution geometry");
    static_assert(tiles > 1 && tiles < 256, "publication counts occupy one byte per value head");
    cuda::dependent_wait();
    cuda::dependent_release();
    key_heads = 16;
    value_heads = 32;
    layout = 0;
    transposed_state = true;
    warp_reductions = true;
    state_addresses = nullptr;
    qkv_float = true;
    silu_gate = false;
    position_major = false;
    as2 = 1;
    bs2 = 1;
    divisors = {134217728u, 268435456u, 2147483648u, 2u};
    if constexpr (FixedWidth > 0)
        width = FixedWidth;
    if constexpr (FixedTaps > 0)
        taps = FixedTaps;
    const int bh = blockIdx.x / tiles, tile = blockIdx.x % tiles;
    const int batch = int(gdn_head_quotient(bh, value_heads, divisors.value_heads));
    const int head = bh - batch * value_heads;
    const int state_batch = state_addresses ? 0 : batch;
    if (state_addresses) {
        convolution_state = reinterpret_cast<const float*>(state_addresses[3 * batch]);
        recurrent_state = reinterpret_cast<const float*>(state_addresses[3 * batch + 1]);
        recurrent_out = reinterpret_cast<float*>(state_addresses[3 * batch + 1]);
        workspace = reinterpret_cast<float*>(state_addresses[3 * batch + 2]);
    }
    const int workspace_head = state_addresses ? head : bh;
    const int head_group = int(gdn_head_quotient(head, key_heads, divisors.key_heads));
    const int key_head = tiled_heads ? head - head_group * key_heads
                                     : int(gdn_head_quotient(head, divisors.group_size, divisors.groups)),
              tid = threadIdx.x;
    const bool first_value_head = tiled_heads ? head < key_heads : head == key_head * int(divisors.group_size);
    const int qk_width = 2 * key_heads * width, channels = qk_width + value_heads * width;
    __shared__ float query[128], key[128], value[128], attended[128];
    __shared__ float qsum[256], ksum[256], norm_sum[128], decay_value, beta_value;
    __shared__ bool final_tile, final_key_group;
    __shared__ float query_inverse, key_inverse;
    const auto conv_offset = InplaceConv && state_addresses ? size_t(batch) * (taps - 1) * channels : 0;
    if constexpr (InplaceConv)
        if (state_addresses)
            convolution_out = const_cast<float*>(convolution_state);
    const auto store_conv = [&](size_t index, float value) {
        convolution_out[index - conv_offset] = value;
        if constexpr (Snapshot)
            checkpoint_convolution[index] = value;
    };
    // Fetch each contiguous four-tap filter once, retaining the original
    // per-channel FMA order and supporting float-aligned raw API pointers.
    const auto load_conv4 = [](const float* p) {
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0)
            return *reinterpret_cast<const float4*>(p);
        // Explicit scalar loads keep NVCC from folding the fallback back
        // into a vector access requiring 16-byte alignment.
        float4 v;
        asm volatile("ld.global.f32 %0,[%4]; ld.global.f32 %1,[%4+4]; "
                     "ld.global.f32 %2,[%4+8]; ld.global.f32 %3,[%4+12];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(p)
                     : "memory");
        return v;
    };
    float q = 0, k = 0, v = 0;
    if (tid < width) {
        const int qc = key_head * width + tid, kc = key_heads * width + qc, vc = qk_width + head * width + tid;
        const size_t state_base = size_t(batch) * (taps - 1) * channels;
        const size_t input_base = size_t(state_batch) * (taps - 1) * channels;
        const auto wq = load_conv4(convolution_weight + qc * 4);
        const auto wk = load_conv4(convolution_weight + kc * 4);
        const auto wv = load_conv4(convolution_weight + vc * 4);
        q += convolution_state[input_base + qc] * wq.x;
        k += convolution_state[input_base + kc] * wk.x;
        v += convolution_state[input_base + vc] * wv.x;
        q += convolution_state[input_base + channels + qc] * wq.y;
        k += convolution_state[input_base + channels + kc] * wk.y;
        v += convolution_state[input_base + channels + vc] * wv.y;
        q += convolution_state[input_base + 2 * channels + qc] * wq.z;
        k += convolution_state[input_base + 2 * channels + kc] * wk.z;
        v += convolution_state[input_base + 2 * channels + vc] * wv.z;
        const float q_current = gdn_qkv_value(qkv, size_t(batch) * qkv_stride + qc, qkv_float);
        const float k_current = gdn_qkv_value(qkv, size_t(batch) * qkv_stride + kc, qkv_float);
        const float v_current = gdn_qkv_value(qkv, size_t(batch) * qkv_stride + vc, qkv_float);
        q += q_current * wq.w;
        k += k_current * wk.w;
        v += v_current * wv.w;
        q = q / (1.f + expf(-q));
        k = k / (1.f + expf(-k));
        v = v / (1.f + expf(-v));
        query[tid] = q;
        key[tid] = k;
        value[tid] = v;
        if constexpr (!InplaceConv) {
            for (int tap = 0; tap < taps - 2; ++tap) {
                if (tile == 0 && first_value_head) {
                    store_conv(state_base + size_t(tap) * channels + qc,
                               convolution_state[input_base + size_t(tap + 1) * channels + qc]);
                    store_conv(state_base + size_t(tap) * channels + kc,
                               convolution_state[input_base + size_t(tap + 1) * channels + kc]);
                }
                if (tile == 0)
                    store_conv(state_base + size_t(tap) * channels + vc,
                               convolution_state[input_base + size_t(tap + 1) * channels + vc]);
            }
            if (tile == 0 && first_value_head) {
                store_conv(state_base + size_t(taps - 2) * channels + qc, q_current);
                store_conv(state_base + size_t(taps - 2) * channels + kc, k_current);
            }
            if (tile == 0)
                store_conv(state_base + size_t(taps - 2) * channels + vc, v_current);
        }
    }
    if (tid < 256) {
        qsum[tid] = tid < width ? q * q : 0.f;
        ksum[tid] = tid < width ? k * k : 0.f;
    }
    if (tid == width) {
        const float a = static_cast<float>(alpha[int64_t(batch) * as0 + int64_t(head) * as2]) + dt_bias[head];
        const float sp = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        const float gate_log = sp * -expf(a_log[head]);
        decay_value = expf(gate_log);
        const float raw_beta = static_cast<float>(beta[int64_t(batch) * bs0 + int64_t(head) * bs2]);
        beta_value = 1.f / (1.f + expf(-raw_beta));
    }
    __syncthreads();
    const size_t state_head = (size_t(state_batch) * value_heads + head) * width * width;
    const tyloi::cuda::gdn_raw::DecodeColumns<FixedWidth, tiles> columns(recurrent_state + state_head, tile, width,
                                                                         transposed_state);
    // One warp reduces the common Q/K vectors; the existing CTA barrier
    // publishes both inverse norms before recurrent-column work begins.
    if (tid < 32) {
        const int lane = tid & 31;
        float qr = (qsum[lane] + qsum[lane + 128]) + (qsum[lane + 64] + qsum[lane + 192]);
        float kr = (ksum[lane] + ksum[lane + 128]) + (ksum[lane + 64] + ksum[lane + 192]);
        qr += (qsum[lane + 32] + qsum[lane + 160]) + (qsum[lane + 96] + qsum[lane + 224]);
        kr += (ksum[lane + 32] + ksum[lane + 160]) + (ksum[lane + 96] + ksum[lane + 224]);
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float qother = __shfl_down_sync(0xffffffffu, qr, d), kother = __shfl_down_sync(0xffffffffu, kr, d);
            if (lane < d) {
                qr += qother;
                kr += kother;
            }
        }
        if (lane == 0) {
            query_inverse = 1.f / fmaxf(sqrtf(qr), convolution_eps);
            key_inverse = 1.f / fmaxf(sqrtf(kr), convolution_eps);
        }
    }
    __syncthreads();
    columns.template update<Snapshot>(query, key, value, query_inverse, key_inverse, decay_value, beta_value,
                                      tiles == 1 ? attended : workspace + size_t(workspace_head) * (width + 1),
                                      recurrent_out + state_head,
                                      Snapshot ? checkpoint_recurrent + state_head : nullptr);
    if (tiles > 1) {
        // The CTA barrier orders every writer's workspace stores and every
        // convolution-history read before the leader's acq_rel RMW. Its
        // release publishes them transitively; the acquire/release RMW chain
        // makes all tiles visible to the final CTA. No additional per-thread
        // device fence is needed before this barrier and release operation.
        __syncthreads();
        if (tid == 0) {
            // The two value heads sharing Q/K publish to separate byte
            // counters in one word. The same RMW identifies both the last
            // tile of this head and the last reader of the shared history.
            const int first_head = tiled_heads ? key_head : key_head * 2;
            const int member = tiled_heads ? head_group : head - first_head;
            const int owner = InplaceConv ? first_head : workspace_head;
            auto* counter = reinterpret_cast<uint32_t*>(workspace + size_t(owner) * (width + 1) + width);
            ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device> progress(*counter);
            const uint32_t increment = InplaceConv ? 1u << (8 * member) : 1u;
            const auto previous = progress.fetch_add(increment, ::cuda::std::memory_order_acq_rel);
            final_tile = (InplaceConv ? ((previous >> (8 * member)) & 255u) : previous) == unsigned(tiles - 1);
            if constexpr (InplaceConv)
                final_key_group = previous + increment == unsigned(tiles) * (1u + 256u);
        }
        __syncthreads();
        if (!final_tile)
            return;
        if (tid < width)
            attended[tid] = workspace[size_t(workspace_head) * (width + 1) + tid];
    }
    if (tid < width)
        norm_sum[tid] = __fadd_rn(0.f, __fmul_rn(attended[tid], attended[tid]));
    __syncthreads();
    float replica_sum = 0;
    if (tid < 128) {
        const int lane = tid & 31;
        replica_sum = __fadd_rn(__fadd_rn(norm_sum[lane], norm_sum[lane + 64]),
                                __fadd_rn(norm_sum[lane + 32], norm_sum[lane + 96]));
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float other = __shfl_down_sync(0xffffffffu, replica_sum, d);
            if (lane < d)
                replica_sum = __fadd_rn(replica_sum, other);
        }
    }
    if constexpr (InplaceConv)
        if (tid >= width && tid < 2 * width) {
            // Threads unused by output normalization commit history in parallel.
            const int column = tid - width, vc = qk_width + head * width + column;
            const size_t base = size_t(batch) * (taps - 1) * channels;
            const size_t input_base = size_t(state_batch) * (taps - 1) * channels;
            for (int tap = 0; tap < taps - 2; ++tap)
                store_conv(base + size_t(tap) * channels + vc,
                           convolution_state[input_base + size_t(tap + 1) * channels + vc]);
            store_conv(base + size_t(taps - 2) * channels + vc,
                       gdn_qkv_value(qkv, size_t(batch) * qkv_stride + vc, qkv_float));
            if (final_key_group) {
                const int qc = key_head * width + column, kc = key_heads * width + qc;
                for (int tap = 0; tap < taps - 2; ++tap) {
                    store_conv(base + size_t(tap) * channels + qc,
                               convolution_state[input_base + size_t(tap + 1) * channels + qc]);
                    store_conv(base + size_t(tap) * channels + kc,
                               convolution_state[input_base + size_t(tap + 1) * channels + kc]);
                }
                store_conv(base + size_t(taps - 2) * channels + qc,
                           gdn_qkv_value(qkv, size_t(batch) * qkv_stride + qc, qkv_float));
                store_conv(base + size_t(taps - 2) * channels + kc,
                           gdn_qkv_value(qkv, size_t(batch) * qkv_stride + kc, qkv_float));
            }
        }
    if (tid < width) {
        float inverse;
        if constexpr (BroadcastNorm == 1)
            inverse = norm_sum[0];
        else if constexpr (BroadcastNorm >= 2) {
            inverse = 0.f;
            if ((tid & 31) == 0) {
                const float mean = __fdiv_rn(replica_sum, float(width));
                const float variance = float(double(mean) + norm_eps);
                inverse = __fdiv_rn(1.f, __fsqrt_rn(variance));
            }
            inverse = __shfl_sync(0xffffffffu, inverse, 0);
        } else {
            const float mean = __fdiv_rn(replica_sum, float(width));
            const float variance = float(double(mean) + norm_eps);
            inverse = __fdiv_rn(1.f, __fsqrt_rn(variance));
        }
        const size_t index = (size_t(batch) * value_heads + head) * width + tid;
        const float z = static_cast<float>(output_gate[size_t(batch) * gate_stride + size_t(head) * width + tid]);
        const float sigmoid = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-z)));
        const float gate = silu_gate ? __fmul_rn(z, sigmoid) : sigmoid;
        const float scaled = __fmul_rn(__fmul_rn(attended[tid], inverse), norm_weight[tid]);
        const auto rounded = static_cast<Output>(__fmul_rn(scaled, gate));
        if (quantized_output) {
            if (position_major)
                tyloi::cuda::gguf::store_q8_position_major(float(rounded), index, int64_t(value_heads) * width,
                                                           int(gridDim.x) / (value_heads * tiles), quantized_output);
            else
                tyloi::cuda::gguf::store_q8(float(rounded), index, quantized_output);
        } else
            output[index] = rounded;
    }
    if constexpr (InplaceConv) {
        // A subsequent replay starts only after this kernel completes. All
        // tiles have published their reads, so the shared counter is no longer in use.
        const int first_head = tiled_heads ? key_head : key_head * 2;
        if (final_key_group && tid == 0) {
            auto* counter = reinterpret_cast<uint32_t*>(workspace + size_t(first_head) * (width + 1) + width);
            ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device> progress(*counter);
            progress.store(0u, ::cuda::std::memory_order_release);
        }
    } else if (tiles > 1) {
        __syncthreads();
        if (tid == 0) {
            auto* counter = reinterpret_cast<uint32_t*>(workspace + size_t(workspace_head) * (width + 1) + width);
            ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device> progress(*counter);
            progress.store(0u, ::cuda::std::memory_order_release);
        }
    }
}

} // namespace
bool tq_gdn_decode_cuda(const TyloInferQwen4GdnDecodeV1& a, cudaStream_t stream) {
    const bool legacy = a.struct_size == offsetof(TyloInferQwen4GdnDecodeV1, quantized_output);
    if ((!legacy && a.struct_size != sizeof(a)) || !a.qkv || !a.gate || !a.alpha || !a.beta || !a.conv_state ||
        !a.state || !a.weight || !a.dt_bias || !a.a_log || !a.norm || (!a.output && (legacy || !a.quantized_output)) ||
        !a.workspace || a.conv_out != a.conv_state || a.state_out != a.state)
        return false;
    constexpr int tiles = 4;
    launch_dependent(gdn_static_kernel<tiles, float, float, 128, 4, true, 2, false>, 32 * tiles,
                     cuda::gdn_raw::decode_threads, 0, stream, a.qkv, a.gate, a.alpha, a.beta, a.conv_state, a.state,
                     a.weight, a.dt_bias, a.a_log, a.norm, a.output,
                     legacy ? nullptr : static_cast<block_q8_1*>(a.quantized_output), a.conv_out, a.state_out, 16, 32,
                     128, 4, 0, a.conv_eps, a.norm_eps, false, true, 32, 1, 32, 1, a.workspace, nullptr, 8192, 4096,
                     true, nullptr, nullptr, true, a.tiled_heads, gdn_head_divisors(32, 16), false);
    return true;
}
} // namespace tyloi::optimizations::qwen4
