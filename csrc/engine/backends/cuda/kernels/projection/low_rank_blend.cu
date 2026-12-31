#include "../reduce.cuh"
#include "low_rank_blend.h"
#include "engine/backends/cuda/native/tensor/backend.h"

namespace tyloi::cuda::projection {

struct BlendRows {
    const float* data;
    int64_t batch_stride, token_stride;
    __device__ const float* operator()(int batch, int token) const {
        return data + batch * batch_stride + token * token_stride;
    }
};

struct BlendBranch {
    BlendRows current, message;
    const float *down, *gain, *forget;
};

struct BlendBranches {
    BlendBranch data[4];
};

// Fuse the independent RMS normalization of both inputs with the down
// projection. Each block shares the normalized input across its rank rows.
template <bool Vector>
__global__ void normalized_down(BlendBranches branches, float* low, int tokens, int width, int rank, float epsilon) {
    constexpr int threads = 128, rank_tile = threads / 32;
    extern __shared__ __align__(16) float joined[];
    const int branch = blockIdx.z, row = blockIdx.y, first = blockIdx.x * rank_tile;
    const auto& weights = branches.data[branch];
    const int tid = threadIdx.x;
    const auto* a = weights.current(row / tokens, row % tokens);
    const auto* b = weights.message(row / tokens, row % tokens);
    float a_square = 0.f, b_square = 0.f;
    for (int i = tid; i < width; i += threads) {
        a_square = fmaf(a[i], a[i], a_square);
        b_square = fmaf(b[i], b[i], b_square);
    }
    const int lane = tid % 32, local_rank = tid / 32;
    __shared__ float left_sums[rank_tile], right_sums[rank_tile];
    a_square = warp_sum(a_square);
    b_square = warp_sum(b_square);
    if (!lane) {
        left_sums[local_rank] = a_square;
        right_sums[local_rank] = b_square;
    }
    __syncthreads();
    float total_left = 0.f, total_right = 0.f;
#pragma unroll
    for (int i = 0; i < rank_tile; ++i) {
        total_left += left_sums[i];
        total_right += right_sums[i];
    }
    const float a_norm = rsqrtf(total_left / float(width) + epsilon);
    const float b_norm = rsqrtf(total_right / float(width) + epsilon);
    for (int i = tid; i < width; i += threads) {
        joined[i] = a[i] * a_norm;
        joined[width + i] = b[i] * b_norm;
    }
    __syncthreads();
    const int r = first + local_rank;
    if (r >= rank)
        return;
    const auto* down = weights.down + int64_t(r) * 2 * width;
    float dot = 0.f;
    if constexpr (Vector) {
        const auto* x = reinterpret_cast<const float4*>(joined);
        const auto* w = reinterpret_cast<const float4*>(down);
        float y = 0.f, z = 0.f, last = 0.f;
        for (int i = lane; i < width / 2; i += 32) {
            const auto a = x[i], b = w[i];
            dot = fmaf(a.x, b.x, dot);
            y = fmaf(a.y, b.y, y);
            z = fmaf(a.z, b.z, z);
            last = fmaf(a.w, b.w, last);
        }
        dot = (dot + y) + (z + last);
    } else {
        for (int i = lane; i < width * 2; i += 32)
            dot = fmaf(joined[i], down[i], dot);
    }
    dot = warp_sum(dot);
    if (!lane)
        low[(int64_t(branch) * gridDim.y + row) * rank + r] = dot;
}

// Both up projections consume the same rank vector. Apply their gates
// before writing the blended output to global memory.
template <bool Vector>
__global__ void blend_up(BlendBranches branches, const float* low, float* output, int tokens, int width, int rank) {
    constexpr int group = 8;
    constexpr unsigned mask = 0xffffffffu;
    const int branch = blockIdx.z, row = blockIdx.y;
    const int lane = threadIdx.x % group;
    const int col = blockIdx.x * (blockDim.x / group) + threadIdx.x / group;
    const auto& weights = branches.data[branch];
    const auto index = int64_t(branch) * gridDim.y + row;
    const auto* src = low + index * rank;
    float gain = 0.f, forget = 0.f;
    if (col < width) {
        const auto* g = weights.gain + int64_t(col) * rank;
        const auto* f = weights.forget + int64_t(col) * rank;
        if constexpr (Vector) {
            const auto* x = reinterpret_cast<const float4*>(src);
            const auto* gain_weights = reinterpret_cast<const float4*>(g);
            const auto* forget_weights = reinterpret_cast<const float4*>(f);
            for (int i = lane; i < rank / 4; i += group) {
                const auto v = x[i], a = gain_weights[i], b = forget_weights[i];
                gain = fmaf(v.x, a.x, fmaf(v.y, a.y, fmaf(v.z, a.z, fmaf(v.w, a.w, gain))));
                forget = fmaf(v.x, b.x, fmaf(v.y, b.y, fmaf(v.z, b.z, fmaf(v.w, b.w, forget))));
            }
        } else {
            for (int i = lane; i < rank; i += group) {
                gain = fmaf(src[i], g[i], gain);
                forget = fmaf(src[i], f[i], forget);
            }
        }
    }
    for (int shift = group / 2; shift; shift /= 2) {
        gain += __shfl_xor_sync(mask, gain, shift, group);
        forget += __shfl_xor_sync(mask, forget, shift, group);
    }
    if (lane || col >= width)
        return;
    const auto* a = weights.current(row / tokens, row % tokens);
    const auto* b = weights.message(row / tokens, row % tokens);
    output[index * width + col] = a[col] * (1.f - tanhf(forget)) + b[col] * tanhf(gain);
}

tensor::DenseTensor grouped_low_rank_blend(std::span<const LowRankBlend> branches, float epsilon) {
    if (branches.empty() || branches.size() > std::size(BlendBranches{}.data))
        return {};
    const auto& first = branches.front();
    const auto& input = first.current;
    if (input.dim() != 3 || !input.is_cuda() || !first.down.defined() || first.down.dim() != 2)
        return {};
    const auto batch = input.size(0), tokens = input.size(1), width = input.size(2);
    const auto rank = first.down.size(0);
    if (batch <= 0 || tokens <= 0 || batch * tokens > 16 || width <= 0 || width > 6144 || rank <= 0 || rank > 256)
        return {};
    const auto valid_input = [&](const tensor::DenseTensor& value) {
        return value.sizes() == input.sizes() && value.scalar_type() == tensor::kFloat32 &&
               value.device() == input.device() && value.stride(2) == 1;
    };
    const auto matrix = [&](const tensor::Tensor& value, int64_t rows, int64_t cols) -> const float* {
        const auto* dense = value.representation<tensor::DenseTensor>();
        if (!dense || dense->device() != input.device() || !dense->is_contiguous() ||
            dense->scalar_type() != tensor::kFloat32 || dense->dim() != 2 || dense->size(0) != rows ||
            dense->size(1) != cols)
            return nullptr;
        return dense->data_ptr<float>();
    };
    const auto view = [](const tensor::DenseTensor& value) {
        return BlendRows{value.data_ptr<float>(), value.stride(0), value.stride(1)};
    };
    BlendBranches descriptors{};
    bool vector = width % 4 == 0 && rank % 4 == 0;
    for (std::size_t i = 0; i < branches.size(); ++i) {
        const auto& item = branches[i];
        if (!valid_input(item.current) || !valid_input(item.message))
            return {};
        const auto* down = matrix(item.down, rank, 2 * width);
        const auto* gain = matrix(item.gain, width, rank);
        const auto* forget = matrix(item.forget, width, rank);
        if (!down || !gain || !forget)
            return {};
        descriptors.data[i] = {view(item.current), view(item.message), down, gain, forget};
        vector = vector && ((reinterpret_cast<std::uintptr_t>(down) | reinterpret_cast<std::uintptr_t>(gain) |
                             reinterpret_cast<std::uintptr_t>(forget)) %
                            alignof(float4)) == 0;
    }
    const MfqCudaGuard guard(input.device());
    auto low = empty({int64_t(branches.size()), batch * tokens, rank}, input.options());
    auto out = empty({int64_t(branches.size()), batch, tokens, width}, input.options());
    const auto rows = unsigned(batch * tokens), count = unsigned(branches.size());
    const auto stream = mfq_current_cuda_stream();
    const auto launch = [&]<bool Vector>() {
        normalized_down<Vector>
            <<<dim3(unsigned((rank + 3) / 4), rows, count), 128, 2 * width * sizeof(float), stream>>>(
                descriptors, low.data_ptr<float>(), int(tokens), int(width), int(rank), epsilon);
        blend_up<Vector><<<dim3(unsigned((width + 31) / 32), rows, count), 256, 0, stream>>>(
            descriptors, low.data_ptr<float>(), out.data_ptr<float>(), int(tokens), int(width), int(rank));
    };
    if (vector)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

} // namespace tyloi::cuda::projection
