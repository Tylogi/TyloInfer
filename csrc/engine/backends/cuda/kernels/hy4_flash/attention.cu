#include "attention.h"
#include "engine/backends/cuda/kernels/attention/selected.h"
#include "engine/backends/cuda/kernels/attention/window.cuh"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <algorithm>
#include <climits>

namespace tyloi::cuda::hy4_flash {
namespace {

__global__ void expand_indices(const int32_t* groups, const int64_t* positions, int32_t* output, int batch, int tokens,
                               int selected, int group_size, int window, int ring_capacity, int live_width,
                               int padded_width, bool packed_positions, bool keep_tail) {
    const auto end = int64_t(batch) * tokens * padded_width;
    for (auto at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; at < end; at += int64_t(gridDim.x) * blockDim.x) {
        const auto row = at / padded_width;
        const int column = int(at % padded_width);
        const auto position = positions[packed_positions ? row : row % tokens];
        int64_t key = -1;
        if (position >= 0 && column < live_width) {
            if (!groups) {
                key = attention::window_begin(position, window) + column;
            } else if (column < selected * group_size) {
                const auto group = groups[row * selected + column / group_size];
                const auto last = (int64_t(group) + 1) * group_size - 1;
                if (group >= 0 && last <= position && (!keep_tail || group < position / group_size))
                    key = int64_t(group) * group_size + column % group_size;
            } else {
                key = position - position % group_size + (column - selected * group_size);
            }
        }
        output[at] =
            key >= 0 && key <= position && key <= INT_MAX ? int(ring_capacity ? key % ring_capacity : key) : -1;
    }
}

} // namespace

tensor::DenseTensor latent_indices(const tensor::DenseTensor& query, const tensor::DenseTensor& groups,
                                   const tensor::DenseTensor& positions, std::int64_t group_size, std::int64_t window,
                                   std::int64_t ring_capacity, bool keep_tail) {
    const auto batch = query.size(0), tokens = query.size(2);
    const auto selected = groups.defined() ? groups.size(2) : 0;
    const auto live = selected ? (selected + int(keep_tail)) * group_size : window;
    if (!positions.is_contiguous() || positions.scalar_type() != tensor::kInt64 ||
        !((positions.dim() == 1 && positions.size(0) == tokens) ||
          (positions.dim() == 2 && positions.size(0) == batch && positions.size(1) == tokens)) ||
        (selected &&
         (ring_capacity || groups.dim() != 3 || groups.size(0) != batch || groups.size(1) != tokens ||
          groups.scalar_type() != tensor::kInt32 || !groups.is_contiguous() || groups.device() != query.device())) ||
        ring_capacity < 0 || ring_capacity > INT_MAX || live <= 0 || live > INT_MAX - 255 || window > INT_MAX ||
        group_size <= 0 || positions.device() != query.device())
        throw std::invalid_argument("invalid Hy4 latent attention geometry");
    const MfqCudaGuard guard(query.device());
    const auto choices = empty({batch, tokens, live}, query.options().dtype(tensor::kInt32));
    constexpr int threads = 256;
    const auto grid = unsigned(std::min((choices.numel() - 1) / threads + 1, std::int64_t{65535}));
    const auto stream = mfq_current_cuda_stream();
    expand_indices<<<grid, threads, 0, stream>>>(
        selected ? groups.data_ptr<int32_t>() : nullptr, positions.data_ptr<int64_t>(), choices.data_ptr<int32_t>(),
        int(batch), int(tokens), int(selected), int(group_size), int(window), int(ring_capacity), int(live), int(live),
        positions.dim() == 2, keep_tail);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return choices;
}

tensor::DenseTensor latent_attention(const tensor::DenseTensor& query, const tensor::DenseTensor& cache,
                                     const tensor::DenseTensor& groups, const tensor::DenseTensor& positions,
                                     const tensor::DenseTensor& sinks, std::int64_t group_size, std::int64_t window,
                                     bool ring, bool keep_tail, std::int64_t value_width, double scale,
                                     tensor::DenseTensor* selections) {
    if (!groups.defined()) {
        if (selections)
            *selections =
                latent_indices(query, groups, positions, group_size, window, ring ? cache.size(1) : 0, keep_tail);
        return attention::latent_cache_attention(query, cache, sinks, value_width, scale, {}, positions, window, ring);
    }
    const auto choices =
        latent_indices(query, groups, positions, group_size, window, ring ? cache.size(1) : 0, keep_tail);
    if (selections)
        *selections = choices;
    return selected_attention(query, cache, choices, sinks, value_width, scale);
}

tensor::DenseTensor selected_attention(const tensor::DenseTensor& query, const tensor::DenseTensor& cache,
                                       const tensor::DenseTensor& choices, const tensor::DenseTensor& sinks,
                                       std::int64_t value_width, double scale) {
    return attention::latent_cache_attention(query, cache, sinks, value_width, scale, choices);
}

} // namespace tyloi::cuda::hy4_flash
