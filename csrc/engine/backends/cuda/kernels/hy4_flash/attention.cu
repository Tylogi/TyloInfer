#include "attention.h"
#include "engine/backends/cuda/kernels/attention/selected_raw.h"
#include "engine/backends/cuda/kernels/attention/window.cuh"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <algorithm>
#include <climits>

namespace tyloi::cuda::hy4_flash {
namespace {

__global__ void expand_indices(const int32_t* groups, const int64_t* positions, int32_t* output,
    int batch, int tokens, int selected, int group_size, int window, int ring_capacity,
    int live_width, int padded_width, bool packed_positions, bool keep_tail) {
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
        output[at] = key >= 0 && key <= position && key <= INT_MAX ? int(ring_capacity ? key % ring_capacity : key) : -1;
    }
}

} // namespace

DenseTensor latent_indices(const DenseTensor& query, const DenseTensor& groups, const DenseTensor& positions,
        std::int64_t group_size, std::int64_t window, std::int64_t ring_capacity, bool keep_tail) {
    const auto batch = query.size(0), tokens = query.size(2);
    const auto selected = groups.defined() ? groups.size(2) : 0;
    const auto live = selected ? (selected + int(keep_tail)) * group_size : window;
    if (!positions.is_contiguous() || positions.scalar_type() != kInt64 ||
        !((positions.dim() == 1 && positions.size(0) == tokens) ||
          (positions.dim() == 2 && positions.size(0) == batch && positions.size(1) == tokens)) ||
        (selected && (ring_capacity || groups.dim() != 3 || groups.size(0) != batch || groups.size(1) != tokens ||
            groups.scalar_type() != kInt32 || !groups.is_contiguous() || groups.device() != query.device())) ||
        ring_capacity < 0 || ring_capacity > INT_MAX || live <= 0 || live > INT_MAX - 255 || window > INT_MAX || group_size <= 0 ||
        positions.device() != query.device())
        throw std::invalid_argument("invalid Hy4 latent attention geometry");
    const MfqCudaGuard guard(query.device());
    const auto choices = empty({batch, tokens, live}, query.options().dtype(kInt32));
    constexpr int threads = 256;
    const auto grid = unsigned(std::min((choices.numel() - 1) / threads + 1, std::int64_t{65535}));
    const auto stream = mfq_current_cuda_stream();
    expand_indices<<<grid, threads, 0, stream>>>(selected ? groups.data_ptr<int32_t>() : nullptr,
        positions.data_ptr<int64_t>(), choices.data_ptr<int32_t>(), int(batch), int(tokens), int(selected),
        int(group_size), int(window), int(ring_capacity), int(live), int(live), positions.dim() == 2, keep_tail);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return choices;
}

namespace {
DenseTensor attend_cache(const DenseTensor& query, const DenseTensor& cache,
        const DenseTensor& choices, const DenseTensor& sinks, std::int64_t value_width, double scale,
        const DenseTensor& positions = {}, std::int64_t window = 0, bool ring = false) {
    const auto batch = query.size(0), tokens = query.size(2), heads = query.size(1), width = query.size(3);
    const auto capacity = cache.size(1), live = positions.defined() ? window : choices.size(2);
    const bool half_query = query.scalar_type() == kFloat16;
    if (!query.is_cuda() || (!half_query && query.scalar_type() != kFloat32) || !query.is_contiguous() ||
        query.dim() != 4 || cache.dim() != 3 || cache.size(0) != batch || cache.size(2) != width ||
        cache.scalar_type() != kFloat16 || !cache.is_contiguous() ||
        sinks.scalar_type() != kFloat32 || !sinks.is_contiguous() || sinks.numel() != heads ||
        live <= 0 || live > INT_MAX - 255 || capacity > INT_MAX ||
        cache.device() != query.device() || sinks.device() != query.device() ||
        (choices.defined() && (!choices.is_contiguous() || choices.scalar_type() != kInt32 || choices.dim() != 3 ||
            choices.size(0) != batch || choices.size(1) != tokens || choices.device() != query.device())) ||
        (positions.defined() && (!positions.is_contiguous() || positions.scalar_type() != kInt64 ||
            positions.device() != query.device() || window > capacity ||
            !((positions.dim() == 1 && positions.size(0) == tokens) ||
              (positions.dim() == 2 && positions.size(0) == batch && positions.size(1) == tokens)))))
        throw std::invalid_argument("invalid latent attention geometry");
    const MfqCudaGuard guard(query.device());
    const auto alignment = sparse_mma_raw::selection_alignment(int(width), int(value_width), query.device().index);
    const auto columns = (live + alignment - 1) / alignment * alignment;
    DenseTensor indices, mask;
    const auto stream = mfq_current_cuda_stream();
    if (choices.defined()) {
        indices = empty({batch, tokens, columns}, choices.options());
        mask = empty({batch, tokens, columns}, query.options().dtype(kFloat16));
        selected_raw::prepare_indices(choices.data_ptr<int32_t>(), indices.data_ptr<int32_t>(), mask.data_ptr(),
            batch * tokens, int(live), int(columns), int(capacity), {}, stream);
    }
    const auto plan = sparse_mma_raw::plan(int(batch), int(tokens), int(heads), 1, int(capacity),
        int(columns), int(width), int(value_width), false);
    const auto scratch = empty({int64_t(plan.workspace_bytes)}, query.options().dtype(kUInt8));
    auto result = empty({batch, tokens, heads, value_width}, query.options().dtype(kFloat32));
    const int64_t strides[] = {query.stride(0), query.stride(1), query.stride(2), query.stride(3)};
    const sparse_mma_raw::WindowRows range{int(window), positions.defined() && positions.dim() == 2 ? int(tokens) : 0, ring};
    sparse_mma_raw::launch(plan, query.data_ptr(), cache.data_ptr(), cache.data_ptr(),
        indices.defined() ? indices.data_ptr<int32_t>() : nullptr, mask.defined() ? mask.data_ptr() : nullptr,
        sinks.data_ptr<float>(), positions.defined() ? positions.data_ptr() : nullptr, strides, half_query, true,
        positions.defined(), int(window), {}, float(scale), result.data_ptr<float>(), scratch.data_ptr(),
        plan.workspace_bytes, false, stream, range);
    return result;
}
} // namespace

DenseTensor latent_attention(const DenseTensor& query, const DenseTensor& cache,
    const DenseTensor& groups, const DenseTensor& positions, const DenseTensor& sinks,
    std::int64_t group_size, std::int64_t window, bool ring, bool keep_tail,
    std::int64_t value_width, double scale, DenseTensor* selections) {
    if (!groups.defined()) {
        if (selections) *selections = latent_indices(query, groups, positions, group_size, window,
            ring ? cache.size(1) : 0, keep_tail);
        return attend_cache(query, cache, {}, sinks, value_width, scale, positions, window, ring);
    }
    const auto choices = latent_indices(query, groups, positions, group_size, window,
        ring ? cache.size(1) : 0, keep_tail);
    if (selections) *selections = choices;
    return selected_attention(query, cache, choices, sinks, value_width, scale);
}

DenseTensor selected_attention(const DenseTensor& query, const DenseTensor& cache,
        const DenseTensor& choices, const DenseTensor& sinks, std::int64_t value_width, double scale) {
    return attend_cache(query, cache, choices, sinks, value_width, scale);
}

} // namespace tyloi::cuda::hy4_flash
