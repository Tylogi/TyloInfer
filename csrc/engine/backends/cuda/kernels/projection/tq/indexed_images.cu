#include "ops.h"
#include "engine/backends/cuda/kernels/moe/routed_snapshot.h"

namespace {
// The validated TQ image retains its standard 64-byte header. Address
// relocation changes only the base; precision remains in each row descriptor.
__device__ TrellisProjectionView image_view(const std::uint8_t* base, int columns) {
    const auto* header = reinterpret_cast<const std::uint32_t*>(base);
    const auto rows = __ldg(header + 3), stored = __ldg(header + 4);
    const auto column_scaled = __ldg(header + 5), gs = __ldg(header + 6);
    const auto packed_bytes = __ldg(header + 7);
    const auto scales = std::uint64_t{64} + std::uint64_t(rows) * 8;
    const auto groups = column_scaled ? 0 : (std::uint64_t(stored) + gs - 1) / gs;
    const auto scale_bytes = column_scaled ? std::uint64_t(stored) * 2 : (std::uint64_t(rows) * groups + 1) / 2;
    const auto words = (scales + scale_bytes + 3) & ~std::uint64_t{3};
    return {reinterpret_cast<const std::uint32_t*>(base + words),
            reinterpret_cast<const std::uint64_t*>(base + 64),
            base + scales,
            base + words + packed_bytes,
            nullptr,
            int(rows),
            int(stored),
            columns,
            column_scaled ? 0 : __ffs(gs) - 1,
            int(column_scaled)};
}

__global__ void prepare_image_jobs(const std::uint64_t* addresses, const std::int64_t* ids,
                                   const tyloi::cuda::RouteGroup* groups, TrellisIndexedProjectionJob* jobs, int slots,
                                   int routes, int experts, int input, int output, bool routed_input) {
    const auto index = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= std::uint64_t(slots))
        return;
    TrellisIndexedProjectionJob job{};
    const bool active = !groups || index < std::uint64_t(groups[0].count);
    if (active) {
        const auto expert = groups ? groups[index + 1].expert : ids[index];
        if (expert >= 0 && expert < experts) {
            const auto address = addresses[expert];
            if (address) {
                job.weight = image_view(reinterpret_cast<const std::uint8_t*>(address), input);
                job.count = groups ? groups[index + 1].count : 1;
                for (int row = 0; row < job.count; ++row) {
                    const auto slot = groups ? std::int64_t(groups[index + 1].slots[row]) : std::int64_t(index);
                    job.input_offsets[row] = (routed_input ? slot : slot / routes) * input;
                    job.output_offsets[row] = slot * output;
                }
            }
        }
    }
    jobs[index] = job;
}
} // namespace

extern "C" int mfq_tq_prepare_image_indexed(const std::uint64_t* addresses, const std::int64_t* ids,
                                            const tyloi::cuda::RouteGroup* groups, TrellisIndexedProjectionJob* jobs,
                                            int slots, int routes, int experts, int input, int output,
                                            bool routed_input, cudaStream_t stream) {
    if (!addresses || !ids || !jobs || slots < 1 || routes < 1 || slots % routes || experts < 1 || input < 1 ||
        output < 1)
        return -1;
    prepare_image_jobs<<<(std::uint64_t(slots) + 127) / 128, 128, 0, stream>>>(
        addresses, ids, groups, jobs, slots, routes, experts, input, output, routed_input);
    return int(cudaGetLastError());
}
