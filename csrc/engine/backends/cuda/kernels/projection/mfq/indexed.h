#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloi::cuda::mfq {

enum class ExpertEncoding : std::int32_t {
    none,
    nint,
    nvq,
    mxfp4,
    nint8_zero,
    mxfp4_sq,
    mxfp8_sq,
    fp8_128_sq,
    nepq,
};

// Immutable encoding offsets; the runtime owns all image addresses and lifetimes.
struct ExpertLayout {
    std::uint64_t offsets[7]{};
    ExpertEncoding family = ExpertEncoding::none;
    std::int32_t reserved = 0;
};

struct IndexedRoutes {
    const ExpertLayout* layouts = nullptr;
    const std::int64_t* addresses = nullptr;
    const std::int32_t* ids = nullptr;
    const void* input = nullptr;
    void* output = nullptr;
    int pairs = 0, routes = 0, experts = 0, outputs = 0;
    bool shared_input = false;
};

struct NepqLayout {
    const std::int8_t* table = nullptr;
    const void* residual_dictionary = nullptr;
    std::int64_t indices_bytes = 0, aux_bytes = 0, state_bytes = 0;
    int format = 0, table_stride = 0, state_bits = 0, transform = 0;
    int residual_blocks = 0, residual_position_bits = 0, residual_block_vectors = 0;
};

void project_indexed_nepq(const IndexedRoutes&, const NepqLayout*, const std::int8_t* codes, const float* scales,
                          int width, int format, int transform, cudaStream_t stream);
void add_indexed_nepq_residual(const IndexedRoutes&, const NepqLayout*, int width, int transform, cudaStream_t stream);

void bind_indexed_images(const ExpertLayout* layouts, const std::int64_t* addresses, std::int64_t* nint_pointers,
                         std::int64_t* nvq_pointers, std::int64_t* mx_pointers, std::int32_t* nint_experts,
                         std::int32_t* nvq_experts, std::int32_t* mx_experts, int experts, cudaStream_t stream);

void project_indexed_nint8_zero(const ExpertLayout* layouts, const std::int64_t* addresses, const std::int32_t* ids,
                                const std::int8_t* input, const float* input_scale, void* output, int pairs, int routes,
                                int experts, int outputs, int groups, bool routed_input, cudaStream_t stream);

} // namespace tyloi::cuda::mfq
