#pragma once

#include "backend.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/backends/cuda/native/profile.h"
#include "scratch.h"
#include "engine/ops/ops.h"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda {

using AttentionInput = tyloi::ops::AttentionInput;
using AttentionResult = tyloi::ops::AttentionResult;

inline tensor::DenseTensor dense_kv_buffer(const tensor::Tensor& tensor) {
    if (!tensor || !tensor.defined())
        return {};
    const auto* dense = tensor.representation<tensor::DenseTensor>();
    if (!dense)
        throw std::invalid_argument("attention requires dense tensors");
    return *dense;
}

inline QuantizedKvPages quantized_pages(const tyloi::state::KvView& kv) {
    return kv.paged() ? QuantizedKvPages{dense_kv_buffer(kv.key_chunk_ptrs),   dense_kv_buffer(kv.value_chunk_ptrs),
                                         dense_kv_buffer(kv.page_table),       static_cast<int>(kv.page_size),
                                         static_cast<int>(kv.pages_per_chunk), static_cast<int>(kv.heads)}
                      : QuantizedKvPages{};
}

struct AttentionKernels {
    bool bf16_flash128 = false;
    bool flash128_casts = false;
    bool bf16_gqa_decode = false;
    bool decode_aten = false;
    bool mma_prefill = false;
    bool mma_decode = false;
    bool split_k = false;
};

struct AttentionOptions {
    AttentionKernels kernels;
    bool fused_norm = true;
    bool fused_rope = true;
    bool fused_qk_rope_kv = true;
    bool fused_rope_kv = true;
    bool write_aten = false;
};

struct AttentionConfig {
    bool official_bf16 = false;
    bool sliding = false;
    std::int64_t window = 0;
    double scale = 0.0;
    AttentionKernels kernels;
};

namespace ops {
std::int64_t attention_parts(std::int64_t planned_len);
tensor::DenseTensor select_pooled_blocks(const tensor::DenseTensor& scores, std::int64_t query_offset,
                                         std::int64_t logical_length, std::int64_t pool, std::int64_t budget,
                                         bool include_tail);
tyloi::ops::AttentionResult attention(const tyloi::ops::AttentionInput&, const tyloi::state::KvView&,
                                      const tyloi::ops::AttentionConfig&);
tensor::DenseTensor sparse_attention(tensor::DenseTensor query, tensor::DenseTensor cache, tensor::DenseTensor indices,
                                     tensor::DenseTensor mask, tensor::DenseTensor sinks, double scale);
tensor::DenseTensor mla_attention(tensor::DenseTensor query, tensor::DenseTensor cache, tensor::DenseTensor lengths,
                                  tensor::DenseTensor indices, std::int64_t length, std::int64_t planned, double scale);
std::optional<tensor::DenseTensor> norm_rope_kv(const tyloi::ops::AttentionInput&, const tyloi::state::KvView&,
                                                const tyloi::ops::RopeTable&, const tensor::DenseTensor&,
                                                const tensor::DenseTensor&, double, double);
std::optional<tensor::DenseTensor> rope_kv(const tyloi::ops::AttentionInput&, const tyloi::state::KvView&,
                                           const tyloi::ops::RopeTable&);
} // namespace ops

} // namespace tyloi::cuda
