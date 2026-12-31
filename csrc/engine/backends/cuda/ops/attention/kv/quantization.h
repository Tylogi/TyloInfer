#pragma once

#include "backend.h"
#include "engine/state/kv/view.h"
#include "hot_cache.h"
#include <string>

namespace tyloi::cuda {
struct KvQuantizationTables {
    tensor::DenseTensor centers, signs;
};
KvQuantizationTables kv_quantization_tables(int width, int bits, bool value, const tensor::Device& device);

int cuda_kv_packed_width(int dimension, int bits);
tensor::DenseTensor cuda_kv_encode(const tensor::DenseTensor&, int bits, bool value);
tensor::DenseTensor cuda_kv_decode(const tensor::DenseTensor&, int dimension, int bits, bool value,
                                   tensor::ScalarType dtype = tensor::kFloat16);
// A latent row shares its content between K and V but has a separate rotary tail.
tensor::DenseTensor cuda_kv_encode_latent(const tensor::DenseTensor&, int latent, int rotary, int bits);
tensor::DenseTensor cuda_kv_decode_latent(const tensor::DenseTensor&, int latent, int rotary, int bits,
                                          const tensor::DenseTensor& lengths = {});

// Packed rows contain the FP32 norm followed by bit-packed centroid indices.
// Both resident and paged attention consume these rows without a floating KV copy.
struct QuantizedKvPages {
    tensor::DenseTensor keys, values, table;
    int page_size = 0, pages_per_chunk = 0, heads = 0;
    bool enabled() const noexcept { return page_size > 0; }
};
// Materialize one visible prefix for a dense attention operator. The page table
// and packed cache remain unchanged; key and value bit widths may differ.
tensor::DenseTensor cuda_kv_decode_paged(const QuantizedKvPages&, int batch, int length, int dimension, int bits,
                                         bool value, tensor::ScalarType dtype = tensor::kFloat16);
void cuda_kv_write_paged(const QuantizedKvPages&, const tensor::DenseTensor& keys, const tensor::DenseTensor& values,
                         const tensor::DenseTensor& positions);
// Query [B,H,T,D], packed caches [B,KVH,L,P], selected [B,T,N] or empty for dense.
// Positions [T] or [B,T] are device-side causal boundaries, including graph replay.
// Output [B,T,H,D], FP32. Indexer and recurrent state are never quantized.
tensor::DenseTensor cuda_kv_attention(const tensor::DenseTensor& query, const tensor::DenseTensor& keys,
                                      const tensor::DenseTensor& values, tyloi::state::KvQuantization quantization,
                                      const tensor::DenseTensor& selected = {},
                                      const tensor::DenseTensor& positions = {}, int64_t query_offset = 0,
                                      const QuantizedKvPages& pages = {}, int64_t capacity = 0,
                                      const tensor::DenseTensor& lengths = {}, const tensor::DenseTensor& mask = {},
                                      double scale = 0, HotKvView hot = {});
} // namespace tyloi::cuda
