#pragma once

#include "backend.h"

#include <cstdint>
#include <vector>

tyloi::tensor::DenseTensor glm_dsa_cache_write_cuda(tyloi::tensor::DenseTensor cache, tyloi::tensor::DenseTensor values,
                                                    tyloi::tensor::DenseTensor positions);
std::vector<tyloi::tensor::DenseTensor> kv_cache_write_cuda(tyloi::tensor::DenseTensor k_cache,
                                                            tyloi::tensor::DenseTensor v_cache,
                                                            tyloi::tensor::DenseTensor k, tyloi::tensor::DenseTensor v,
                                                            tyloi::tensor::DenseTensor positions);
std::vector<tyloi::tensor::DenseTensor> kv_cache_write_ring_cuda(tyloi::tensor::DenseTensor k_cache,
                                                                 tyloi::tensor::DenseTensor v_cache,
                                                                 tyloi::tensor::DenseTensor k,
                                                                 tyloi::tensor::DenseTensor v, int64_t position_start);
std::vector<tyloi::tensor::DenseTensor> kv_cache_write_ring_positions_cuda(tyloi::tensor::DenseTensor k_cache,
                                                                           tyloi::tensor::DenseTensor v_cache,
                                                                           tyloi::tensor::DenseTensor k,
                                                                           tyloi::tensor::DenseTensor v,
                                                                           tyloi::tensor::DenseTensor positions);

void paged_kv_cache_write_cuda(tyloi::tensor::DenseTensor k_chunk_ptrs, tyloi::tensor::DenseTensor v_chunk_ptrs,
                               tyloi::tensor::DenseTensor page_table, tyloi::tensor::DenseTensor k,
                               tyloi::tensor::DenseTensor v, tyloi::tensor::DenseTensor positions, int64_t page_size,
                               int64_t pages_per_chunk);

bool paged_attention_window_available_cuda(const tyloi::tensor::DenseTensor& q, int64_t parts);

tyloi::tensor::DenseTensor attention_paged_cache_decode_cuda(
    tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_chunk_ptrs, tyloi::tensor::DenseTensor v_chunk_ptrs,
    tyloi::tensor::DenseTensor page_table, tyloi::tensor::DenseTensor seq_len, double scale, int64_t page_size,
    int64_t pages_per_chunk, int64_t kv_heads, tyloi::tensor::DenseTensor partial_o,
    tyloi::tensor::DenseTensor partial_m, tyloi::tensor::DenseTensor partial_l, int64_t parts, bool dynamic_parts);

void paged_kv_cache_gather_cuda(tyloi::tensor::DenseTensor k_chunk_ptrs, tyloi::tensor::DenseTensor v_chunk_ptrs,
                                tyloi::tensor::DenseTensor page_table, tyloi::tensor::DenseTensor k,
                                tyloi::tensor::DenseTensor v, int64_t page_size, int64_t pages_per_chunk);
