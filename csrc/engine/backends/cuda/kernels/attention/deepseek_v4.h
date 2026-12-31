#pragma once

#include "backend.h"

#include <cstdint>
#include <vector>

tyloi::tensor::DenseTensor dsv4_compress_cuda(tyloi::tensor::DenseTensor kv, tyloi::tensor::DenseTensor gate,
                                              tyloi::tensor::DenseTensor ape, tyloi::tensor::DenseTensor norm,
                                              tyloi::tensor::DenseTensor prev_kv, tyloi::tensor::DenseTensor prev_gate,
                                              tyloi::tensor::DenseTensor positions, tyloi::tensor::DenseTensor cos,
                                              tyloi::tensor::DenseTensor sin, std::int64_t ratio, bool overlap,
                                              std::int64_t quant_mode, double eps);

tyloi::tensor::DenseTensor dsv4_fp4_sim_cuda(tyloi::tensor::DenseTensor input);

tyloi::tensor::DenseTensor dsv4_decode_pool_update_cuda(
    tyloi::tensor::DenseTensor kv_token, tyloi::tensor::DenseTensor gate_token, tyloi::tensor::DenseTensor ape,
    tyloi::tensor::DenseTensor norm, tyloi::tensor::DenseTensor state_kv, tyloi::tensor::DenseTensor state_gate,
    tyloi::tensor::DenseTensor prev_kv, tyloi::tensor::DenseTensor prev_gate, tyloi::tensor::DenseTensor pool,
    tyloi::tensor::DenseTensor seq_len, tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
    std::int64_t ratio, bool overlap, std::int64_t quant_mode, double eps);

tyloi::tensor::DenseTensor dsv4_indexer_scores_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                    tyloi::tensor::DenseTensor weights, std::int64_t query_offset,
                                                    std::int64_t ratio);

tyloi::tensor::DenseTensor dsv4_topk512_cuda(tyloi::tensor::DenseTensor scores);

std::vector<tyloi::tensor::DenseTensor> dsv4_build_prefill_plan_cuda(tyloi::tensor::DenseTensor topk,
                                                                     std::int64_t query_offset,
                                                                     std::int64_t local_history, std::int64_t pool_len,
                                                                     std::int64_t ratio, std::int64_t window);

std::vector<tyloi::tensor::DenseTensor> dsv4_build_decode_plan_cuda(tyloi::tensor::DenseTensor topk,
                                                                    tyloi::tensor::DenseTensor seq_len,
                                                                    std::int64_t pool_len, std::int64_t ratio,
                                                                    std::int64_t window);

tyloi::tensor::DenseTensor attention_dsv4_sparse_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor kv,
                                                      tyloi::tensor::DenseTensor indices,
                                                      tyloi::tensor::DenseTensor mask, tyloi::tensor::DenseTensor sinks,
                                                      tyloi::tensor::DenseTensor meta, double scale);

tyloi::tensor::DenseTensor dsv4_indexer_candidate_scores_cuda(tyloi::tensor::DenseTensor q,
                                                              tyloi::tensor::DenseTensor k,
                                                              tyloi::tensor::DenseTensor weights,
                                                              tyloi::tensor::DenseTensor candidates,
                                                              int64_t query_offset, int64_t ratio);
