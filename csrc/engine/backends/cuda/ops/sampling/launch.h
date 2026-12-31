#pragma once

#include "backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

void decode_graph_commit_cuda(tyloi::tensor::DenseTensor next, tyloi::tensor::DenseTensor generated,
                              tyloi::tensor::DenseTensor step, tyloi::tensor::DenseTensor input,
                              tyloi::tensor::DenseTensor pos, tyloi::tensor::DenseTensor len);
tyloi::tensor::DenseTensor sample_greedy_cuda(tyloi::tensor::DenseTensor logits);
tyloi::tensor::DenseTensor sample_greedy_probability_cuda(tyloi::tensor::DenseTensor logits,
                                                          tyloi::tensor::DenseTensor output = {},
                                                          const volatile std::int32_t* probability_enabled = nullptr);
void sample_export_greedy_ids_cuda(tyloi::tensor::DenseTensor packets, tyloi::tensor::DenseTensor ids,
                                   std::int32_t* mapped = nullptr);
std::size_t sample_workspace_bytes_cuda(std::int64_t vocabulary, std::int64_t top_k, bool greedy, bool constrained);
tyloi::tensor::DenseTensor sample_softmax_cuda(tyloi::tensor::DenseTensor logits, tyloi::tensor::DenseTensor random,
                                               double temperature);
tyloi::tensor::DenseTensor sample_top_k_top_p_cuda(tyloi::tensor::DenseTensor logits, tyloi::tensor::DenseTensor random,
                                                   double temperature, int64_t top_k, double top_p);
// Returns false when the pinned buffers cannot be mapped on the logit device.
// A successful call waits until the CPU can read the selected IDs.
bool sample_top_k_top_p_host_cuda(const tyloi::tensor::DenseTensor& logits, const tyloi::tensor::DenseTensor& random,
                                  const tyloi::tensor::DenseTensor& output, double temperature, int64_t top_k,
                                  double top_p);
// [B,top_k] int64 packets: high 32 bits original f32 logit, low 32 bits token ID.
tyloi::tensor::DenseTensor sample_top_k_compact_cuda(tyloi::tensor::DenseTensor logits, int64_t top_k);
// Returns a completed CPU packet, using mapped pinned storage when available.
tyloi::tensor::DenseTensor sample_top_k_compact_host_cuda(tyloi::tensor::DenseTensor logits, int64_t top_k);
// A stable device flag selects work at replay time without another graph
// shape. The owner must publish it before launch and retain it through replay.
tyloi::tensor::DenseTensor sample_top_k_compact_if_cuda(tyloi::tensor::DenseTensor logits, int64_t top_k,
                                                        const volatile int32_t* enabled,
                                                        tyloi::tensor::DenseTensor output = {});
void sample_publish_packets_cuda(tyloi::tensor::DenseTensor packets, int64_t* mapped_packets);
void sample_publish_packets_cuda(tyloi::tensor::DenseTensor packets, int64_t* mapped_packets,
                                 tyloi::tensor::DenseTensor second, int64_t* second_mapped);
void sample_token_counts_add_cuda(tyloi::tensor::DenseTensor counts, tyloi::tensor::DenseTensor tokens);
tyloi::tensor::DenseTensor sample_apply_penalties_cuda(tyloi::tensor::DenseTensor logits,
                                                       tyloi::tensor::DenseTensor counts, double presence_penalty,
                                                       double frequency_penalty, double repetition_penalty);
