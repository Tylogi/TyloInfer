#pragma once

#include "backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

void decode_graph_commit_cuda(::tyloi::DenseTensor next, ::tyloi::DenseTensor generated, ::tyloi::DenseTensor step,
                              ::tyloi::DenseTensor input, ::tyloi::DenseTensor pos, ::tyloi::DenseTensor len);
::tyloi::DenseTensor sample_greedy_cuda(::tyloi::DenseTensor logits);
::tyloi::DenseTensor sample_greedy_probability_cuda(::tyloi::DenseTensor logits, ::tyloi::DenseTensor output = {},
                                                    const volatile std::int32_t* probability_enabled = nullptr);
void sample_export_greedy_ids_cuda(::tyloi::DenseTensor packets, ::tyloi::DenseTensor ids,
                                   std::int32_t* mapped = nullptr);
std::size_t sample_workspace_bytes_cuda(std::int64_t vocabulary, std::int64_t top_k, bool greedy, bool constrained);
::tyloi::DenseTensor sample_softmax_cuda(::tyloi::DenseTensor logits, ::tyloi::DenseTensor random, double temperature);
::tyloi::DenseTensor sample_top_k_top_p_cuda(::tyloi::DenseTensor logits, ::tyloi::DenseTensor random,
                                             double temperature, int64_t top_k, double top_p);
// Returns false when the pinned buffers cannot be mapped on the logit device.
// A successful call waits until the CPU can read the selected IDs.
bool sample_top_k_top_p_host_cuda(const ::tyloi::DenseTensor& logits, const ::tyloi::DenseTensor& random,
                                  const ::tyloi::DenseTensor& output, double temperature, int64_t top_k, double top_p);
// [B,top_k] int64 packets: high 32 bits original f32 logit, low 32 bits token ID.
::tyloi::DenseTensor sample_top_k_compact_cuda(::tyloi::DenseTensor logits, int64_t top_k);
// Returns a completed CPU packet, using mapped pinned storage when available.
::tyloi::DenseTensor sample_top_k_compact_host_cuda(::tyloi::DenseTensor logits, int64_t top_k);
// A stable device flag selects work at replay time without another graph
// shape. The owner must publish it before launch and retain it through replay.
::tyloi::DenseTensor sample_top_k_compact_if_cuda(::tyloi::DenseTensor logits, int64_t top_k,
                                                  const volatile int32_t* enabled, ::tyloi::DenseTensor output = {});
void sample_publish_packets_cuda(::tyloi::DenseTensor packets, int64_t* mapped_packets);
void sample_publish_packets_cuda(::tyloi::DenseTensor packets, int64_t* mapped_packets, ::tyloi::DenseTensor second,
                                 int64_t* second_mapped);
void sample_token_counts_add_cuda(::tyloi::DenseTensor counts, ::tyloi::DenseTensor tokens);
::tyloi::DenseTensor sample_apply_penalties_cuda(::tyloi::DenseTensor logits, ::tyloi::DenseTensor counts,
                                                 double presence_penalty, double frequency_penalty,
                                                 double repetition_penalty);
