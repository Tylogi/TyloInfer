#pragma once

#include <cstdint>
#include <vector>

namespace tyloi::ops {
struct QsaWeights;
struct QsaConfig;
} // namespace tyloi::ops
namespace tyloi::cuda::test::qsa_offload {
tyloi::ops::QsaWeights make_weights(int hidden, const tyloi::ops::QsaConfig& config);
void qsa_reserved_staging_case();
void qsa_streamed_graph_case(double quantization_bits);
void qsa_tail_graph_case();
void qsa_kv_offload_case();
void selection_pipeline_case(const std::vector<std::int64_t>& widths);
} // namespace tyloi::cuda::test::qsa_offload
