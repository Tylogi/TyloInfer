#pragma once

#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include <span>
#include <vector>

namespace tyloi::cuda {
struct RoutedPrefillStats;
}
namespace tq_ops {
// Math adapter over the shared routed prefill scheduler. Routes were already
// read and grouped once by the three-bank entry point.
tyloi::tensor::DenseTensor prefill_pairs(TqExec& exec, const TqMoeBanks& banks, const tyloi::tensor::DenseTensor& input,
                                         const tyloi::tensor::DenseTensor& ids, std::span<const std::int64_t> experts,
                                         const std::vector<std::vector<std::int64_t>>& slots, float limit,
                                         bool partitioned, CudaProfiler* profiler,
                                         ::tyloi::cuda::RoutedPrefillStats* execution_stats = nullptr,
                                         ::tyloi::ops::ExpertIndexedDown indexed_down = nullptr,
                                         ::tyloi::ops::ExpertIndexedShort indexed_short = nullptr,
                                         bool stage_indexed_jobs = false);
} // namespace tq_ops
