#include "moe_expert_cache.h"
#include "engine/tensor/encoding/formats.h"

std::shared_ptr<MoeExpertCache> make_moe_expert_cache(std::int64_t bytes, const CudaExecutionConfig& config) {
    return {};
}

bool moe_expert_cache_has_sources(const std::shared_ptr<MoeExpertCache>& cache) { return {}; }

bool moe_expert_cache_finalized(const std::shared_ptr<MoeExpertCache>& cache) { return {}; }

void finalize_moe_expert_cache(const std::shared_ptr<MoeExpertCache>& cache) {}

double moe_expert_cache_ram_pcie_fraction(const std::shared_ptr<MoeExpertCache>& cache) { return {}; }

void finish_moe_expert_exchanges(const std::shared_ptr<MoeExpertCache>& cache) {}

void prepare_moe_pipeline_comparison(const std::shared_ptr<MoeExpertCache>& cache, bool replay) {}

void prepare_moe_cpu_budget_comparison(const std::shared_ptr<MoeExpertCache>& cache, bool replay,
                                       bool transfer_budget) {}

void prepare_moe_cpu_calibration_comparison(const std::shared_ptr<MoeExpertCache>& cache, bool replay) {}

std::size_t finish_moe_pipeline_comparison(const std::shared_ptr<MoeExpertCache>& cache) { return {}; }

void print_moe_expert_cache_stats(const std::shared_ptr<MoeExpertCache>& cache, std::ostream& output) {}

void set_moe_expert_cache_profile(MoeExpertCache& cache, mfq::MoeCacheProfile profile) {}
