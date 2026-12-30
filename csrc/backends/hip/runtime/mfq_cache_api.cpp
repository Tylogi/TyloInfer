#include "moe_expert_cache.h"
#include "mfq_cache_provider.h"
#include "engine/tensor/encoding/formats.h"

#include <utility>

std::shared_ptr<MoeExpertCache> make_moe_expert_cache(std::int64_t bytes, const CudaExecutionConfig& config) {
    return mfq_legacy_make_moe_expert_cache(bytes, config);
}

bool moe_expert_cache_has_sources(const std::shared_ptr<MoeExpertCache>& cache) {
    return mfq_legacy_moe_expert_cache_has_sources(cache);
}

bool moe_expert_cache_finalized(const std::shared_ptr<MoeExpertCache>& cache) {
    return mfq_legacy_moe_expert_cache_finalized(cache);
}

void finalize_moe_expert_cache(const std::shared_ptr<MoeExpertCache>& cache) {
    mfq_legacy_finalize_moe_expert_cache(cache);
}

double moe_expert_cache_ram_pcie_fraction(const std::shared_ptr<MoeExpertCache>& cache) {
    return mfq_legacy_moe_expert_cache_ram_pcie_fraction(cache);
}

void finish_moe_expert_exchanges(const std::shared_ptr<MoeExpertCache>& cache) {
    mfq_legacy_finish_moe_expert_exchanges(cache);
}

void prepare_moe_pipeline_comparison(const std::shared_ptr<MoeExpertCache>& cache, bool replay) {
    mfq_legacy_prepare_moe_pipeline_comparison(cache, replay);
}

void prepare_moe_cpu_budget_comparison(const std::shared_ptr<MoeExpertCache>& cache, bool replay,
                                       bool transfer_budget) {
    mfq_legacy_prepare_moe_cpu_budget_comparison(cache, replay, transfer_budget);
}

void prepare_moe_cpu_calibration_comparison(const std::shared_ptr<MoeExpertCache>& cache, bool replay) {
    mfq_legacy_prepare_moe_cpu_calibration_comparison(cache, replay);
}

std::size_t finish_moe_pipeline_comparison(const std::shared_ptr<MoeExpertCache>& cache) {
    return mfq_legacy_finish_moe_pipeline_comparison(cache);
}

void print_moe_expert_cache_stats(const std::shared_ptr<MoeExpertCache>& cache, std::ostream& output) {
    mfq_legacy_print_moe_expert_cache_stats(cache, output);
}

void set_moe_expert_cache_profile(MoeExpertCache& cache, mfq::MoeCacheProfile profile) {
    mfq_legacy_set_moe_expert_cache_profile(cache, std::move(profile));
}
