#pragma once

#include "depth_controller.h"
#include "metrics.h"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace tyloi::engine::mtp {

struct DepthCost {
    bool calibrate_graph_windows = false;
    bool periodic_transfers = true;
};

bool chain_extension_pays(const GenerationStats& stats, std::size_t depth);

struct ChainVerification {
    std::size_t accepted_drafts = 0;
    int32_t next_token = -1;
    bool bonus = false;
};

int block_tail_depth(int available, int limit, std::int64_t context_room, bool greedy, bool full_seen);
void bound_verified_output(ChainVerification& result, std::span<const std::int32_t> drafts, std::size_t remaining);
void assign_tokens(std::vector<std::int32_t>& tokens, std::span<const std::int64_t> ids, std::int64_t vocab_size);
ChainVerification verify_greedy(std::span<const int32_t> drafts, std::span<const int32_t> targets);

struct InvalidLogits : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::vector<float> distribution(std::span<const float> logits, double temperature, int top_k, double top_p);

struct CompactDistribution {
    std::vector<int32_t> tokens;
    std::vector<float> probabilities;

    float probability(int32_t token) const;
};

void validate_compact_distribution(const CompactDistribution& distribution);
CompactDistribution compact_distribution_from_topk(const float* values, const int64_t* indices, int count,
                                                    double temperature, double top_p);
int32_t sample_compact(const CompactDistribution& distribution, double uniform);
CompactDistribution positive_residual(const CompactDistribution& target, const CompactDistribution& proposal);
ChainVerification verify_compact_chain(std::span<const int32_t> drafts,
                                       const std::vector<CompactDistribution>& proposals,
                                       const std::vector<CompactDistribution>& targets,
                                       std::span<const double> acceptance_uniforms, double sample_uniform);

void validate_distribution(std::span<const float> probabilities);
int32_t sample(std::span<const float> probabilities, double uniform);

struct Verification {
    bool accepted;
    int32_t next_token;
};

Verification verify(int32_t draft, std::span<const float> proposal, std::span<const float> target,
                    std::span<const float> bonus, double acceptance_uniform, double sample_uniform);
ChainVerification verify_stochastic_chain(std::span<const int32_t> drafts,
                                          const std::vector<std::vector<float>>& proposals,
                                          const std::vector<std::vector<float>>& targets,
                                          std::span<const double> acceptance_uniforms, double sample_uniform);

} // namespace tyloi::engine::mtp
