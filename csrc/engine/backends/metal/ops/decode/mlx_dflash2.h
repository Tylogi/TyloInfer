#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <mlx/mlx.h>
#include "engine/requests/sampling.h"

namespace tyloi::engine::mtp {
struct ChainVerification;
}
namespace tyloi::metal {
namespace detail {
int dflash2_history_columns(int window, std::span<const int> positions);
struct DFlash2Tiles {
    int splits;
    mlx::core::array metadata;
    mlx::core::array attention(const mlx::core::array& q, const mlx::core::array& k, const mlx::core::array& v,
                               const std::vector<mlx::core::array>& keys,
                               const std::vector<mlx::core::array>& values) const;
};
std::optional<DFlash2Tiles> dflash2_tiles(std::span<const int> positions);
// Short, unwrapped DFlash2 ring attention for 32/8 and 16/2 query/KV heads.
mlx::core::array dflash2_ring_attention(const mlx::core::array& query, const mlx::core::array& key,
                                        const mlx::core::array& value, const std::vector<mlx::core::array>& past_keys,
                                        const std::vector<mlx::core::array>& past_values,
                                        const mlx::core::array& positions);
} // namespace detail

class MlxQwen4CausalLm;
class MlxQwen35CausalLm;
class MlxSampler;
struct MlxSamplingParams;

std::int32_t mlx_dflash2_constrained_token(MlxSampler& sampler, const mlx::core::array& logits, std::int32_t token,
                                           const engine::TokenConstraintPtr& constraint);
tyloi::engine::mtp::ChainVerification mlx_dflash2_verify_constraint(MlxSampler& sampler, const mlx::core::array& logits,
                                                                    std::span<const std::int32_t> drafts,
                                                                    std::span<const std::int32_t> targets,
                                                                    const engine::TokenConstraintPtr& constraint);

struct MlxDFlash2Config {
    int hidden = 0, vocabulary = 0, layers = 0, intermediate = 0;
    int query_heads = 0, kv_heads = 0, head_dimension = 0;
    int block_size = 0, window = 0, convolution_group = 0, selector_rank = 0, candidates = 0;
    int mask_token = -1;
    float rope_theta = 0, epsilon = 0;
    std::vector<int> target_layers;
    static MlxDFlash2Config load(const std::filesystem::path& directory);
};

struct MlxDFlash2Context {
    struct Layer {
        std::optional<mlx::core::array> keys, values;
    };
    int position = 0;
    const void* owner = nullptr;
    std::vector<Layer> layers;
    std::size_t bytes() const noexcept;
};

struct MlxDFlash2Block {
    mlx::core::array logits, selector, candidates;
};

struct MlxDFlash2Proposal {
    mlx::core::array tokens;
    mlx::core::array confidence;
};

struct MlxDFlash2TreeInput {
    int depth, rows;
    std::vector<std::int32_t> lookup;
    std::vector<std::array<float, 4>> lookup_rates;
};

struct MlxDFlash2Tree {
    std::vector<std::int64_t> tokens;
    std::vector<int> parents;
    std::vector<float> reach;
};

struct MlxDFlash2GenerationStats {
    std::size_t cycles = 0, proposed = 0, verified = 0, accepted = 0;
    std::array<std::uint64_t, 8> depth_cycles{};
    std::array<std::uint64_t, 7> position_verified{}, position_accepted{};
    std::size_t standard_tokens = 0;
    double prefill_ms = 0;
    double target_ms = 0, head_ms = 0, rollback_ms = 0;
    std::array<double, 8> measured_depth_ms{};
};

class MlxDFlash2 {
  public:
    static MlxDFlash2 load(const std::filesystem::path& directory);
    const MlxDFlash2Config& config() const noexcept;
    std::size_t weight_bytes() const noexcept;
    const std::string& prefix_cache_key() const noexcept;
    void track_weights() const;
    void prepare(const std::function<mlx::core::array(const mlx::core::array&)>& output_head,
                 bool tree_batch = false) const;
    void reset(MlxDFlash2Context& context) const;
    void restore_context(MlxDFlash2Context& context, const MlxDFlash2Context& snapshot) const;
    void append_context(MlxDFlash2Context& context, const mlx::core::array& target_hidden, int start_position,
                        bool submit = true) const;
    struct ContextCommit {
        MlxDFlash2Context* context;
        mlx::core::array features;
        int position;
    };
    void append_context_batch(std::span<const ContextCommit> commits, bool submit = true) const;
    void restore_context(MlxDFlash2Context& context) const;
    MlxDFlash2Block block(const MlxDFlash2Context& context, const mlx::core::array& embeddings,
                          const std::function<mlx::core::array(const mlx::core::array&)>& output_head,
                          const std::function<void(std::string_view, const mlx::core::array&)>& trace = {}) const;
    MlxDFlash2Proposal select(const MlxDFlash2Block& block, const mlx::core::array& anchor) const;
    mlx::core::array selector_logits(const MlxDFlash2Block& block, int row, const mlx::core::array& previous,
                                     const mlx::core::array& logits) const;
    MlxDFlash2Proposal propose(const MlxDFlash2Context& context, int anchor, const mlx::core::array& embeddings,
                               const std::function<mlx::core::array(const mlx::core::array&)>& output_head,
                               const std::function<void(std::string_view, const mlx::core::array&)>& trace = {}) const;
    // Returns [lanes, max_depth] with only the requested prefix valid in each lane.
    // With no explicit depths, returns a full proposal for every lane.
    MlxDFlash2Proposal
    propose_batch(std::span<const MlxDFlash2Context* const> contexts, std::span<const std::int32_t> anchors,
                  const mlx::core::array& embeddings,
                  const std::function<mlx::core::array(const mlx::core::array&)>& output_head,
                  std::span<const int> depths = {},
                  const std::function<void(std::string_view, const mlx::core::array&)>& trace = {}) const;
    std::vector<MlxDFlash2Tree>
    propose_tree_batch(std::span<const MlxDFlash2Context* const> contexts, std::span<const std::int32_t> anchors,
                       const mlx::core::array& embeddings,
                       const std::function<mlx::core::array(const mlx::core::array&)>& output_head,
                       std::span<const MlxDFlash2TreeInput> inputs) const;
    std::int32_t generate(MlxQwen4CausalLm& target, const std::vector<std::int64_t>& prompt,
                          const MlxSamplingParams& sampling, std::int32_t max_tokens,
                          const std::function<bool(std::int64_t)>& callback = {},
                          const std::function<void(std::size_t, double)>& prefill_callback = {},
                          int prefill_chunk_size = 4096, std::optional<int> stop_token = std::nullopt,
                          MlxDFlash2GenerationStats* stats = nullptr, int maximum_drafts = 7,
                          const engine::TokenConstraintPtr& constraint = {}) const;
    std::int32_t generate_greedy(MlxQwen4CausalLm& target, const std::vector<std::int64_t>& prompt,
                                 std::int32_t max_tokens, const std::function<bool(std::int64_t)>& callback = {},
                                 const std::function<void(std::size_t, double)>& prefill_callback = {},
                                 int prefill_chunk_size = 4096, std::optional<int> stop_token = std::nullopt,
                                 MlxDFlash2GenerationStats* stats = nullptr, int maximum_drafts = 7) const;
    std::int32_t generate(MlxQwen35CausalLm& target, const std::vector<std::int64_t>& prompt,
                          const MlxSamplingParams& sampling, std::int32_t max_tokens,
                          const std::function<bool(std::int64_t)>& callback = {},
                          const std::function<void(std::size_t, double)>& prefill_callback = {},
                          int prefill_chunk_size = 4096, std::optional<int> stop_token = std::nullopt,
                          MlxDFlash2GenerationStats* stats = nullptr, int maximum_drafts = 7,
                          const engine::TokenConstraintPtr& constraint = {}) const;

    // The same ranked candidates and conditional edge scores feed either tree walk.
    struct TreeProposals {
        mlx::core::array ids, edges;
        std::vector<int> offsets;
    };
    TreeProposals tree_proposals(std::span<const MlxDFlash2Context* const> contexts,
                                 std::span<const std::int32_t> anchors, const mlx::core::array& embeddings,
                                 const std::function<mlx::core::array(const mlx::core::array&)>& output_head,
                                 std::span<const MlxDFlash2TreeInput> inputs) const;

  private:
    struct ProposalLattice;
    ProposalLattice proposal_lattice(std::span<const MlxDFlash2Context* const> contexts,
                                     std::span<const std::int32_t> anchors, const mlx::core::array& embeddings,
                                     const std::function<mlx::core::array(const mlx::core::array&)>& output_head,
                                     std::span<const int> depths,
                                     const std::function<void(std::string_view, const mlx::core::array&)>& trace) const;
    struct Impl;
    explicit MlxDFlash2(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
    std::shared_ptr<Impl> impl_;
};

} // namespace tyloi::metal
