#pragma once

#include "engine/generation/sequence.h"
#include "engine/models/session/snapshot.h"
#include "engine/tensor/tensor.h"
#include "engine/models/state.h"
#include "engine/models/input.h"
#include "engine/generation/mtp/policy.h"
#include "engine/requests/sampling.h"

#include <array>
#include <cstdint>
#include <functional>
#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>

namespace tyloi::models {

class CausalModel;

struct MtpStep {
    tensor::Tensor sample_hidden;
    tensor::Tensor chain_hidden;
    // Optional last-row vocabulary projection computed in the predictor graph.
    tensor::Tensor sample_logits;
    int32_t greedy_token = -1;
    tensor::Tensor sample_compact{};
};

struct MtpRow {
    MtpState* state = nullptr;
    tensor::Tensor hidden;
    tensor::Tensor ids;
    tensor::Tensor positions;
    tensor::Tensor context = {};
    bool compact_sampling = false;
};

struct MtpBlockRow {
    MtpState* state = nullptr;
    tensor::Tensor ids;
    int depth = 0;
    tensor::Tensor context;
};

// A block predictor may score every edge between consecutive candidate sets.
// The first row uses the anchor. Each later row indexes the preceding set.
struct ConditionalBlockDraft {
    virtual ~ConditionalBlockDraft() = default;
    // A greedy walk returns one packed (probability, token) per step.
    virtual tensor::Tensor conditional_scores(MtpState&, const tensor::Tensor& anchor, int depth,
                                              bool greedy = false) const = 0;
};

struct MtpDraft {
    // The last history ID followed by the device-generated proposals.
    tensor::Tensor ids;
    bool initialized = false;
};

struct MtpGreedyRow {
    MtpState* state = nullptr;
    tensor::Tensor hidden;
    std::int64_t anchor = 0;
    int depth = 0;
    tensor::Tensor context;
};

struct MtpTreeInput {
    int depth = 0, rows = 0;
    std::vector<std::int32_t> lookup;
    std::vector<std::array<float, 4>> lookup_rates;
    double temperature = 0.;
    std::function<double()> uniform = {};
};
struct MtpTree {
    std::vector<std::int64_t> tokens;
    std::vector<int> parents;
    std::vector<float> reach;
    bool initialized = false;
    // A predictor that draws siblings also owns their conditional verification.
    std::function<std::vector<std::int32_t>(std::span<const tyloi::engine::mtp::CompactDistribution>,
                                            const std::function<double()>&)>
        sample = {};
};

// A predictor may own a per-batch tree selection policy. The runtime only
// forwards proposals and elapsed-step observations to that owner.
struct MtpTreePolicy {
    virtual ~MtpTreePolicy() = default;
    virtual void choose(std::span<MtpTree>, bool calibrated, bool price_wide_rows, std::span<const double> weights) = 0;
    virtual void observe(int lanes, int rows, double milliseconds, bool price_wide_rows) = 0;
};

struct MtpContextRow {
    MtpState* state = nullptr;
    tensor::Tensor hidden;
    std::int64_t start = 0;
};

enum class MtpStepMode { full, history, tail };

// Predictor weights and math use the explicit state owned by the request.
struct Mtp {
    Mtp() = default;
    Mtp(Mtp&&) noexcept = default;
    Mtp& operator=(Mtp&&) noexcept = default;
    virtual ~Mtp() = default;
    bool weights_ready() const noexcept { return !weight_loader_ && !loading_weights_; }
    std::span<const std::pair<tensor::Device, std::size_t>> weight_growth() const noexcept { return weight_growth_; }
    void defer_weights(std::vector<std::pair<tensor::Device, std::size_t>> growth,
                       std::function<void(Mtp&, const std::function<void()>&)> loader) {
        if (!loader || weight_loader_ || loading_weights_)
            throw std::logic_error("invalid deferred predictor weight loader");
        weight_growth_ = std::move(growth);
        weight_loader_ = std::move(loader);
    }
    // Called by the request owner after budget admission, before constructing
    // predictor state. The object identity remains stable for existing batches.
    // Load into unpublished owners, finalize shared resources, then publish by
    // a nonthrowing move. A failed finalization leaves the predictor retryable.
    void prepare_weights(const std::function<void()>& before_publish = {}) {
        if (loading_weights_)
            throw std::logic_error("recursive predictor weight loading");
        if (!weight_loader_)
            return;
        auto loader = std::move(weight_loader_);
        loading_weights_ = true;
        try {
            bool finalized = false;
            loader(*this, [&] {
                if (finalized)
                    throw std::logic_error("predictor weights were finalized twice");
                if (before_publish)
                    before_publish();
                finalized = true;
            });
            if (!finalized)
                throw std::logic_error("predictor weights were published without finalization");
            loading_weights_ = false;
            weight_growth_.clear();
        } catch (...) {
            loading_weights_ = false;
            weight_loader_ = std::move(loader);
            throw;
        }
    }
    virtual std::unique_ptr<MtpState> make_state() const = 0;
    // Predictors that allocate on reset report new backing before admission.
    virtual std::vector<std::pair<tensor::Device, std::size_t>> reset_growth(const MtpState& state,
                                                                             std::int64_t batch) const {
        if (!state.belongs_to(*this) || batch <= 0)
            throw std::invalid_argument("invalid predictor reset state or batch");
        return {};
    }
    virtual void reset(MtpState& state, int64_t batch = 1) const = 0;
    // Request reuse clears history while retaining reusable execution storage.
    // Explicit resets and memory reclamation still release graphs.
    virtual void reset_for_request(MtpState& state, int64_t batch = 1) const { reset(state, batch); }
    // Additional predictor state backing required by the next step or prefill.
    virtual std::vector<std::pair<tensor::Device, std::size_t>> growth(const MtpState&, const tensor::Tensor&,
                                                                       const tensor::Tensor&, const tensor::Tensor&,
                                                                       const ForwardOptions&) const {
        return {};
    }
    virtual MtpStep step(MtpState& state, const tensor::Tensor& previous_hidden, const tensor::Tensor& next_ids,
                         const tensor::Tensor& positions = {}, const ForwardOptions& options = {}) const = 0;
    virtual std::vector<MtpStep> batch_step(std::span<const MtpRow>, const ForwardOptions& = {}) const {
        throw std::logic_error("batched MTP step is unsupported");
    }
    // Some lazy backends queue a full greedy draft without captured execution.
    virtual bool queues_greedy_draft() const noexcept { return false; }
    virtual StepSequence<MtpDraft> greedy_draft(const CausalModel&, MtpRow, int, const ForwardOptions&) const {
        return {};
    }
    virtual StepSequence<std::vector<MtpDraft>> greedy_draft_batch(const CausalModel&, std::span<const MtpGreedyRow>,
                                                                   const ForwardOptions&) const {
        return {};
    }
    virtual bool queues_greedy_tree() const noexcept { return false; }
    virtual bool queues_sampled_tree() const noexcept { return false; }
    virtual bool calibrated_tree_costs() const noexcept { return false; }
    virtual std::unique_ptr<MtpTreePolicy> make_tree_policy() const { return {}; }
    virtual StepSequence<std::vector<MtpTree>> greedy_tree_batch(const CausalModel&, std::span<const MtpGreedyRow>,
                                                                 std::span<const MtpTreeInput>,
                                                                 const ForwardOptions&) const {
        return {};
    }
    virtual StepSequence<MtpStep> graph_step(const CausalModel&, MtpRow, MtpStepMode, const ForwardOptions&) const {
        return {};
    }
    virtual StepSequence<std::vector<MtpStep>> graph_batch_step(const CausalModel&, std::span<const MtpRow>,
                                                                const ForwardOptions&) const {
        return {};
    }
    virtual void trim_cache_to(MtpState& state, int64_t position) const = 0;
    virtual bool teacher_forced_prompt_prime() const noexcept = 0;
    virtual bool target_bootstrap_decode() const noexcept = 0;
    virtual bool preserve_output_dtype() const noexcept = 0;
    virtual std::int64_t prefill_chunk_size(std::int64_t requested) const noexcept {
        return std::min<std::int64_t>(512, requested);
    }
    virtual bool stream_prompt_history(std::int64_t) const { return false; }
    virtual bool host_prompt_history(std::int64_t tokens, std::size_t available, std::size_t raw_row_bytes) const {
        if (tokens <= 0)
            return false;
        const auto rows = std::size_t(tokens);
        if (raw_row_bytes && rows > std::numeric_limits<std::size_t>::max() / raw_row_bytes)
            return true;
        const auto margin = std::size_t(32) << 20;
        return available < margin || rows * raw_row_bytes > available - margin;
    }
    virtual bool bootstrap_before_publication() const { return false; }
    virtual std::size_t predictor_history_merge_limit() const { return 0; }
    virtual std::size_t predictor_history_flush_threshold() const { return 512; }
    virtual std::size_t predictor_parked_history_flush_threshold() const { return 512; }
    virtual std::size_t prefill_workspace_bytes(std::int64_t) const { return 0; }
    virtual MtpStep prefill(MtpState& state, const tensor::Tensor& hidden, const tensor::Tensor& ids,
                            const tensor::Tensor& positions, const ForwardOptions& options) const {
        return step(state, hidden, ids, positions, options);
    }
    virtual int maximum_draft_depth() const noexcept { return tyloi::memory::kMaximumDraftDepth; }
    virtual bool blockwise_drafting() const noexcept { return false; }
    virtual std::string_view session_cache_key() const noexcept { return {}; }
    virtual std::span<const std::int64_t> target_layers() const noexcept { return {}; }
    // Zero means the predictor needs every committed target row. A bounded
    // predictor can seed from just the final window before the first draft.
    virtual std::int64_t target_context_window() const noexcept { return 0; }
    std::int64_t target_context_rows(std::int64_t tokens) const noexcept {
        const auto window = target_context_window();
        return window > 0 ? std::min(tokens, window) : tokens;
    }
    virtual std::vector<std::pair<tensor::Device, std::size_t>> target_context_growth(const MtpState&, std::int64_t,
                                                                                      std::int64_t) const {
        return {};
    }
    virtual std::unique_ptr<tyloi::engine::mtp::DepthPolicy>
    depth_policy(int maximum_depth, tyloi::engine::mtp::PolicyState& state, tyloi::engine::mtp::DepthCost cost) const {
        return std::make_unique<tyloi::engine::mtp::AdaptivePolicy>(maximum_depth, &state, cost.calibrate_graph_windows,
                                                                    false, 0, blockwise_drafting(),
                                                                    cost.periodic_transfers);
    }
    virtual engine::SamplingParams draft_sampling(engine::SamplingParams sampling, bool) const { return sampling; }
    virtual bool split_target_verification() const noexcept { return false; }
    virtual bool retains_partial_target_prefix() const noexcept { return false; }
    virtual bool supports_session_state(const MtpState&) const noexcept { return false; }
    virtual bool session_boundary(std::int64_t target, std::int64_t predictor) const noexcept {
        return target > 0 && predictor == target - 1;
    }
    virtual std::unique_ptr<Restore> prepare_restore(MtpState& state, const MtpSessionState& snapshot) const {
        if (!state.belongs_to(*this))
            throw std::invalid_argument("predictor state belongs to another model");
        return state.prepare_restore(snapshot);
    }
    virtual MtpSessionState capture_session_state(const MtpState&, std::int64_t, const tensor::Tensor&) const {
        throw std::runtime_error("this CUDA MTP predictor has no session state");
    }
    virtual std::optional<MtpSessionState> capture_host_session_state(const MtpState&, std::int64_t,
                                                                      const tensor::Tensor&) const {
        return {};
    }
    virtual void restore_session_state(MtpState&, const MtpSessionState&) const {
        throw std::runtime_error("this CUDA MTP predictor has no session state");
    }
    virtual void seed_target_context(MtpState& state, const tensor::Tensor& hidden, std::int64_t tokens) const {
        if (hidden.dim() != 3 || hidden.size(1) != tokens)
            throw std::runtime_error("this CUDA MTP predictor requires complete prompt context");
        append_target_context(state, hidden, 0);
    }
    virtual void append_target_context(MtpState&, const tensor::Tensor&, std::int64_t) const {
        throw std::runtime_error("this CUDA MTP predictor has no target-context adapter");
    }
    virtual bool batches_target_context() const noexcept { return false; }
    virtual void append_target_context_batch(std::span<const MtpContextRow> rows) const {
        for (const auto& row : rows) {
            if (!row.state || !row.state->belongs_to(*this))
                throw std::invalid_argument("target context belongs to a different predictor");
            append_target_context(*row.state, row.hidden, row.start);
        }
    }
    virtual StepSequence<tensor::Tensor> draft_block(MtpState&, const tensor::Tensor&, int, bool,
                                                     const tensor::Tensor&) const {
        throw std::runtime_error("this CUDA MTP predictor has no block-draft adapter");
    }
    virtual StepSequence<std::vector<tensor::Tensor>> draft_blocks(std::span<const MtpBlockRow>, bool) const {
        co_return;
    }
    virtual tensor::Tensor draft_next(MtpState&, const tensor::Tensor&, const tensor::Tensor&) const {
        throw std::runtime_error("this CUDA MTP predictor has no block-draft adapter");
    }

  protected:
    template <class T> T& state(MtpState& value) const {
        if (!value.belongs_to(*this))
            throw std::invalid_argument("predictor state belongs to another model");
        return static_cast<T&>(value);
    }
    template <class T> const T& state(const MtpState& value) const {
        if (!value.belongs_to(*this))
            throw std::invalid_argument("predictor state belongs to another model");
        return static_cast<const T&>(value);
    }

  private:
    std::vector<std::pair<tensor::Device, std::size_t>> weight_growth_;
    std::function<void(Mtp&, const std::function<void()>&)> weight_loader_;
    bool loading_weights_ = false;
};

} // namespace tyloi::models
