#pragma once

#include "engine/tensor/tensor.h"
#include "engine/requests/result.h"
#include "engine/metrics.h"
#include "engine/generation/sequence.h"
#include "engine/generation/prefill/budget.h"
#include "engine/models/input.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::models {

class State;

/** Per-device allocation requirements for batch state. */
using BatchGrowth = std::vector<std::pair<tensor::Device, std::size_t>>;

/** Configure batch layout and numerical execution policy. */
struct BatchConfig {
    std::size_t slots = 0;
    bool paged = false, preallocate = false, cpu_offload = false;
    int cached_slots = 0;
    bool graph = false, greedy = false;
    std::int64_t minimum = 0;
    ForwardOptions forward;
};

struct BatchSample {
    tensor::Tensor next;
    int64_t token = 0;
    engine::PrefillTiming timing;
    // A non-empty value is a complete candidate round (for example, an MTP
    // accepted prefix followed by its next token). Ordinary sampling keeps
    // this empty and uses token above.
    std::vector<int64_t> tokens;
};

/** Own one request's numerical state independently of the batch scheduler. */
class BatchState {
  public:
    virtual ~BatchState() = default;
    /** Return the independent target state, when this row owns one. */
    virtual State* target() noexcept { return nullptr; }
    /** Return the number of committed tokens. */
    virtual std::int64_t position() const = 0;
    /** Return resident bytes owned by this request. */
    virtual std::size_t resident_bytes() const = 0;
    /** Return state tensors that must be submitted after numerical execution. */
    virtual std::vector<tensor::Tensor> storage() const { return {}; }
    /** Return backing required before initializing this request. */
    virtual BatchGrowth initial_growth_bytes() const = 0;
    /** Initialize request backing after runtime admission. */
    virtual void initialize() = 0;
    /** Reset the sequence after pausing its Graph, retaining reusable backing. */
    virtual void reset_for_next_request() { initialize(); }
    /** Return backing required for the next token span. */
    virtual BatchGrowth prefill_growth_bytes(std::int64_t tokens) const = 0;
    /** Peak extra per-request memory on the primary batch device. */
    virtual engine::PrefillWorkspaceBytes prefill_workspace_bytes(std::int64_t) const { return {}; }
};

/** Describe one active request, including rows paused by the scheduler. */
struct BatchRow {
    BatchState* state;
    std::int64_t token, position, remaining;
    bool eligible, greedy;
    tensor::Tensor* raw_output = nullptr;
    bool short_continuation = false;
    std::int64_t maximum_verification_width = 1;
};

inline bool batch_graph_has_runway(std::span<const BatchRow> rows, std::int64_t minimum) {
    return std::ranges::all_of(rows, [minimum](const auto& row) {
        return !row.eligible ||
               row.remaining >= (row.short_continuation ? std::min<std::int64_t>(2, minimum) : minimum);
    });
}

struct VerificationRow {
    std::vector<std::int64_t> tokens;
    std::int64_t remaining;
    std::int64_t maximum_verification_width = 1;
    std::vector<int> parents;
    int tuned_width = 0;
    bool compact_sampling = false;
};

/** Return the number of consecutive requests that can share the first row's verification width. */
inline std::size_t verification_group_size(std::span<const VerificationRow> rows) {
    if (rows.empty())
        return 0;
    const auto width = rows.front().tokens.size();
    const auto end = std::ranges::find_if(rows, [width](const auto& row) { return row.tokens.size() != width; });
    return static_cast<std::size_t>(end - rows.begin());
}

struct BatchGrowthRow {
    BatchState* state;
    std::int64_t tokens;
    const tensor::Tensor* verification_ids = nullptr;
    std::int64_t confirmed = 0;
    bool tree = false;
};

/** Own batch computation and graph state; request scheduling stays in the Engine. */
class Batch {
  public:
    /** Keep a model-specific graph layout alive between admission and execution. */
    struct Plan {
        virtual ~Plan() = default;
        /** New device backing admitted before capture. */
        BatchGrowth growth;
        /** Pinned CPU subset charged to each CUDA device's host-pinning quota. */
        BatchGrowth pinned_growth;
        /** Whether the captured layout must be rebuilt. */
        bool rebuild = false;
        /** Whether capture publishes an installed boundary before first replay. */
        bool restores_routed_on_install = false;
    };
    virtual ~Batch() = default;
    /** Plan batch-wide backing before initialization. */
    virtual BatchGrowth initial_growth_bytes() const { return {}; }
    /** Initialize batch-wide backing after admission. */
    virtual void initialize() {}
    /** Report whether request-owned target states support session snapshots. */
    virtual bool supports_sessions() const noexcept { return false; }
    /** Report whether request-owned target states can carry an MTP predictor. */
    virtual bool supports_mtp() const noexcept { return false; }
    /** Supply requested intermediate target features in prefill and decode. */
    virtual bool supports_target_taps() const noexcept { return false; }
    /** Prefer one verification width for a cohort of predictors. */
    virtual bool prefers_uniform_verification() const noexcept { return false; }
    /** Return predictor inputs alongside ordinary decode when a row requests them. */
    virtual bool supports_decode_raw() const noexcept { return false; }
    virtual bool supports_tree_verification(BatchState&, std::int64_t) const noexcept { return false; }
    /** Create uninitialized numerical state for one request. */
    virtual std::unique_ptr<BatchState> make_state(std::int64_t prompt_tokens) = 0;
    /** Report whether independent prompt spans can be computed together. */
    virtual bool supports_packed() const { return false; }
    /** Plan backing needed to admit a prefetched request into decode. */
    virtual BatchGrowth activate_growth(const BatchState&) const { return {}; }
    /** Admit a prefetched request to the active batch. */
    virtual void activate(BatchState&) {}
    /** Release a request before its numerical state is destroyed. */
    virtual void release(BatchState&) {}
    /** Leave the replay layout without releasing the captured program. */
    virtual bool pause_decode(BatchState&) { return false; }
    /** Detach request attention layouts while retaining validated graph variants. */
    virtual bool pause_graphs() { return false; }
    /** Evict an inactive graph under runtime memory pressure. */
    virtual bool release_cached_graph() { return false; }
    /** Resume the aggregate state after prompt processing. */
    virtual void resume(std::int64_t) {}
    /** Update aggregate state after requests are retired. */
    virtual void retire(std::int64_t) {}
    /** Reset aggregate state after runtime has drained failed work. */
    virtual void recover() {}
    /** Plan backing needed before preparing the active decode rows. */
    virtual BatchGrowth decode_growth(std::span<const BatchRow>) const { return {}; }
    /** Plan one set of token spans, including any capacity shared by its requests. */
    virtual BatchGrowth step_growth(std::span<const BatchGrowthRow>, const ForwardOptions&) const;
    /** Submit immutable host row reads before waiting on weight residency. */
    virtual void prefetch_decode_rows(std::span<const BatchRow>) {}
    /** Prepare active rows after their backing has been admitted. */
    virtual void prepare_decode(std::span<const BatchRow>) {}
    /** Return numerical workspace bytes per prompt row for runtime admission. */
    virtual std::size_t prefill_row_bytes() const = 0;
    /** Persistent allocations and returned outputs support a scoped scratch loan. */
    virtual bool supports_prefill_workspace_loan() const { return false; }
    /** Compute independent prompt spans in row order, yielding resource boundaries. */
    virtual StepSequence<std::vector<Decoded>> prefill(std::vector<BatchState*> states,
                                                       std::vector<tensor::Tensor> ids) = 0;
    /** Compute ragged speculative target rows from host IDs. */
    virtual StepSequence<std::vector<Decoded>> verify(std::vector<BatchState*>, std::vector<tensor::Tensor>,
                                                      std::span<const VerificationRow>) {
        throw std::logic_error("batched MTP verification is unsupported");
    }
    /** Compute one ordinary decode step for each supplied row. */
    virtual tensor::Tensor decode(std::span<const BatchRow> rows, tensor::Tensor ids,
                                  const tensor::Tensor& host_ids) = 0;
    /** Prepare an eligible graph layout without executing the numerical step. */
    virtual tyloi::StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow> rows, bool greedy) = 0;
    /** Execute an admitted graph, returning no result when ordinary decode is required. */
    virtual StepSequence<std::optional<tensor::Tensor>>
    capture(std::span<const BatchRow> rows, const tensor::Tensor& host_ids, bool greedy, const Plan& plan) = 0;
    /** Report transient backing needed to leave the captured cache layout. */
    virtual BatchGrowth graph_exit_growth() const { return {}; }
    /** Release verification workspace after the last speculative step was committed. */
    virtual bool release_verification_workspace() { return false; }
    /** Retire graphs before releasing or changing request backing. */
    virtual void clear() = 0;
    /** Report numerical graph capture and replay metrics. */
    virtual tyloi::engine::Metrics metrics() const = 0;
};

} // namespace tyloi::models
