#pragma once
#include <array>

#include "engine/tensor/tensor.h"
#include "engine/ops/projection_override.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace tyloi::ops {
namespace detail {
class GdnCore;
}

/** Immutable projection and recurrence weights for a gated delta network. */
struct GdnWeights {
    std::vector<Tensor> input_projection;
    Tensor output, conv, dt_bias, a_log, norm;
    std::size_t qkv_count = 1;
    bool tiled_heads = false;
    ProjectionOverride projection;
    // Optional numerical launch inside the existing owned-state decode branch.
    bool (*decode)(const void*, std::uintptr_t) = nullptr;
};

/** Own gated delta network numerical policy and execute against request state. */
class Gdn {
  public:
    /** Commit one accepted prefix shared by several recurrent layers. */
    struct VerificationCommit {
        virtual ~VerificationCommit() = default;
        virtual void resolve(std::int64_t tokens) = 0;
    };
    /** Own recurrent values and rollback checkpoints for one request. */
    struct State {
        State();
        ~State();
        State(State&&) noexcept;
        State& operator=(State&&) noexcept;
        State(const State&) = delete;
        State& operator=(const State&) = delete;
        Tensor conv, recurrent, saved_conv, saved_state;
        std::vector<Tensor> saved_prefix_conv, saved_prefix_state;
        std::int64_t saved_prefix_position = -1;

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
        friend class Gdn;
        friend class detail::GdnCore;
    };

    struct VerificationRecord {
        Tensor qkv, updates;
        int key_heads = 0;
        bool transposed = false, tiled_heads = false;
    };

    /** Preserve projection row geometry while evaluating a complete prefill layer. */
    class ProjectionScope {
      public:
        explicit ProjectionScope(std::int64_t rows);
        ~ProjectionScope();
        ProjectionScope(const ProjectionScope&) = delete;
        ProjectionScope& operator=(const ProjectionScope&) = delete;

      private:
        std::int64_t previous_;
    };

    /** Freeze numerical policy for the supplied weights, recurrence geometry and execution target. */
    Gdn(GdnWeights weights, std::int64_t key_heads, std::int64_t value_heads, std::int64_t width, std::int64_t kernel,
        double eps, bool silu_gate, Device target);
    ~Gdn();
    Gdn(Gdn&&) noexcept;
    Gdn& operator=(Gdn&&) noexcept;
    Gdn(const Gdn&) = delete;
    Gdn& operator=(const Gdn&) = delete;
    /** Reset request state, optionally retaining graph-stable storage. */
    void reset(State&, bool retain_storage = false) const;
    /** Commit a speculative state checkpoint. */
    void commit(State&) const;
    /** Restore a saved checkpoint or retained prefix. */
    void rollback(State&, std::int64_t keep = -1) const;
    /** Allocate persistent request workspace after admission. */
    void initialize_request_cache(State&, bool allocate_counters = true) const;
    /** Estimate missing recurrent backing. */
    std::size_t growth_bytes(const State&) const;
    /** Estimate retained and temporary backing for ordinary execution. */
    std::pair<std::size_t, std::size_t> ordinary_growth_bytes(const State&, std::int64_t batch,
                                                              std::int64_t tokens) const;
    /** Estimate speculative checkpoint backing. */
    std::size_t checkpoint_growth_bytes(const State&, std::int64_t batch, std::int64_t tokens,
                                        std::int64_t confirmed) const;
    /** Estimate recurrent backing and persistent workspace. */
    std::size_t request_cache_growth_bytes(const State&) const;
    /** Restore recurrent values into compatible request storage. */
    void restore_session(State&, const Tensor& convolution, const Tensor& recurrent, bool retain_storage = false) const;
    /** Return the logical recurrent matrix view. */
    Tensor recurrent_state(const State&) const;
    /** Return stable recurrent slots required by graph capture. */
    std::vector<Tensor*> graph_state(State&) const;
    std::array<Tensor*, 2> graph_state_view(State&) const;
    /** Enumerate request-owned recurrent and private workspace handles. */
    std::vector<Tensor> storage(const State&) const;
    /** Project input rows using the configured grouped policy. */
    std::vector<Tensor> project_inputs(const Tensor&) const;
    /** Project a recurrent output into the model width. */
    Tensor project_output(const Tensor&) const;
    /** Prepare stable addresses for independent request rows when supported. */
    using IndependentRows = std::vector<std::pair<const Gdn*, State*>>;
    static std::vector<Tensor> prepare_independent_layers(std::span<const IndependentRows> layers);
    /** Run one independent batch using prepared state addresses and project its output. */
    Tensor forward_independent_batch(State&, const Tensor&, const std::vector<Tensor>&, const Tensor&) const;
    struct GraphRow {
        State* state;
        std::span<const Tensor> convolution, recurrent;
        std::int64_t confirmed;
    };
    /** Prepare request and checkpoint addresses for a uniform verification window. */
    Tensor prepare_graph_addresses(std::span<const GraphRow>, std::int64_t width) const;
    /** Execute independent windows with optional fused output preparation. */
    Tensor forward_graph_batch(std::span<const GraphRow>, const Tensor&, const std::vector<Tensor>& projections,
                               const Tensor& addresses, bool project_output = false) const;
    /** Execute a graph window and update its supplied checkpoints. */
    Tensor forward_graph(State&, const Tensor&, std::int64_t confirmed, std::vector<Tensor>& checkpoint_conv,
                         std::vector<Tensor>& checkpoint_state, const std::vector<Tensor>& projections = {},
                         bool project_output = true) const;
    bool records_verification(const State&, std::int64_t width) const;
    Tensor verify_readonly(const State&, const Tensor&, VerificationRecord&) const;
    Tensor verify_readonly(const State&, const Tensor&, VerificationRecord&, const std::vector<Tensor>& projections,
                           bool project_output) const;
    Tensor verify_readonly_batch(std::span<State* const>, const Tensor&, std::span<VerificationRecord>,
                                 const std::vector<Tensor>& projections, const Tensor& addresses,
                                 bool project_output = true) const;
    void bind_verification_commit(State&, std::shared_ptr<VerificationCommit>, std::int64_t position,
                                  std::int64_t tokens) const;
    /** Bind graph checkpoints for speculative rollback. */
    void bind_graph_checkpoint(State&, const std::vector<Tensor>& conv, const std::vector<Tensor>& recurrent,
                               std::int64_t position) const;
    /** Execute a request sequence and maintain speculative checkpoints. */
    Tensor forward(State&, const Tensor&, bool cache, std::int64_t confirmed = 0,
                   std::int64_t cache_position = -1) const;
    /** Execute a bounded sequence chunk with optional precomputed projections. */
    Tensor forward_chunk(State&, const Tensor&, bool cache, std::vector<Tensor> projections = {},
                         bool project_output = true, Tensor checkpoint_conv = {}, Tensor checkpoint_state = {},
                         bool* snapshot_written = nullptr) const;
    struct RequestRow {
        State* state;
        Tensor input;
        std::vector<Tensor> projections;
        std::int64_t confirmed = 0, position = -1;
    };
    /** Execute independent request states with shared projections and recurrence weights. */
    std::vector<Tensor> forward_batch(std::span<const RequestRow>, bool project_output = true) const;
    struct TreeRow {
        State* state;
        Tensor input;
        std::vector<Tensor> projections;
        std::span<const int> parents;
    };
    bool supports_tree() const noexcept;
    /** Verify independent trees without changing their committed recurrent states. */
    std::vector<Tensor> forward_tree_batch(std::span<const TreeRow>, bool project_output = true,
                                           std::span<const Tensor> packed_projections = {},
                                           Tensor* packed_output = nullptr) const;
    /** Commit the root-to-node path, or discard the transaction with node -1. */
    void resolve_tree(State&, int node) const;

  private:
    Tensor forward_sequence(State&, const Tensor&, std::int64_t confirmed, std::int64_t position,
                            std::vector<Tensor> projections, bool project_output) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::ops
