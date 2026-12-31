#pragma once

#include "engine/ops/ops.h"
#include "engine/ops/projection_override.h"
#include "engine/generation/prefill/budget.h"
#include "engine/generation/sequence.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace tyloi::state::qsa {
struct Session;
}

namespace tyloi::ops {

/** Immutable projection and normalization weights for pooled sparse attention. */
struct QsaWeights {
    std::vector<tensor::Tensor> input_projection;
    tensor::Tensor output, query_norm, key_norm, index_query_norm, index_key_norm;
    bool has_gate = false;
    // Separate indexer projections consume FP32 activations. A joined
    // projection remains part of input_projection and keeps its original dtype.
    std::array<tensor::Tensor, 2> split_index_projection{};
    tensor::Tensor index_pre_key_norm;
    ProjectionOverride projection;
    // The model package permits the ordinary GGUF Q8 output projection.
    bool prepared_q8_output = false;

    bool split_indexer() const { return split_index_projection[0].defined(); }
    bool valid_input_projections() const {
        return split_indexer() == split_index_projection[1].defined() &&
               input_projection.size() == 3u + !split_indexer() + has_gate;
    }
    tensor::Tensor project_indexer(const tensor::Tensor& input) const {
        if (!split_indexer())
            return projection.project(input, input_projection[3]);
        const auto fp32 = cast(input, tensor::kFloat32);
        const std::array<tensor::Tensor, 2> parts{projection.project(fp32, split_index_projection[0]),
                                                  projection.project(fp32, split_index_projection[1])};
        return cat(parts, -1);
    }
    tensor::Tensor index_key(const tensor::Tensor& projected, std::int64_t query_width, std::int64_t width,
                             double eps) const {
        return normalize_index_key(slice(projected, -1, query_width, query_width + width), eps);
    }
    tensor::Tensor project_index_key(const tensor::Tensor& input, std::int64_t query_width, std::int64_t width,
                                     double eps) const {
        if (!split_indexer())
            return index_key(project_indexer(input), query_width, width, eps);
        return normalize_index_key(projection.project(cast(input, tensor::kFloat32), split_index_projection[1]), eps);
    }

  private:
    tensor::Tensor normalize_index_key(const tensor::Tensor& key, double eps) const {
        return index_pre_key_norm.defined() ? rms_norm(contiguous(key), index_pre_key_norm, eps, 0.0, key.scalar_type())
                                            : key;
    }
};

/** Geometry and rotary policy for pooled sparse attention. */
struct QsaConfig {
    std::int64_t heads, kv_heads, width, index_heads, index_width, pool, budget, maximum;
    double eps;
    std::int64_t rotary;
    double rope_base;
    std::vector<std::int64_t> sections;
    bool interleaved;
    YarnScaling yarn;
    /** Execution target, independent of host-resident projection weights. */
    tensor::Device device = tensor::Device(tensor::kCUDA, 0);
    state::KvQuantization quantization{};
};

/** Execute pooled sparse attention using an independently owned request state. */
class Qsa {
  public:
    /** Own attention cache and backend resources for one request. */
    class State {
      public:
        explicit State(const Qsa& model);
        ~State();
        State(State&&) noexcept;
        State& operator=(State&&) noexcept;
        State(const State&) = delete;
        State& operator=(const State&) = delete;

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
        friend class Qsa;
    };

    /** Keep staged operands valid across tiles of a single prefill layer. */
    class LayerPrefill {
      public:
        LayerPrefill(State& state, std::int64_t end);
        ~LayerPrefill();
        LayerPrefill(const LayerPrefill&) = delete;
        LayerPrefill& operator=(const LayerPrefill&) = delete;

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    /** Keep host staging capacity borrowed during prefill, within the supplied states' lifetime. */
    class HostLoan {
      public:
        HostLoan(std::span<State* const> layers, std::size_t base_bytes, std::int64_t end, std::int64_t rows);
        ~HostLoan();
        HostLoan(const HostLoan&) = delete;
        HostLoan& operator=(const HostLoan&) = delete;
        std::size_t bytes() const noexcept { return bytes_; }
        /** Reclaim host memory before allocating the input staging buffers. */
        void prepare();
        /** Retire completed GPU images before returning the expert workspace. */
        void collect();

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
        std::size_t bytes_;
    };

    /** Plan and prepare graph cache layouts for transient request states. */
    class Graph {
      public:
        /** Describe one request and its attention layers in execution order. */
        struct Request {
            std::vector<std::pair<const Qsa*, State*>> layers;
            std::int64_t position = 0, maximum = 0, reserve = 0;
            std::int64_t width = 1;
            std::int64_t staging_width = 1;
            // -1 scores every query, 0 only appends history, and 1 scores the tail.
            std::int64_t attention_rows = -1;
        };
        /** Describe a request's capacity, private unmanaged growth and pending append kind. */
        struct Row {
            std::int64_t capacity = 0;
            std::size_t growth = 0;
            int pending_kind = 0;
        };
        /** Borrow the supplied operators and states for this plan's lifetime. */
        Graph(std::vector<Request> requests, bool independent);
        ~Graph();
        Graph(Graph&&) noexcept;
        Graph& operator=(Graph&&) noexcept;
        Graph(const Graph&) = delete;
        Graph& operator=(const Graph&) = delete;
        /** Report graph eligibility under the active execution policy. */
        bool eligible(bool allow_pending = false) const;
        /** Report whether a single-request graph has reusable managed backing. */
        bool reusable() const;
        /** Report whether startup warmup has eligible managed attention backing. */
        bool warmup_supported() const;
        /** Plan the window without allocating backend backing. */
        void admit(std::int64_t tokens = 1, std::int64_t previous_capacity = 0, bool hidden = false);
        // Renew an executed plan only while its layer bindings and backing fit.
        std::size_t layer_count(std::size_t row) const noexcept;
        bool matches_layer(std::size_t row, std::size_t layer, const Qsa*, const State*) const noexcept;
        bool refresh(std::span<const std::int64_t> positions);
        /** Optionally admit a shared RAM staging arena for future verification widths. */
        std::optional<GraphRequest> preferred_staging_reservation(bool& accepted) const;
        void select_reserved_staging(bool accepted);
        /** Report whether materialization would replace an existing staging binding. */
        bool staging_rebind_required() const;
        /** Pending append identity for the admitted window, or zero for dense caches. */
        int pending_kind() const;
        /** Whether history-only advance reads a GPU-produced completed block on the host. */
        bool history_requires_completion() const;
        /** Inspect a pending append and borrow its storage until the cache is changed. */
        std::pair<int, std::vector<const tensor::DenseTensor*>> pending(std::int64_t tokens,
                                                                        std::int64_t offset = 0) const;
        /** Report per-device backing required by this plan without allocating it. */
        std::vector<std::pair<tensor::Device, std::size_t>>
        growth(std::vector<std::pair<tensor::Device, std::size_t>>* pinned_growth = nullptr) const;
        /** Add fresh per-window CPU indexer publication buffers, only before recording. */
        void add_indexer_capture_growth(std::vector<std::pair<tensor::Device, std::size_t>>& growth,
                                        std::vector<std::pair<tensor::Device, std::size_t>>& pinned_growth,
                                        bool allow_mapped = false) const;
        /** Materialize the managed backing after its growth has been admitted. */
        void materialize();
        /** Report whether single-request graph storage must be retired. */
        bool clear_required() const;
        /** Commit completed request appends and publish their shared cache updates. */
        bool advance() const;
        /** Complete the numeric layout after any previous graph is retired. */
        void layout();
        /** Return the planned capacity and QSA growth for each request. */
        const std::vector<Row>& rows() const;
        /** Borrow fixed pending cache storage until the cache is changed. */
        std::vector<const tensor::DenseTensor*> storage() const;
        std::vector<const tensor::DenseTensor*> storage(std::size_t reserve) const;
        /** Attach optional packed RAM KV replicas after the graph owns its required storage. */
        void activate_ram_cache(std::size_t replay_growth) const;
        /** Prepare one attention layer at its original execution boundary. */
        void prepare(std::size_t request_index, std::size_t qsa_index, const tensor::Tensor& positions) const;
        /** Prepare all attention layers of a request in order. */
        void prepare(std::size_t request_index, const tensor::Tensor& positions) const;

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    /** Own the attention state in a session snapshot. */
    struct Snapshot {
        tensor::Tensor keys, values, index;
        std::shared_ptr<const tyloi::state::qsa::Session> ram;
    };
    /** Describe one independently cached graph row. */
    struct GraphRow {
        State* state;
        tensor::Tensor positions, cache_positions;
    };

    /** Construct attention from its immutable weights and geometry. */
    Qsa(QsaWeights weights, QsaConfig config);
    ~Qsa();
    Qsa(Qsa&&) noexcept;
    Qsa& operator=(Qsa&&) noexcept;
    Qsa(const Qsa&) = delete;
    Qsa& operator=(const Qsa&) = delete;

    /** Packed TurboQuant precision, independent of the block archive codec. */
    state::KvQuantization kv_quantization() const noexcept;
    /** Return the committed request cache position. */
    std::int64_t position(const State&) const;
    /** Report whether managed backing is active for the request. */
    bool managed_memory(const State&) const;
    /** Return the graph-compatible managed cache capacity. */
    std::int64_t graph_capacity(const State&) const;
    /** Borrow stable graph state slots from the request. */
    std::vector<tensor::Tensor*> graph_state(State&) const;
    std::array<tensor::Tensor*, 4> graph_state_view(State&) const;
    /** Activate already admitted managed cache storage. */
    void activate_memory(State&) const;
    /** Estimate additional cache backing for a token span. */
    std::size_t growth_bytes(const State&, std::int64_t tokens) const;
    /** Plan cache allocation for a batch window, including a pending batch reset. */
    std::size_t allocation_bytes(const State&, std::int64_t batch, std::int64_t tokens, bool reset) const;
    /** Estimate additional temporary memory for prefill, separate from backing growth. */
    engine::PrefillWorkspaceBytes prefill_workspace_bytes(const State&, std::int64_t tokens) const;
    /** Plan temporary copies needed when leaving an unmanaged graph cache. */
    std::size_t exit_growth(const State&, std::int64_t tokens) const;
    /** Plan copies needed to restore the current unmanaged graph cache. */
    std::size_t graph_exit_growth_bytes(const State&) const;
    /** Estimate backing needed for the requested graph capacity. */
    std::size_t graph_growth_bytes(const State&, std::int64_t capacity) const;
    std::size_t verification_workspace_bytes(const State&, std::int64_t maximum_width) const;
    /** Report whether this request supports session snapshots. */
    bool supports_session(const State&) const;
    /** Validate a snapshot against the request and target device. */
    void validate_session(const State&, const Snapshot&, std::int64_t count, tensor::Device device) const;
    /** Hold the RAM target until all restored layers are hydrated. */
    std::shared_ptr<void> reserve_session(State&, const tyloi::state::qsa::Session&) const;
    /** Estimate fresh backing needed by a staged session restore. */
    std::size_t fresh_session_growth(const State&, std::int64_t count) const;
    /** Stage a validated snapshot into an independent request state. */
    void stage_session(State&, const Snapshot&, std::int64_t count, tensor::Device device) const;
    /** Return the logical snapshot bytes for the given prefix. */
    std::size_t session_bytes(const State&, std::int64_t count) const;
    /** Capture a committed prefix and add its bytes to the caller's total. */
    void capture_session(const State&, Snapshot&, std::int64_t count, std::size_t& bytes, bool host = false) const;
    /** Restore a validated snapshot into request cache storage. */
    void restore_session(State&, const Snapshot&, std::int64_t count) const;
    /** Enumerate unmanaged resident tensors for request telemetry. */
    std::vector<tensor::Tensor> resident_cache_tensors(const State&) const;
    /** Enumerate request and backend cache backings for graph keep-alive. */
    std::vector<tensor::Tensor> storage(const State&) const;
    /** Return graph cache to its ordinary sequence representation. */
    void leave_graph(State&) const;
    /** Reset the request cache and graph views. */
    void reset(State&, bool retain_graph_storage = false) const;
    /** Prepare graph cache storage and pooled positions. */
    void prepare_graph(State&, const tensor::Tensor& positions, std::int64_t capacity, std::int64_t pending_tokens = 0,
                       int host_mode = 0) const;
    /** Advance the request after a graph replay. */
    // Reports whether advancing the cache may have submitted post-replay device work.
    bool advance_graph(State&, std::int64_t tokens, std::int64_t attention_rows = -1) const;
    /** Truncate request cache to the accepted prefix. */
    void truncate(State&, std::int64_t keep) const;
    /** Project input rows under the configured grouped policy. */
    std::vector<tensor::Tensor> project_inputs(const tensor::Tensor&) const;
    /** Project attention output to model width. */
    tensor::Tensor project_output(const tensor::Tensor&) const;
    /** Execute attention using request-owned cache and optional projected inputs. */
    tensor::Tensor forward(State&, const tensor::Tensor& hidden, const tensor::Tensor& positions,
                           const tensor::Tensor& full_positions, bool cache,
                           std::vector<tensor::Tensor>* selection_trace = nullptr,
                           std::vector<tensor::Tensor> projections = {}, bool project_output = true,
                           bool history_only = false) const;
    /** Execute attention using prepared graph cache storage. */
    tensor::Tensor forward_graph(State&, const tensor::Tensor& hidden, const tensor::Tensor& positions,
                                 const tensor::Tensor& cache_positions, std::vector<tensor::Tensor> projections = {},
                                 bool project_output = true, bool history_only = false, bool query_tail = false,
                                 const tensor::Tensor& pool_positions = {}) const;
    /** Project and attend independently cached graph rows without the output projection. */
    tensor::Tensor forward_independent_graph(const tensor::Tensor& hidden, std::span<const GraphRow> rows) const;
    struct TreeRow {
        State* state;
        tensor::Tensor input;
        std::vector<tensor::Tensor> projections;
        std::span<const int> parents;
        std::int64_t position_delta = 0;
    };
    bool supports_tree(const State&, std::int64_t maximum_path) const noexcept;
    std::vector<tensor::Tensor> forward_tree_batch(std::span<const TreeRow>, bool project_output = true,
                                                   int tuned_width = 0,
                                                   std::span<const tensor::Tensor> packed_projections = {},
                                                   tensor::Tensor* packed_output = nullptr) const;
    void resolve_tree(State&, int node) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::ops
