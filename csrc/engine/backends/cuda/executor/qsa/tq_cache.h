#pragma once
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/state/kv/qsa/adaptive_cache.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/generation/prefill/budget.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace tyloi::state::qsa {
struct Session;
}

namespace tyloi::cuda {
struct QsaCacheLayout {
    int tokens_per_block = 0;
    int quantize_tokens = 0;
    std::size_t gpu_view_bytes = 0;
    std::size_t host_block_metadata_bytes = 0;
    std::size_t shared_vram_cache_bytes = 0;
    std::size_t dense_shared_vram_cache_bytes = 0;
    std::size_t private_vram_cache_bytes_per_layer = 0;
    int graph_query_capacity = 0;
};
QsaCacheLayout qsa_cache_layout();
std::optional<int> qsa_tq_cache_bits();
bool qsa_fixed_cache_precision(std::optional<int> bits);
bool qsa_cpu_indexer_requested();
class QsaTqCache {
  public:
    using Tensor = ::tyloi::DenseTensor;
    using Pool = std::function<Tensor(const Tensor&, const Tensor&)>;
    using CompletePool = std::function<Tensor(const Tensor&, const Tensor&, const Tensor&, const Tensor&)>;
    QsaTqCache(int64_t maximum, int heads, int kv_heads, int width, int index_heads, int index_width, int budget,
               const ::tyloi::TensorOptions& options, bool ssd_cache = false, std::optional<int> ram_bits = {},
               std::string directory = {}, bool fixed_precision = false);
    ~QsaTqCache();
    void preallocate_context();
    int64_t position() const;
    void reset(bool retain_graph_storage = false);
    void truncate(int64_t keep);
    void wait();
    // Retire completed GPU append owners without joining background codecs.
    void collect();
    void release_idle();
    void set_budget(std::size_t bytes);
    // Additional device bytes for cache encoding, outside the workspace loan.
    std::size_t prefill_resident_growth_bytes(std::int64_t rows) const;
    // Peak temporary device bytes for an append, including resident encoding storage.
    engine::PrefillWorkspaceBytes prefill_workspace_bytes(std::int64_t rows) const;
    // Inputs that the QSA caller will allocate after selecting an append tile.
    // Existing hidden/position/projection tensors are already charged by the
    // allocator and must be omitted. Preparation buffers expire before append.
    struct PrefillInputs {
        std::vector<std::size_t> fixed, per_row;
        std::vector<std::size_t> preparation_fixed, preparation_per_row;
        std::vector<std::size_t> pool_fixed, pool_per_block;
        std::size_t pool_position_axes = 1;
        bool history_only = false;
    };
    // Attention scratch follows the live allocator budget independently of FFN.
    int64_t prefill_rows(int64_t requested) const;
    int64_t prefill_rows(int64_t requested, const PrefillInputs& inputs) const;
    // Retain a layer's staged KV only while the next append's inputs still fit.
    void prepare_prefill_inputs(int64_t rows, const PrefillInputs& inputs);
    void release_prefill_workspace();
    class PrefillScope {
      public:
        PrefillScope(QsaTqCache& cache, std::int64_t end);
        ~PrefillScope();
        PrefillScope(const PrefillScope&) = delete;
        PrefillScope& operator=(const PrefillScope&) = delete;

      private:
        QsaTqCache* owner_ = nullptr;
    };
    // Low bits: partial M1, complete M1, or M2..8. Bit 2 requests host
    // staging boundaries; a model applies it to all its QSA layers so the
    // captured boundary count remains stable as individual layers spill.
    int device_graph_kind(int64_t tokens, int64_t offset = 0) const;
    int pending_graph_kind(std::int64_t tokens) const;
    bool pending_supported() const;
    using GraphScratchKey = std::tuple<int, std::uintptr_t, int, int, int, int, int, int, int>;
    using GraphScratchPlan = std::set<GraphScratchKey>;
    // Prices a pending graph layout already admitted by pending_graph_kind.
    std::vector<std::pair<tyloi::Device, std::size_t>> graph_growth(int64_t tokens, GraphScratchPlan* scratch = nullptr,
                                                                    std::size_t* pinned_bytes = nullptr,
                                                                    std::int64_t attention_rows = -1) const;
    std::size_t indexer_capture_pinned_bytes(std::int64_t queries, bool allow_mapped) const;
    void append_graph_tensors(int64_t tokens, std::vector<const Tensor*>& tensors) const;
    bool pending_graph_enabled() const;
    bool graph_publication_pending() const;
    // Completed blocks publish GPU-produced archive bytes to host metadata.
    bool graph_history_requires_completion() const;
    void prepare_decode(bool allow_pending_graph = false);
    void prepare_decode_tokens(int64_t tokens, bool allow_pending_graph = false, int host_mode = 0,
                               const Tensor& history = {});
    // Layers of one request may share the prepared block position descriptor.
    void prepare_decode_tokens_shared(int64_t tokens, bool allow_pending_graph, int host_mode, const Tensor& history,
                                      const QsaTqCache* prepared_positions);
    bool graph_task_supported() const;
    // Side streams cannot suspend a partially submitted branch for host work.
    bool graph_branch_safe(bool mapped_indexer) const;
    bool graph_selection_pipeline_safe() const;
    using SelectionReady = std::function<void(std::initializer_list<const Tensor*>)>;
    bool advance_graph(int64_t tokens, int64_t attention_rows = -1);
    Tensor forward_pending_graph(const Tensor& query, const Tensor& key, const Tensor& value, const Tensor& iq,
                                 const Tensor& raw_index, const Tensor& cache_positions, const Tensor& gate,
                                 Tensor output, const Pool& pool = {}, const Tensor& absolute_positions = {},
                                 const CompletePool& complete_pool = {}, const Tensor& quantized_output = {},
                                 const SelectionReady& ready = {});
    Tensor forward(const Tensor& query, const Tensor& keys, const Tensor& values, const Tensor& iq,
                   const Tensor& raw_index, const Tensor& positions, const Pool& pool, bool history_only = false,
                   const Tensor& gate = {}, Tensor output = {}, bool fp16_math = true,
                   const Tensor& full_positions = {});
    tyloinfer::qsa::AdaptiveCacheStats stats() const;
    // Observe I/O without finishing pending history or changing cache policy.
    std::uint64_t ssd_read_bytes() const;
    std::optional<QsaRamMemory> ram_memory() const;
    std::size_t host_indexer_bytes() const;
    // The caller must retire graphs that reference this cache and stop submissions.
    void relocate_indexer(bool host);
    QsaRamCache* ram() noexcept;
    std::size_t prefill_host_bytes(std::int64_t end, std::int64_t rows) const;
    std::vector<Tensor> resident_tensors() const;
    bool supports_session() const;
    std::size_t fresh_session_growth(std::int64_t count = 0) const;
    std::size_t session_bytes(std::int64_t count) const;
    void validate_session(const tyloi::state::qsa::Session& state, std::int64_t count) const;
    std::shared_ptr<tyloi::state::qsa::Session> capture_session(std::int64_t tokens);
    std::shared_ptr<void> reserve_session_restore(const tyloi::state::qsa::Session& state);
    void restore_session(const tyloi::state::qsa::Session& state, bool borrow_prefix);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Construct the nested aggregate after its enclosing class is complete; GCC 11
// rejects it as a default argument while PrefillInputs has member initializers.
inline int64_t QsaTqCache::prefill_rows(int64_t requested) const { return prefill_rows(requested, PrefillInputs{}); }
} // namespace tyloi::cuda
