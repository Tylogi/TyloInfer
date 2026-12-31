#pragma once
#include "engine/models/source/runtime_layout.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/state/kv/qsa/adaptive_cache.h"
#include "engine/state/kv/qsa/ram_store.h"
#include <cuda_runtime_api.h>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace tyloi::cuda {
class KvMemoryManager;
bool qsa_host_metadata_enabled(int device, bool preferred);
tensor::DenseTensor qsa_descriptor_table(std::int64_t rows, std::int64_t stride, const tensor::TensorOptions& options,
                                         bool mapped);

struct QsaRamMemory {
    const void* pool = nullptr;
    std::size_t payload = 0, allocated = 0, target = 0, disk = 0;
    std::size_t index_disk = 0;
    std::array<std::uint64_t, 4> tokens{};
    bool ssd_enabled = false;
    std::uint64_t ssd_read_bytes = 0, ssd_written_bytes = 0;
    std::size_t metadata_ram = 0, metadata_device = 0;
};
struct QsaRamPrefillStage {
    tensor::DenseTensor payload, views;
    std::size_t blocks = 0, used_bytes = 0;
};

class QsaRamCache {
  public:
    using Tensor = tensor::DenseTensor;
    using Encode = std::function<std::vector<tyloi::encoding::qsa::MicroblockImage>(
        const std::vector<tyloi::encoding::qsa::MicroblockImage>&,
        const std::vector<tyloi::encoding::qsa::Precision>&)>;
    QsaRamCache(int capacity, int rows, int selected, int bits, const tensor::TensorOptions& options,
                const Tensor& live, bool ssd, const std::string& directory, Encode encode,
                bool adaptive_precision = true, const QsaCacheLayout& layout = qsa_cache_layout());
    ~QsaRamCache();
    // Reserve canonical storage in the same pool used by subsequent appends.
    void preallocate_context();
    // Use the cache's owning worker even after loader/request thread handoff.
    std::shared_ptr<void> hold_workspace(std::size_t bytes);
    void reserve_prefill_pinning(std::size_t bytes) const;
    const void* workspace_pool() const noexcept;
    // Reserve each worker first; pass one live cache per worker.
    static void prepare_workspace(std::span<QsaRamCache* const> pools, std::size_t bytes);
    void prepare(int queries = 1);
    void prepare_decode_stage(int queries, bool require_mapped_selection = false);
    static int maximum_decode_queries() noexcept;
    int decode_stage_capacity() const noexcept;
    bool independent_stage(int queries) const noexcept;
    bool can_reserve_decode_stage(int queries) const noexcept;
    void decline_decode_stage_reservation(int queries) noexcept;
    static std::pair<std::size_t, std::size_t> graph_growth(std::span<QsaRamCache* const> caches,
                                                            std::span<QsaRamCache* const> host_tasks, int queries,
                                                            std::vector<std::shared_ptr<void>>* reused_stages = nullptr,
                                                            std::size_t* pinned_bytes = nullptr);
    void append_graph_tensors(std::vector<const Tensor*>& tensors) const;
    Tensor prepared_views() const;
    std::shared_ptr<void> prepared_stage_owner() const;
    bool collect_graph_selection(const Tensor& selected, int queries, int count);
    bool graph_task_supported() const;
    void prepare_graph_task(std::uint64_t epoch, int queries = 1);
    Tensor stage_graph_task(const Tensor& selected, int queries, int count, const Tensor& live, const Tensor& positions,
                            int appended);
    void append(std::vector<tyloi::encoding::qsa::MicroblockImage> images, std::uint64_t epoch, bool fresh = false);
    // Consume completed FP16/Affine8 archive views synchronously. The caller
    // retains the archive; the cache copies into its normal accounted slabs.
    void append_canonical_views(std::span<const tyloi::encoding::qsa::RamKvImage> images, std::uint64_t epoch);
    // Batch only completed graph appends. Publish before any subsequent reader.
    static void publish_together(std::span<QsaRamCache* const> caches, const std::function<void()>& append);
    void drain();
    // Use the cache's owning worker even when execution moved from the loader
    // thread to the request thread. Called after reset, outside graph capture.
    void release_idle();
    // Keep eager prefill recall buffers separate from captured decode buffers.
    void prepare_prefill_stage(int queries);
    void release_prefill_stage() noexcept;
    Tensor stage(const Tensor& selected, int queries, int count, const Tensor& live, const Tensor& position,
                 std::int64_t host_position, int appended, bool selection_ready = false, bool unique_selection = false,
                 bool prefill_stage = false, std::shared_ptr<void> stage_owner = {});
    // Stage original encoded KV and reserve room for a layer's future blocks.
    // A prior stage from this cache and stream can be extended in place.
    // Every stage must leave next_resident_bytes available for required work.
    // Return no stage if the prefix or available workspace cannot be reused.
    // A sorted selection stages only those complete blocks at their logical IDs.
    std::optional<QsaRamPrefillStage> stage_prefill(std::size_t blocks, std::size_t reserve_blocks = 0,
                                                    const QsaRamPrefillStage* previous = nullptr,
                                                    std::size_t next_resident_bytes = 0,
                                                    std::span<const std::int32_t> selected = {});
    void observe(const std::vector<double>& hits, std::uint64_t epoch);
    void wait();
    void truncate(std::size_t blocks);
    void truncate(std::size_t blocks, bool undo_append);
    bool graph_safe() const;
    std::pair<int, std::size_t> graph_cache_metadata() const;
    void activate_graph_cache(const std::shared_ptr<KvMemoryManager>& manager, std::size_t replay_growth,
                              std::size_t directory_reserve);
    std::shared_ptr<tyloinfer::qsa::RamKvSnapshot> snapshot(std::size_t blocks);
    // Hold all incoming layer targets before hydrating the first layer. The
    // lease restores the previous target even if a later layer fails to load.
    std::shared_ptr<void> reserve_restore(const tyloinfer::qsa::RamKvSnapshot& state, bool borrow_prefix = false);
    void restore(const tyloinfer::qsa::RamKvSnapshot& state, bool borrow_prefix);
    void restore(const tyloinfer::qsa::RamKvSnapshot& state, bool borrow_prefix,
                 const std::function<void(std::size_t)>& block_read);
    tyloi::encoding::qsa::MicroblockImage reconstruction_image(std::size_t id);
    tyloinfer::qsa::AdaptiveCacheStats stats() const;
    QsaRamMemory memory() const;
    void charge_host_storage(std::span<const Tensor> storage);
    std::vector<Tensor> resident_tensors() const;

  private:
    struct WorkspaceProgress {
        std::size_t logical = 0, physical = 0;
    };
    WorkspaceProgress reclaim_shared_workspace();
    void bind_graph_cache(const std::shared_ptr<KvMemoryManager>& manager, std::size_t replay_growth,
                          std::size_t directory_reserve, bool allow_creation);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tyloi::cuda
