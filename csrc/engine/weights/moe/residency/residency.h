#pragma once
#include "engine/memory/host.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <functional>
#include <span>
#include <vector>
#include <iosfwd>
class MoeExpertCache;
namespace tyloi {
class DenseTensor;
}
class MoeResidencyManager {
  public:
    using MemorySample = tyloi::HostMemorySample;
    struct Stats {
        std::uint64_t observed_routes = 0, scheduled_rounds = 0, candidate_bundles = 0;
        std::uint64_t planned_bundles = 0, committed_bundles = 0, memory_rejections = 0;
        std::uint64_t host_pack_bytes = 0, direct_upload_bytes = 0, backup_peak_bytes = 0, shared_backup_bytes = 0;
        std::uint64_t candidate_projections = 0, planned_projections = 0, committed_projections = 0,
                      projection_memory_rejections = 0;
        std::uint64_t prepare_ns = 0, join_ns = 0, dma_wait_ns = 0, map_ns = 0, host_exchange_ns = 0, apply_ns = 0;
        std::uint64_t decode_prepare_ns = 0, decode_join_ns = 0, decode_dma_wait_ns = 0, decode_map_ns = 0,
                      decode_host_exchange_ns = 0, decode_apply_ns = 0;
        std::uint64_t backup_copies = 0, upload_copies = 0;
        std::uint64_t parallel_host = 0, parallel_host_bytes = 0, parallel_host_batches = 0;
        std::uint64_t batched = 0, batch_device_bytes = 0, batch_descriptor_copies = 0;
        std::uint64_t async_publish = 0, async_publish_ns = 0, decode_async_publish_ns = 0;
        std::uint64_t window_prepares = 0;
        std::uint64_t cached_copy_bytes = 0, cached_copy_fields = 0;
        std::uint64_t expert_fence_waits = 0;
        std::uint64_t cached_copy_batches = 0;
        std::uint64_t expert_fence_wait_ns = 0, backup_submit_ns = 0, refill_submit_ns = 0;
        std::uint64_t cached_copy_dma_bytes = 0, cached_copy_dma_fields = 0;
        std::uint64_t direct_exchange_rounds = 0, direct_exchange_bytes = 0, direct_exchange_ns = 0;
        std::uint64_t cached_copy_descriptors = 0, cached_copy_blocks = 0;
        std::uint64_t exchange_defaults = 0;
        std::uint64_t kv_refill_bytes = 0;
        std::uint64_t native_dma_batches = 0, native_dma_copies = 0, native_dma_fallbacks = 0;
        std::uint64_t staging_budget_skips = 0;
        std::uint64_t plan_ns = 0, decode_plan_ns = 0;
        std::uint64_t speculative_route_windows = 0, speculative_routes_committed = 0;
        std::uint64_t speculative_routes_discarded = 0, speculative_route_cancels = 0;
        std::uint64_t shadow_backup_bytes = 0, shadow_backup_fields = 0;
        std::uint64_t shadow_index_rebuilds = 0, shadow_index_matches = 0, shadow_index_backup_bytes = 0;
        std::uint64_t speculative_heat_routes = 0;
        std::uint64_t predictor_overlap_rounds = 0, predictor_overlap_serves = 0;
        std::uint64_t ssd_load_requests = 0, ssd_load_bytes = 0;
        std::uint64_t ssd_gpu_image_bytes = 0, ssd_gpu_images = 0, ssd_gpu_image_ns = 0, ssd_gpu_image_copies = 0;
    };
    using Observer = std::function<void(const char*, std::size_t)>;
    using MemoryProbe = std::function<MemorySample()>;
    static MemorySample sample_host_memory() { return tyloi::sample_host_memory(); }
    explicit MoeResidencyManager(MoeExpertCache*, Observer observer = {}, MemoryProbe memory_probe = {});
    ~MoeResidencyManager();
    void before_layer(int layer);
    void prepare_predictor();
    // Publish route IDs without entering the after-layer scheduling path.
    // Packed callers provide the exact window coordinates of this publication.
    void observe_routes(int layer, std::span<const int32_t> ids, int tokens, int row_offset = 0, int row_total = 0,
                        bool independent_sequences = false);
    void after_layer(int layer, const std::vector<int32_t>& ids, int tokens, bool window_inflight = false,
                     bool independent_sequences = false);
    void begin_speculative_routes(int rows);
    void commit_speculative_routes(std::span<const std::uint8_t> keep, bool executed = false);
    void discard_speculative_routes() noexcept;
    bool prepare_during_window() const noexcept;
    void finish_window(int layer);
    void record_window_expert_fence(int layer, void* stream);
    void apply_pending();
    void record_prefill_routes(int layer, const int32_t* ids, int tokens, int routes, void* stream);
    bool can_record_prefill(int layer) const;
    void record_prefill_counts(int layer, const tyloi::DenseTensor& counts, int tokens, int routes, int row_offset = 0,
                               int row_total = 0);
    void discard_prefill();
    void prepare_decode();
    void release_transfer_stages();
    Stats stats() const noexcept;
    void trace_rank_summary(std::ostream&) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    void prepare();
    void prepare_batched(std::int64_t bytes);
    void prepare_direct_exchange();
    void publish_pending();
    void rollback();
    void record_prefill_sample(int layer, const int32_t* data, std::size_t elements, int tokens, int routes,
                               const tyloi::DenseTensor* counts, int row_offset, int row_total, void* stream);
};
