#pragma once

#include "engine/memory/policy.h"
#include "engine/state/kv/offload.h"
#include "engine/state/kv/layout.h"
#include "engine/backends/cuda/ops/attention/kv/hot_cache.h"
#include "engine/weights/layout/prefetch.h"

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine {
class Budget;
struct KvLoadOptions;
} // namespace tyloi::engine
namespace tyloi::ops {
struct KvGatherWorkspace;
}
namespace tyloi::state {
struct KvPrecisionPolicy;
}
namespace tyloi::cuda {

memory::KvOptions kv_memory_options(const state::KvPrecisionPolicy* precision = nullptr);
void configure_qsa_kv_memory(memory::KvOptions&, const engine::KvLoadOptions&, bool supported_layout);
std::string qsa_session_key(const memory::KvOptions&);
class QsaTqCache;
class QsaRamCache;
struct QsaSharedRamStageCache;

struct CompactQsaAllocation {
    tensor::Device device;
    std::size_t index_bytes;
    std::weak_ptr<QsaTqCache> cache;
};

struct PackedKvLayout {
    tensor::Device device;
    std::int64_t maximum = 0;
    std::size_t resident_bytes = 0, packed_bytes = 0;
    std::size_t index_bytes = 0, fixed_device_bytes = 0, staging_bytes = 0, block_bytes = 0;
    bool packed_requested = false;
};

struct PackedKvAllocation {
    PackedKvLayout layout;
    std::shared_ptr<state::KvOffloadStore> offload;
    bool host_indexer = false;
};

struct KvMemoryAllocation {
    KvMemoryAllocation() = default;
    KvMemoryAllocation(const KvMemoryAllocation&) = delete;
    KvMemoryAllocation& operator=(const KvMemoryAllocation&) = delete;
    KvMemoryAllocation(KvMemoryAllocation&&) noexcept = default;
    KvMemoryAllocation& operator=(KvMemoryAllocation&&) noexcept = default;
    state::QsaLayout layout;
    tensor::Tensor keys, values, index, pooled;
    tensor::TensorOptions options;
    std::shared_ptr<state::KvOffloadStore> offload;
    HotKvCache hot;
    std::int64_t selected_columns = 0;
    bool host = false, ready = false;
    std::vector<tensor::Tensor> storage() const;
    std::size_t gpu_bytes() const;
    std::size_t ram_bytes() const;
    std::size_t growth_bytes(std::int64_t tokens) const;
    void ensure(std::int64_t tokens);

  private:
    struct Virtual;
    std::shared_ptr<Virtual> virtual_keys_, virtual_values_;
    std::shared_ptr<tyloi::ops::KvGatherWorkspace> graph_gather_;
    std::vector<weights::KvRegion> expert_regions_;
    std::size_t initial_bytes() const;
    void materialize(const memory::KvOptions&, const memory::KvPlacement&, std::shared_ptr<state::KvOffloadStore>,
                     Residency* lending);
    friend class KvMemoryManager;
};

// Root-owned registration and storage; forked executors borrow this manager.
class KvMemoryManager {
  public:
    explicit KvMemoryManager(memory::KvOptions options = kv_memory_options());
    std::shared_ptr<KvMemoryAllocation> add(std::int64_t maximum, std::int64_t heads, std::int64_t key_width,
                                            std::int64_t value_width, std::int64_t index_width, std::int64_t pool,
                                            const tensor::TensorOptions& options, std::int64_t selected_columns = 0);
    std::shared_ptr<CompactQsaAllocation> register_compact_index(tensor::Device device, std::size_t bytes);
    // Called after decode graphs have retired, before the next graph is planned.
    std::size_t spill_compact_indexes(tensor::Device device, std::size_t bytes);
    std::shared_ptr<PackedKvAllocation> add_packed(PackedKvLayout layout);
    // Cache outlives the manager and its allocations; call before expert arenas.
    void finalize(Residency& cache, std::size_t minimum_experts = 0);
    std::vector<std::pair<tensor::Device, std::size_t>> growth(std::int64_t tokens) const;
    void ensure(std::int64_t tokens);
    void bind_budget(engine::Budget* budget);
    std::shared_ptr<state::KvOffloadStore> offload() const { return offload_; }
    bool dynamic() const { return options_.dynamic; }
    bool ssd_enabled() const { return options_.placement == "auto_ssd"; }
    const memory::KvOptions& policy() const noexcept { return options_; }
    std::size_t growth_reserve() const;
    std::size_t expert_budget_charge() const;
    std::vector<std::pair<std::string, double>> metrics() const;

  private:
    friend class QsaRamCache;
    void finalize_packed(PackedKvAllocation&, Residency&, std::size_t minimum_experts);
    std::mutex qsa_stage_mutex_;
    std::map<int, std::weak_ptr<QsaSharedRamStageCache>> qsa_stage_caches_;
    memory::KvOptions options_;
    std::vector<std::weak_ptr<KvMemoryAllocation>> allocations_;
    std::vector<std::weak_ptr<CompactQsaAllocation>> compact_indexes_;
    std::weak_ptr<PackedKvAllocation> packed_;
    std::shared_ptr<state::KvOffloadStore> offload_;
    engine::Budget* budget_ = nullptr;
    bool ready_ = false, automatic_ram_ = false;
    Residency* cache_ = nullptr;
    bool lending_ = false;
    std::size_t gpu_budget_ = 0, ram_required_ = 0;
};

} // namespace tyloi::cuda
