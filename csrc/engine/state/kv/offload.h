#pragma once

#include "engine/ops/kv_storage.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include <utility>

namespace tyloi {
class Executor;
}
namespace tyloi::engine {
class Budget;
}
namespace tyloi::weights {
class Cache;
}
namespace tyloi::state {
struct KvOffloadConfig {
    std::size_t gpu_budget_bytes = 0;
    std::size_t ram_budget_bytes = 0;
    std::size_t buffer_bytes = 64ULL << 20;
    std::string directory;
    bool preallocate = false;
    bool ram_preallocated = true;
    bool ssd_enabled = true;
    bool grow_ram = false;
    ::tyloi::Device device{::tyloi::DeviceType::cuda, 0};
    std::size_t gpu_hot_bytes() const { return gpu_budget_bytes - buffer_bytes; }
};

// Immutable microblocks have one native GPU hot copy. Eviction transfers to
// the shared RAM LRU; only RAM eviction writes the session-owned SSD file.
class KvOffloadStore {
  public:
    struct Block;
    using BlockPtr = std::shared_ptr<Block>;
    struct GatherLayout {
        int64_t rows, width, descriptors;
        ::tyloi::ScalarType dtype;
        std::size_t gpu_bytes() const;
        std::size_t host_bytes() const;
    };
    static GatherLayout gather_layout(int64_t rows, int64_t width, ::tyloi::ScalarType dtype, int64_t heads = 1,
                                      int64_t key_width = 0);
    std::shared_ptr<ops::KvGatherWorkspace> gather_workspace(int64_t rows, int64_t width, ::tyloi::ScalarType dtype,
                                                             int64_t heads = 1, int64_t key_width = 0,
                                                             std::uintptr_t stream = 0);
    std::shared_ptr<ops::KvGatherWorkspace> find_graph_gather(const GatherLayout& layout, std::int64_t heads = 1,
                                                              std::int64_t key_width = 0) const;
    std::size_t graph_workspace_bytes() const;
    void reclaim_idle_gathers();
    // Metal borrows this executor; it outlives the store and is active during device operations.
    explicit KvOffloadStore(state::KvOffloadConfig config, ::tyloi::Executor* executor = nullptr);
    ~KvOffloadStore();
    BlockPtr write(const ::tyloi::Tensor& rows);
    ::tyloi::Tensor read(const BlockPtr& block);
    const state::KvOffloadConfig& config() const;
    std::vector<std::pair<std::string, double>> metrics() const;
    void flush();
    void bind_budget(tyloi::engine::Budget* budget);
    void lend(tyloi::weights::Cache& cache);
    std::size_t lent_bytes() const;

  private:
    friend class KvOffloadSequence;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

class KvOffloadSequence {
  public:
    class Bookmark {
        friend class KvOffloadSequence;
        std::weak_ptr<KvOffloadStore> owner;
        std::vector<std::weak_ptr<KvOffloadStore::Block>> blocks;
        std::int64_t position = 0, width = 0, block_rows = 0;
        ScalarType dtype = kFloat16;
    };
    KvOffloadSequence(std::shared_ptr<KvOffloadStore> store, int64_t width, int64_t block_rows,
                      ::tyloi::ScalarType dtype = ::tyloi::kFloat16);
    int64_t position() const { return position_; }
    void reset();
    void truncate(int64_t position);
    void append(const ::tyloi::Tensor& rows);
    bool supports_staged_host_append(ScalarType dtype) const;
    void append_host(const ::tyloi::Tensor& rows, bool transferred_from_device = false);
    Bookmark bookmark() const;
    void restore_host(const ::tyloi::Tensor& rows, const Bookmark&);
    ::tyloi::Tensor gather(const std::vector<int64_t>& rows) const;
    // Returns compact KV rows and the corresponding remapped selections.
    std::pair<Tensor, Tensor> gather_selected(const Tensor& selections, std::uintptr_t stream,
                                              std::size_t output_row_bytes = 0) const;
    // Attention queries are independent. Bound each contiguous query window by the
    // admitted staging space, sharing rows selected by several queries in that window.
    void gather_selected_windows(const Tensor& selections, std::uintptr_t stream, std::size_t output_row_bytes,
                                 const std::function<void(Tensor rows, Tensor remapped, int64_t first)>& consume) const;
    // Shared staging is reused between completed decode graph segments. The
    // prior consumer must finish before the next call overwrites these buffers.
    void gather_into(const std::vector<int64_t>& rows, const ops::KvGatherWorkspace& workspace) const;
    struct GatherSlice {
        const KvOffloadSequence* sequence;
        std::span<const std::int64_t> rows;
        std::int64_t destination;
    };
    void gather_into(std::span<const GatherSlice> slices, const ops::KvGatherWorkspace& workspace,
                     const void* mapped_host = nullptr) const;
    std::shared_ptr<ops::KvGatherWorkspace> gather_workspace(int64_t rows, int64_t heads = 1,
                                                             int64_t key_width = 0) const {
        return store_->gather_workspace(rows, width_, dtype_, heads, key_width);
    }
    ::tyloi::Tensor range(int64_t start, int64_t count) const;
    ::tyloi::Tensor range_host(int64_t start, int64_t count) const;

  private:
    bool host_only() const;
    void append_host_only(const ::tyloi::Tensor& rows, bool from_device);
    bool truncate_host(int64_t position);
    std::size_t gather_row_limit(std::size_t output_row_bytes) const;
    std::pair<Tensor, Tensor> materialize_selection(Tensor remapped, const std::vector<int64_t>& unique,
                                                    std::uintptr_t stream, std::size_t limit) const;
    std::shared_ptr<KvOffloadStore> store_;
    int64_t width_, block_rows_, position_ = 0;
    ::tyloi::ScalarType dtype_;
    ::tyloi::TensorOptions options_;
    std::vector<KvOffloadStore::BlockPtr> blocks_;
};
} // namespace tyloi::state
