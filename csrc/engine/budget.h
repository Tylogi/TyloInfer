#pragma once

#include "engine/generation/policy.h"
#include "engine/generation/prefill/budget.h"
#include "engine/executor.h"
#include "engine/memory/policy.h"
#include "engine/residency.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>
#include <utility>

namespace tyloi {
struct Workspace;
}
namespace tyloi::state {
class Sessions;
}
namespace tyloi::weights {
class Loan;
class Memory;
} // namespace tyloi::weights
namespace tyloi::engine {
struct SessionCommand;
struct SessionResult;

class Budget {
  public:
    static memory::KvPlacement place_kv(const memory::KvOptions& options, const memory::KvDemand& demand,
                                        std::size_t available, ::tyloi::Residency& cache);
    Budget(::tyloi::Executor& executor, ::tyloi::weights::Memory& weight_memory, state::Sessions& cache,
           tensor::Device primary);
    ~Budget();
    Budget(const Budget&) = delete;
    Budget& operator=(const Budget&) = delete;

    // Referenced owners outlive Budget; bind within their execution scope and unbind before retirement.
    void unbind() noexcept;
    void bind_dense_graph_retirement(std::function<bool()> retire);
    void bind_indexer_spill(std::function<std::size_t(tensor::Device, std::size_t)> spill);
    void bind_idle_graph_release(std::function<bool(tensor::Device)> release);
    bool retire_borrowed_dense_graphs();
    void restore_dense(tensor::Device device, std::size_t reserve, std::uint64_t borrowed_after = 0);
    void restore_dense(tensor::Device device, std::span<const std::pair<tensor::Device, std::size_t>> growth);

    class Change {
      public:
        Change(const Change&) = delete;
        Change& operator=(const Change&) = delete;
        engine::SessionResult apply();

      private:
        friend class Budget;
        Change(Budget&, const engine::SessionCommand&);
        Budget& budget_;
        std::size_t bytes, requested_weights, limit, dense, minimum;
        std::size_t previous_limit, previous_experts, before;
    };

    // Create to validate, then retire State and apply once in the same quiescent owner scope.
    // Budget must outlive Change.
    Change change(const engine::SessionCommand& command);

    std::size_t resident() const noexcept { return resident_budget_; }
    std::size_t weights() const noexcept { return weight_budget_; }
    // Call within the owner's execution scope.
    void reclaim(std::size_t bytes);
    void reclaim_kv(tensor::Device device, std::size_t bytes);
    void reserve_kv(tensor::Device device, std::size_t bytes, bool prefill = false);
    void reserve_ram(std::size_t bytes);
    void reserve_host_pinning(tensor::Device device, std::size_t bytes);
    std::size_t reclaim_host_pinning(std::size_t bytes);
    /** Relieve immediate host pressure before compacting live KV. */
    void reclaim_ram_to(std::size_t available);
    std::size_t reclaim_ram_capacity_to(std::size_t available);
    /** Keep capacity available for active RAM KV workers until they release it. */
    void share_ram(const void* worker, std::size_t bytes);
    void reserve(std::span<const std::pair<tensor::Device, std::size_t>> growth, bool prefill = false);
    void reserve_graph(std::span<const std::pair<tensor::Device, std::size_t>> growth, bool measured = false,
                       std::span<const std::pair<tensor::Device, std::size_t>> pinned_growth = {});
    bool place_graph_snapshots(std::span<const std::pair<tensor::Device, std::size_t>> growth);
    void workspace(tensor::Device device, std::size_t bytes);
    void borrow_dense_workspace(tensor::Device device, std::size_t bytes,
                                const std::filesystem::path& paused_spill_directory = {});
    std::int64_t tiled_workspace(tensor::Device device, weights::Loan& loan, const Workspace& request,
                                 bool allow_dense_loan = true);
    struct BatchWorkspace {
        std::size_t bytes = 0;
        std::size_t ordinary_bytes = 0;
        bool borrow = false;
    };
    std::size_t batch_prefill_floor(std::size_t state_growth, bool allow_borrow) const;
    PrefillChunk batch(tensor::Device device, std::size_t row_bytes, PrefillChunk chunk,
                       const std::function<PrefillWorkspaceBytes(std::int64_t)>& demand, bool allow_borrow,
                       BatchWorkspace* admitted_workspace = nullptr);
    void open_batch_workspace(tensor::Device device, const BatchWorkspace&, weights::Loan&);
    void request(tensor::Device device, bool retire_decode);
    bool retained_prefill(std::size_t tokens, bool resumed) const;
    std::int64_t prefill(std::size_t tokens, std::int64_t limit, std::size_t row_bytes, bool resumed, bool automatic,
                         bool allow_borrow = false);
    std::int64_t chunk(tensor::Device device, std::size_t tokens, std::int64_t limit, std::size_t row_bytes,
                       bool resumed, bool automatic, bool allow_borrow = false);
    bool snapshot(tensor::Device device, std::size_t bytes, std::size_t peak);

  private:
    void reserve_growth(std::span<const std::pair<tensor::Device, std::size_t>> growth, bool prefill, bool measured);
    ::tyloi::Executor::Memory memory(tensor::Device device) const;
    std::size_t trim_prefix(std::size_t bytes, tensor::Device device);
    void prefill_workspace(tensor::Device device, std::size_t bytes);
    ::tyloi::Executor& executor_;
    ::tyloi::weights::Memory& weight_memory_;
    state::Sessions& cache_;
    tensor::Device primary_;
    bool shared_memory_ = false;
    std::size_t resident_budget_ = 0;
    std::size_t weight_budget_ = 0;
    std::size_t initial_expert_budget_ = 0;
    std::size_t allocation_ceiling_ = 0;
    std::unordered_map<const void*, std::size_t> ram_shares_;
    std::function<bool()> retire_dense_graphs_;
    std::function<std::size_t(tensor::Device, std::size_t)> spill_indexer_;
    std::function<bool(tensor::Device)> release_idle_graph_;
    bool release_idle_graph(tensor::Device device, std::size_t bytes);
};

} // namespace tyloi::engine
