#pragma once

#include "engine/memory/host.h"
#include "engine/tensor/encoding/tq/tensor.h"
#include "engine/backends/cuda/executor/residency/pool.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/tensor/encoding/readers/tq_rows.h"

#include <array>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tyloi {
class Residency;
}
namespace tyloi::encoding {
class TqTable;
}
class TqExec;
struct TrellisProjectionView;
namespace tyloi::weights {
class RoutedPinnedHost;
class RoutedDisplacements;
template <class Key> struct RoutedWorkspaceBacking;
class RoutedResidentSnapshot;
struct RoutedUploadPacket;
class RoutedUploadSlots;
struct RoutedLayerUpload;
enum class RoutedPhase;
} // namespace tyloi::weights

// Selected weights own their backing after eviction; uploads retain host data
// until DMA completes. Cache mutation is serialized across request streams.
class TqCache final : public ::tyloi::weights::RoutedWeightPool {
  public:
    TqCache(std::size_t budget, std::size_t host_budget, std::size_t process_limit, bool retain_all,
            std::shared_ptr<TqExec> exec);
    explicit TqCache(std::shared_ptr<tyloi::weights::RoutedExpertCache> storage, std::shared_ptr<TqExec> exec);
    ~TqCache() override;

    const tyloi::weights::RoutedExpertBank* expert_images(std::uint64_t source, int device) {
        return bank(source, device).get();
    }
    tyloi::encoding::TqTensor view_image(std::uint64_t source, std::int64_t expert,
                                         const tyloi::tensor::DenseTensor& image) const;

    std::uint64_t add(std::shared_ptr<const tyloi::encoding::TqTable>, std::int64_t rows, bool resident = false,
                      std::string name = {}, bool host_only = false);
    tyloi::tensor::DenseTensor resident_views(std::uint64_t source, int device,
                                              std::span<const tyloi::tensor::DenseTensor> images = {});
    std::shared_lock<std::shared_mutex> lock_residency() const;
    std::shared_ptr<const tyloi::weights::RoutedLayerUpload> graph_upload(int device,
                                                                          std::span<const std::uint64_t> sources) const;
    void refresh_resident(const std::array<std::uint64_t, 3>& banks, int device, std::span<TrellisProjectionView> views,
                          tyloi::weights::RoutedResidentSnapshot& snapshot);
    void touch_resident(const std::array<std::uint64_t, 3>& banks, int device, std::span<const std::int64_t> experts);
    std::size_t peak_expert_bytes(const std::array<std::uint64_t, 3>& banks, std::span<const std::int64_t> experts);
    std::size_t refine_startup_prefill(const std::array<std::uint64_t, 3>& banks,
                                       std::span<const std::int64_t> ordered_ids, int device,
                                       std::span<const std::size_t> route_counts = {}, std::size_t prompt_rows = 0);
    struct UploadArena {
        tyloi::tensor::DenseTensor image;
        std::size_t used = 0;
        tyloi::tensor::DenseTensor host;
        // Copies or unresolved producer dependencies in the current phase.
        bool pending = false;
        ::tyloi::weights::RoutedUploadPacket* packet = nullptr;
        std::function<void(const void*, void*, std::size_t, std::shared_ptr<void>)> record_copy;
        ::tyloi::weights::RoutedUploadSlots* slots = nullptr;
        std::size_t role = 0;
        std::span<const std::int64_t> previous_experts;
        std::array<tyloi::weights::RoutedUploadSlots*, 3> projection_slots{};
    };
    std::vector<::tyloi::encoding::TqTensor> get(std::uint64_t source, const std::int64_t* ids, std::size_t count,
                                                 int device, UploadArena* arena = nullptr, bool replay = false);
    void prepare_graph_layer(const std::array<std::uint64_t, 3>& banks, std::span<const std::int64_t> ids, int device,
                             UploadArena* arena, bool replay,
                             std::array<std::vector<::tyloi::encoding::TqTensor>, 3>& weights,
                             const std::function<void(::tyloi::weights::RoutedPhase)>& publish);
    tyloi::tensor::DenseTensor views(std::uint64_t source, const std::int64_t* ids,
                                     const std::vector<::tyloi::encoding::TqTensor>& weights, int device);
    std::size_t budget() const override;
    std::size_t resident_bytes() const override;
    std::size_t cache_demand() const override;
    std::size_t uncovered_bytes(tyloi::tensor::Device device) const override;
    void require_resident(tyloi::tensor::Device device) override;
    bool has_streamed_sources() const override { return cache_demand() != 0; }
    std::size_t lendable_bytes(int device) const;
    std::vector<std::shared_ptr<tyloi::tensor::TensorStorage>> take_workspace(int device, std::size_t bytes);
    void return_workspace(std::optional<::tyloi::weights::WorkspaceRegions> writes = std::nullopt,
                          const ::tyloi::weights::PrefillRouteJournal* hint = nullptr) override;
    void resize(std::size_t bytes, bool remember_displaced = false) override;
    void prime_sources(tyloi::tensor::Device device, std::size_t workspace_reserve,
                       const ::tyloi::weights::ExpertStartupProfile&) override;
    void reclaim(int device, std::size_t available_bytes, bool remember_displaced = false);
    std::size_t reclaim(std::size_t bytes) override;
    std::size_t reclaim_duplicates(std::size_t bytes) override;
    std::size_t share_host(std::size_t free_bytes);
    void share_host_budget(std::size_t bytes) override { share_host(bytes); }
    std::size_t lendable_bytes(tyloi::tensor::Device device) const override { return lendable_bytes(device.index); }
    std::vector<std::shared_ptr<tyloi::tensor::TensorStorage>> take_workspace(tyloi::tensor::Device device,
                                                                              std::size_t bytes) override {
        return take_workspace(device.index, bytes);
    }
    void reclaim_device(tyloi::tensor::Device device, std::size_t bytes, bool displaced) override {
        reclaim(device.index, bytes, displaced);
    }
    void restore_decode(tyloi::tensor::Device device, std::size_t workspace_reserve,
                        bool restore_displaced = false) override;
    // Decode boundary only. Replay can select experts but cannot admit a prepared group.
    bool admission_due() override;
    void admit_routes(tyloi::tensor::Device device, std::size_t workspace_reserve) override;
    void observe_routes(const std::array<std::uint64_t, 3>& banks, std::span<const std::int64_t> ids, int rows,
                        int row_offset, int row_total, int device, bool independent, bool prefill = false);
    void attach_prefill(::tyloi::weights::PrefillRouteJournal& journal) override;
    void detach_prefill(const ::tyloi::weights::PrefillRouteJournal& journal) noexcept override;
    void finish_prefill(::tyloi::weights::PrefillRouteJournal& journal,
                        std::span<const std::uint8_t> accepted) override;
    void begin_routes(int rows) override;
    void commit_routes(std::span<const std::uint8_t> keep, bool single_sequence) override;
    void discard_routes() noexcept override;
    bool set_learning(bool enabled) override;
    void begin_route_warmup() override;
    void end_route_warmup() noexcept override;
    std::uint64_t streamed_bytes() const override;
    ::tyloi::weights::RoutedTimings timings() const override;
    std::vector<std::pair<std::string, double>> metrics() const override;

  private:
    friend class tyloi::Residency;
    std::size_t source_registration_count();
    void rollback_source_registrations(std::size_t first) noexcept;
    struct Source;
    struct ViewTable;
    std::shared_ptr<tyloi::weights::RoutedExpertCache> storage_;
    std::shared_ptr<TqExec> tq_;
    std::vector<std::shared_ptr<Source>> sources_;
    std::unordered_map<std::uint64_t, std::vector<ViewTable>> view_tables_;
    std::mutex mutex_;
    bool automatic_budget_ = false;
    std::shared_ptr<Source> source(std::uint64_t id) const;
    std::shared_ptr<tyloi::weights::RoutedExpertBank> bank(std::uint64_t id, int device);
    std::array<const tyloi::weights::RoutedExpertBank*, 3> banks(const std::array<std::uint64_t, 3>&, int device);
    void upload(const tyloi::tensor::DenseTensor&, std::span<const std::uint8_t>);
};
