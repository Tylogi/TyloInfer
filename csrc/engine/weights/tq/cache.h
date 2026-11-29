#pragma once

#include "engine/memory/host.h"
#include "engine/weights/encoding/tq/tensor.h"
#include "engine/weights/cache/lru.h"
#include "engine/weights/cache/routed_pool.h"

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

namespace tyloi { class TqTable; }
class TqExec;
struct TrellisProjectionView;
namespace tyloi::weights {
class RoutedPinnedHost;
class RoutedDisplacements;
template<class Key> struct RoutedWorkspaceBacking;
class RoutedResidentSnapshot;
struct RoutedUploadPacket;
class RoutedUploadSlots;
struct RoutedLayerUpload;
enum class RoutedPhase;
}

// Selected weights own their backing after eviction; uploads retain host data
// until DMA completes. Cache mutation is serialized across request streams.
class TqCache final : public ::tyloi::weights::RoutedWeightPool {
public:
    TqCache(std::size_t budget, std::size_t host_budget, std::size_t process_limit,
            bool retain_all, std::shared_ptr<TqExec> exec);
    ~TqCache() override;

    std::uint64_t add(std::shared_ptr<const tyloi::TqTable>, std::int64_t rows, bool resident = false,
        std::string name = {});
    ::tyloi::DenseTensor resident_views(std::uint64_t source, int device);
    std::shared_lock<std::shared_mutex> lock_residency() const;
    std::shared_ptr<const tyloi::weights::RoutedLayerUpload> graph_upload(int device,
        std::span<const std::uint64_t> sources) const;
    void refresh_resident(const std::array<std::uint64_t, 3>& banks, int device,
        std::span<TrellisProjectionView> views, tyloi::weights::RoutedResidentSnapshot& snapshot);
    void touch_resident(const std::array<std::uint64_t, 3>& banks, int device, std::span<const std::int64_t> experts);
    std::size_t peak_expert_bytes(const std::array<std::uint64_t,3>& banks,
                                 std::span<const std::int64_t> experts);
    std::size_t refine_startup_prefill(const std::array<std::uint64_t, 3>& banks,
        std::span<const std::int64_t> ordered_ids, int device,
        std::span<const std::size_t> route_counts = {}, std::size_t prompt_rows = 0);
    struct UploadArena {
        ::tyloi::DenseTensor image;
        std::size_t used = 0;
        ::tyloi::DenseTensor host;
        // Copies or unresolved producer dependencies in the current phase.
        bool pending = false;
        ::tyloi::weights::RoutedUploadPacket* packet = nullptr;
        std::function<void(const void*, void*, std::size_t, std::shared_ptr<void>)> record_copy;
        ::tyloi::weights::RoutedUploadSlots* slots = nullptr;
        std::size_t role = 0;
        std::span<const std::int64_t> previous_experts;
    };
    std::vector<::tyloi::encoding::TqTensor> get(std::uint64_t source, const std::int64_t* ids,
        std::size_t count, int device, UploadArena* arena = nullptr, bool replay = false);
    void prepare_graph_layer(const std::array<std::uint64_t, 3>& banks, std::span<const std::int64_t> ids,
        int device, UploadArena* arena, bool replay,
        std::array<std::vector<::tyloi::encoding::TqTensor>, 3>& weights,
        const std::function<void(::tyloi::weights::RoutedPhase)>& publish);
    ::tyloi::DenseTensor views(std::uint64_t source, const std::int64_t* ids,
                                      const std::vector<::tyloi::encoding::TqTensor>& weights, int device);
    std::size_t budget() const override;
    std::size_t resident_bytes() const override;
    std::size_t cache_demand() const override;
    bool has_streamed_sources() const override { return cache_demand() != 0; }
    std::size_t lendable_bytes(int device) const;
    std::vector<std::shared_ptr<::tyloi::TensorStorage>> take_workspace(int device, std::size_t bytes);
    void return_workspace(std::optional<::tyloi::weights::WorkspaceRegions> writes = std::nullopt,
        const ::tyloi::weights::PrefillRouteJournal* hint = nullptr) override;
    void resize(std::size_t bytes, bool remember_displaced = false) override;
    void prime_sources(::tyloi::Device device, std::size_t workspace_reserve,
        const ::tyloi::weights::ExpertStartupProfile&) override;
    void reclaim(int device, std::size_t available_bytes, bool remember_displaced = false);
    std::size_t reclaim(std::size_t bytes) override;
    std::size_t reclaim_duplicates(std::size_t bytes) override;
    std::size_t share_host(std::size_t free_bytes);
    void share_host_budget(std::size_t bytes) override { share_host(bytes); }
    std::size_t lendable_bytes(::tyloi::Device device) const override { return lendable_bytes(device.index); }
    std::vector<std::shared_ptr<::tyloi::TensorStorage>> take_workspace(::tyloi::Device device, std::size_t bytes) override {
        return take_workspace(device.index, bytes);
    }
    void reclaim_device(::tyloi::Device device, std::size_t bytes, bool displaced) override {
        reclaim(device.index, bytes, displaced);
    }
    void restore_decode(::tyloi::Device device, std::size_t workspace_reserve, bool restore_displaced = false) override;
    // Decode boundary only. Replay can select experts but cannot admit a prepared group.
    bool admission_due() override;
    void admit_routes(::tyloi::Device device, std::size_t workspace_reserve) override;
    void observe_routes(const std::array<std::uint64_t,3>& banks, std::span<const std::int64_t> ids,
                        int rows, int row_offset, int row_total, int device, bool independent, bool prefill = false);
    void attach_prefill(::tyloi::weights::PrefillRouteJournal& journal) override;
    void detach_prefill(const ::tyloi::weights::PrefillRouteJournal& journal) noexcept override;
    void finish_prefill(::tyloi::weights::PrefillRouteJournal& journal,
                        std::span<const std::uint8_t> accepted) override;
    void begin_routes(int rows) override;
    void commit_routes(std::span<const std::uint8_t> keep, bool single_sequence) override;
    void discard_routes() noexcept override;
    bool set_learning(bool enabled) override;
    std::uint64_t streamed_bytes() const override;
    std::vector<std::pair<std::string, double>> metrics() const override;

private:
    struct HostAccounting;
    struct Upload;
    struct HostImage;
    struct ImageSources;
    struct Stage;
    struct HostTransfer {
        std::shared_ptr<Upload> ready;
        std::vector<std::shared_ptr<HostImage>> images;
        ~HostTransfer() noexcept;
    };
    struct DeviceKey {
        std::uint64_t image;
        int device;
        bool operator==(const DeviceKey&) const = default;
    };
    struct DeviceKeyHash {
        std::size_t operator()(const DeviceKey& key) const noexcept {
            return std::hash<std::uint64_t>{}(key.image) ^ (std::hash<int>{}(key.device) << 1);
        }
    };
    struct DeviceEntry {
        ::tyloi::encoding::TqTensor weight;
        std::shared_ptr<Upload> uploaded;
        std::size_t source_bytes = 0;
        std::size_t slot_bytes = 0;

    };
    std::vector<tyloi::weights::RoutedWorkspaceBacking<DeviceKey>> workspace_backing(int device, std::size_t minimum,
        std::size_t* capacity = nullptr) const;
    std::shared_ptr<const HostImage> workspace_source(std::uint64_t key) const;
    struct ViewTable;
    struct Routes;
    struct AdmissionChanges;
    std::optional<std::size_t> register_route_group(const std::array<std::uint64_t, 3>& sources, int device);
    bool is_retained(const DeviceKey&) const;
    struct DeviceStages {
        std::array<std::unique_ptr<Stage>, 2> stages;
        unsigned index = 0;
    };
    struct Source {
        std::shared_ptr<const tyloi::TqTable> table;
        std::int64_t rows;
        std::vector<::tyloi::encoding::TqTensor> resident;
        ::tyloi::DenseTensor resident_views;
        std::vector<std::uint64_t> changes;
        std::uint64_t revision = 0;
        std::string name;
        std::vector<std::size_t> image_bytes;
    };

    // Streams outlive every cached tensor and its final consumer fence.
    std::shared_ptr<TqExec> tq_;
    std::shared_ptr<HostAccounting> host_accounting_;
    std::unique_ptr<tyloi::weights::RoutedPinnedHost> pinned_host_;
    std::unique_ptr<tyloi::weights::RoutedDisplacements> displaced_;
    tyloi::weights::Lru<std::uint64_t, std::shared_ptr<HostImage>> host_;
    tyloi::weights::Lru<DeviceKey, DeviceEntry, DeviceKeyHash> device_;
    std::optional<std::size_t> device_budget_;
    std::optional<std::size_t> workspace_budget_;
    struct WorkspaceImages;
    std::unique_ptr<WorkspaceImages> workspace_images_;
    std::unique_ptr<Routes> routes_;
    ::tyloi::weights::PrefillRouteJournal* prefill_ = nullptr;
    bool learning_ = true;
    std::unordered_map<std::uint64_t, std::vector<ViewTable>> view_tables_;
    std::size_t payload_bytes_ = 0, resident_bound_ = 0, process_host_limit_ = 0;
    std::size_t predictor_resident_bytes_ = 0;
    std::size_t ordinary_host_limit_;
    std::uint64_t source_reads_ = 0, source_batches_ = 0;
    std::vector<Source> sources_;
    mutable std::mutex mutex_;
    mutable std::shared_mutex residency_;
    std::uint64_t resident_revision_ = 0;
    std::unordered_map<int, DeviceStages> stages_;
    std::list<HostTransfer> host_transfers_;
    std::uint64_t calls_ = 0, gpu_hits_ = 0, host_hits_ = 0, source_bytes_ = 0, transfer_bytes_ = 0;
    std::uint64_t direct_transfer_bytes_ = 0, direct_batch_ranges_ = 0;
    std::uint64_t route_admit_groups_ = 0, route_admit_images_ = 0, route_admit_bytes_ = 0;
    std::uint64_t route_admit_skips_ = 0, route_admit_failures_ = 0;
    std::uint64_t demoted_bytes_ = 0;
    double fetch_ms_ = 0, upload_submit_ms_ = 0, demotion_ms_ = 0;
    bool profile_;

    std::shared_ptr<HostImage> allocate_host_image(int device, std::size_t bytes, std::size_t wire_bytes,
        bool allow_pinned, bool allow_growth, std::size_t reserve);
    std::shared_ptr<HostImage> load_host_image(int device, std::span<const std::uint8_t> wire,
        bool allow_pinned, bool allow_growth, std::size_t reserve);
    std::shared_ptr<HostImage> lookup_host_image(std::uint64_t key);
    std::size_t physical_host_bytes() const noexcept;
    std::size_t reclaim_host_locked(std::size_t bytes, bool duplicates_only = false);
    std::size_t reserve_host_headroom_locked(std::size_t bytes);
    std::size_t reserve_host_locked(std::size_t bytes);
    bool admit_host_locked(std::size_t reserve) const;
    void record_resident_change(const DeviceKey& key);
    void erase_device(const DeviceKey& key);
    void evict_device_image(const DeviceKey& key);
    void evict_device(DeviceKey key, bool remember_displaced = false,
        tyloi::weights::PrefillRouteJournal* prompt = nullptr);
    void trim_device(std::size_t bytes, bool protect = false, bool remember_displaced = false);
    bool reserve_device(std::size_t bytes, int device);
    bool adapt_routes(bool prefill);
    void admit_live_routes(int device, std::size_t workspace_reserve,
        bool boundary = false, bool restore_displaced = false);
    ImageSources snapshot_sources(std::uint64_t source, std::span<const std::int64_t> experts, int device,
        bool direct, std::vector<::tyloi::encoding::TqTensor> retained = {});
    void read_sources(ImageSources& sources, std::span<const std::int64_t> experts);
    std::vector<::tyloi::encoding::TqTensor> get_locked(std::uint64_t source,const std::int64_t* ids,
        std::size_t count,int device,bool demand=true,UploadArena* arena=nullptr,bool allow_admission=true,
        ImageSources* prepared=nullptr);
    void report() const;
    void upload(const ::tyloi::DenseTensor&, std::span<const std::uint8_t>);
};
