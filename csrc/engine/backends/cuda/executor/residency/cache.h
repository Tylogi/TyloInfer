#pragma once

#include "engine/memory/host.h"
#include "engine/weights/moe/lru.h"
#include "engine/backends/cuda/executor/residency/pool.h"
#include "engine/backends/cuda/executor/residency/bank.h"
#include "engine/weights/source/source.h"

#include <array>
#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tyloi {
class Residency;
}

namespace tyloi::cuda {
class Event;
class Stream;
class StreamHandle;
} // namespace tyloi::cuda

namespace tyloi::weights {

struct RoutedUpload;
struct RoutedImages;
struct ExpertStartupProfile;
class PrefillHostPacket;
class PrefillHostPackets;
class RoutedResidentSnapshot;
struct RoutedLayerUpload;
class RoutedPinnedHost;
class RoutedDisplacements;
class RoutedUploadSlots;
template <class Key> struct RoutedWorkspaceBacking;
template <class Key> class RoutedBackupPlan;
enum class RoutedPhase;

class RoutedExpertCache final : public RoutedWeightPool {
  public:
    RoutedExpertCache(std::size_t device_bytes, std::size_t host_bytes, std::size_t host_limit,
                      std::size_t pinned_limit = SIZE_MAX);
    ~RoutedExpertCache() override;
    std::uint32_t register_source(const std::shared_ptr<RoutedExpertBank>& bank, weights::Source::TensorReader read,
                                  weights::Source::TensorBatchReader read_batch, bool permanent = false,
                                  const std::function<void()>& prepare_views = {});
    RoutedImages prepare(const RoutedExpertBank& bank, std::span<const std::int64_t> ids,
                         const RoutedUpload* graph_upload = nullptr, bool admit = true);
    RoutedImages prepare_prefill_group(const RoutedExpertBank& bank, std::span<const std::int64_t> ids);
    // The replay holds a shared residency lease until the last consumer.
    // The final bank is prepared after publishing the earlier banks.
    void prepare_graph_layer(RoutedBanks banks, std::span<const std::int64_t> ids,
                             std::span<const std::int64_t> resident_ids, std::span<const RoutedUpload* const> uploads,
                             std::span<RoutedImages> prepared, const std::function<void(RoutedPhase)>& publish);
    std::array<std::shared_ptr<const std::byte>, 3> retain_ram_expert(RoutedBanks banks, std::int64_t expert,
                                                                      std::size_t& pageable_bytes);
    std::size_t graph_transfer_bytes(RoutedBanks banks, std::span<const std::int64_t> ids,
                                     std::span<RoutedUploadSlots> slots = {});
    // A defined destination lends transient storage for misses. An empty view
    // keeps normal admission. The caller orders arena reuse after compute.
    RoutedImages prepare_on_stream(const RoutedExpertBank& bank, std::span<const std::int64_t> ids,
                                   const tensor::DenseTensor& destination, const cuda::StreamHandle& upload,
                                   PrefillHostPacket* host_packet = nullptr, std::span<const std::size_t> packed = {});
    struct StagedPrefill {
        std::shared_ptr<PrefillHostPacket> packet;
        std::vector<std::size_t> packed;
    };
    StagedPrefill stage_prefill(const RoutedExpertBank& bank, std::span<const std::int64_t> ids);
    std::size_t refine_startup_prefill(RoutedBanks banks, std::span<const std::int64_t> ordered_ids,
                                       std::span<const std::size_t> route_counts = {}, std::size_t prompt_rows = 0);
    std::size_t resident_bytes() const override;
    void record_graph_packing(std::uint64_t nanoseconds);
    enum class ResidentViewAvailability { none, fixed, reclaimable };
    enum class ResidentViewContents { addresses, images };
    struct ResidentViews {
        std::array<tensor::DenseTensor, 3> addresses;
        std::array<std::vector<tensor::DenseTensor>, 3> images;
        std::shared_ptr<const bool> residency;
        ResidentViewAvailability availability = ResidentViewAvailability::none;
    };
    ResidentViewAvailability resident_view_availability(RoutedBanks banks) const;
    ResidentViews pin_resident_views(RoutedBanks banks,
                                     ResidentViewContents contents = ResidentViewContents::addresses);
    bool prepare_resident_batch(RoutedBanks banks, std::span<const std::int64_t> ids,
                                std::span<const std::span<std::uint64_t>> addresses, std::span<RoutedImages> prepared);
    std::shared_lock<std::shared_mutex> lock_residency() const;
    std::shared_ptr<const RoutedLayerUpload> graph_upload(int device, std::span<const std::uint64_t> sources) const;
    void refresh_resident(RoutedBanks banks, std::span<std::uint64_t> addresses, RoutedResidentSnapshot& snapshot);
    void visit_resident(RoutedBanks banks, RoutedResidentSnapshot& snapshot,
                        const std::function<void(std::size_t, std::size_t, const tensor::DenseTensor*)>& publish);
    void observe_routes(RoutedBanks banks, const tensor::DenseTensor& ids, int row_offset, int row_total, bool prefill,
                        std::int64_t visit, std::int64_t visits);
    void attach_prefill(PrefillRouteJournal& journal) override;
    void detach_prefill(const PrefillRouteJournal& journal) noexcept override;
    void finish_prefill(PrefillRouteJournal& journal, std::span<const std::uint8_t> accepted) override;
    void begin_routes(int rows) override;
    void commit_routes(std::span<const std::uint8_t> keep, bool single_sequence) override;
    void discard_routes() noexcept override;
    bool set_learning(bool enabled) override;
    bool learning_enabled() const;
    bool cpu_cost_learning_enabled() const;
    void record_cpu_execution(std::size_t experts, std::uint64_t nanoseconds) noexcept;
    void record_cpu_observation(bool valid, std::uint64_t extra_wait_nanoseconds = 0,
                                bool gpu_waiting = false) noexcept;
    void begin_route_warmup() override;
    void end_route_warmup() noexcept override;
    bool admission_due() override;
    void admit_routes(tensor::Device device, std::size_t workspace_reserve) override;
    void prime_sources(tensor::Device device, std::size_t workspace_reserve, const ExpertStartupProfile&) override;
    void restore_decode(tensor::Device device, std::size_t workspace_reserve, bool restore_displaced) override;
    void resize(std::size_t bytes, bool remember_displaced = false) override;
    void reclaim_device(tensor::Device device, std::size_t available, bool remember_displaced = false) override;
    std::size_t lendable_bytes(tensor::Device device) const override;
    std::vector<std::shared_ptr<tensor::TensorStorage>> take_workspace(tensor::Device device,
                                                                       std::size_t bytes) override;
    void return_workspace(std::optional<WorkspaceRegions> writes, const PrefillRouteJournal* hint = nullptr) override;
    void share_host(std::size_t available);
    void share_host_budget(std::size_t bytes) override { share_host(bytes); }
    std::size_t reclaim(std::size_t bytes) override;
    std::size_t reclaim_duplicates(std::size_t bytes) override;
    std::size_t reclaim_pinned(std::size_t bytes);
    std::size_t pinned_expert_bytes() const;
    std::size_t budget() const override;
    std::size_t cache_demand() const override;
    std::size_t uncovered_bytes(tensor::Device device) const override;
    void require_resident(tensor::Device device) override;
    bool has_streamed_sources() const override { return host_routes_required(); }
    bool host_routes_required() const;
    std::uint64_t streamed_bytes() const override;
    RoutedTimings timings() const override;
    std::vector<std::pair<std::string, double>> metrics() const override;
    ExpertActivitySnapshot expert_activity() const override;

  private:
    struct UploadCompletion {
        std::shared_ptr<cuda::Event> ready;
        std::shared_ptr<const RoutedLayerUpload> exchange;
        bool pending(bool query, bool consumer = false);
    };
    struct DeviceImage {
        tensor::DenseTensor tensor;
        std::shared_ptr<UploadCompletion> completion;
        std::size_t capacity = 0;
        std::size_t slot_capacity() const { return capacity ? capacity : tensor.nbytes(); }
        tensor::DenseTensor slot() const {
            if (!capacity)
                return tensor;
            const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(capacity)};
            return tensor::DenseTensor(
                tensor.storage(),
                tensor::make_contiguous_view(tensor.data_ptr(), shape, tensor::kUInt8, tensor.device()),
                tensor.byte_offset());
        }
    };
    struct HostImage;
    struct ImageSources;
    struct AdmissionChanges;
    ResidentViewAvailability resident_view_availability_locked(RoutedBanks banks, ResidentViews* views) const;
    enum class ImageUse { demand, prefill_group, prime_host, prime_device, transient };
    enum class HostPin { none, reuse, grow };
    void use_device_image(const RoutedExpertBank&, std::int64_t id, std::size_t index, const DeviceImage&,
                          const RoutedUpload*, RoutedImages&, std::optional<bool>& query_events);
    ImageSources snapshot_sources(const RoutedExpertBank&, std::span<const std::int64_t>, const RoutedUpload*,
                                  RoutedImages&, bool preserve_residents, std::optional<bool>& query_events);
    void read_missing_images(const RoutedExpertBank&, std::span<const std::int64_t>, ImageSources&, bool serving_graph,
                             bool scratch_upload = false, ImageUse use = ImageUse::demand);
    void prepare_graph_upload(const RoutedExpertBank&, std::span<const std::int64_t>, const RoutedUpload&,
                              ImageSources&, std::span<std::size_t> uploads, RoutedImages&);
    bool refresh_retention();
    void exchange_prefill_slots(RoutedBanks, std::span<const std::int64_t> ordered_ids,
                                std::span<const std::size_t> route_counts, std::size_t prompt_rows);
    void exchange_resident_slots(tensor::Device, std::size_t workspace_reserve, bool boundary = false,
                                 bool restore_displaced = false);
    RoutedImages prepare_images(const RoutedExpertBank&, std::span<const std::int64_t>, const RoutedUpload*,
                                ImageUse use = ImageUse::demand, const tensor::DenseTensor* prefill = nullptr,
                                const cuda::StreamHandle* upload = nullptr, PrefillHostPacket* host_packet = nullptr,
                                std::span<const std::size_t> packed = {},
                                std::span<const tensor::DenseTensor> slots = {});
    void record_resident_change(std::uint64_t key);
    void release_mirrors_if_resident();
    bool recoverable_device(std::uint64_t key, bool grouped) const;
    bool preserve_device_source(std::uint64_t key, const DeviceImage& image,
                                const std::unordered_set<std::uint64_t>& protected_keys,
                                RoutedBackupPlan<std::uint64_t>* backups = nullptr);
    void evict_device(std::uint64_t key, bool remember_displaced = false, PrefillRouteJournal* prompt = nullptr,
                      bool preserve_source = true, RoutedBackupPlan<std::uint64_t>* backups = nullptr);
    void trim_device(std::size_t bytes, bool remember_displaced = false);
    std::size_t uncovered_bytes_locked() const;
    std::unordered_set<std::uint64_t> retained_source_keys() const;
    std::size_t uncovered_bytes_locked(tensor::Device device) const;
    void set_device_limit(std::size_t bytes, bool remember_displaced = false);
    std::vector<RoutedWorkspaceBacking<std::uint64_t>> workspace_backing(tensor::Device, std::size_t minimum,
                                                                         std::size_t* capacity = nullptr) const;
    std::shared_ptr<const HostImage> workspace_source(std::uint64_t key) const;
    struct Routes;
    struct Reader {
        std::weak_ptr<const RoutedExpertBank> bank;
        weights::Source::TensorReader read;
        weights::Source::TensorBatchReader read_batch;
        std::uint64_t revision = 0;
        std::vector<std::uint64_t> changed;
        std::vector<Lru<std::uint64_t, DeviceImage>::Lookup> recency;
        // Required RAM sources share this cache's accounting and DMA leases.
        std::vector<std::shared_ptr<const HostImage>> fixed_host;
        std::size_t source_bytes = 0;
        std::size_t permanent_bytes = 0;
        std::size_t device_demand = 0;
        std::size_t device_images = 0;
        std::size_t host_only_bytes = 0;
        std::size_t host_cap_reduction = 0;
        bool host_routes_required = false;
    };
    friend class ::tyloi::Residency;
    std::size_t begin_source_registration();
    void commit_source_registration(std::size_t first, bool required, std::size_t workspace);
    void prime_registered_sources(tensor::Device, std::size_t workspace, const ExpertStartupProfile&, std::size_t first,
                                  bool seed_routes);
    std::size_t source_registration_count() const;
    void rollback_source_registrations(std::size_t first) noexcept;
    struct HostImage {
        tensor::DenseTensor tensor;
        const std::byte* mapped;
        std::shared_ptr<std::atomic_size_t> physical;
        HostImage(tensor::DenseTensor tensor, std::shared_ptr<std::atomic_size_t> physical,
                  const std::byte* mapped = nullptr);
        ~HostImage();
    };
    std::shared_ptr<HostImage> allocate_host_image(tensor::Device, std::size_t bytes, HostPin pin, bool locked = false);
    std::shared_ptr<const HostImage> fixed_host_image(std::uint64_t key) const;
    std::shared_ptr<const HostImage>
    lookup_host_image(std::uint64_t key, std::vector<std::shared_ptr<const RoutedLayerUpload>>* dependencies = nullptr);
    void pin_graph_sources(const RoutedExpertBank&, std::span<const std::int64_t> ids, ImageSources&);
    void pin_graph_sources(std::span<const RoutedExpertBank* const>, std::span<const std::int64_t> ids,
                           std::span<ImageSources>, std::span<const RoutedUpload* const> uploads);
    std::size_t reclaim_upload_packets(std::size_t bytes);
    std::size_t compact_pinned(std::size_t bytes);
    std::size_t reclaim_host_locked(std::size_t bytes, bool duplicates_only);
    std::size_t evacuate_host(std::size_t bytes, bool& interrupted);
    struct Upload {
        tensor::DenseTensor packet;
        std::shared_ptr<cuda::Event> ready;
        std::shared_ptr<const RoutedLayerUpload> exchange;
        std::vector<std::shared_ptr<const HostImage>> sources;
        bool idle() const;
        void wait() const;
    };
    mutable std::shared_mutex residency_;
    mutable std::mutex mutex_;
    std::mutex staging_mutex_;
    // Image leases can outlive the cache without retaining the cache itself.
    std::shared_ptr<std::atomic_size_t> host_physical_ = std::make_shared<std::atomic_size_t>(0);
    // A full prefill wave can have Gate, Up and Down packets in flight.
    std::array<Upload, 3> staging_;
    std::unordered_map<int, std::shared_ptr<cuda::Stream>> readback_streams_;
    std::unique_ptr<PrefillHostPackets> prefill_packets_;
    std::unique_ptr<RoutedPinnedHost> pinned_;
    std::unique_ptr<RoutedDisplacements> displaced_;
    Lru<std::uint64_t, std::shared_ptr<const HostImage>> host_;
    Lru<std::uint64_t, DeviceImage> device_;
    std::optional<std::uint64_t> pinned_reuse_cursor_;
    struct WorkspaceImages;
    std::unique_ptr<WorkspaceImages> workspace_images_;
    std::optional<std::size_t> workspace_budget_;
    std::size_t host_limit_, ordinary_host_budget_, source_bytes_ = 0, permanent_bytes_ = 0;
    std::size_t device_demand_ = 0, device_image_count_ = 0;
    std::size_t host_only_bytes_ = 0, reserved_host_bytes_ = 0;
    std::vector<Reader> sources_;
    std::unordered_set<int> resident_required_;
    std::optional<std::size_t> source_registration_first_;
    std::unordered_set<int> source_registration_required_;
    std::unique_ptr<Routes> routes_;
    std::shared_ptr<const bool> fixed_graph_views_ = std::make_shared<const bool>(true);
    PrefillRouteJournal* prefill_ = nullptr;
    bool learning_ = true;
    bool cpu_cost_learning_ = true;
    std::size_t route_warmup_depth_ = 0;
    bool host_routes_required_ = false;
    std::uint64_t resident_revision_ = 0, resident_graph_batches_ = 0;
    std::uint64_t staging_waits_ = 0, direct_upload_bytes_ = 0;
    std::uint64_t fetched_ = 0, reads_ = 0, transferred_ = 0, device_hits_ = 0, host_hits_ = 0;
    std::uint64_t restored_bytes_ = 0;
    std::uint64_t exchanged_bytes_ = 0;
    std::uint64_t host_evacuated_bytes_ = 0, host_evacuated_images_ = 0;
    std::uint64_t unique_d2h_bytes_ = 0, unique_d2h_copies_ = 0, unique_d2h_ns_ = 0;
    std::uint64_t graph_packed_bytes_ = 0, graph_direct_bytes_ = 0, graph_packing_ns_ = 0;
    // Graph service owns the observations. Recording needs neither a cache
    // lock nor a retained replay/Graph owner.
    std::atomic<std::uint64_t> cpu_experts_{0}, cpu_math_ns_{0}, cpu_math_batches_{0};
    std::atomic<std::uint64_t> cpu_extra_wait_ns_{0}, cpu_observation_samples_{0};
    std::atomic<std::uint64_t> cpu_observation_skipped_samples_{0}, cpu_gpu_wait_samples_{0};
};

} // namespace tyloi::weights
