#pragma once

#include "engine/memory/host.h"
#include "engine/weights/cache/lru.h"
#include "engine/weights/cache/routed_pool.h"
#include "engine/weights/moe/ggml_bank.h"
#include "engine/weights/source/source.h"

#include <array>
#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tyloi::cuda { class Event; class Stream; class StreamHandle; }

namespace tyloi::weights {

struct GgmlUpload;
struct PreparedExperts;
struct ExpertStartupProfile;
class PrefillHostPacket;
class PrefillHostPackets;
class RoutedResidentSnapshot;
struct RoutedLayerUpload;
class RoutedPinnedHost;
class RoutedDisplacements;
template<class Key> struct RoutedWorkspaceBacking;
enum class RoutedPhase;

class GgmlExpertCache final : public RoutedWeightPool {
public:
    GgmlExpertCache(std::size_t device_bytes, std::size_t host_bytes, std::size_t host_limit);
    ~GgmlExpertCache() override;
    std::uint32_t register_source(const std::shared_ptr<const GgmlExpertBank>& bank,
        source::Source::TensorReader read, source::Source::TensorBatchReader read_batch);
    PreparedExperts prepare(const GgmlExpertBank& bank, std::span<const std::int64_t> ids,
        const GgmlUpload* graph_upload = nullptr);
    PreparedExperts prepare_prefill_group(const GgmlExpertBank& bank, std::span<const std::int64_t> ids);
    // The replay holds a shared residency lease until the last consumer.
    // The final bank is prepared after publishing the earlier banks.
    void prepare_graph_layer(std::span<const GgmlExpertBank* const> banks,
        std::span<const std::int64_t> ids, std::span<const std::int64_t> resident_ids,
        std::span<const GgmlUpload* const> uploads,
        std::span<PreparedExperts> prepared, const std::function<void(RoutedPhase)>& publish);
    std::array<std::shared_ptr<const std::byte>, 3> retain_ram_expert(
        const std::array<const GgmlExpertBank*, 3>& banks, std::int64_t expert, std::size_t& pageable_bytes);
    // A defined destination lends transient storage for misses. An empty view
    // keeps normal admission. The caller orders arena reuse after compute.
    PreparedExperts prepare_on_stream(const GgmlExpertBank& bank, std::span<const std::int64_t> ids,
        const DenseTensor& destination, const cuda::StreamHandle& upload,
        PrefillHostPacket* host_packet = nullptr, std::span<const std::size_t> packed = {});
    struct StagedPrefill {
        std::shared_ptr<PrefillHostPacket> packet;
        std::vector<std::size_t> packed;
    };
    StagedPrefill stage_prefill(const GgmlExpertBank& bank, std::span<const std::int64_t> ids);
    std::size_t refine_startup_prefill(std::span<const GgmlExpertBank* const> banks,
        std::span<const std::int64_t> ordered_ids, std::span<const std::size_t> route_counts = {},
        std::size_t prompt_rows = 0);
    std::size_t resident_bytes() const override;
    void record_graph_packing(std::uint64_t nanoseconds);
    struct ResidentViews {
        std::array<DenseTensor, 3> addresses;
        std::vector<DenseTensor> images;
        std::shared_ptr<const bool> residency;
    };
    ResidentViews pin_resident_views(std::span<const GgmlExpertBank* const> banks);
    bool prepare_resident_batch(std::span<const GgmlExpertBank* const> banks,
        std::span<const std::int64_t> ids, std::span<const std::span<std::uint64_t>> addresses,
        std::span<PreparedExperts> prepared);
    std::shared_lock<std::shared_mutex> lock_residency() const;
    std::shared_ptr<const RoutedLayerUpload> graph_upload(int device, std::span<const std::uint64_t> sources) const;
    void refresh_resident(std::span<const GgmlExpertBank* const> banks,
        std::span<std::uint64_t> addresses, RoutedResidentSnapshot& snapshot);
    void observe_routes(std::span<const GgmlExpertBank* const> banks, const DenseTensor& ids,
        int row_offset, int row_total, bool prefill, std::int64_t visit, std::int64_t visits);
    void attach_prefill(PrefillRouteJournal& journal) override;
    void detach_prefill(const PrefillRouteJournal& journal) noexcept override;
    void finish_prefill(PrefillRouteJournal& journal, std::span<const std::uint8_t> accepted) override;
    void begin_routes(int rows) override;
    void commit_routes(std::span<const std::uint8_t> keep, bool single_sequence) override;
    void discard_routes() noexcept override;
    bool set_learning(bool enabled) override;
    bool admission_due() override;
    void admit_routes(Device device, std::size_t workspace_reserve) override;
    void prime_sources(Device device, std::size_t workspace_reserve, const ExpertStartupProfile&) override;
    void restore_decode(Device device, std::size_t workspace_reserve, bool restore_displaced) override;
    void resize(std::size_t bytes, bool remember_displaced = false) override;
    void reclaim_device(Device device, std::size_t available, bool remember_displaced = false) override;
    std::size_t lendable_bytes(Device device) const override;
    std::vector<std::shared_ptr<TensorStorage>> take_workspace(Device device, std::size_t bytes) override;
    void return_workspace(std::optional<WorkspaceRegions> writes, const PrefillRouteJournal* hint = nullptr) override;
    void share_host(std::size_t available);
    void share_host_budget(std::size_t bytes) override { share_host(bytes); }
    std::size_t reclaim(std::size_t bytes) override;
    std::size_t reclaim_duplicates(std::size_t bytes) override;
    std::size_t budget() const override;
    std::size_t cache_demand() const override;
    bool has_streamed_sources() const override { return host_routes_required(); }
    bool host_routes_required() const;
    std::uint64_t streamed_bytes() const override;
    std::vector<std::pair<std::string, double>> metrics() const override;

private:
    struct DeviceImage;
    struct HostImage;
    struct ImageSources;
    struct AdmissionChanges;
    enum class ImageUse { demand, prefill_group, prime_host, prime_device };
    enum class HostPin { none, reuse, grow };
    void use_device_image(const GgmlExpertBank&, std::int64_t id, std::size_t index,
        const DeviceImage&, const GgmlUpload*, PreparedExperts&, std::optional<bool>& query_events);
    ImageSources snapshot_sources(const GgmlExpertBank&, std::span<const std::int64_t>,
        const GgmlUpload*, PreparedExperts&, bool preserve_residents, std::optional<bool>& query_events);
    void read_missing_images(const GgmlExpertBank&, std::span<const std::int64_t>,
        ImageSources&, bool serving_graph, bool scratch_upload = false,
        ImageUse use = ImageUse::demand);
    void prepare_graph_upload(const GgmlExpertBank&, std::span<const std::int64_t>,
        const GgmlUpload&, ImageSources&, std::span<std::size_t> uploads, PreparedExperts&);
    bool refresh_retention();
    void exchange_prefill_slots(std::span<const GgmlExpertBank* const>,
        std::span<const std::int64_t> ordered_ids, std::span<const std::size_t> route_counts,
        std::size_t prompt_rows);
    void exchange_resident_slots(Device, std::size_t workspace_reserve,
        bool boundary = false, bool restore_displaced = false);
    PreparedExperts prepare_images(const GgmlExpertBank&, std::span<const std::int64_t>,
        const GgmlUpload*, ImageUse use = ImageUse::demand, const DenseTensor* prefill = nullptr,
        const cuda::StreamHandle* upload = nullptr, PrefillHostPacket* host_packet = nullptr,
        std::span<const std::size_t> packed = {}, std::span<const DenseTensor> slots = {});
    void record_resident_change(std::uint64_t key);
    void evict_device(std::uint64_t key, bool remember_displaced = false,
        PrefillRouteJournal* prompt = nullptr);
    void trim_device(std::size_t bytes, bool remember_displaced = false);
    std::size_t uncovered_bytes_locked() const;
    void set_device_limit(std::size_t bytes, bool remember_displaced = false);
    std::vector<RoutedWorkspaceBacking<std::uint64_t>> workspace_backing(Device, std::size_t minimum,
        std::size_t* capacity = nullptr) const;
    std::shared_ptr<const HostImage> workspace_source(std::uint64_t key) const;
    struct Routes;
    struct Reader {
        std::weak_ptr<const GgmlExpertBank> bank;
        source::Source::TensorReader read;
        source::Source::TensorBatchReader read_batch;
        std::uint64_t revision = 0;
        std::vector<std::uint64_t> changed;
    };
    struct HostImage {
        DenseTensor tensor;
        const std::byte* mapped;
        std::atomic_size_t& physical;
        HostImage(DenseTensor tensor, std::atomic_size_t& physical, const std::byte* mapped = nullptr);
        ~HostImage();
    };
    std::shared_ptr<HostImage> allocate_host_image(Device, std::size_t bytes, HostPin pin, bool locked = false);
    std::shared_ptr<const HostImage> lookup_host_image(std::uint64_t key, bool direct = false,
        std::vector<std::shared_ptr<const RoutedLayerUpload>>* dependencies = nullptr);
    std::size_t reclaim_host_locked(std::size_t bytes, bool duplicates_only);
    struct UploadCompletion {
        std::shared_ptr<cuda::Event> ready;
        std::shared_ptr<const RoutedLayerUpload> exchange;
        bool pending(bool query, bool consumer = false);
    };
    struct DeviceImage {
        DenseTensor tensor;
        std::shared_ptr<UploadCompletion> completion;

    };
    struct Upload {
        DenseTensor packet;
        std::shared_ptr<cuda::Event> ready;
        std::shared_ptr<const RoutedLayerUpload> exchange;
        std::vector<std::shared_ptr<const HostImage>> sources;
        bool idle() const;
        void wait() const;
    };
    mutable std::shared_mutex residency_;
    mutable std::mutex mutex_;
    std::mutex staging_mutex_;
    std::atomic_size_t host_physical_{0};
    // A full prefill wave can have Gate, Up and Down packets in flight.
    std::array<Upload, 3> staging_;
    std::unordered_map<int, std::shared_ptr<cuda::Stream>> admission_streams_;
    std::unique_ptr<PrefillHostPackets> prefill_packets_;
    std::unique_ptr<RoutedPinnedHost> pinned_;
    std::unique_ptr<RoutedDisplacements> displaced_;
    Lru<std::uint64_t, std::shared_ptr<const HostImage>> host_;
    Lru<std::uint64_t, DeviceImage> device_;
    struct WorkspaceImages;
    std::unique_ptr<WorkspaceImages> workspace_images_;
    std::optional<std::size_t> workspace_budget_;
    std::size_t host_limit_, ordinary_host_budget_, source_bytes_ = 0, permanent_bytes_ = 0;
    std::vector<Reader> sources_;
    std::unique_ptr<Routes> routes_;
    std::shared_ptr<const bool> fixed_graph_views_ = std::make_shared<const bool>(true);
    PrefillRouteJournal* prefill_ = nullptr;
    bool learning_ = true;
    bool host_routes_required_ = false;
    std::uint64_t resident_revision_ = 0, resident_graph_batches_ = 0;
    std::uint64_t staging_waits_ = 0, direct_upload_bytes_ = 0;
    std::uint64_t fetched_ = 0, reads_ = 0, transferred_ = 0, device_hits_ = 0, host_hits_ = 0;
    std::uint64_t restored_bytes_ = 0;
    std::uint64_t exchanged_bytes_ = 0;
    std::uint64_t graph_packed_bytes_ = 0, graph_direct_bytes_ = 0, graph_packing_ns_ = 0;
};

} // namespace tyloi::weights
