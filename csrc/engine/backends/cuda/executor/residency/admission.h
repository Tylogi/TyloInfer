#pragma once
#include "engine/backends/cuda/native/memory.h"

#include "engine/error.h"
#include "engine/memory/host.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/weights/moe/cost.h"
#include "engine/weights/moe/policy.h"

#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_map>

namespace tyloi::weights {

template <class Occupied, class Allocate>
auto routed_host_backup(std::size_t limit, Occupied occupied, Allocate allocate) {
    // Reuse a charged pinned slot after a budget shrink without increasing
    // the existing overage.
    const auto ceiling = std::max(limit, occupied());
    auto image = allocate();
    return occupied() <= ceiling ? std::move(image) : decltype(image){};
}

template <class Slot> struct RoutedIdlePacket {
    Slot* slot = nullptr;
    DenseTensor owner;
};

// The caller owns the slot writer lock and binds device outside CUDA capture.
template <class Slot> bool routed_idle_packet_available(const Slot& slot, int device, long owners = 1) {
    // Mapped host aliases belong to the upload's CUDA context. Unbound
    // packets have not participated in a device upload yet.
    return (slot.device < 0 || slot.device == device) && (!slot.host_copy || slot.host_copy->reusable()) &&
           (!slot.packet.defined() || slot.packet.storage().use_count() == owners) &&
           (!slot.ready || slot.ready->ready());
}

template <class Slot, std::size_t Extent>
RoutedIdlePacket<Slot> lease_routed_idle_packet(Slot& selected, std::span<Slot, Extent> slots, int device) {
    if (!routed_idle_packet_available(selected, device))
        return {};
    auto* largest = &selected;
    for (auto& donor : slots) {
        if (&donor == &selected || !donor.packet.defined() ||
            (largest->packet.defined() && donor.packet.nbytes() <= largest->packet.nbytes()))
            continue;
        if (routed_idle_packet_available(donor, device))
            largest = &donor;
    }
    // A short lease protects this paid capacity from pressure callbacks while
    // planning. Small or entirely mapped uploads leave the packets in place.
    if (largest == &selected)
        return {};
    return {largest, largest->packet};
}

template <class Slot>
bool reuse_routed_idle_packet(Slot& selected, RoutedIdlePacket<Slot>& lease, std::size_t required, int device) {
    if (!lease.slot || !lease.owner.defined() || (selected.packet.defined() && required <= selected.packet.nbytes()) ||
        !required || required > lease.owner.nbytes() || !routed_idle_packet_available(selected, device))
        return false;
    auto& donor = *lease.slot;
    if (!donor.packet.defined() || donor.packet.storage() != lease.owner.storage() ||
        donor.packet.data_ptr() != lease.owner.data_ptr() || donor.packet.nbytes() != lease.owner.nbytes() ||
        !routed_idle_packet_available(donor, device, 2))
        return false;
    lease.owner = {};
    if (donor.packet.storage().use_count() != 1)
        return false;
    // Both packets remain charged and owned. In particular the smaller old
    // packet stays in its donor slot rather than becoming headroom credit.
    std::swap(selected.packet, donor.packet);
    // Do not change any recorded event's device. Binding formerly unused
    // slots here also survives an early return before upload publication.
    if (selected.device < 0)
        selected.device = device;
    if (donor.device < 0)
        donor.device = device;
    return true;
}

namespace routed_admission_detail {
template <class Slots, class Backups, class Retire>
void retire_completed_uploads(Slots& slots, const Backups& backups, Retire retire) {
    // RAM readability does not retire a GPU transaction or its queued CPU task.
    // Keep the slot's event/group owners until both original conditions hold.
    for (auto& slot : slots)
        if ((!slot.host_copy || slot.host_copy->reusable()) && slot.ready && slot.ready->ready()) {
            if (std::ranges::any_of(backups, [&](const auto& image) {
                    return image.host_ready && image.ready && image.ready->batch == slot.ready->batch;
                }))
                continue;
            retire(slot);
        }
}

template <class Slots, class Backups, class Completed, class Publish>
void collect_backups(Slots& slots, Backups& backups, Completed& completed, Publish publish) {
    retire_completed_uploads(slots, backups, [](auto& slot) {
        slot.ready.reset();
        slot.owners.clear();
        slot.sources.clear();
        slot.groups.clear();
        slot.host_copy.reset();
    });
    completed.clear();
    std::erase_if(backups, [&](const auto& image) {
        // A pressure transaction still validates its target after the upload.
        if (image.host_ready && image.ready)
            return false;
        if (!image.ready_to_publish())
            return false;
        image.publish_staged();
        if (publish(image))
            return true;
        completed.try_emplace(image.key, image.owner);
        return false;
    });
}
} // namespace routed_admission_detail

// Completed route windows, placement decisions and DMA ownership are independent
// of the encoded payload. Layout adapters provide bounded physical images.
class RoutedAdmission {
    // Worker updates do not borrow a replay's thread-local profile owner.
    // These are update-round observations, not per-replay counters.
    struct DecisionProfile {
        bool enabled = false;
        std::size_t no_slot = 0, not_ready_candidates = 0, missing_source_candidates = 0;
        std::size_t capacity_pair_rejections = 0, copy_margin_pair_rejections = 0;
        std::size_t backup_limit_rejections = 0, host_limit_rejections = 0, packet_limit_rejections = 0;
        std::size_t reserve_pruned = 0, final_headroom_rejections = 0, packet_allocation_rejections = 0;
        std::size_t proposed = 0, planned = 0, role_permutations = 0;
        ~DecisionProfile() {
            if (enabled)
                std::fprintf(stderr,
                             "runtime_routed_admission_decisions no_slot=%zu not_ready_candidates=%zu "
                             "missing_source_candidates=%zu "
                             "capacity_pair_rejections=%zu copy_margin_pair_rejections=%zu backup_limit_rejections=%zu "
                             "host_limit_rejections=%zu packet_limit_rejections=%zu reserve_pruned=%zu "
                             "final_headroom_rejections=%zu "
                             "packet_allocation_rejections=%zu proposed=%zu planned=%zu role_permutations=%zu\n",
                             no_slot, not_ready_candidates, missing_source_candidates, capacity_pair_rejections,
                             copy_margin_pair_rejections, backup_limit_rejections, host_limit_rejections,
                             packet_limit_rejections, reserve_pruned, final_headroom_rejections,
                             packet_allocation_rejections, proposed, planned, role_permutations);
        }
    };
    struct Slot {
        DenseTensor packet;
        std::shared_ptr<const RoutedLayerUpload> ready;
        std::shared_ptr<RoutedBackupHostCopy> host_copy;
        std::shared_ptr<RoutedResidentSignals> signals;
        std::vector<std::shared_ptr<const void>> owners;
        std::vector<std::pair<std::uint64_t, std::size_t>> sources;
        std::vector<std::shared_ptr<const RoutedLayerUpload>> groups;
        std::uint64_t submission = 0;
        int device = -1;
    };
    struct RefillOrder {
        std::vector<std::size_t> slots;
        std::unordered_map<std::size_t, std::vector<std::size_t>> donors;
    };

  public:
    struct Image {
        std::uint64_t key = 0;
        std::size_t bytes = 0, capacity = 0;
        bool source = false;
        bool mapped = false;
        bool resident = false;
        bool ready = true;
        std::size_t recovery_bytes = 0;
        std::size_t charge = 0;
    };
    struct Images {
        std::array<Image, 3> roles{};
        std::size_t count = 0;
        bool empty() const noexcept { return count == 0; }
        std::size_t size() const noexcept { return count; }
        Image* begin() noexcept { return roles.data(); }
        Image* end() noexcept { return roles.data() + count; }
        const Image* begin() const noexcept { return roles.data(); }
        const Image* end() const noexcept { return roles.data() + count; }
        Image& operator[](std::size_t index) noexcept { return roles[index]; }
        const Image& operator[](std::size_t index) const noexcept { return roles[index]; }
        void clear() noexcept {
            for (auto& image : *this)
                image = {};
            count = 0;
        }
        void push_back(Image image) {
            if (count == roles.size())
                throw std::logic_error("too many physical expert roles");
            roles[count++] = std::move(image);
        }
    };
    struct Candidate {
        std::size_t bundle = 0, expert = 0;
        float heat = 0;
        bool retained = false;
        Images images;
        bool displaced = false;
        bool refill_slot = false;
        float refill_margin = 0;

        bool missing() const noexcept {
            return std::ranges::any_of(images, [](const auto& image) { return !image.resident; });
        }
        // Resident victims are checked for a RAM backup after ranking.
        bool needs_sources() const noexcept {
            return retained || displaced || refill_margin > 0 || heat >= engine::expert_min_admission_heat;
        }

        bool select_for_refill(bool prompt_boundary) noexcept {
            // Use spare capacity for prompt-hot RAM images after displaced slots.
            if (prompt_boundary && heat >= engine::expert_min_admission_heat)
                retained = true;
            return retained || displaced || (refill_margin > 0 && heat > refill_margin);
        }
    };

    // Slots store opaque encoded bytes. Preserve identity when it fits;
    // otherwise match each incoming role to one whole paid victim slot.
    static std::optional<std::array<std::size_t, 3>> role_slot_mapping(const Candidate& incoming,
                                                                       const Candidate& outgoing) noexcept;

    static bool fits_new_slots(const Candidate& candidate, std::size_t available);

    template <class Measure>
    static std::size_t device_headroom(std::span<const Candidate> candidates, std::size_t logical, Measure measure);
    struct Source {
        const std::byte* data;
        const std::byte* mapped;
        std::shared_ptr<const void> owner;
    };
    struct Change {
        std::uint64_t incoming = 0, outgoing = 0;
        DenseTensor target;
        std::size_t capacity = 0;
        std::shared_ptr<const void> source;
        std::shared_ptr<const RoutedLayerUpload> ready;
        std::size_t bundle, expert;
        std::size_t charge = 0;
    };
    struct Backup {
        std::uint64_t key = 0;
        DenseTensor target;
        std::shared_ptr<const void> owner;
        std::shared_ptr<const RoutedLayerUpload> ready;
        bool pinned = false;
        mutable DenseTensor staging;
        // An evacuation source already contains valid CPU bytes. Its upload
        // fence retains the lease; readers need not wait for that GPU copy.
        bool host_ready = false;
        std::shared_ptr<RoutedBackupHostCopy> host_copy;

        bool ready_to_publish() const {
            if (host_ready)
                return true;
            // CPU completion already proves the staging DMA landed. Its event
            // can remain pending while the slot keeps the transaction alive.
            if (host_copy)
                return host_copy->ready();
            // Without mapped landing words, preserve the per-group event
            // fallback instead of waiting for the slot's final group.
            return ready && (ready->landed() || (!ready->mapped_flag() && ready->ready()));
        }

        void publish_staged() const {
            if (host_copy) {
                host_copy->finish();
                staging = {};
                return;
            }
            if (!staging.defined())
                return;
            if (!ready->landed())
                ready->wait();
            std::memcpy(target.data_ptr(), staging.data_ptr(), target.nbytes());
            staging = {};
        }
    };
    struct Job {
        std::size_t incoming;
        std::optional<std::size_t> outgoing;
        std::optional<std::size_t> replaced = std::nullopt;
    };
    class CandidateScope {
      public:
        std::vector<Candidate>& values;
        explicit CandidateScope(std::vector<Candidate>& storage) : values(storage) { values.clear(); }
        ~CandidateScope() { values.clear(); }
        CandidateScope(const CandidateScope&) = delete;
        CandidateScope& operator=(const CandidateScope&) = delete;
    };
    // Caller holds the cache writer lock, shared with admission execution.
    void set_replay_diagnostic(bool enabled) noexcept { replay_diagnostic_ = enabled; }

    // Candidate snapshots contain only placement metadata.
    CandidateScope candidates();

    struct ResidentRoles {
        std::array<const void*, 3> slots{};
        std::size_t count = 0;
    };

    // The cache holds its writer lock. A gap in LRU changes invalidates the
    // index before any retained slot pointers can be read.
    template <class Entries, class ImageKey, class ImageValue>
    std::span<const ResidentRoles> resident_roles(const ExpertRetentionIndex& index, std::size_t revision,
                                                  std::size_t count, const Entries& entries, ImageKey image_key,
                                                  ImageValue image_value);

    template <class FindSlot>
    void resident_changed(const ExpertRetentionIndex& index, std::size_t revision, std::uint64_t image,
                          FindSlot find_slot);

    template <class Sources> static std::size_t role_count(const Sources& sources);

    static float hottest_missing(std::span<const ExpertRetention> experts, std::span<const ResidentRoles> occupied,
                                 int device);

    static bool live_candidate(const ExpertRetention& expert, std::size_t resident, std::size_t roles,
                               float hottest_missing);

    void sample() noexcept { sampled_ = true; }
    void prompt() noexcept { forced_ = true; }
    void invalidate() noexcept {
        budget_.reset();
        resident_index_ = nullptr;
    }
    bool has_decode_history() const noexcept { return warmup_remaining_ == 0; }

    template <class History> bool due(const History& history, std::size_t budget);

    template <class History, class Groups>
    bool update(History& history, std::span<ExpertRetention> items, std::size_t budget, const Groups& groups);
    // Backup images remain private until their device-to-host copy completes.
    // A demand can join that copy without reading an uninitialized RAM image.
    std::shared_ptr<const void> backup(std::uint64_t key) const { return backup_source(key, nullptr); }

    std::shared_ptr<const void>
    backup_source(std::uint64_t key, std::vector<std::shared_ptr<const RoutedLayerUpload>>* dependencies) const;
    std::shared_ptr<const void> completed_backup(std::uint64_t key) const;
    bool has_backup(std::uint64_t key) const noexcept {
        return std::ranges::any_of(backups_, [&](const Backup& image) { return image.key == key; });
    }

    void retain_host_source(Backup source);
    void finish_host_source(std::uint64_t key, const void* owner, bool retain);

    template <class Publish> void collect(Publish publish) {
        routed_admission_detail::collect_backups(slots_, backups_, completed_backups_, std::move(publish));
    }

    std::size_t backup_bytes() const noexcept;
    std::span<const Backup> backup_images() const noexcept { return backups_; }

    std::shared_ptr<const RoutedLayerUpload> graph_upload(int device, std::span<const std::uint64_t> sources) const;

    ~RoutedAdmission();

    bool reuse_upload_packet(DenseTensor& packet);

    std::size_t reclaim_idle_packets(std::size_t bytes);

    // The pressure caller has waited for this upload outside the cache lock.
    // Match the batch identity: another caller may already have reused a slot.
    void retire_upload(const std::shared_ptr<const RoutedLayerUpload>& upload);

    // Allocation and backup callbacks prepare representation-specific owners.
    // Publication runs before submission; rollback restores every old mapping
    // when queuing fails. Workers only copy bytes and publish completion fences.
    using Retain = std::function<Source(const Image&)>;
    using VictimSlot = std::function<DenseTensor(const Image&)>;
    using AllocateBackup = std::function<Backup(const Image&)>;
    using Publish = std::function<void(std::span<const Change>)>;
    using Rollback = std::function<void(std::span<const Change>)>;
    using ReserveBackup =
        std::function<std::array<std::size_t, 3>(std::size_t, const std::unordered_set<std::uint64_t>&)>;
    using InspectVictim = std::function<void(Image&)>;

    std::size_t admit(std::span<Candidate> candidates, Device device, std::size_t logical_free,
                      std::size_t physical_free, std::size_t backup_free, std::size_t host_free, Retain retain,
                      VictimSlot victim_slot, AllocateBackup allocate_backup, Publish publish, Rollback rollback,
                      std::size_t group_limit, bool allow_exchange, std::size_t reusable_backup,
                      std::size_t host_capacity, ReserveBackup reserve_backup, InspectVictim inspect_victim,
                      std::vector<std::size_t>* replaced = nullptr, const RefillOrder* refill = nullptr,
                      std::span<const Job> explicit_jobs = {}, bool deferred = false);

    // Request IDs are ordered by this layer's prompt demand. The caller
    // holds the cache writer lock and excludes loaned or busy donor images.
    // Fixed slots need no new device storage, backup, budget change or host wait.
    template <class Retain, class VictimSlot, class Publish, class Rollback>
    std::size_t exchange_prefill(std::span<Candidate> candidates, Device device,
                                 std::span<const std::int64_t> ordered_ids, std::span<const std::size_t> route_counts,
                                 std::size_t prompt_rows, Retain retain, VictimSlot victim_slot, Publish publish,
                                 Rollback rollback);

    template <class Space, class Retain, class VictimSlot, class AllocateBackup, class Publish, class Rollback,
              class Consume>
    std::size_t restore(std::vector<Candidate>& candidates, Device device, Space space, Retain retain,
                        VictimSlot victim_slot, AllocateBackup allocate_backup, Publish publish, Rollback rollback,
                        Consume consume);

    template <class Retain, class VictimSlot, class AllocateBackup, class Publish, class Rollback, class ReserveBackup,
              class InspectVictim>
    std::size_t exchange_prompt_residents(std::span<Candidate> candidates, Device device, std::size_t backup_free,
                                          std::size_t host_free, std::size_t reusable_backup, std::size_t host_capacity,
                                          Retain retain, VictimSlot victim_slot, AllocateBackup allocate_backup,
                                          Publish publish, Rollback rollback, ReserveBackup reserve_backup,
                                          InspectVictim inspect_victim);

  private:
    std::array<Slot, routed_upload_slots> slots_;
    std::uint64_t submissions_ = 0;
    std::unordered_map<int, std::shared_ptr<cuda::Stream>> streams_;
    std::vector<Backup> backups_;
    std::unordered_map<std::uint64_t, std::shared_ptr<const void>> completed_backups_;
    std::optional<std::size_t> budget_;
    std::uint64_t windows_ = 0;
    const std::uint64_t interval_ = cuda::options::residency_interval();
    const std::optional<float> retention_ = cuda::env_lookup("TYLOINFER_MOE_RESIDENCY_HEAT_RETENTION")
                                                ? std::optional{cuda::options::residency_heat_retention()}
                                                : std::nullopt;
    std::uint64_t warmup_remaining_ = interval_;
    bool sampled_ = false, forced_ = false;
    std::vector<Candidate> candidates_;
    std::vector<ResidentRoles> resident_roles_;
    const ExpertRetentionIndex* resident_index_ = nullptr;
    std::size_t resident_revision_ = 0;
    std::chrono::steady_clock::time_point candidate_started_{};
    bool replay_diagnostic_ = false;

    struct RankedCandidate {
        std::array<std::size_t, 5> key;
        std::size_t index;
        int placement;
    };
    std::vector<RankedCandidate> ranked_candidates_;
    MoeResidencyRanker::Round ranking_;
    std::vector<Job> jobs_;
    std::vector<bool> selected_;
    std::vector<bool> inspected_victims_;
    std::vector<std::size_t> order_;

    static bool refill_donor(const Candidate& candidate);

    static void order_refill_slots(std::span<const Candidate> candidates, std::vector<std::size_t>& order,
                                   std::size_t available = SIZE_MAX);

    static RefillOrder refill_order(std::span<const Candidate> candidates);

    void replace_refill_jobs(std::span<Candidate> candidates, const RefillOrder& order);

    static double exchange_margin(const Candidate& incoming, const Candidate& outgoing);

    template <class InspectVictim>
    const std::vector<MoeResidencyRanker::Pair>&
    rank_swaps(std::span<Candidate> candidates, InspectVictim inspect_victim, DecisionProfile* diagnostic = nullptr);

  public:
    // The boundary can restore all eligible RAM images without changing live
    // window quotas or evicting another resident. Displaced images rank first.
    template <class InspectVictim>
    const std::vector<Job>& plan(std::span<Candidate> candidates, std::size_t available, std::size_t backup_free,
                                 std::size_t host_free, std::size_t packet_capacity, std::size_t group_limit,
                                 bool allow_exchange, std::size_t reusable_backup, InspectVictim inspect_victim,
                                 const RefillOrder* refill = nullptr, DecisionProfile* diagnostic = nullptr);
};

} // namespace tyloi::weights
