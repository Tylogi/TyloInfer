#pragma once
#include "engine/backends/cuda/native/memory.h"

#include "components/error.h"
#include "engine/memory/host_allocation_profile.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/moe/residency/ranker.h"
#include "engine/weights/moe/residency/retention.h"

#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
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
                                                                       const Candidate& outgoing) noexcept {
        const auto count = incoming.images.size();
        if (!count || count != outgoing.images.size())
            return std::nullopt;
        std::array<std::size_t, 3> roles{0, 1, 2};
        do {
            bool fits = true;
            for (std::size_t role = 0; role < count; ++role)
                fits &= incoming.images[role].capacity <= outgoing.images[roles[role]].capacity;
            if (fits)
                return roles;
        } while (std::next_permutation(roles.begin(), roles.begin() + count));
        return std::nullopt;
    }

    static bool fits_new_slots(const Candidate& candidate, std::size_t available) {
        if (!candidate.retained && !candidate.displaced)
            return false;
        const auto original = available;
        for (const auto& image : candidate.images) {
            if (!image.ready)
                return false;
            if (image.resident)
                continue;
            if (!image.source || image.capacity > available)
                return false;
            available -= image.capacity;
        }
        return available < original;
    }

    template <class Measure>
    static std::size_t device_headroom(std::span<const Candidate> candidates, std::size_t logical, Measure measure) {
        // The allocator reserves the missing projections together. Leave the
        // driver query out of exchanges when only an individual role fits.
        if (!logical ||
            std::ranges::none_of(candidates, [&](const auto& candidate) { return fits_new_slots(candidate, logical); }))
            return 0;
        return std::min(logical, measure());
    }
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
    CandidateScope candidates() {
        candidate_started_ = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false)
                                 ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
        return CandidateScope(candidates_);
    }

    struct ResidentRoles {
        std::array<const void*, 3> slots{};
        std::size_t count = 0;
    };

    // The cache holds its writer lock. A gap in LRU changes invalidates the
    // index before any retained slot pointers can be read.
    template <class Entries, class ImageKey, class ImageValue>
    std::span<const ResidentRoles> resident_roles(const ExpertRetentionIndex& index, std::size_t revision,
                                                  std::size_t count, const Entries& entries, ImageKey image_key,
                                                  ImageValue image_value) {
        if (resident_index_ == &index && resident_revision_ == revision && resident_roles_.size() == count)
            return resident_roles_;
        resident_roles_.assign(count, {});
        for (const auto& [key, entry] : entries) {
            const auto image = image_key(key);
            if (!image)
                continue;
            if (const auto location = index.find(*image)) {
                auto& expert = resident_roles_[location->expert];
                expert.slots[location->role] = &image_value(entry);
                ++expert.count;
            }
        }
        resident_index_ = &index;
        resident_revision_ = revision;
        return resident_roles_;
    }

    template <class FindSlot>
    void resident_changed(const ExpertRetentionIndex& index, std::size_t revision, std::uint64_t image,
                          FindSlot find_slot) {
        if (!resident_index_)
            return;
        if (resident_index_ != &index || revision - resident_revision_ != 1) {
            resident_index_ = nullptr;
            return;
        }
        if (const auto at = index.find(image)) {
            auto& roles = resident_roles_[at->expert];
            auto& previous = roles.slots[at->role];
            const auto* slot = find_slot();
            roles.count += (slot != nullptr);
            roles.count -= (previous != nullptr);
            previous = slot;
        }
        resident_revision_ = revision;
    }

    template <class Sources> static std::size_t role_count(const Sources& sources) {
        std::size_t count = 0;
        for (auto it = sources.begin(); it != sources.end(); ++it)
            if (*it && std::find(sources.begin(), it, *it) == it)
                ++count;
        return count;
    }

    static float hottest_missing(std::span<const ExpertRetention> experts, std::span<const ResidentRoles> occupied,
                                 int device) {
        auto heat = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < experts.size(); ++i)
            if (experts[i].device == device && !occupied[i].count &&
                experts[i].heat >= engine::expert_min_admission_heat)
                heat = std::max(heat, experts[i].heat);
        return heat;
    }

    static bool live_candidate(const ExpertRetention& expert, std::size_t resident, std::size_t roles,
                               float hottest_missing) {
        // A complete resident only participates as an exchange victim.
        if (resident == roles)
            return hottest_missing - expert.heat >= engine::expert_replacement_margin;
        return expert.retained || (!resident && expert.heat >= engine::expert_min_admission_heat);
    }

    void sample() noexcept { sampled_ = true; }
    void prompt() noexcept { forced_ = true; }
    void invalidate() noexcept {
        budget_.reset();
        resident_index_ = nullptr;
    }
    bool has_decode_history() const noexcept { return warmup_remaining_ == 0; }

    template <class History> bool due(const History& history, std::size_t budget) {
        if (history.pending())
            return false;
        if (std::exchange(sampled_, false)) {
            ++windows_;
            if (warmup_remaining_)
                --warmup_remaining_;
        }
        return budget_ != budget || forced_ || windows_ >= interval_;
    }

    template <class History, class Groups>
    bool update(History& history, std::span<ExpertRetention> items, std::size_t budget, const Groups& groups) {
        if (!due(history, budget))
            return false;
        const bool rebuild = budget_ != budget;
        const bool profile = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
        const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        history.flush();
        for (std::size_t bundle = 0; bundle < groups.size(); ++bundle) {
            const auto scores = history.heat(bundle);
            auto experts = items.subspan(groups[bundle].first, groups[bundle].count);
            if (experts.size() != scores.size())
                throw std::logic_error("inconsistent routed heat geometry");
            for (std::size_t expert = 0; expert < experts.size(); ++expert)
                experts[expert].heat = scores[expert];
        }
        const auto heat_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        select_expert_retention(items, budget, rebuild);
        const auto selected_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (windows_)
            history.decay(retention_.value_or(engine::expert_usage_decay(windows_)));
        if (profile) {
            const auto finished = std::chrono::steady_clock::now();
            std::fprintf(stderr,
                         "runtime_routed_heat_update items=%zu bundles=%zu windows=%llu rebuild=%d "
                         "heat_update_ms=%.3f heat_copy_ms=%.3f retention_select_ms=%.3f heat_decay_ms=%.3f\n",
                         items.size(), groups.size(), static_cast<unsigned long long>(windows_), int(rebuild),
                         std::chrono::duration<double, std::milli>(finished - started).count(),
                         std::chrono::duration<double, std::milli>(heat_at - started).count(),
                         std::chrono::duration<double, std::milli>(selected_at - heat_at).count(),
                         std::chrono::duration<double, std::milli>(finished - selected_at).count());
        }
        windows_ = 0;
        forced_ = false;
        budget_ = budget;
        return true;
    }
    // Backup images remain private until their device-to-host copy completes.
    // A demand can join that copy without reading an uninitialized RAM image.
    std::shared_ptr<const void> backup(std::uint64_t key) const { return backup_source(key, nullptr); }

    std::shared_ptr<const void>
    backup_source(std::uint64_t key, std::vector<std::shared_ptr<const RoutedLayerUpload>>* dependencies) const {
        if (auto image = completed_backup(key))
            return image;
        for (const auto& image : backups_)
            if (image.key == key) {
                if (image.host_ready)
                    return image.owner;
                if (image.host_copy || image.staging.defined()) {
                    image.publish_staged();
                } else if (dependencies) {
                    if (std::ranges::find(*dependencies, image.ready) == dependencies->end())
                        dependencies->push_back(image.ready);
                } else if (!image.ready->landed()) {
                    image.ready->wait();
                }
                return image.owner;
            }
        return {};
    }
    std::shared_ptr<const void> completed_backup(std::uint64_t key) const {
        if (const auto found = completed_backups_.find(key); found != completed_backups_.end())
            return found->second;
        return {};
    }
    bool has_backup(std::uint64_t key) const noexcept {
        return std::ranges::any_of(backups_, [&](const Backup& image) { return image.key == key; });
    }

    void retain_host_source(Backup source) {
        if (has_backup(source.key))
            return;
        source.host_ready = true;
        backups_.push_back(std::move(source));
    }
    void finish_host_source(std::uint64_t key, const void* owner, bool retain) {
        for (auto it = backups_.begin(); it != backups_.end(); ++it)
            if (it->key == key && it->host_ready && it->owner.get() == owner) {
                if (retain)
                    it->ready.reset();
                else
                    backups_.erase(it);
                break;
            }
        if (const auto it = completed_backups_.find(key); it != completed_backups_.end() && it->second.get() == owner)
            completed_backups_.erase(it);
    }

    template <class Publish> void collect(Publish publish) {
        routed_admission_detail::collect_backups(slots_, backups_, completed_backups_, std::move(publish));
    }

    std::size_t backup_bytes() const noexcept {
        std::size_t bytes = 0;
        for (const auto& image : backups_)
            bytes += image.target.nbytes();
        return bytes;
    }
    std::span<const Backup> backup_images() const noexcept { return backups_; }

    std::shared_ptr<const RoutedLayerUpload> graph_upload(int device, std::span<const std::uint64_t> sources) const {
        // All groups on a device share the transfer stream. Waiting for the
        // newest matching group also orders the earlier matching groups.
        const Slot* latest = nullptr;
        std::size_t group = 0;
        for (const auto& slot : slots_) {
            if (slot.device != device || !slot.ready || (latest && slot.submission < latest->submission))
                continue;
            for (const auto source : sources) {
                auto next = std::upper_bound(slot.sources.begin(), slot.sources.end(), source,
                                             [](auto key, const auto& entry) { return key < entry.first; });
                if (next == slot.sources.begin() || (--next)->first != source)
                    continue;
                if (&slot != latest || next->second > group) {
                    latest = &slot;
                    group = next->second;
                }
            }
        }
        if (!latest || latest->groups[group]->landed())
            return {};
        return latest->groups[group];
    }

    ~RoutedAdmission() {
        for (const auto& slot : slots_) {
            if (slot.host_copy)
                try {
                    slot.host_copy->finish();
                } catch (...) {
                }
            if (slot.ready)
                try {
                    slot.ready->wait_recorded().synchronize();
                } catch (...) {
                }
        }
    }

    bool reuse_upload_packet(DenseTensor& packet) {
        if (!packet.defined())
            return false;
        for (auto& slot : slots_) {
            if (slot.host_copy && !slot.host_copy->reusable())
                continue;
            if (slot.ready && !slot.ready->ready())
                continue;
            if (slot.packet.defined() && slot.packet.storage().use_count() != 1)
                continue;
            if (slot.packet.defined() && slot.packet.nbytes() >= packet.nbytes())
                return false;
            std::swap(slot.packet, packet);
            if (cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
                std::fprintf(stderr, "runtime_routed_admission_reused_packet bytes=%zu\n", slot.packet.nbytes());
            return true;
        }
        return false;
    }

    std::size_t reclaim_idle_packets(std::size_t bytes) {
        if (!bytes)
            return 0;
        {
            // Pick completed uploads only between Graph windows, including
            // mapped uploads that never needed an intermediate packet.
            decltype(slots_) retired;
            auto registration = cuda::try_host_registration();
            if (!registration.owns_lock())
                return 0;
            auto next = retired.begin();
            routed_admission_detail::retire_completed_uploads(slots_, backups_, [&](Slot& slot) {
                auto& previous = *next++;
                previous.ready = std::move(slot.ready);
                previous.owners = std::move(slot.owners);
                previous.sources = std::move(slot.sources);
                previous.groups = std::move(slot.groups);
                previous.host_copy = std::move(slot.host_copy);
            });
            // Destroy owners after unlocking. This can retire graph resources
            // or drop a backup view that still shares the packet below.
        }
        auto registration = cuda::try_host_registration();
        if (!registration.owns_lock())
            return 0;
        std::size_t released = 0;
        for (auto& slot : slots_) {
            if (slot.host_copy && !slot.host_copy->reusable())
                continue;
            if (slot.ready && !slot.ready->ready())
                continue;
            if (!slot.packet.defined() || slot.packet.storage().use_count() != 1)
                continue;
            released += slot.packet.nbytes();
            slot.packet = {};
            if (released >= bytes)
                break;
        }
        return released;
    }

    // The pressure caller has waited for this upload outside the cache lock.
    // Match the batch identity: another caller may already have reused a slot.
    void retire_upload(const std::shared_ptr<const RoutedLayerUpload>& upload) {
        if (!upload)
            return;
        for (auto& slot : slots_)
            if (slot.ready && slot.ready->batch == upload->batch) {
                if (slot.host_copy)
                    slot.host_copy->finish();
                slot.ready.reset();
                slot.owners.clear();
                slot.sources.clear();
                slot.groups.clear();
                slot.packet = {};
                if (!slot.host_copy || slot.host_copy->reusable())
                    slot.host_copy.reset();
            }
    }

    // Allocation and backup callbacks prepare representation-specific owners.
    // Publication runs before submission; rollback restores every old mapping
    // when queuing fails. Workers only copy bytes and publish completion fences.
    template <class Retain, class VictimSlot, class AllocateBackup, class Publish, class Rollback, class ReserveBackup,
              class InspectVictim>
    std::size_t admit(std::span<Candidate> candidates, Device device, std::size_t logical_free,
                      std::size_t physical_free, std::size_t backup_free, std::size_t host_free, Retain retain,
                      VictimSlot victim_slot, AllocateBackup allocate_backup, Publish publish, Rollback rollback,
                      std::size_t group_limit, bool allow_exchange, std::size_t reusable_backup,
                      std::size_t host_capacity, ReserveBackup reserve_backup, InspectVictim inspect_victim,
                      std::vector<std::size_t>* replaced = nullptr, const RefillOrder* refill = nullptr,
                      std::span<const Job> explicit_jobs = {}, bool deferred = false) {
        if (candidates.empty())
            return 0;
        if (deferred && (allow_exchange || !explicit_jobs.empty()))
            throw std::invalid_argument("deferred admission only fills unused device capacity");
        DecisionProfile decisions;
        decisions.enabled = allow_exchange && replay_diagnostic_;
        auto* diagnostic = decisions.enabled ? &decisions : nullptr;
        const cuda::DeviceGuard guard(device.index);
        const auto producer = cuda::current_stream(device.index);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(producer.stream(), &capture));
        if (capture != cudaStreamCaptureStatusNone)
            return 0;
        Slot* slot = nullptr;
        for (auto& entry : slots_) {
            if (entry.host_copy && !entry.host_copy->reusable())
                continue;
            if (deferred && entry.packet.defined() && entry.packet.storage().use_count() != 1)
                continue;
            if (!entry.ready || entry.ready->ready()) {
                slot = &entry;
                break;
            }
        }
        const bool reuse_in_flight = !slot && !deferred && !allow_exchange && group_limit == SIZE_MAX;
        if (reuse_in_flight) {
            // A cooperatively completed CPU tail can still have its task shell
            // queued. Preserve that bounded ticket until the worker retires it.
            for (auto& entry : slots_)
                if (!entry.host_copy || entry.host_copy->reusable()) {
                    slot = &entry;
                    break;
                }
        }
        if (!slot) {
            if (diagnostic)
                ++diagnostic->no_slot;
            return 0;
        }

        // Keep paid donor capacity available through planning and callbacks,
        // without letting a small upload occupy the larger packet first.
        auto idle_packet = reuse_in_flight ? RoutedIdlePacket<Slot>{}
                                           : lease_routed_idle_packet(*slot, std::span{slots_}, device.index);

        const auto device_free = std::min(logical_free, physical_free);
        const auto packet_capacity = std::max(slot->packet.defined() ? slot->packet.nbytes() : 0,
                                              idle_packet.owner.defined() ? idle_packet.owner.nbytes() : 0);
        const auto potential_backup = allow_exchange ? host_capacity : backup_free;
        // Select potential swaps before reclaiming RAM. Enforce the measured
        // scratch and process headroom again before allocating any backup.
        const bool profile = allow_exchange && candidate_started_ != std::chrono::steady_clock::time_point{};
        const auto before_plan = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!explicit_jobs.empty())
            jobs_.assign(explicit_jobs.begin(), explicit_jobs.end());
        const auto& jobs = explicit_jobs.empty()
                               ? plan(candidates, device_free, potential_backup, host_free, packet_capacity,
                                      group_limit, allow_exchange, allow_exchange ? potential_backup : reusable_backup,
                                      inspect_victim, refill, diagnostic)
                               : jobs_;
        const auto plan_ms =
            profile ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before_plan).count()
                    : 0.;
        const auto costs = [&](const Job& job) {
            std::size_t backup = 0, packet = 0;
            if (job.outgoing)
                for (const auto& victim : candidates[*job.outgoing].images)
                    if (!victim.source)
                        backup += victim.bytes;
            for (const auto& source : candidates[job.incoming].images)
                if (!source.mapped && (job.outgoing || !source.resident))
                    packet += source.bytes;
            return std::pair{backup, packet};
        };
        const auto extra = [](std::size_t bytes, std::size_t reusable) { return bytes - std::min(bytes, reusable); };
        const auto fits = [&](std::size_t backup, std::size_t packet, std::size_t host, std::size_t reuse) {
            const auto new_packet = extra(packet, packet_capacity);
            return new_packet <= host && extra(backup, reuse) <= host - new_packet;
        };
        std::size_t requested_backup = 0, requested_packet = 0;
        const auto proposed = jobs.size();
        if (diagnostic)
            diagnostic->proposed = proposed;
        for (const auto& job : jobs) {
            const auto [backup, packet] = costs(job);
            requested_backup += backup;
            requested_packet += packet;
        }
        if (requested_backup > backup_free || !fits(requested_backup, requested_packet, host_free, reusable_backup)) {
            std::unordered_set<std::uint64_t> protected_keys;
            for (const auto& job : jobs) {
                for (const auto& source : candidates[job.incoming].images)
                    protected_keys.insert(source.key);
                if (job.outgoing)
                    for (const auto& victim : candidates[*job.outgoing].images)
                        protected_keys.insert(victim.key);
            }
            const auto upload_room = host_free - std::min(host_free, extra(requested_packet, packet_capacity));
            const auto shortage = std::max(extra(requested_backup, backup_free),
                                           extra(extra(requested_backup, reusable_backup), upload_room));
            const auto [reserved, room, reusable] = reserve_backup(shortage, protected_keys);
            backup_free = reserved;
            host_free = room;
            reusable_backup = reusable;
            // Retain the inspected jobs and their protected sources when only
            // part of the requested scratch could be made available.
            std::size_t backed = 0, packed = 0;
            std::erase_if(jobs_, [&](const Job& job) {
                const auto [backup, packet] = costs(job);
                if (backup > reserved - backed || !fits(backed + backup, packed + packet, room, reusable)) {
                    if (diagnostic)
                        ++diagnostic->reserve_pruned;
                    return true;
                }
                backed += backup;
                packed += packet;
                return false;
            });
            requested_backup = backed;
            requested_packet = packed;
        }
        if (profile) {
            const auto exchanges = std::ranges::count_if(jobs, [](const Job& job) { return job.outgoing.has_value(); });
            std::fprintf(
                stderr,
                "runtime_routed_admission proposed=%zu planned=%zu planned_exchanges=%zu free_device_bytes=%zu "
                "backup_bytes=%zu reusable_backup_bytes=%zu host_free_bytes=%zu requested_backup_bytes=%zu "
                "candidates=%zu snapshot_ms=%.3f plan_ms=%.3f\n",
                proposed, jobs.size(), static_cast<std::size_t>(exchanges), device_free, backup_free, reusable_backup,
                host_free, requested_backup, candidates.size(),
                std::chrono::duration<double, std::milli>(before_plan - candidate_started_).count(), plan_ms);
        }
        if (diagnostic)
            diagnostic->planned = jobs.size();
        if (jobs.empty())
            return 0;
        const auto host_charge_before_prepare = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
        const auto before_prepare =
            profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        HostAllocationProfile backup_allocation_profile;
        double backup_allocate_ms = 0;
        std::size_t backup_allocate_calls = 0, backup_allocate_bytes = 0;
        if (reuse_in_flight && slot->host_copy)
            slot->host_copy->finish();
        if (reuse_in_flight)
            slot->ready->wait();
        if (slot->packet.defined() && slot->packet.storage().use_count() != 1)
            for (const auto& pending : backups_)
                if (pending.staging.defined() && pending.staging.storage() == slot->packet.storage())
                    pending.publish_staged();
        const auto fresh_bytes = [](const Candidate& candidate) {
            std::size_t bytes = 0;
            for (const auto& image : candidate.images)
                if (!image.resident)
                    bytes += image.capacity;
            return bytes;
        };
        const auto planned_slot = [&](const Job& job) -> const Candidate& {
            return candidates[job.replaced.value_or(job.incoming)];
        };
        constexpr auto segment_bytes = RoutedAllocationBatch::segment_bytes;
        std::size_t refill_bytes = 0;
        for (const auto& job : jobs)
            if (!job.outgoing)
                refill_bytes += fresh_bytes(planned_slot(job));
        RoutedAllocationBatch refill_backing;
        std::size_t refill_room = device_free;
        // Idle async-pool pages can back ordinary images, but a new VMM
        // segment needs physical pages outside that pool.
        if (refill_bytes >= segment_bytes && refill_room >= segment_bytes) {
            const auto idle = cuda::default_context(device.index)->available_routed_weight_memory(SIZE_MAX);
            refill_room -= std::min(refill_room, idle);
        }
        std::vector<Change> changes;
        std::vector<RoutedResidentCopy> copies;
        std::vector<std::size_t> ends;
        std::vector<RoutedResidentBackupCopy> backup_copies;
        std::vector<Backup> backups;
        std::vector<std::shared_ptr<const void>> owners;
        std::size_t pageable = 0, bytes = 0, submitted = 0, exchanges = 0;
        std::size_t backup_misses = 0, allocation_misses = 0, source_misses = 0;
        std::optional<std::size_t> previous;
        std::vector<std::size_t> groups;
        std::vector<std::size_t> replaced_slots;
        if (replaced) {
            replaced_slots.reserve(jobs.size());
            replaced->reserve(jobs.size());
        }
        const cuda::RoutedWeightAllocationScope resident(true, !deferred);
        for (const auto& job : jobs) {
            const auto& incoming = candidates[job.incoming];
            const auto* outgoing = job.outgoing ? &candidates[*job.outgoing] : nullptr;
            const auto mapping =
                outgoing ? role_slot_mapping(incoming, *outgoing) : std::optional{std::array<std::size_t, 3>{0, 1, 2}};
            if (!mapping)
                continue;
            const auto& slot_plan = planned_slot(job);
            std::array<DenseTensor, 3> targets;
            std::array<Backup, 3> prepared_backups;
            std::array<Source, 3> payloads{};
            bool prepared = true;
            bool loading_sources = false;
            try {
                DenseTensor slot_image;
                std::size_t offset = 0;
                if (!outgoing) {
                    const auto bytes = fresh_bytes(slot_plan);
                    // Refilled experts can lend contiguous prefill workspace again
                    // when their backing uses the same segments as startup.
                    if (bytes <= refill_backing.remaining()) {
                        slot_image = refill_backing.allocate(device, bytes, 0);
                    } else if (bytes <= segment_bytes && refill_bytes >= segment_bytes &&
                               refill_room >= segment_bytes) {
                        try {
                            slot_image = refill_backing.allocate(device, bytes, segment_bytes);
                            refill_room -= segment_bytes;
                        } catch (const ResourceExhausted&) {
                        }
                    }
                    refill_bytes -= bytes;
                    if (!slot_image.defined()) {
                        slot_image = cuda::empty({static_cast<std::int64_t>(bytes)},
                                                 TensorOptions{}.device(device).dtype(kUInt8));
                        refill_room -= std::min(refill_room, bytes);
                    }
                }
                for (std::size_t i = 0; i < incoming.images.size(); ++i) {
                    const auto& source = incoming.images[i];
                    if (outgoing) {
                        const auto& victim = outgoing->images[(*mapping)[i]];
                        targets[i] = victim_slot(victim);
                        if (victim.source)
                            continue;
                        auto& backup = prepared_backups[i];
                        if (profile) {
                            const auto started = std::chrono::steady_clock::now();
                            ++backup_allocate_calls;
                            backup_allocate_bytes += victim.bytes;
                            try {
                                const HostAllocationProbe probe(backup_allocation_profile);
                                backup = allocate_backup(victim);
                            } catch (...) {
                                backup_allocate_ms += std::chrono::duration<double, std::milli>(
                                                          std::chrono::steady_clock::now() - started)
                                                          .count();
                                throw;
                            }
                            backup_allocate_ms +=
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                                    .count();
                        } else
                            backup = allocate_backup(victim);
                        if (!backup.target.defined()) {
                            ++backup_misses;
                            prepared = false;
                            break;
                        }
                        backup.key = victim.key;
                    } else if (!source.resident) {
                        // Keep the displaced expert's planned role boundaries
                        // when a smaller, hotter image fills its slot.
                        const auto capacity = slot_plan.images[i].capacity;
                        targets[i] = slot_image.narrow(0, static_cast<std::int64_t>(offset),
                                                       static_cast<std::int64_t>(capacity));
                        offset += capacity;
                    }
                }
                if (prepared) {
                    loading_sources = true;
                    for (std::size_t i = 0; i < incoming.images.size(); ++i)
                        if (targets[i].defined()) {
                            payloads[i] = retain(incoming.images[i]);
                            if (!explicit_jobs.empty() &&
                                (!payloads[i].mapped || !payloads[i].data || !payloads[i].owner)) {
                                ++source_misses;
                                prepared = false;
                                break;
                            }
                        }
                }
            } catch (const ResourceExhausted&) {
                if (loading_sources)
                    ++source_misses;
                else
                    ++allocation_misses;
                prepared = false;
            }
            // An expert owns all of its projections. A failed allocation
            // releases this expert's provisional storage and leaves other
            // same-layer swaps eligible for the same submission.
            if (!prepared)
                continue;
            if (diagnostic && outgoing && *mapping != std::array<std::size_t, 3>{0, 1, 2})
                ++diagnostic->role_permutations;
            if (job.replaced)
                replaced_slots.push_back(*job.replaced);
            if (previous && *previous != incoming.bundle)
                ends.push_back(copies.size());
            previous = incoming.bundle;
            const auto group = ends.size();
            ++submitted;
            exchanges += outgoing != nullptr;
            for (std::size_t i = 0; i < incoming.images.size(); ++i) {
                const auto& source = incoming.images[i];
                auto& target = targets[i];
                if (!target.defined())
                    continue;
                const auto* victim = outgoing ? &outgoing->images[(*mapping)[i]] : nullptr;
                auto& backup = prepared_backups[i];
                if (backup.target.defined()) {
                    backup_copies.push_back({target.narrow(0, 0, victim->bytes), backup.target});
                    backups.push_back(std::move(backup));
                    groups.push_back(group);
                }
                auto& payload = payloads[i];
                if (!payload.mapped) {
                    if (source.bytes > SIZE_MAX - pageable)
                        throw std::overflow_error("resident packet size overflows");
                    pageable += source.bytes;
                }
                bytes += source.bytes;
                const auto capacity = outgoing ? source.capacity : slot_plan.images[i].capacity;
                changes.push_back({source.key,
                                   victim ? victim->key : 0,
                                   target,
                                   capacity,
                                   payload.owner,
                                   {},
                                   incoming.bundle,
                                   incoming.expert,
                                   victim ? (victim->charge ? victim->charge : victim->capacity) : capacity});
                copies.push_back({target.narrow(0, 0, source.bytes), payload.data, payload.mapped});
                owners.push_back(std::move(payload.owner));
            }
        }
        ends.push_back(copies.size());
        if (allow_exchange && cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
            std::fprintf(stderr,
                         "runtime_routed_admission_prepared groups=%zu exchanges=%zu bytes=%zu "
                         "backup_misses=%zu allocation_misses=%zu source_misses=%zu\n",
                         submitted, exchanges, bytes, backup_misses, allocation_misses, source_misses);
        if (copies.empty())
            return 0;
        // Every pageable backup needs a pinned DMA destination before any
        // resident mapping is published or its old payload is overwritten.
        std::size_t prepared_backup_bytes = 0, staged_backup_bytes = 0, direct_pinned_backup_bytes = 0;
        for (const auto& backup : backups) {
            const auto size = backup.target.nbytes();
            if (size > SIZE_MAX - prepared_backup_bytes)
                throw std::overflow_error("resident backup size overflows");
            prepared_backup_bytes += size;
            if (backup.pinned)
                direct_pinned_backup_bytes += size;
            else
                staged_backup_bytes += size;
        }
        if (staged_backup_bytes > SIZE_MAX - pageable)
            throw std::overflow_error("resident upload and backup packet size overflows");
        const auto required_packet = pageable + staged_backup_bytes;
        const auto host_charge_after_prepare = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
        const auto net_host_growth =
            host_charge_after_prepare - std::min(host_charge_after_prepare, host_charge_before_prepare);
        // Payload is the minimum debit even when an idle allocator block was
        // reused. Net charge also covers padding and recovered source storage.
        const auto physical_debit = std::max(staged_backup_bytes, net_host_growth);
        if (physical_debit > host_free) {
            if (diagnostic)
                ++diagnostic->final_headroom_rejections;
            return 0;
        }
        auto spare = host_free - physical_debit;
        if (allow_exchange && explicit_jobs.empty() && (physical_debit || required_packet > packet_capacity)) {
            // Zero shortage refreshes headroom without evicting sources.
            const std::unordered_set<std::uint64_t> protected_keys;
            const auto refreshed = reserve_backup(0, protected_keys);
            // This snapshot already sees committed pages; do not debit twice.
            spare = std::min(spare, refreshed[1]);
        }
        const auto before_packet = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        reuse_routed_idle_packet(*slot, idle_packet, required_packet, device.index);
        idle_packet.owner = {};
        const auto actual_packet_capacity = slot->packet.defined() ? slot->packet.nbytes() : 0;
        if (required_packet > actual_packet_capacity) {
            if (allow_exchange && explicit_jobs.empty() && !physical_debit && required_packet <= packet_capacity) {
                // A callback may have replaced the leased slot. Fall back to
                // the ordinary growth check with a fresh physical snapshot.
                const std::unordered_set<std::uint64_t> protected_keys;
                spare = std::min(spare, reserve_backup(0, protected_keys)[1]);
            }
            constexpr auto limit = static_cast<std::size_t>(INT64_MAX);
            if (required_packet > limit)
                throw std::overflow_error("resident upload packet is too large");
            // Credit only an old packet whose final owner this reset releases.
            // A retained view must keep its physical charge and original bytes.
            const auto released_packet =
                slot->packet.defined() && slot->packet.storage().use_count() == 1 ? slot->packet.nbytes() : 0;
            const auto room = spare + std::min(released_packet, SIZE_MAX - spare);
            if (required_packet > room) {
                if (diagnostic)
                    ++diagnostic->final_headroom_rejections;
                return 0;
            }
            const auto rounded = std::bit_ceil(required_packet);
            const auto capacity = std::max(required_packet, std::min({rounded, room, limit}));
            const cuda::PinnedReclaimPause optional_packet;
            const auto options = TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true);
            // The slot's former upload has finished. Release its packet before
            // growing it so idle staging does not compete with the new allocation.
            slot->packet = {};
            try {
                slot->packet = cuda::empty({static_cast<std::int64_t>(capacity)}, options);
            } catch (const ResourceExhausted&) {
                if (capacity == required_packet) {
                    if (diagnostic)
                        ++diagnostic->packet_allocation_rejections;
                    return 0;
                }
                try {
                    slot->packet = cuda::empty({static_cast<std::int64_t>(required_packet)}, options);
                } catch (const ResourceExhausted&) {
                    if (diagnostic)
                        ++diagnostic->packet_allocation_rejections;
                    return 0;
                }
            }
        }
        const auto before_pack = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto packed_bytes = deferred ? 0 : pack_routed_resident_copies(copies, slot->packet);
        auto backup_offset = packed_bytes;
        if (slot->packet.defined()) {
            for (std::size_t i = 0; i < backups.size(); ++i) {
                auto& backup = backups[i];
                const auto bytes = backup.target.nbytes();
                if (backup.pinned)
                    continue;
                if (bytes > slot->packet.nbytes() - backup_offset)
                    throw std::logic_error("resident pageable backup exceeds its pinned packet");
                backup.staging =
                    slot->packet.narrow(0, static_cast<std::int64_t>(backup_offset), static_cast<std::int64_t>(bytes));
                backup_copies[i].target = backup.staging;
                backup_offset += bytes;
            }
        }
        const auto unstaged_pageable_bytes = staged_backup_bytes - (backup_offset - packed_bytes);
        if (unstaged_pageable_bytes)
            throw std::logic_error("resident pageable backup has no pinned DMA destination");
        const auto packed_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (explicit_jobs.empty() && (!slot->signals || !slot->signals->fits(device, ends.size()))) {
            int mapped = 0;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
            slot->signals.reset();
            if (mapped) {
                try {
                    slot->signals = cuda::make_graph_resource<RoutedResidentSignals>(device, ends.size());
                } catch (const ResourceExhausted&) {
                }
            }
        }
        const auto signals = explicit_jobs.empty() ? slot->signals : nullptr;
        if (signals)
            signals->reset(ends.size());
        const auto before_events = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto progress = cuda::make_graph_resource<RoutedResidentUpload>(ends.size(), signals);
        const auto events_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::shared_ptr<const RoutedLayerUpload> last;
        std::vector<std::size_t> backup_ends;
        backup_ends.reserve(ends.size());
        std::size_t backup = 0;
        const auto before_slot_clear =
            profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        slot->sources.clear();
        slot->groups.clear();
        const auto slot_cleared_at =
            profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (std::size_t group = 0, begin = 0; group < ends.size(); ++group) {
            auto ready = std::make_shared<RoutedLayerUpload>(RoutedLayerUpload{progress, group});
            last = ready;
            slot->groups.push_back(ready);
            for (; begin < ends[group]; ++begin) {
                auto& change = changes[begin];
                change.ready = ready;
                slot->sources.emplace_back(change.incoming >> 32, group);
                if (change.outgoing)
                    slot->sources.emplace_back(change.outgoing >> 32, group);
            }
            while (backup < backups.size() && groups[backup] == group)
                backups[backup++].ready = ready;
            backup_ends.push_back(backup);
        }
        std::vector<RoutedBackupHostCopy::Copy> host_copies;
        for (const auto& image : backups)
            if (image.staging.defined())
                host_copies.push_back({image.staging, image.target, image.owner});
        auto host_copy = host_copies.empty()
                             ? nullptr
                             : std::make_shared<RoutedBackupHostCopy>(last, std::move(host_copies), profile);
        for (auto& image : backups)
            if (image.staging.defined())
                image.host_copy = host_copy;
        std::ranges::sort(slot->sources);
        const auto duplicates = std::ranges::unique(slot->sources);
        slot->sources.erase(duplicates.begin(), duplicates.end());
        slot->device = device.index;
        slot->submission = ++submissions_;
        auto& transfer = streams_[device.index];
        if (!transfer)
            transfer = std::make_shared<cuda::Stream>(device.index);
        const auto before_readers =
            profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto readers = deferred ? nullptr : cuda::make_graph_resource<cuda::Event>();
        if (readers)
            readers->record(producer.stream());
        const auto readers_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto old_backups = backups_.size();
        slot->owners = owners;
        slot->ready = std::move(last);
        slot->host_copy = host_copy;
        const auto before_publish =
            profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        try {
            backups_.insert(backups_.end(), backups.begin(), backups.end());
            publish(changes);
        } catch (...) {
            const auto error = std::current_exception();
            rollback(changes);
            backups_.resize(old_backups);
            progress->fail(error);
            if (host_copy)
                host_copy->fail(error);
            slot->ready.reset();
            slot->owners.clear();
            slot->host_copy.reset();
            throw;
        }
        const auto published_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (deferred) {
            try {
                // The existing upload owns the source images. The worker owns
                // target views, packet, stream and progress, never caller locals.
                submit_routed_resident_upload(progress, std::move(copies), std::move(ends), slot->packet, producer,
                                              transfer);
            } catch (...) {
                const auto error = std::current_exception();
                rollback(changes);
                progress->fail(error);
                slot->ready.reset();
                slot->owners.clear();
                slot->sources.clear();
                slot->groups.clear();
                throw;
            }
            return bytes;
        }
        // The admission worker must submit every device operation before
        // the next graph can wait on host service. Transfers still complete
        // asynchronously and publish readiness per layer.
        try {
            transfer->wait(*readers);
            // Complete the layer's backups before replacing any of its weights.
            // An idle tail in the upload packet can receive pageable backups.
            RoutedResidentSubmitProfile submit_profile;
            const auto before_submit =
                profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            queue_routed_resident_copies(copies, ends, slot->packet,
                                         cuda::StreamHandle(transfer->device(), transfer->get(), transfer), *progress,
                                         backup_copies, backup_ends, allow_exchange ? 0 : routed_dma_mode(),
                                         profile ? &submit_profile : nullptr);
            if (profile)
                std::fprintf(
                    stderr,
                    "runtime_routed_admission_transfer groups=%zu packed_bytes=%zu staged_backup_bytes=%zu "
                    "prepare_ms=%.3f pack_ms=%.3f submit_ms=%.3f packet_ms=%.3f "
                    "ready_publish_ms=%.3f signals_setup_ms=%.3f event_create_ms=%.3f reader_event_ms=%.3f "
                    "slot_release_ms=%.3f publish_ms=%.3f new_events=%zu published_images=%zu backup_images=%zu "
                    "backup_allocate_ms=%.3f backup_allocate_calls=%zu backup_allocate_bytes=%zu "
                    "submit_d2h_ms=%.3f submit_d2h_calls=%zu submit_d2h_bytes=%zu "
                    "submit_h2d_ms=%.3f submit_h2d_batches=%zu submit_h2d_ranges=%zu submit_h2d_bytes=%zu "
                    "submit_record_stream_ms=%.3f submit_record_stream_calls=%zu "
                    "submit_landing_ms=%.3f submit_landing_calls=%zu submit_event_ms=%.3f submit_event_calls=%zu "
                    "submit_stream_query_ms=%.3f submit_stream_query_calls=%zu "
                    "direct_pinned_backup_bytes=%zu unstaged_pageable_bytes=%zu "
                    "backup_alloc_pin_ms=%.3f backup_alloc_pin_calls=%zu "
                    "backup_alloc_pool_ms=%.3f backup_alloc_pool_wait_ms=%.3f backup_alloc_pool_locked_ms=%.3f "
                    "backup_alloc_pool_hits=%zu backup_alloc_pool_misses=%zu "
                    "backup_alloc_new_ms=%.3f backup_alloc_new_calls=%zu backup_alloc_new_bytes=%zu "
                    "backup_alloc_owner_ms=%.3f backup_alloc_owner_calls=%zu\n",
                    ends.size(), packed_bytes, backup_offset - packed_bytes,
                    std::chrono::duration<double, std::milli>(before_pack - before_prepare).count(),
                    std::chrono::duration<double, std::milli>(packed_at - before_pack).count(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before_submit).count(),
                    std::chrono::duration<double, std::milli>(before_pack - before_packet).count(),
                    std::chrono::duration<double, std::milli>(before_submit - packed_at).count(),
                    std::chrono::duration<double, std::milli>(before_events - packed_at).count(),
                    std::chrono::duration<double, std::milli>(events_at - before_events).count(),
                    std::chrono::duration<double, std::milli>(readers_at - before_readers).count(),
                    std::chrono::duration<double, std::milli>((slot_cleared_at - before_slot_clear) +
                                                              (before_publish - readers_at))
                        .count(),
                    std::chrono::duration<double, std::milli>(published_at - before_publish).count(),
                    ends.size() + std::size_t(readers != nullptr), changes.size(), backups.size(), backup_allocate_ms,
                    backup_allocate_calls, backup_allocate_bytes, submit_profile.d2h_ms, submit_profile.d2h_calls,
                    submit_profile.d2h_bytes, submit_profile.h2d_ms, submit_profile.h2d_batches,
                    submit_profile.h2d_ranges, submit_profile.h2d_bytes, submit_profile.record_stream_ms,
                    submit_profile.record_stream_calls, submit_profile.landing_ms, submit_profile.landing_calls,
                    submit_profile.event_ms, submit_profile.event_calls, submit_profile.stream_query_ms,
                    submit_profile.stream_query_calls, direct_pinned_backup_bytes, unstaged_pageable_bytes,
                    backup_allocation_profile.pinned_ms, backup_allocation_profile.pinned_calls,
                    backup_allocation_profile.pool_ms, backup_allocation_profile.pool_wait_ms,
                    backup_allocation_profile.pool_locked_ms, backup_allocation_profile.pool_hits,
                    backup_allocation_profile.pool_misses, backup_allocation_profile.new_ms,
                    backup_allocation_profile.new_calls, backup_allocation_profile.new_bytes,
                    backup_allocation_profile.owner_ms, backup_allocation_profile.owner_calls);
            // Every GPU fence is now recorded. Keep the CPU-tail dispatch out
            // of the existing GPU submission timing range.
            submit_routed_backup_host_copy(host_copy);
            // Fixed slots can be read by prefill as soon as they are published.
            if (!explicit_jobs.empty())
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaStreamWaitEvent(producer.stream(), slot->ready->wait_recorded().get(), 0));
        } catch (...) {
            const auto error = std::current_exception();
            try {
                transfer->synchronize();
            } catch (...) {
                std::terminate();
            }
            progress->fail(error);
            if (host_copy)
                host_copy->fail(error);
            std::rethrow_exception(error);
        }
        if (replaced)
            replaced->assign(replaced_slots.begin(), replaced_slots.end());
        return bytes;
    }

    // Request IDs are ordered by this layer's prompt demand. The caller
    // holds the cache writer lock and excludes loaned or busy donor images.
    // Fixed slots need no new device storage, backup, budget change or host wait.
    template <class Retain, class VictimSlot, class Publish, class Rollback>
    std::size_t exchange_prefill(std::span<Candidate> candidates, Device device,
                                 std::span<const std::int64_t> ordered_ids, std::span<const std::size_t> route_counts,
                                 std::size_t prompt_rows, Retain retain, VictimSlot victim_slot, Publish publish,
                                 Rollback rollback) {
        if (ordered_ids.empty())
            return 0;
        if (std::ranges::any_of(ordered_ids, [&](auto id) { return id < 0 || std::size_t(id) >= candidates.size(); }))
            return 0;
        const cuda::DeviceGuard guard(device.index);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(cuda::current_stream(device.index).stream(), &capture));
        if (capture != cudaStreamCaptureStatusNone)
            return 0;
        const auto bundle = candidates[ordered_ids.front()].bundle;
        const auto present = [](const Candidate& candidate) {
            return !candidate.images.empty() && std::ranges::all_of(candidate.images, &Image::resident);
        };
        const auto resident_count = static_cast<std::size_t>(std::ranges::count_if(candidates, present));
        const auto quota = std::min(ordered_ids.size(), resident_count);
        if (!quota)
            return 0;
        const bool warm = has_decode_history() && prompt_rows && route_counts.size() == candidates.size();
        const auto prompt_unit = warm ? engine::expert_prefill_usage(1, prompt_rows) : 1.f;
        const auto score = [&](std::size_t index) {
            return warm ? static_cast<float>(route_counts[index]) + candidates[index].heat / prompt_unit
                        : candidates[index].heat;
        };
        std::vector<bool> protected_experts(candidates.size(), false);
        for (const auto index : ordered_ids)
            if (candidates[index].bundle != bundle)
                throw std::invalid_argument("prefill exchanges require one layer");
        std::vector<std::size_t> prompted;
        if (warm) {
            for (std::size_t i = 0; i < route_counts.size(); ++i)
                if (route_counts[i])
                    prompted.push_back(i);
            const auto keep = std::min(resident_count, prompted.size());
            std::partial_sort(prompted.begin(), prompted.begin() + keep, prompted.end(), [&](auto a, auto b) {
                return route_counts[a] != route_counts[b] ? route_counts[a] > route_counts[b] : a < b;
            });
            for (const auto index : std::span(prompted).first(keep))
                protected_experts[index] = true;
        } else {
            for (const auto index : ordered_ids)
                protected_experts[index] = true;
        }
        std::vector<bool> selected(candidates.size(), false);
        std::vector<Job> jobs;
        jobs.reserve(quota);
        const auto complete = [](const Candidate& candidate) {
            return !candidate.images.empty() && std::ranges::all_of(candidate.images, [](const Image& image) {
                return image.resident && image.ready && image.source && image.bytes && image.capacity >= image.bytes;
            });
        };
        std::vector<std::size_t> donors;
        donors.reserve(candidates.size());
        for (std::size_t i = 0; i < candidates.size(); ++i)
            if (!protected_experts[i] && candidates[i].bundle == bundle && complete(candidates[i]))
                donors.push_back(i);
        if (donors.empty())
            return 0;
        const auto order = [&](auto index) { return std::pair{score(index), candidates[index].expert}; };
        std::ranges::sort(donors, [&](auto a, auto b) { return order(a) < order(b); });
        const auto compatible = [&](const Candidate& incoming, const Candidate& donor) {
            const auto mapping = role_slot_mapping(incoming, donor);
            if (!mapping)
                return false;
            const TensorStorage* backing = nullptr;
            std::array<std::uintptr_t, 3> begins{}, ends{};
            for (std::size_t role = 0; role < incoming.images.size(); ++role) {
                const auto& source = incoming.images[role];
                const auto& old = donor.images[(*mapping)[role]];
                if (source.capacity > old.capacity || source.bytes > old.capacity)
                    return false;
                const auto target = victim_slot(old);
                if (!target.defined() || target.device() != device || !target.is_contiguous() ||
                    target.nbytes() < old.capacity || !target.storage())
                    return false;
                const auto* storage = target.storage().get();
                const auto begin = reinterpret_cast<std::uintptr_t>(target.data_ptr());
                const auto base = reinterpret_cast<std::uintptr_t>(storage->base);
                if (begin < base || begin - base > storage->bytes || old.capacity > storage->bytes - (begin - base))
                    return false;
                if (backing && storage != backing)
                    return false;
                if (old.capacity > UINTPTR_MAX - begin)
                    return false;
                const auto end = begin + old.capacity;
                for (std::size_t other = 0; other < role; ++other)
                    if (begin < ends[other] && begins[other] < end)
                        return false;
                backing = storage;
                begins[role] = begin;
                ends[role] = end;
            }
            return true;
        };
        std::vector<std::int64_t> ranked;
        auto incoming_ids = ordered_ids.first(quota);
        if (warm) {
            ranked.assign(ordered_ids.begin(), ordered_ids.end());
            std::ranges::stable_sort(ranked, [&](auto a, auto b) { return score(a) > score(b); });
            incoming_ids = ranked;
        }
        for (const auto id : incoming_ids) {
            if (jobs.size() == quota)
                break;
            const auto index = static_cast<std::size_t>(id);
            if (selected[index])
                continue;
            selected[index] = true;
            const auto& incoming = candidates[index];
            if (incoming.images.empty() || !std::ranges::all_of(incoming.images, [](const Image& image) {
                    return !image.resident && image.ready && image.source && image.mapped && image.bytes &&
                           image.capacity && image.bytes <= image.capacity;
                }))
                continue;
            std::optional<std::size_t> victim;
            for (const auto donor : donors) {
                const auto& candidate = candidates[donor];
                if (selected[donor])
                    continue;
                if (warm && score(index) < score(donor) + engine::expert_replacement_margin)
                    break;
                if (compatible(incoming, candidate)) {
                    victim = donor;
                    break;
                }
            }
            if (!victim)
                continue;
            selected[*victim] = true;
            jobs.push_back({index, *victim});
        }
        if (jobs.empty())
            return 0;
        const auto bytes = admit(
            candidates, device, 0, 0, 0, 0, retain, victim_slot, [](const Image&) { return Backup{}; }, publish,
            rollback, jobs.size(), true, 0, 0, [](std::size_t, const auto&) { return std::array<std::size_t, 3>{}; },
            [](Image&) {}, nullptr, nullptr, jobs);
        if (bytes && cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
            std::fprintf(stderr, "runtime_routed_prefill_swap layer=%zu bytes=%zu\n", bundle, bytes);
        return bytes;
    }

    template <class Space, class Retain, class VictimSlot, class AllocateBackup, class Publish, class Rollback,
              class Consume>
    std::size_t restore(std::vector<Candidate>& candidates, Device device, Space space, Retain retain,
                        VictimSlot victim_slot, AllocateBackup allocate_backup, Publish publish, Rollback rollback,
                        Consume consume) {
        std::size_t total = 0;
        std::size_t replaced_count = 0;
        std::vector<std::size_t> replaced;
        // Copy packets change eligibility and capacity. Their route scores
        // stay fixed until this prefill boundary has been fully restored.
        const auto order = refill_order(candidates);
        if (order.slots.empty())
            return 0;
        std::unordered_map<std::uint64_t, Image*> images;
        for (auto& candidate : candidates)
            for (auto& image : candidate.images)
                images.emplace(image.key, &image);
        for (;;) {
            const auto [logical, physical, backup, host, reusable] = space();
            if (!logical || !physical)
                break;
            const auto bytes = admit(
                candidates, device, logical, physical, backup, host, retain, victim_slot, allocate_backup,
                [&](const auto& changes) {
                    publish(changes);
                    for (const auto& change : changes)
                        images.at(change.incoming)->resident = true;
                },
                rollback, SIZE_MAX, false, reusable, backup,
                [](std::size_t, const auto&) { return std::array<std::size_t, 3>{}; }, [](Image&) {}, &replaced,
                &order);
            if (!bytes)
                break;
            for (const auto index : replaced) {
                auto& prior = candidates[index];
                std::array<std::uint64_t, 3> keys{};
                std::size_t count = 0;
                for (const auto& image : prior.images)
                    keys[count++] = image.key;
                consume(std::span{keys}.first(count));
                prior.displaced = prior.retained = prior.refill_slot = false;
                prior.refill_margin = 0;
            }
            replaced_count += replaced.size();
            replaced.clear();
            if (bytes > SIZE_MAX - total)
                throw std::overflow_error("restored expert bytes overflow");
            total += bytes;
        }
        if (cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false)) {
            const auto eligible = std::ranges::count_if(candidates, &Candidate::refill_slot);
            if (total)
                std::fprintf(stderr, "runtime_routed_prefill_refill eligible_slots=%zu replacements=%zu bytes=%zu\n",
                             static_cast<std::size_t>(eligible) + replaced_count, replaced_count, total);
        }
        return total;
    }

    template <class Retain, class VictimSlot, class AllocateBackup, class Publish, class Rollback, class ReserveBackup,
              class InspectVictim>
    std::size_t exchange_prompt_residents(std::span<Candidate> candidates, Device device, std::size_t backup_free,
                                          std::size_t host_free, std::size_t reusable_backup, std::size_t host_capacity,
                                          Retain retain, VictimSlot victim_slot, AllocateBackup allocate_backup,
                                          Publish publish, Rollback rollback, ReserveBackup reserve_backup,
                                          InspectVictim inspect_victim) {
        // Prompt scores can exchange paid slots after restoring displaced
        // experts. Only the regular refill pass can allocate new device slots.
        return admit(candidates, device, 0, 0, backup_free, host_free, retain, victim_slot, allocate_backup, publish,
                     rollback, engine::expert_replacements_per_window, true, reusable_backup, host_capacity,
                     reserve_backup, inspect_victim);
    }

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

    static bool refill_donor(const Candidate& candidate) {
        return !candidate.displaced && candidate.refill_margin > 0 && !candidate.images.empty() &&
               std::ranges::all_of(candidate.images, [](const Image& image) {
                   return !image.resident && image.ready && image.source && !image.recovery_bytes;
               });
    }

    static void order_refill_slots(std::span<const Candidate> candidates, std::vector<std::size_t>& order,
                                   std::size_t available = SIZE_MAX) {
        order.clear();
        for (std::size_t i = 0; i < candidates.size(); ++i)
            if (fits_new_slots(candidates[i], available))
                order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
            if (candidates[a].displaced != candidates[b].displaced)
                return candidates[a].displaced;
            return candidates[a].heat > candidates[b].heat;
        });
    }

    static RefillOrder refill_order(std::span<const Candidate> candidates) {
        RefillOrder order;
        order_refill_slots(candidates, order.slots);
        if (std::ranges::none_of(candidates, &Candidate::refill_slot))
            return order;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const auto& candidate = candidates[i];
            if (refill_donor(candidate))
                order.donors[candidate.bundle].push_back(i);
        }
        for (auto& [_, group] : order.donors)
            std::stable_sort(group.begin(), group.end(),
                             [&](auto a, auto b) { return candidates[a].heat > candidates[b].heat; });
        return order;
    }

    void replace_refill_jobs(std::span<Candidate> candidates, const RefillOrder& order) {
        for (auto& job : jobs_) {
            const auto& prior = candidates[job.incoming];
            if (!prior.refill_slot ||
                !std::ranges::all_of(prior.images, [](const Image& image) { return !image.resident && image.ready; }))
                continue;
            const auto group = order.donors.find(prior.bundle);
            if (group == order.donors.end())
                continue;
            for (const auto index : group->second) {
                const auto& candidate = candidates[index];
                if (candidate.heat <= prior.heat + prior.refill_margin)
                    break;
                if (selected_[index] || !refill_donor(candidate) ||
                    !std::ranges::equal(prior.images, candidate.images, [](const Image& before, const Image& after) {
                        return before.capacity >= after.capacity && before.bytes >= after.bytes &&
                               (!before.mapped || after.mapped);
                    }))
                    continue;
                job.replaced = job.incoming;
                job.incoming = index;
                selected_[index] = true;
                break;
            }
        }
    }

    static double exchange_margin(const Candidate& incoming, const Candidate& outgoing) {
        double upload = 0, overhead = 0;
        for (const auto& image : incoming.images) {
            upload += double(image.bytes);
            if (!image.mapped)
                overhead += double(image.bytes);
        }
        for (const auto& image : outgoing.images)
            if (!image.source)
                overhead += double(image.bytes);
        return engine::expert_replacement_margin + (upload ? overhead / upload : 0.);
    }

    template <class InspectVictim>
    const std::vector<MoeResidencyRanker::Pair>&
    rank_swaps(std::span<Candidate> candidates, InspectVictim inspect_victim, DecisionProfile* diagnostic = nullptr) {
        ranked_candidates_.clear();
        inspected_victims_.assign(candidates.size(), false);
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const auto& candidate = candidates[i];
            const auto& images = candidate.images;
            if (selected_[i] || images.empty())
                continue;
            if (std::ranges::any_of(
                    images, [](const Image& image) { return !image.ready || (!image.resident && !image.source); })) {
                if (diagnostic) {
                    diagnostic->not_ready_candidates +=
                        std::ranges::any_of(images, [](const Image& image) { return !image.ready; });
                    diagnostic->missing_source_candidates += std::ranges::any_of(
                        images, [](const Image& image) { return !image.resident && !image.source; });
                }
                continue;
            }
            const auto resident = std::ranges::count_if(images, &Image::resident);
            const bool hot = std::size_t(resident) == images.size();
            if (!hot && (resident || candidate.heat < engine::expert_min_admission_heat))
                continue;
            // Encoded images share paid slots across layers when their capacities fit.
            RankedCandidate entry{{0, images.size(), 0, 0, 0}, i, hot ? 1 : 0};
            ranked_candidates_.push_back(entry);
        }
        const auto earlier = [](const RankedCandidate& a, const RankedCandidate& b) {
            return std::tie(a.key, a.index) < std::tie(b.key, b.index);
        };
        if (!std::ranges::is_sorted(ranked_candidates_, earlier))
            std::ranges::sort(ranked_candidates_, earlier);
        const auto compatible = [&](const auto& incoming, const auto& outgoing) {
            const auto& source = candidates[incoming.bundle];
            auto& target = candidates[outgoing.bundle];
            if (source.bundle != target.bundle && (!source.retained || target.retained))
                return false;
            if (!role_slot_mapping(source, target)) {
                if (diagnostic)
                    ++diagnostic->capacity_pair_rejections;
                return false;
            }
            // Check actual copy costs before consuming a donor. Later incoming
            // experts reuse its inspected backup state within this round.
            if (!inspected_victims_[outgoing.bundle]) {
                for (auto& image : target.images)
                    inspect_victim(image);
                inspected_victims_[outgoing.bundle] = true;
            }
            const auto gain = source.heat - target.heat;
            const bool compatible = gain >= exchange_margin(source, target);
            if (diagnostic && !compatible && gain >= engine::expert_replacement_margin)
                ++diagnostic->copy_margin_pair_rejections;
            return compatible;
        };
        const auto waste = [&](const auto& incoming, const auto& outgoing) {
            const auto capacity = [&](const auto& expert) {
                std::size_t total = 0;
                for (const auto& image : candidates[expert.bundle].images)
                    total += image.capacity;
                return total;
            };
            return capacity(outgoing) - capacity(incoming);
        };
        ranking_.begin();
        const RankedCandidate* previous = nullptr;
        for (const auto& entry : ranked_candidates_) {
            if (previous && previous->key != entry.key)
                ranking_.finish_group(compatible, waste);
            ranking_.add({static_cast<int>(entry.index), 0}, candidates[entry.index].heat, entry.placement);
            previous = &entry;
        }
        ranking_.finish_group(compatible, waste);
        return ranking_.finish();
    }

  public:
    // The boundary can restore all eligible RAM images without changing live
    // window quotas or evicting another resident. Displaced images rank first.
    template <class InspectVictim>
    const std::vector<Job>& plan(std::span<Candidate> candidates, std::size_t available, std::size_t backup_free,
                                 std::size_t host_free, std::size_t packet_capacity, std::size_t group_limit,
                                 bool allow_exchange, std::size_t reusable_backup, InspectVictim inspect_victim,
                                 const RefillOrder* refill = nullptr, DecisionProfile* diagnostic = nullptr) {
        constexpr std::size_t packet_limit = std::size_t(64) << 20;
        // Live exchanges can defer a candidate to the next decode window.
        // Grow an existing packet only when a single expert cannot fit.
        const auto batch_limit =
            allow_exchange && packet_capacity ? std::min(packet_limit, packet_capacity) : packet_limit;
        auto& jobs = jobs_;
        jobs.clear();
        auto& selected = selected_;
        selected.assign(candidates.size(), false);
        std::size_t pageable = 0, backup_bytes = 0, recovery_bytes = 0;
        const auto accept = [&](std::size_t bytes, std::size_t backup = 0, std::size_t recovery = 0) {
            if (bytes > SIZE_MAX - pageable)
                return false;
            if (backup > backup_free - backup_bytes) {
                if (diagnostic)
                    ++diagnostic->backup_limit_rejections;
                return false;
            }
            const auto backup_total = backup_bytes + backup;
            // A victim without a RAM source may need a pageable backup.
            // Its reverse copy shares the pinned packet with incoming data.
            // Price both directions before choosing a live exchange batch.
            if (backup_total > SIZE_MAX - (pageable + bytes))
                return false;
            const auto total = pageable + bytes;
            const auto growth = total - std::min(total, packet_capacity);
            const auto backup_growth = backup_total - std::min(backup_total, reusable_backup);
            if (recovery > host_free - recovery_bytes) {
                if (diagnostic)
                    ++diagnostic->host_limit_rejections;
                return false;
            }
            const auto spare = host_free - (recovery + recovery_bytes);
            if (backup_growth > spare || growth > spare - backup_growth) {
                if (diagnostic)
                    ++diagnostic->host_limit_rejections;
                return false;
            }
            const auto previous = pageable + backup_bytes;
            const auto staged = total + backup_total;
            const bool fits = staged == previous || previous == 0 || staged <= batch_limit;
            if (diagnostic && !fits)
                ++diagnostic->packet_limit_rejections;
            return fits;
        };
        if (!refill && available)
            order_refill_slots(candidates, order_, available);
        const auto order = available ? std::span(refill ? refill->slots : order_) : std::span<const std::size_t>{};
        for (const auto index : order) {
            if (jobs.size() == group_limit)
                break;
            const auto& candidate = candidates[index];
            if (!candidate.retained && !candidate.displaced)
                continue;
            std::size_t capacity = 0, packet = 0, recovery = 0;
            bool valid = !candidate.images.empty();
            for (const auto& image : candidate.images) {
                valid &= image.ready && (image.resident || image.source);
                if (image.resident)
                    continue;
                if (image.capacity > SIZE_MAX - capacity || image.bytes > SIZE_MAX - packet ||
                    image.recovery_bytes > SIZE_MAX - recovery) {
                    valid = false;
                    break;
                }
                capacity += image.capacity;
                if (!image.mapped)
                    packet += image.bytes;
                recovery += image.recovery_bytes;
            }
            if (!valid || !capacity || capacity > available || !accept(packet, 0, recovery))
                continue;
            jobs.push_back({index, {}});
            selected[index] = true;
            available -= capacity;
            pageable += packet;
            recovery_bytes += recovery;
        }
        if (!allow_exchange) {
            if (std::ranges::any_of(jobs, [&](const Job& job) { return candidates[job.incoming].refill_slot; })) {
                if (refill)
                    replace_refill_jobs(candidates, *refill);
                else
                    replace_refill_jobs(candidates, refill_order(candidates));
            }
            std::stable_sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) {
                return std::tie(candidates[a.incoming].bundle, candidates[a.incoming].expert) <
                       std::tie(candidates[b.incoming].bundle, candidates[b.incoming].expert);
            });
            return jobs;
        }
        const auto& pairs = rank_swaps(candidates, inspect_victim, diagnostic);
        for (const auto& pair : pairs) {
            if (jobs.size() == group_limit)
                break;
            const auto incoming = std::size_t(pair.incoming.bundle), outgoing = std::size_t(pair.outgoing.bundle);
            std::size_t packet = 0, backup = 0;
            for (const auto& image : candidates[incoming].images) {
                if (!image.mapped)
                    packet += image.bytes;
            }
            for (const auto& image : candidates[outgoing].images) {
                if (!image.source)
                    backup += image.bytes;
            }
            // Charge packing and reverse copies in units of a normal upload.
            // A pinned source with a backed victim pays only the base margin.
            if (pair.gain < exchange_margin(candidates[incoming], candidates[outgoing]))
                continue;
            if (!accept(packet, backup))
                continue;
            jobs.push_back({incoming, outgoing});
            pageable += packet;
            backup_bytes += backup;
        }
        std::stable_sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) {
            return std::tie(candidates[a.incoming].bundle, candidates[a.incoming].expert) <
                   std::tie(candidates[b.incoming].bundle, candidates[b.incoming].expert);
        });
        return jobs;
    }
};

} // namespace tyloi::weights
