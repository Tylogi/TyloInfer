#pragma once

#include "engine/memory/host.h"
#include "engine/memory/parallel.h"

#include <chrono>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace tyloi::cuda {

struct RoutedReplayProfile {
    std::chrono::nanoseconds route_wait{}, host_prepare{}, host_expert_math{};
    std::chrono::nanoseconds source_snapshot{}, source_pinning{}, source_read{}, transfer_plan{};
    std::chrono::nanoseconds operator_plan{}, source_packing{};
    std::chrono::nanoseconds source_pin_copy{};
    std::chrono::nanoseconds source_pin_lock{}, source_pin_prepare{}, source_pin_publish{}, source_pin_retire{};
    memory::HostAllocationProfile source_pin_release;
    bool collect_host_copy_details = false;
    memory::HostCopyProfile pin_copies, packing_copies;
    std::uint64_t source_pin_bytes = 0, source_pin_images = 0, source_pin_batches = 0;
    std::uint64_t source_pin_donor_probes = 0, source_pin_donor_capacity = 0;
    std::uint64_t source_pin_donor_busy = 0, source_pin_donor_missing = 0;
    std::uint64_t host_gate_up_ns = 0, host_down_ns = 0;
    std::uint64_t host_pool_wait_ns = 0, host_pool_wake_ns = 0, host_pool_work_ns = 0;
    std::uint64_t cpu_experts = 0, cpu_split_samples = 0;
    std::uint64_t upload_bytes = 0, source_bytes = 0;
    std::uint64_t upload_images = 0, upload_payload_bytes = 0, unique_upload_images = 0, unique_upload_bytes = 0;
    std::uint64_t device_hit_images = 0, device_hit_bytes = 0;
    std::uint64_t resident_kernel_experts = 0, resident_kernel_route_slots = 0;
    std::uint64_t resident_gate_up_bytes = 0, resident_down_bytes = 0;
    std::uint64_t cpu_selected_images = 0, cpu_selected_bytes = 0;
    std::uint64_t reused_payload_images = 0;
    std::uint64_t route_slots = 0, grouped_experts = 0, unique_experts = 0;
    std::uint64_t repeated_payload_bytes = 0;
    std::uint64_t reused_payload_bytes = 0;

    void record_routes(const void* layer, std::size_t slots, std::span<const std::int64_t> experts) {
        route_slots += slots;
        grouped_experts += experts.size();
        auto& seen = routes_[layer];
        for (const auto expert : experts)
            unique_experts += seen.insert(expert).second;
    }

    void record_upload(const void* bank, std::int64_t expert, std::size_t bytes) {
        ++upload_images;
        upload_payload_bytes += bytes;
        if (uploads_[bank].insert(expert).second) {
            ++unique_upload_images;
            unique_upload_bytes += bytes;
        } else
            repeated_payload_bytes += bytes;
    }

    void record_device_hit(std::size_t bytes) noexcept {
        ++device_hit_images;
        device_hit_bytes += bytes;
    }

  private:
    using ExpertSet = std::unordered_map<const void*, std::unordered_set<std::int64_t>>;
    ExpertSet routes_, uploads_;
};

inline thread_local RoutedReplayProfile* routed_replay_profile = nullptr;

inline void routed_copy_host_ranges(const std::vector<memory::HostCopy>& copies,
                                    memory::HostCopyProfile RoutedReplayProfile::* field) {
    auto* profile = routed_replay_profile;
    if (!profile || !profile->collect_host_copy_details) {
        memory::copy_host_ranges(copies);
        return;
    }
    memory::HostCopyProfile observation;
    observation.inspect_source_pages = true;
    observation.inspect_destination_pages = true;
    try {
        memory::copy_host_ranges_profiled(copies, observation);
    } catch (...) {
        (profile->*field).merge(observation);
        throw;
    }
    (profile->*field).merge(observation);
}

class RoutedProfileScope {
  public:
    explicit RoutedProfileScope(std::chrono::nanoseconds RoutedReplayProfile::* field)
        : target_(routed_replay_profile ? &(routed_replay_profile->*field) : nullptr),
          started_(target_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    ~RoutedProfileScope() {
        if (target_)
            *target_ += std::chrono::steady_clock::now() - started_;
    }
    RoutedProfileScope(const RoutedProfileScope&) = delete;
    RoutedProfileScope& operator=(const RoutedProfileScope&) = delete;

  private:
    std::chrono::nanoseconds* target_;
    std::chrono::steady_clock::time_point started_;
};

} // namespace tyloi::cuda
