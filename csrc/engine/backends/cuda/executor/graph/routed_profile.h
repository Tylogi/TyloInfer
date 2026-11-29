#pragma once

#include <chrono>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace tyloi::cuda {

struct RoutedReplayProfile {
    std::chrono::nanoseconds route_wait{}, host_prepare{}, host_expert_math{};
    std::uint64_t host_gate_up_ns = 0, host_down_ns = 0;
    std::uint64_t host_pool_wait_ns = 0, host_pool_wake_ns = 0, host_pool_work_ns = 0;
    std::uint64_t cpu_experts = 0;
    std::uint64_t upload_bytes = 0, source_bytes = 0;
    std::uint64_t route_slots = 0, grouped_experts = 0, unique_experts = 0;
    std::uint64_t repeated_payload_bytes = 0;
    std::uint64_t reused_payload_bytes = 0;

    void record_routes(const void* layer, std::size_t slots, std::span<const std::int64_t> experts) {
        route_slots += slots;
        grouped_experts += experts.size();
        auto& seen = routes_[layer];
        for (const auto expert : experts) unique_experts += seen.insert(expert).second;
    }

    void record_upload(const void* bank, std::int64_t expert, std::size_t bytes) {
        if (!uploads_[bank].insert(expert).second) repeated_payload_bytes += bytes;
    }

private:
    using ExpertSet = std::unordered_map<const void*, std::unordered_set<std::int64_t>>;
    ExpertSet routes_, uploads_;
};

inline thread_local RoutedReplayProfile* routed_replay_profile = nullptr;

} // namespace tyloi::cuda
