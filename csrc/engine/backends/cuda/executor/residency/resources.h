#pragma once

#include "engine/residency.h"
#include "engine/memory/policy.h"

#include <atomic>
#include <future>
#include <optional>
#include <utility>

class TqCache;
class TqExec;
namespace tyloi::weights {
struct MoeCacheProfile;
class RoutedExpertCache;
class RoutedWeightPool;
struct PrefillWorkspace;
struct KvLoanState;
struct DenseWeightBackup;
} // namespace tyloi::weights
namespace tyloi {
struct Residency::Resources {
    Resources();
    ~Resources();
    std::shared_ptr<weights::KvLoanState> kv;
    std::shared_ptr<const weights::MoeCacheProfile> startup_profile;
    bool assert_resident = false;
    bool finalized = false;
    std::shared_ptr<TqCache> tq;
    std::shared_ptr<weights::RoutedExpertCache> routed;
    std::vector<std::shared_ptr<weights::RoutedWeightPool>> routed_pools;
    std::optional<std::size_t> device_bytes;
    std::optional<std::size_t> registration_budget;
    std::optional<std::pair<tensor::Device, std::size_t>> decode_workspace;
    std::future<void> routed_admission;
    std::atomic_uint64_t route_admission_ns{0};
    std::atomic_uint64_t route_admission_wait_ns{0};
    bool adaptive_routes = true;
    bool profile_route_admission = false;
    std::size_t host_bytes = 0;
    // Only an explicit override survives the transition to the smaller decode workspace.
    std::optional<std::size_t> explicit_workspace_bytes;
    std::size_t host_limit = 0;
    std::shared_ptr<TqExec> exec;
    std::unique_ptr<weights::PrefillWorkspace> workspace;
    std::vector<std::weak_ptr<weights::DenseProjections>> dense_projections;
    struct BorrowedDense {
        std::weak_ptr<weights::DenseProjections> projections;
        std::size_t index;
        std::size_t buffer_index;
        tensor::Device device;
        std::shared_ptr<weights::DenseWeightBackup> host;
        std::uint64_t borrowed_at;
    };
    std::vector<BorrowedDense> borrowed_dense;
    std::uint64_t dense_bytes_borrowed = 0;
    std::uint64_t dense_bytes_restored = 0;
};

} // namespace tyloi
