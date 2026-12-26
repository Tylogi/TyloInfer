#pragma once

#include "engine/weights/cache/cache.h"

#include <atomic>
#include <future>
#include <optional>
#include <utility>

class TqCache;
class TqExec;
namespace tyloi {
struct MoeCacheProfile;
}
namespace tyloi::weights {
class RoutedExpertCache;
class RoutedWeightPool;
struct PrefillWorkspace;
struct KvLoanState;
struct DenseWeightBackup;
struct Cache::Resources {
    Resources();
    ~Resources();
    std::shared_ptr<KvLoanState> kv;
    std::shared_ptr<const MoeCacheProfile> startup_profile;
    bool assert_resident = false;
    bool finalized = false;
    std::shared_ptr<TqCache> tq;
    std::shared_ptr<RoutedExpertCache> routed;
    std::vector<std::shared_ptr<RoutedWeightPool>> routed_pools;
    std::optional<std::size_t> device_bytes;
    std::optional<std::size_t> registration_budget;
    std::optional<std::pair<Device, std::size_t>> decode_workspace;
    std::future<void> routed_admission;
    std::atomic_uint64_t route_admission_ns{0};
    std::atomic_uint64_t route_admission_wait_ns{0};
    bool adaptive_routes = true;
    bool profile_route_admission = false;
    std::size_t host_bytes = 0;
    std::size_t host_limit = 0;
    std::shared_ptr<TqExec> exec;
    std::unique_ptr<PrefillWorkspace> workspace;
    std::vector<std::weak_ptr<DenseProjections>> dense_projections;
    struct BorrowedDense {
        std::weak_ptr<DenseProjections> projections;
        std::size_t index;
        std::size_t buffer_index;
        Device device;
        std::shared_ptr<DenseWeightBackup> host;
        std::uint64_t borrowed_at;
    };
    std::vector<BorrowedDense> borrowed_dense;
    std::uint64_t dense_bytes_borrowed = 0;
    std::uint64_t dense_bytes_restored = 0;
};

} // namespace tyloi::weights
