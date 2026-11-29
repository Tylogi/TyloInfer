#pragma once

#include "engine/weights/cache/cache.h"

#include <atomic>
#include <future>
#include <optional>
#include <utility>

class MoeExpertCache;
class TqCache;
class TqExec;
namespace tyloi::weights {
class GgmlExpertCache;
class RoutedWeightPool;
struct PrefillWorkspace;
struct KvLoanState;
struct DensePinnedWeight;
struct Cache::Resources {
    Resources();
    ~Resources();
    std::shared_ptr<KvLoanState> kv;
    std::shared_ptr<MoeExpertCache> moe;
    std::shared_ptr<TqCache> tq;
    std::shared_ptr<GgmlExpertCache> ggml;
    std::vector<std::shared_ptr<RoutedWeightPool>> routed_pools;
    std::optional<std::size_t> device_bytes;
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
        Device device;
        std::shared_ptr<DensePinnedWeight> host;
    };
    std::vector<BorrowedDense> borrowed_dense;
    std::uint64_t dense_bytes_borrowed = 0;
    std::uint64_t dense_bytes_restored = 0;
};

} // namespace tyloi::weights
