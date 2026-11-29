#pragma once

#include "engine/backends/cpu/native/host_copy.h"
#include "engine/weights/moe/host/cache.h"
#include "engine/weights/moe/host/dispatch_plan.h"
#include "engine/tensor/encoding/ggml.h"

#include <cstddef>
#include <memory>
#include <unordered_map>
#include <unordered_set>

class MoeCachedSource;
struct MoeRoutePlan;
namespace tyloi { class GgmlExpertBank; class MfeTensor; }
namespace tyloi::cuda { class Event; }

namespace tyloi::weights {

class GgmlExpertCache;
class RoutedUploadSlots;
struct RoutedLayerUpload;
enum class ExpertProjection { project, prequantized, glu, clamp };

struct ExpertRows {
    struct Group { std::int64_t expert, begin, count; };
    std::int64_t tokens, routes, experts;
    DenseTensor inputs, slots;
    std::vector<Group> groups;
    DenseTensor host_ids;
    DenseTensor device_ids, device_groups;
};

struct ExpertRouteStage {
    DenseTensor host_ids, host_indices;
};

struct GgmlUpload {
    std::span<std::byte> host, device;
    std::span<std::uint64_t> addresses;
    const std::byte* mapped_host;
    std::vector<HostCopy>& packing;
    RoutedUploadSlots* slots = nullptr;
    std::size_t arena_offset = 0;
};

struct GgmlGraphCopy {
    const std::byte* source;
    const std::byte* mapped;
    std::byte* destination;
    std::size_t bytes;
};

inline std::int64_t ggml_upload_stride(std::int64_t bytes) {
    return (bytes + 255) / 256 * 256;
}

struct PreparedExperts {
    enum class Mode { gpu, cpu, hybrid, staged } mode = Mode::gpu;
    std::shared_ptr<const MfeTensor> weight;
    std::vector<GgmlQuantizedTensor> ggml;
    std::unordered_map<int, MoeHostExpertCache::Lease> cpu;
    MoeDispatchPlan dispatch;
    Device device;
    bool complete = false;
    bool quantized = false;
    std::size_t upload_bytes = 0;
    std::vector<GgmlGraphCopy> graph_copies;

    PreparedExperts() = default;
    ~PreparedExperts() = default;
    PreparedExperts(PreparedExperts&&) noexcept = default;
    PreparedExperts& operator=(PreparedExperts&&) noexcept = default;
    PreparedExperts(const PreparedExperts&) = delete;
    PreparedExperts& operator=(const PreparedExperts&) = delete;

    // Order the consuming stream after the selected uploads.
    bool uploads_pending() const noexcept { return !ready_.empty() || !exchanges_.empty(); }
    void clear() noexcept;
    void wait() const;
    void wait_for_uploads() const;
    // Register the consuming stream. Storage fences its last use when released.
    void retire();
    void record_cpu(std::size_t projections);
    void record_hybrid();

private:
    friend class GgmlExpertCache;
    friend PreparedExperts prepare_cached_projection(const MfeTensor&, const MoeRoutePlan&,
        Device, ExpertProjection, bool);
    std::shared_ptr<MoeCachedSource> source_;
    std::vector<DenseTensor> graph_images_;
    std::vector<std::shared_ptr<const void>> graph_host_images_;
    std::unordered_set<std::shared_ptr<cuda::Event>> ready_;
    std::unordered_set<std::shared_ptr<const RoutedLayerUpload>> exchanges_;
    bool retired_ = false;
};

PreparedExperts prepare_cached_projection(const MfeTensor& weight, const MoeRoutePlan& route,
    Device input_device, ExpertProjection projection, bool heterogeneous);
struct ExpertAddressSnapshot {
    const std::uint64_t* mapped;
    std::uint64_t* device;
    const std::uint64_t* upload_ready = nullptr;
    const std::uint64_t* generation = nullptr;
    std::uint64_t* cached_generations = nullptr;
    std::int32_t* publish_ids = nullptr;
    std::uint32_t* publish_ready = nullptr;
};

ExpertRows group_expert_rows(const DenseTensor& ids, std::int64_t experts, bool device_resident = false,
    const ExpertRouteStage* stage = nullptr, const ExpertAddressSnapshot* snapshot = nullptr);
PreparedExperts prepare_cached_projection(const GgmlExpertBank& bank,
    std::span<const ExpertRows::Group> selected);
PreparedExperts prepare_indexed_projection(const GgmlExpertBank& bank,
    std::span<const std::int64_t> selected, const GgmlUpload* upload = nullptr);
void observe_ggml_routes(std::span<const GgmlExpertBank* const> banks,
    const DenseTensor& host_ids, int row_offset, int row_total, bool prefill,
    std::int64_t visit = 0, std::int64_t visits = 1);

} // namespace tyloi::weights
