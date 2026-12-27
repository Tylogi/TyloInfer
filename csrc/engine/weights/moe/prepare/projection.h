#pragma once

#include "engine/backends/cpu/native/host_copy.h"
#include "engine/weights/moe/host/cache.h"
#include "engine/weights/moe/host/dispatch_plan.h"
#include "engine/tensor/encoding/ggml/tensor.h"
#include "engine/weights/cache/routed_images.h"

#include <cstddef>
#include <memory>
#include <unordered_map>
#include <unordered_set>

class MoeCachedSource;
struct MoeRoutePlan;
namespace tyloi {
class GgmlExpertBank;
class MfeTensor;
} // namespace tyloi
namespace tyloi::cuda {
class Event;
}

namespace tyloi::weights {

class RoutedExpertCache;
class RoutedUploadSlots;
struct RoutedLayerUpload;
enum class ExpertProjection { project, prequantized, glu, clamp };

struct ExpertRows {
    struct Group {
        std::int64_t expert, begin, count;
    };
    struct Indices {
        DenseTensor inputs, slots;
    };
    std::int64_t tokens, routes, experts;
    mutable Indices grouped;
    std::vector<Group> groups;
    DenseTensor host_ids;
    DenseTensor device_ids, device_groups;
    Device index_device;

    // The owning batch builds the gather/scatter map only for projections
    // that consume it. Packed kernels already construct their own row order.
    const Indices& indices() const {
        if (!grouped.slots.defined())
            build_indices();
        return grouped;
    }

  private:
    void build_indices() const;
};

struct ExpertRouteStage {
    DenseTensor host_ids, host_indices;
};

inline std::int64_t ggml_upload_stride(std::int64_t bytes) { return (bytes + 255) / 256 * 256; }

struct PreparedExperts : RoutedImages {
    enum class Mode { gpu, cpu, hybrid, staged } mode = Mode::gpu;
    std::shared_ptr<const MfeTensor> weight;
    std::vector<GgmlQuantizedTensor> ggml;
    std::unordered_map<int, MoeHostExpertCache::Lease> cpu;
    MoeDispatchPlan dispatch;
    bool complete = false;
    bool quantized = false;

    PreparedExperts() = default;
    explicit PreparedExperts(RoutedImages images) : RoutedImages(std::move(images)) {}
    ~PreparedExperts() = default;
    PreparedExperts(PreparedExperts&&) noexcept = default;
    PreparedExperts& operator=(PreparedExperts&&) noexcept = default;
    PreparedExperts(const PreparedExperts&) = delete;
    PreparedExperts& operator=(const PreparedExperts&) = delete;

    void clear() noexcept;
    // Register the consuming stream. Storage fences its last use when released.
    void retire();
    void record_cpu(std::size_t projections);
    void record_hybrid();

  private:
    friend PreparedExperts prepare_cached_projection(const MfeTensor&, const MoeRoutePlan&, Device, ExpertProjection,
                                                     bool);
    std::shared_ptr<MoeCachedSource> source_;
};

PreparedExperts prepare_cached_projection(const MfeTensor& weight, const MoeRoutePlan& route, Device input_device,
                                          ExpertProjection projection, bool heterogeneous);
struct ExpertAddressSnapshot {
    const std::uint64_t* mapped;
    std::uint64_t* device;
    const std::uint64_t* upload_ready = nullptr;
    const std::uint64_t* generation = nullptr;
    std::uint64_t* cached_generations = nullptr;
    std::int32_t* publish_ids = nullptr;
    std::uint32_t* publish_ready = nullptr;
    std::uint64_t* publish_clock = nullptr;
};

ExpertRows group_expert_rows(const DenseTensor& ids, std::int64_t experts, bool device_resident = false,
                             const ExpertRouteStage* stage = nullptr, const ExpertAddressSnapshot* snapshot = nullptr);
void attach_ggml_views(PreparedExperts&, const GgmlExpertBank&, std::span<const std::int64_t>);
PreparedExperts prepare_cached_projection(const GgmlExpertBank& bank, std::span<const ExpertRows::Group> selected);
PreparedExperts prepare_indexed_projection(const GgmlExpertBank& bank, std::span<const std::int64_t> selected,
                                           const RoutedUpload* upload = nullptr);
void observe_expert_routes(std::span<const Tensor> gate_up, const Tensor& down, Device device,
                           const DenseTensor& host_ids, int row_offset, int row_total, bool prefill,
                           std::int64_t visit = 0, std::int64_t visits = 1);

} // namespace tyloi::weights
