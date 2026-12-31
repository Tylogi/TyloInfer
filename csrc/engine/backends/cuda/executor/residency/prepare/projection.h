#pragma once

#include "engine/memory/parallel.h"
#include "engine/weights/moe/cost.h"
#include "engine/tensor/encoding/ggml/tensor.h"
#include "engine/backends/cuda/executor/residency/images.h"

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
        tensor::DenseTensor inputs, slots;
    };
    std::int64_t tokens, routes, experts;
    mutable Indices grouped;
    std::vector<Group> groups;
    tensor::DenseTensor host_ids;
    tensor::DenseTensor device_ids, device_groups;
    tensor::Device index_device;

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
    tensor::DenseTensor host_ids, host_indices;
};

inline std::int64_t ggml_upload_stride(std::int64_t bytes) { return (bytes + 255) / 256 * 256; }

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

ExpertRows group_expert_rows(const tensor::DenseTensor& ids, std::int64_t experts, bool device_resident = false,
                             const ExpertRouteStage* stage = nullptr, const ExpertAddressSnapshot* snapshot = nullptr);
void attach_ggml_views(PreparedExperts&, const GgmlExpertBank&, std::span<const std::int64_t>);
PreparedExperts prepare_cached_projection(const GgmlExpertBank& bank, std::span<const ExpertRows::Group> selected);
PreparedExperts prepare_indexed_projection(const GgmlExpertBank& bank, std::span<const std::int64_t> selected,
                                           const RoutedUpload* upload = nullptr);
void observe_expert_routes(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down, tensor::Device device,
                           const tensor::DenseTensor& host_ids, int row_offset, int row_total, bool prefill,
                           std::int64_t visit = 0, std::int64_t visits = 1);

} // namespace tyloi::weights
