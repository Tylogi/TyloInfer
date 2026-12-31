#pragma once

#include "engine/tensor/encoding/ggml/tensor.h"
#include "engine/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace tyloi::weights {
struct CachePolicy {
    bool mapped = false;
    int copy_blocks = 64;
    int io_workers = 8;
    bool overlap = true;
    bool pipeline = false;
    bool hybrid_cpu = false;
    bool assert_resident = false;
    bool ram_pcie = false;
    bool direct_ram = true;
    bool adapt = true;
    bool warm = true;
    bool projection_heat = true;
    std::optional<double> ram_fraction;
    std::size_t host_cache_bytes = 0;
    std::optional<std::size_t> workspace_bytes;
};

struct MoeLoadOptions {
    bool nvq2 = false;
    bool nvq_groups = false;
    bool heterogeneous = true;
};
} // namespace tyloi::weights

namespace tyloi::ops {
struct Ffn;
enum class MlpActivation;
} // namespace tyloi::ops

namespace tyloi::weights {

// Create before shared-expert work; retain it through the selected projections.
// Preparation and consumption require the same execution scope.
class ExpertBatch {
  public:
    ExpertBatch(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down, const tensor::Tensor& ids,
                std::int64_t row_offset, std::int64_t row_total, ops::MlpActivation activation = {},
                bool prefill = false);
    ~ExpertBatch();
    ExpertBatch(ExpertBatch&&) noexcept;
    ExpertBatch& operator=(ExpertBatch&&) noexcept;
    ExpertBatch(const ExpertBatch&) = delete;
    ExpertBatch& operator=(const ExpertBatch&) = delete;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend struct ops::Ffn;
};

void validate_expert_geometry(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                              bool ungated = false);

void prepare_experts(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down, std::int64_t top_k,
                     double limit);

bool cached(const tensor::Tensor& bank);
bool expert_parallel(const tensor::Tensor& gate_up, const tensor::Tensor& down);

struct RoutedGraphCopy {
    const std::byte* source;
    const std::byte* mapped;
    std::byte* destination;
    std::size_t bytes;
    bool staged = false;
};

// Byte images and their asynchronous lifetime. Encoding-specific matrix views
// are attached by the operator adapter after storage preparation.
struct RoutedImages {
    std::vector<tensor::DenseTensor> images;
    tensor::Device device;
    std::size_t upload_bytes = 0;
    std::vector<RoutedGraphCopy> graph_copies;
    RoutedImages() = default;
    RoutedImages(RoutedImages&&) noexcept = default;
    RoutedImages& operator=(RoutedImages&&) noexcept = default;
    RoutedImages(const RoutedImages&) = delete;
    RoutedImages& operator=(const RoutedImages&) = delete;
    bool uploads_pending() const noexcept { return bool(fences_); }
    void clear() noexcept;
    void wait() const;
    void wait_for_uploads() const;
    void retire();

  protected:
    bool retired_ = false;

  private:
    friend class RoutedExpertCache;
    std::vector<tensor::DenseTensor> graph_images_;
    std::vector<std::shared_ptr<const void>> graph_host_images_;
    struct Fences;
    std::shared_ptr<Fences> fences_;
    Fences& fences();
};

struct PreparedExperts : RoutedImages {
    std::vector<encoding::GgmlQuantizedTensor> ggml;
    PreparedExperts() = default;
    explicit PreparedExperts(RoutedImages images) : RoutedImages(std::move(images)) {}
    void clear() noexcept;
    void retire();
};
} // namespace tyloi::weights
