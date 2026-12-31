#pragma once

#include "engine/tensor/tensor.h"
#include "engine/tensor/encoding/tq/tensor.h"
#include "engine/weights/layout/placement.h"
#include "engine/weights/source/source.h"
#include "engine/weights/tables/tq.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class TqCache;

namespace tyloi {

// The source table is CPU-backed; selected device images belong to the cache.
class TqBank final : public tensor::TensorImpl, public weights::ExpertImageProvider {
  public:
    std::shared_ptr<TqCache> cache;
    std::uint64_t source_id = 0;
    std::int64_t experts = 0, out = 0, input = 0;
    std::vector<weights::TensorParallelSlice> slices;

    const weights::RoutedExpertBank* expert_images(tensor::Device device) const override;

    bool defined() const noexcept override { return cache && source_id && experts > 0 && out > 0 && input > 0; }
    std::int64_t dim() const noexcept override { return 3; }
    std::int64_t numel() const override;
    std::size_t nbytes() const override;
    std::size_t backing_nbytes() const override { return 0; }
    std::int64_t size(std::int64_t dimension) const override;
    tensor::ScalarType scalar_type() const noexcept override { return tensor::kFloat16; }
    const tensor::Device& device() const noexcept override {
        static const tensor::Device source{};
        return source;
    }
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    std::vector<const tensor::DenseTensor*> buffers() const override { return {}; }
    void record_stream(std::uintptr_t, std::shared_ptr<void> = {}) const override {}
    std::shared_ptr<tensor::TensorImpl> relocated(tensor::Device) const override;
};

} // namespace tyloi

::tyloi::encoding::TqTensor tq_view(tyloi::tensor::DenseTensor image, const tyloi::encoding::TqLayout& layout,
                                    std::int64_t columns);
::tyloi::encoding::TqTensor promote_tq(const ::tyloi::encoding::TqTensor& weight, const tyloi::tensor::Device& device);
::tyloi::encoding::TqTensor to_device_tq(const std::vector<std::uint8_t>&, std::int64_t input_columns, int device,
                                         bool cuda = true);

/** Load a TQ projection into the requested device representation. */
::tyloi::encoding::TqTensor load_tq_weight(const tyloi::weights::Source&, const std::string&, int device,
                                           bool cuda = true);
