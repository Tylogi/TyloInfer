#include "engine/backends/cuda/executor/residency/tq/routed.h"

#include "engine/weights/tables/tq.h"
#include "engine/backends/cuda/executor/residency/resources.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/memory/host.h"

#include <climits>
#include <cstring>
#include <stdexcept>
#include <utility>

const tyloi::weights::RoutedExpertBank* tyloi::TqBank::expert_images(tyloi::tensor::Device device) const {
    return cache && device.is_cuda() && slices.empty() ? cache->expert_images(source_id, device.index) : nullptr;
}

::tyloi::encoding::TqTensor load_tq_weight(const tyloi::weights::Source& source, const std::string& name, int device,
                                           bool cuda) {
    const auto shape = tyloi::weights::tq_projection_shape(source, name);
    std::vector<std::uint8_t> blob;
    if (source.find_tensor(name)) {
        const auto bytes = source.read(name);
        blob.resize(bytes.size());
        std::memcpy(blob.data(), bytes.data(), bytes.size());
    } else {
        const auto table = tyloi::weights::tq_table(source, name);
        blob = table->slice_rows(0, table->rows());
    }
    auto result = to_device_tq(blob, shape[1], device, cuda);
    if (result.size(0) != shape[0]) {
        throw std::invalid_argument("TQ projection output shape differs: " + name);
    }
    return result;
}

tyloi::tensor::Tensor tyloi::Residency::routed_tq(const tyloi::weights::Source& source, const std::string& name,
                                                  const tyloi::weights::ParallelConfig& parallel, bool permanent,
                                                  bool host_only) {
    const auto shape = tyloi::weights::tq_shape(source, name);
    if (shape.size() != 3)
        throw std::invalid_argument("TQ expert bank must be [experts,out,in]: " + name);
    return routed_tq(source, name, parallel, shape[0], shape[1], shape[2], permanent, host_only);
}

tyloi::tensor::Tensor tyloi::Residency::routed_tq(const tyloi::weights::Source& source, const std::string& name,
                                                  const tyloi::weights::ParallelConfig& parallel, std::int64_t experts,
                                                  std::int64_t output, std::int64_t input, bool permanent,
                                                  bool host_only) {
    auto table = tyloi::weights::tq_table(source, name);
    if (experts < 1 || experts > UINT32_MAX || output < 1 || input < 1 || table->rows() % experts ||
        table->rows() / experts != std::uint64_t(output) || table->width() != input) {
        throw std::invalid_argument("TQ routed projection shape differs: " + name);
    }
    table->prepare_routed_metadata();
    auto slices = parallel.enabled() ? weights::plan_slices(experts, 1, parallel)
                                     : std::vector<tyloi::weights::TensorParallelSlice>{};
    if (!data_->tq)
        data_->tq = std::make_shared<TqCache>(routed_cache(), data_->exec);
    auto cache = data_->tq;
    auto result = std::make_shared<tyloi::TqBank>();
    result->cache = cache;
    result->experts = experts;
    result->out = output;
    result->input = input;
    result->slices = std::move(slices);
    result->source_id = cache->add(std::move(table), output, permanent, name, host_only);
    return result;
}
