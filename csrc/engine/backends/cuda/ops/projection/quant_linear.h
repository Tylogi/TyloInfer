#pragma once

#include "engine/backends/cuda/ops/projection/fp8_sq/tensor.h"
#include "engine/backends/cuda/ops/projection/mx/tensor.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/tensor/encoding/formats.h"
#include "engine/tensor/encoding/tq/tensor.h"
#include "engine/weights/layout/placement.h"

#include "mmq.h"
#include "parallel.h"
#include "backend.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

enum class InputGateMode : int { None = 0, Sigmoid = 1, Silu = 2 };

struct QuantLinearGroup;

tyloi::tensor::DenseTensor dense_projection(tyloi::tensor::DenseTensor input, const tyloi::tensor::DenseTensor& weight);

class TqExec;
namespace tyloi::cuda {
class Collectives;
}
namespace tyloi::cuda::gguf {
struct GgufPrefillProduct;
}

tyloi::tensor::DenseTensor run_quant_linear_shard(CudaProfiler& profiler, KlMmqState& kl_mmq, TqExec& tq,
                                                  const tyloi::weights::ShardedTensor::Shard& shard,
                                                  tyloi::tensor::DenseTensor input,
                                                  MfqOptional<tyloi::tensor::DenseTensor> gate = mfq_nullopt,
                                                  InputGateMode gate_mode = InputGateMode::None);

// Reads the concrete representation a projection was prepared with, and
// rejects a weight that is not one.
template <class Format> const Format& payload_as(const tyloi::tensor::Tensor& weight) {
    const auto* found = weight.representation<Format>();
    if (!found)
        throw std::runtime_error("projection weight has an unexpected representation");
    return *found;
}

void check_projection_width(const tyloi::tensor::Tensor& weight, int64_t width);
void check_projection_device(const tyloi::tensor::Tensor& weight, tyloi::tensor::Device device);
void check_projection(const tyloi::tensor::Tensor& weight, const tyloi::tensor::DenseTensor& input);

void check_device(const tyloi::tensor::DenseTensor& weight, const tyloi::tensor::DenseTensor& input);
void check_device(const tyloi::tensor::TensorImpl& weight, const tyloi::tensor::DenseTensor& input);
/** Check device placement for every buffer of a populated weight. */
inline void check_device(const tyloi::tensor::Tensor& weight, const tyloi::tensor::DenseTensor& input) {
    if (const auto& impl = weight.implementation())
        check_device(*impl, input);
}

tyloi::weights::Placement projection_placement(const tyloi::tensor::Tensor& weight, std::size_t index = 0);

// Where a weight's buffers actually live, matched against the running device.
// Every buffer of a representation is defined and resident on `device`.
void check_fields(const tyloi::tensor::TensorImpl& weight, tyloi::tensor::Device device, bool check_device = true);
/** Check the existing weight fields against the requested placement. */
inline void check_fields(const tyloi::tensor::Tensor& weight, tyloi::tensor::Device device, bool check_device = true) {
    if (const auto& impl = weight.implementation())
        check_fields(*impl, device, check_device);
}

bool tensor_parallel_output_projections_compatible(const std::vector<tyloi::tensor::Tensor>& projections);

struct QuantLinearGroup {
    bool decode_branch_parallel = true;
    TqProjectionGroup tq;
    std::vector<tyloi::tensor::Tensor> layers;
    std::vector<int64_t> outs;
    std::vector<int64_t> cols;
    std::vector<tyloi::weights::Placement> placements;

    std::size_t size() const { return outs.size(); }
    // The projected width and input width of one matrix in the group.
    tyloi::weights::Shape shape(std::size_t index) const { return {outs.at(index), cols.at(index)}; }

    std::vector<tyloi::tensor::Tensor> tensor_parallel_output_projections() const;

    bool tensor_parallel_output_compatible() const;
};

void check_projection(const QuantLinearGroup& group, const tyloi::tensor::DenseTensor& input);

tyloi::tensor::DenseTensor quant_embedding_lookup(const tyloi::tensor::Tensor& weight,
                                                  tyloi::tensor::DenseTensor token_ids);

tyloi::tensor::DenseTensor quant_linear_reference_weight(const tyloi::tensor::Tensor& linear);
tyloi::tensor::DenseTensor prefill_linear_weight(const tyloi::tensor::Tensor& linear);
