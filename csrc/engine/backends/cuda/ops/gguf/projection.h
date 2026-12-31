#pragma once

#include "engine/tensor/encoding/ggml/tensor.h"
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace tyloi {
class GgmlExpertBank;
namespace weights {
struct ExpertRows;
}
} // namespace tyloi

namespace tyloi::cuda::gguf {

struct ProjectionInput {
    tensor::DenseTensor native, interleaved, original;
    std::vector<std::int64_t> shape;
    std::int64_t tokens = 0;
    tensor::ScalarType dtype = tensor::kFloat32;
    bool aligned_m1 = false;
};

tensor::DenseTensor project(const encoding::GgmlQuantizedTensor&, tensor::DenseTensor, bool allow_mmq = true);
tensor::DenseTensor project_gated(const encoding::GgmlQuantizedTensor&, const tensor::DenseTensor& input,
                                  const tensor::DenseTensor& gate, bool silu);
tensor::DenseTensor project_swiglu(const encoding::GgmlQuantizedTensor&, const tensor::DenseTensor& gate_up);
tensor::DenseTensor project_swiglu(const encoding::GgmlQuantizedTensor&, const tensor::DenseTensor& gate,
                                   const tensor::DenseTensor& up);
bool can_prefill_residual(const encoding::GgmlQuantizedTensor&, std::int64_t tokens,
                          const tensor::DenseTensor& residual);
tensor::DenseTensor project_prefill_residual(const encoding::GgmlQuantizedTensor&, tensor::DenseTensor,
                                             const tensor::DenseTensor& residual);
std::optional<std::size_t> grouped_routed_scratch(const encoding::GgmlQuantizedTensor&, std::size_t rows,
                                                  tensor::ScalarType type, int device);
bool project_routed(std::span<const encoding::GgmlQuantizedTensor> images, const weights::ExpertRows&,
                    std::size_t first, const tensor::DenseTensor& input, tensor::DenseTensor& output,
                    bool grouped_only = false);
tensor::DenseTensor project_prefill_moe(const GgmlExpertBank& gate, const GgmlExpertBank& up,
                                        const GgmlExpertBank& down, const weights::ExpertRows&,
                                        const tensor::DenseTensor& input,
                                        std::optional<double> expert_swiglu_limit = std::nullopt);
tensor::DenseTensor project_prefill_moe(const GgmlExpertBank& joined_gate_up, const GgmlExpertBank& down,
                                        const weights::ExpertRows&, const tensor::DenseTensor& input,
                                        const std::function<tensor::DenseTensor(const tensor::DenseTensor&)>& activate);
bool supports_indexed_routed(const encoding::GgmlQuantizedTensor&);
tensor::DenseTensor project_indexed(const encoding::GgmlQuantizedTensor& weight, const tensor::DenseTensor& addresses,
                                    const weights::ExpertRows& rows, const tensor::DenseTensor& input);
tensor::DenseTensor prepare_indexed_input(const encoding::GgmlQuantizedTensor&, const tensor::DenseTensor& input,
                                          float* mapped_unrotated_input = nullptr);
tensor::DenseTensor try_prepare_indexed_situ_input(const encoding::GgmlQuantizedTensor&,
                                                   const tensor::DenseTensor& gate_up, float beta, float linear_beta);
tensor::DenseTensor prepare_indexed_swiglu_input(const encoding::GgmlQuantizedTensor&,
                                                 const tensor::DenseTensor& gate_up);
void project_indexed_down(const encoding::GgmlQuantizedTensor& weight, const tensor::DenseTensor& addresses,
                          const weights::ExpertRows& rows, const tensor::DenseTensor& activation,
                          tensor::DenseTensor& pairs, bool preserve_missing);
tensor::DenseTensor project_indexed_gate_up(const encoding::GgmlQuantizedTensor& gate,
                                            const encoding::GgmlQuantizedTensor& up,
                                            const encoding::GgmlQuantizedTensor& down,
                                            const tensor::DenseTensor& gate_addresses,
                                            const tensor::DenseTensor& up_addresses, const weights::ExpertRows& rows,
                                            const tensor::DenseTensor& gate_input, const tensor::DenseTensor& up_input);
tensor::DenseTensor embedding(const encoding::GgmlQuantizedTensor&, tensor::DenseTensor);
tensor::DenseTensor dequantize(const encoding::GgmlQuantizedTensor&);
bool supports_gated_residual(const encoding::GgmlQuantizedTensor&);
tensor::DenseTensor gated_residual(const encoding::GgmlQuantizedTensor&, const tensor::DenseTensor& gate,
                                   const tensor::DenseTensor& up, const tensor::DenseTensor& residual);
std::vector<tensor::DenseTensor> project_group(const std::vector<encoding::GgmlQuantizedTensor>&, tensor::DenseTensor,
                                               tensor::DenseTensor* joined = nullptr);
bool same_input_basis(const encoding::GgmlQuantizedTensor&, const encoding::GgmlQuantizedTensor&);
bool original_input(const encoding::GgmlQuantizedTensor&);
tensor::DenseTensor project_q8(const encoding::GgmlQuantizedTensor&, const tensor::DenseTensor&, std::int64_t,
                               tensor::ScalarType, bool);
bool position_major_q8(const encoding::GgmlQuantizedTensor&, std::int64_t);
bool tiled_native_q8_group(const std::vector<encoding::GgmlQuantizedTensor>&, std::int64_t);
bool m1_aligned(const std::vector<encoding::GgmlQuantizedTensor>&, std::int64_t);
tensor::DenseTensor canonical_packed(const encoding::GgmlQuantizedTensor&);
ProjectionInput prepare_input(const std::vector<encoding::GgmlQuantizedTensor>&, tensor::DenseTensor);
ProjectionInput prepare_rms_input(const std::vector<encoding::GgmlQuantizedTensor>&, const tensor::DenseTensor& input,
                                  const tensor::DenseTensor& norm, double eps, double offset,
                                  tensor::DenseTensor& normalized);
ProjectionInput prepare_acc_rms_input(const std::vector<encoding::GgmlQuantizedTensor>&,
                                      const tensor::DenseTensor& residual, const tensor::DenseTensor& value,
                                      const tensor::DenseTensor& norm, double eps, double offset,
                                      tensor::DenseTensor& sum);
std::vector<tensor::DenseTensor> project_input(const ProjectionInput&,
                                               const std::vector<encoding::GgmlQuantizedTensor>&,
                                               tensor::DenseTensor* joined = nullptr);

} // namespace tyloi::cuda::gguf
