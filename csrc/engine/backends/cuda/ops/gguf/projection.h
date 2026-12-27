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
    DenseTensor native, interleaved, original;
    std::vector<std::int64_t> shape;
    std::int64_t tokens = 0;
    ScalarType dtype = kFloat32;
    bool aligned_m1 = false;
};

DenseTensor project(const GgmlQuantizedTensor&, DenseTensor, bool allow_mmq = true);
DenseTensor project_gated(const GgmlQuantizedTensor&, const DenseTensor& input, const DenseTensor& gate, bool silu);
DenseTensor project_swiglu(const GgmlQuantizedTensor&, const DenseTensor& gate_up);
DenseTensor project_swiglu(const GgmlQuantizedTensor&, const DenseTensor& gate, const DenseTensor& up);
bool can_prefill_residual(const GgmlQuantizedTensor&, std::int64_t tokens, const DenseTensor& residual);
DenseTensor project_prefill_residual(const GgmlQuantizedTensor&, DenseTensor, const DenseTensor& residual);
std::optional<std::size_t> grouped_routed_scratch(const GgmlQuantizedTensor&, std::size_t rows, ScalarType type,
                                                  int device);
bool project_routed(std::span<const GgmlQuantizedTensor> images, const weights::ExpertRows&, std::size_t first,
                    const DenseTensor& input, DenseTensor& output, bool grouped_only = false);
DenseTensor project_prefill_moe(const GgmlExpertBank& gate, const GgmlExpertBank& up, const GgmlExpertBank& down,
                                const weights::ExpertRows&, const DenseTensor& input,
                                std::optional<double> expert_swiglu_limit = std::nullopt);
DenseTensor project_prefill_moe(const GgmlExpertBank& joined_gate_up, const GgmlExpertBank& down,
                                const weights::ExpertRows&, const DenseTensor& input,
                                const std::function<DenseTensor(const DenseTensor&)>& activate);
bool supports_indexed_routed(const GgmlQuantizedTensor&);
DenseTensor project_indexed(const GgmlQuantizedTensor& weight, const DenseTensor& addresses,
                            const weights::ExpertRows& rows, const DenseTensor& input);
DenseTensor prepare_indexed_input(const GgmlQuantizedTensor&, const DenseTensor& input,
                                  float* mapped_unrotated_input = nullptr);
DenseTensor try_prepare_indexed_situ_input(const GgmlQuantizedTensor&, const DenseTensor& gate_up, float beta,
                                           float linear_beta);
DenseTensor prepare_indexed_swiglu_input(const GgmlQuantizedTensor&, const DenseTensor& gate_up);
void project_indexed_down(const GgmlQuantizedTensor& weight, const DenseTensor& addresses,
                          const weights::ExpertRows& rows, const DenseTensor& activation, DenseTensor& pairs,
                          bool preserve_missing);
DenseTensor project_indexed_gate_up(const GgmlQuantizedTensor& gate, const GgmlQuantizedTensor& up,
                                    const GgmlQuantizedTensor& down, const DenseTensor& gate_addresses,
                                    const DenseTensor& up_addresses, const weights::ExpertRows& rows,
                                    const DenseTensor& gate_input, const DenseTensor& up_input);
DenseTensor embedding(const GgmlQuantizedTensor&, DenseTensor);
DenseTensor dequantize(const GgmlQuantizedTensor&);
bool supports_gated_residual(const GgmlQuantizedTensor&);
DenseTensor gated_residual(const GgmlQuantizedTensor&, const DenseTensor& gate, const DenseTensor& up,
                           const DenseTensor& residual);
std::vector<DenseTensor> project_group(const std::vector<GgmlQuantizedTensor>&, DenseTensor,
                                       DenseTensor* joined = nullptr);
bool same_input_basis(const GgmlQuantizedTensor&, const GgmlQuantizedTensor&);
bool original_input(const GgmlQuantizedTensor&);
DenseTensor project_q8(const GgmlQuantizedTensor&, const DenseTensor&, std::int64_t, ScalarType, bool);
bool position_major_q8(const GgmlQuantizedTensor&, std::int64_t);
bool tiled_native_q8_group(const std::vector<GgmlQuantizedTensor>&, std::int64_t);
bool m1_aligned(const std::vector<GgmlQuantizedTensor>&, std::int64_t);
DenseTensor canonical_packed(const GgmlQuantizedTensor&);
ProjectionInput prepare_input(const std::vector<GgmlQuantizedTensor>&, DenseTensor);
ProjectionInput prepare_rms_input(const std::vector<GgmlQuantizedTensor>&, const DenseTensor& input,
                                  const DenseTensor& norm, double eps, double offset, DenseTensor& normalized);
ProjectionInput prepare_acc_rms_input(const std::vector<GgmlQuantizedTensor>&, const DenseTensor& residual,
                                      const DenseTensor& value, const DenseTensor& norm, double eps, double offset,
                                      DenseTensor& sum);
std::vector<DenseTensor> project_input(const ProjectionInput&, const std::vector<GgmlQuantizedTensor>&,
                                       DenseTensor* joined = nullptr);

} // namespace tyloi::cuda::gguf
