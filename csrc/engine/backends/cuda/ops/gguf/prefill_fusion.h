#pragma once
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/tensor/encoding/ggml/tensor.h"
#include <cuda_runtime_api.h>
#include <array>
#include <memory>
#include <vector>
namespace tyloi::cuda {
class ProjectionInputScope;
}
namespace tyloi::cuda::gguf {

// Scoped numerical override; Core owns packets, caching and stream lifetime.
class GgufMmqPreparationScope {
  public:
    using Function = bool (*)(const float*, void*, std::int32_t*, int, std::int64_t, std::int64_t, cudaStream_t);
    explicit GgufMmqPreparationScope(Function, bool direct_weights = false);
    ~GgufMmqPreparationScope();
    GgufMmqPreparationScope(const GgufMmqPreparationScope&) = delete;
    GgufMmqPreparationScope& operator=(const GgufMmqPreparationScope&) = delete;

  private:
    Function previous_;
    bool previous_direct_;
};

class GgufPrefillInputScope {
    std::unique_ptr<ProjectionInputScope> scope_;
    GgufPrefillInputScope();

  public:
    struct MmqInput {
        DenseTensor activation, exponents;
    };
    explicit GgufPrefillInputScope(const ::tyloi::DenseTensor& input);
    ~GgufPrefillInputScope();
    static bool lookup(const ::tyloi::DenseTensor& input, ::tyloi::DenseTensor& half, ::tyloi::DenseTensor& exponents);
    static MmqInput prepare_mmq(const DenseTensor& input, int type);
    static std::unique_ptr<GgufPrefillInputScope> prepare_gdn(const DenseTensor& attended, const DenseTensor& gate,
                                                              const DenseTensor& weight, double eps, bool silu,
                                                              DenseTensor& normalized);
    static std::unique_ptr<GgufPrefillInputScope> prepare_hc(const DenseTensor& input, const DenseTensor& weight,
                                                             double eps, DenseTensor& normalized, DenseTensor& updated,
                                                             const DenseTensor& branch = {},
                                                             const DenseTensor& injection = {});
    static std::unique_ptr<GgufPrefillInputScope> prepare_rms(const ::tyloi::DenseTensor& input,
                                                              const ::tyloi::DenseTensor& weight, double eps,
                                                              double offset, ::tyloi::DenseTensor& normalized);
};
struct GgufPrefillProduct {
    ::tyloi::DenseTensor values, row_exponents, column_exponents;
    bool defined() const { return values.defined(); }
};
// A following operator may restore values at the point of consumption.
// Empty means the ordinary streamed/reference projection should be used.
GgufPrefillProduct gguf_prefill_product(const ::tyloi::GgmlQuantizedTensor& weight, const DenseTensor& input,
                                        const DenseTensor& input_exponents = {});
std::array<DenseTensor, 2> pack_rms_gated_input(const DenseTensor& attended, const DenseTensor& gate,
                                                const DenseTensor& norm, double eps, bool silu,
                                                const GgufPrefillProduct& scaled_gate = {});

GgufPrefillProduct gguf_rms_gated_product(const ::tyloi::GgmlQuantizedTensor& weight,
                                          const ::tyloi::DenseTensor& attended, const ::tyloi::DenseTensor& gate,
                                          const ::tyloi::DenseTensor& norm, double eps, bool silu);
GgufPrefillProduct gguf_rms_gated_product(const ::tyloi::GgmlQuantizedTensor& weight,
                                          const ::tyloi::DenseTensor& attended, const GgufPrefillProduct& gate,
                                          const ::tyloi::DenseTensor& norm, double eps, bool silu);
// Materialize a scaled [tokens, columns] product for an ordinary FP32 consumer.
::tyloi::DenseTensor gguf_prefill_materialize(const GgufPrefillProduct& product);
std::vector<::tyloi::DenseTensor> gguf_prefill_acc_rms(const GgufPrefillProduct& product,
                                                       const ::tyloi::DenseTensor& residual,
                                                       const ::tyloi::DenseTensor& norm, double eps, double offset);

} // namespace tyloi::cuda::gguf
