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
        tensor::DenseTensor activation, exponents;
    };
    explicit GgufPrefillInputScope(const tensor::DenseTensor& input);
    ~GgufPrefillInputScope();
    static bool lookup(const tensor::DenseTensor& input, tensor::DenseTensor& half, tensor::DenseTensor& exponents);
    static MmqInput prepare_mmq(const tensor::DenseTensor& input, int type);
    static std::unique_ptr<GgufPrefillInputScope> prepare_gdn(const tensor::DenseTensor& attended,
                                                              const tensor::DenseTensor& gate,
                                                              const tensor::DenseTensor& weight, double eps, bool silu,
                                                              tensor::DenseTensor& normalized);
    static std::unique_ptr<GgufPrefillInputScope>
    prepare_hc(const tensor::DenseTensor& input, const tensor::DenseTensor& weight, double eps,
               tensor::DenseTensor& normalized, tensor::DenseTensor& updated, const tensor::DenseTensor& branch = {},
               const tensor::DenseTensor& injection = {});
    static std::unique_ptr<GgufPrefillInputScope> prepare_rms(const tensor::DenseTensor& input,
                                                              const tensor::DenseTensor& weight, double eps,
                                                              double offset, tensor::DenseTensor& normalized);
};
struct GgufPrefillProduct {
    tensor::DenseTensor values, row_exponents, column_exponents;
    bool defined() const { return values.defined(); }
};
// A following operator may restore values at the point of consumption.
// Empty means the ordinary streamed/reference projection should be used.
GgufPrefillProduct gguf_prefill_product(const encoding::GgmlQuantizedTensor& weight, const tensor::DenseTensor& input,
                                        const tensor::DenseTensor& input_exponents = {});
std::array<tensor::DenseTensor, 2> pack_rms_gated_input(const tensor::DenseTensor& attended,
                                                        const tensor::DenseTensor& gate,
                                                        const tensor::DenseTensor& norm, double eps, bool silu,
                                                        const GgufPrefillProduct& scaled_gate = {});

GgufPrefillProduct gguf_rms_gated_product(const encoding::GgmlQuantizedTensor& weight,
                                          const tensor::DenseTensor& attended, const tensor::DenseTensor& gate,
                                          const tensor::DenseTensor& norm, double eps, bool silu);
GgufPrefillProduct gguf_rms_gated_product(const encoding::GgmlQuantizedTensor& weight,
                                          const tensor::DenseTensor& attended, const GgufPrefillProduct& gate,
                                          const tensor::DenseTensor& norm, double eps, bool silu);
// Materialize a scaled [tokens, columns] product for an ordinary FP32 consumer.
tensor::DenseTensor gguf_prefill_materialize(const GgufPrefillProduct& product);
std::vector<tensor::DenseTensor> gguf_prefill_acc_rms(const GgufPrefillProduct& product,
                                                      const tensor::DenseTensor& residual,
                                                      const tensor::DenseTensor& norm, double eps, double offset);

} // namespace tyloi::cuda::gguf
