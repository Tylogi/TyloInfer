#pragma once

#include "engine/backends/cuda/executor/residency/mfe.h"
#include "engine/tensor/encoding/fp8/tensor.h"
#include "engine/tensor/encoding/ggml/tensor.h"
#include "engine/tensor/encoding/quant/mfe_blob.h"
#include "engine/tensor/types.h"
#include "engine/weights/moe/spec.h"
#include "engine/weights/source/source.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tyloi {
namespace source {
class Source;
}
} // namespace tyloi

tyloi::encoding::mfe::Data load_mfe_cpu(const tyloi::weights::Source& source, const std::string& name);
tyloi::tensor::DenseTensor mfe_dense_reference(const tyloi::weights::Source& source, const std::string& name,
                                               tyloi::tensor::DenseTensor input,
                                               const std::vector<std::int32_t>& expert_ids, int tokens, int routes,
                                               bool routed_input);
tyloi::tensor::DenseTensor materialize_mfe_dense(const tyloi::weights::Source& source, const std::string& name,
                                                 int device);
std::shared_ptr<const tyloi::MfeTensor> to_gpu_mfe(const tyloi::encoding::mfe::Data& source);
std::shared_ptr<::tyloi::MfeTensor> make_mfe(const tyloi::encoding::mfe::Data& source, bool cuda,
                                             const tyloi::weights::MoeLoadOptions& options = {});
tyloi::tensor::DenseTensor copy_cpu_weight_to_cuda(const tyloi::tensor::DenseTensor& source);
std::shared_ptr<const tyloi::MfeTensor> to_gpu_mixed_moe(const tyloi::encoding::mfe::Data& source,
                                                         const tyloi::weights::MoeLoadOptions& options = {});
std::shared_ptr<const tyloi::MfeTensor>
to_cuda_device_moe_expert_slice(const tyloi::encoding::mfe::Data& source, int64_t expert_begin, int64_t expert_end,
                                int device, const tyloi::weights::MoeLoadOptions& options = {});

namespace tyloi::weights {

encoding::GgmlQuantizedTensor load_gguf(const weights::Source& source, const std::string& name, tensor::Device target,
                                        std::int64_t row_begin = 0, std::int64_t row_end = -1,
                                        std::int64_t column_begin = 0, std::int64_t column_end = -1,
                                        LayerFileRanges* files = nullptr);

encoding::ChannelFp8Tensor load_channel_fp8(const std::vector<std::uint8_t>& payload, tensor::Device target);
std::optional<TensorFileRange> channel_fp8_file_values(const weights::Source&, const TensorMetadata&);
encoding::ChannelFp8Tensor load_mapped_channel_fp8(const weights::Source&, const TensorMetadata&,
                                                   const TensorFileRange&);

} // namespace tyloi::weights
