#pragma once

#include "engine/backends/cuda/executor/residency/mfe.h"
#include "engine/weights/moe/spec.h"
#include "engine/tensor/encoding/quant/mfe_blob.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tyloi {
namespace source {
class Source;
}
} // namespace tyloi

tyloi::mfe::Data load_mfe_cpu(const tyloi::source::Source& source, const std::string& name);
::tyloi::DenseTensor mfe_dense_reference(const tyloi::source::Source& source, const std::string& name,
                                         ::tyloi::DenseTensor input, const std::vector<std::int32_t>& expert_ids,
                                         int tokens, int routes, bool routed_input);
::tyloi::DenseTensor materialize_mfe_dense(const tyloi::source::Source& source, const std::string& name, int device);
std::shared_ptr<const tyloi::MfeTensor> to_gpu_mfe(const tyloi::mfe::Data& source);
std::shared_ptr<::tyloi::MfeTensor> make_mfe(const tyloi::mfe::Data& source, bool cuda,
                                             const MoeLoadOptions& options = {});
::tyloi::DenseTensor copy_cpu_weight_to_cuda(const ::tyloi::DenseTensor& source);
std::shared_ptr<const tyloi::MfeTensor> to_gpu_mixed_moe(const tyloi::mfe::Data& source,
                                                         const MoeLoadOptions& options = {});
std::shared_ptr<const tyloi::MfeTensor> to_cuda_device_moe_expert_slice(const tyloi::mfe::Data& source,
                                                                        int64_t expert_begin, int64_t expert_end,
                                                                        int device, const MoeLoadOptions& options = {});
