#pragma once

#include <memory>

namespace tyloi {
class ModelSource;
namespace tensor {
class Tensor;
}
namespace models {
struct Mtp;
namespace deepseek_v41 {
struct Config;
}
} // namespace models
} // namespace tyloi
namespace tyloi::weights {
struct Loader;
}

namespace tyloi::cuda::deepseek_v41_runtime {

std::unique_ptr<tyloi::models::Mtp> load_dspark_if_present(const tyloi::weights::Loader& weights,
                                                           const tyloi::models::deepseek_v41::Config& config,
                                                           tensor::Tensor embedding, tensor::Tensor output,
                                                           double softcap);

} // namespace tyloi::cuda::deepseek_v41_runtime
