#pragma once

#include <memory>
#include <string>

class TqCache;

namespace tyloi {
namespace encoding {
class TqTable;
}
namespace tensor {
struct Device;
}
namespace tensor {
class Tensor;
}
namespace tensor {
class DenseTensor;
}
namespace cuda {
class Executor;
}
namespace weights {
class RoutedExpertCache;
}
} // namespace tyloi

namespace tyloi::cuda::test {
namespace resident_overlap_detail {
inline constexpr int width = 256, experts = 4, routes = 3;
void require(bool condition, const char* message);
void close(const tensor::DenseTensor& actual, const tensor::DenseTensor& expected);
tensor::Tensor bank(const std::shared_ptr<weights::RoutedExpertCache>& storage, const std::shared_ptr<TqCache>& tq,
                    const std::shared_ptr<encoding::TqTable>& table, tensor::Device device, int kind, int outputs,
                    bool permanent, const std::string& role);
void masked_projection(const tensor::Tensor& weight, const tensor::DenseTensor& ids, tensor::Device device);
} // namespace resident_overlap_detail
void verify_routed_resident_overlap(const std::shared_ptr<encoding::TqTable>& table, Executor& executor);
} // namespace tyloi::cuda::test
