#pragma once
#include "engine/backends/cuda/native/tensor/tensor.h"
#include <map>
#include <optional>
#include <string>
namespace tyloi::cuda {
class Executor;
}
namespace tyloi::cuda::test {
namespace gguf_combined_contract_detail {
struct Settings {
    std::map<std::string, std::optional<std::string>> previous;
    void set(const char* name, const char* value);
    ~Settings();
};
tyloi::DenseTensor activate(tyloi::DenseTensor gate, tyloi::DenseTensor up, tyloi::ScalarType dtype, float limit);
} // namespace gguf_combined_contract_detail
void verify_gguf_combined_contract(tyloi::cuda::Executor& executor);
} // namespace tyloi::cuda::test
