#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace tyloi {
namespace tensor {
class DenseTensor;
}
} // namespace tyloi
namespace dflash2_test {
inline void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
tyloi::tensor::DenseTensor pattern(std::vector<std::int64_t> shape, float phase = 0);
void check_weight_quantization();
void check_dense_target_hidden();
void check_draft_inputs();
void check_greedy_selector_walk();
void check_device_enqueue();
void check_mapped_selector(bool staged = false);
void check_bf16_context();
void check_pointwise_q8();
void check_rms_q8();
void check_tiled_attention();
void check_rotary_table();
void check_tiled_gemm();
void check_kernels();
void run(const std::filesystem::path& directory, bool shared_pool = false);
void batch_draft_reference(const std::filesystem::path& directory);
void context_overlap_reference(const std::filesystem::path& directory);
} // namespace dflash2_test
