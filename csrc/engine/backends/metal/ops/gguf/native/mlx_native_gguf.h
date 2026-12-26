#pragma once

#include <mlx/mlx.h>
#include <array>
#include <optional>
#include <span>
#include <vector>

namespace tyloi::metal {
class MfqContainer;

struct MlxNativeGgufWeight {
    std::array<mlx::core::array, 3> planes;
    int format, width, outputs, experts = 1, padded_outputs = 0;
    bool draft = false;
    int storage_outputs() const noexcept { return padded_outputs ? padded_outputs : outputs; }
};

struct MlxNativeGgufMoe {
    std::array<MlxNativeGgufWeight, 3> routed, shared;
    mlx::core::array router, scalar_gate, slots;
    int top_k;
};

MlxNativeGgufWeight mlx_native_gguf_load(const MfqContainer& model, const std::string& name);
// Q8_0 mixers normalize and project 32 rows per tile for long prompts.
// At 8192 rows the largest intermediate (8192 BF16 channels) is 128 MiB.
inline constexpr int kQ8HyperMaxRows = 8192;
bool mlx_native_gguf_q8_hyper_supported(const MlxNativeGgufWeight& down, const MlxNativeGgufWeight& up);
std::array<mlx::core::array, 2> mlx_native_gguf_hyper(const mlx::core::array& streams, const mlx::core::array& norm,
                                                      const MlxNativeGgufWeight& down, const MlxNativeGgufWeight& up,
                                                      const mlx::core::array* inject);
MlxNativeGgufWeight mlx_native_gguf_float(const mlx::core::array& weight);
mlx::core::array mlx_native_gguf_moe(const MlxNativeGgufMoe& weights, const mlx::core::array& input,
                                     bool uniform_expert_rows = false, bool use_short_expert_tiles = false,
                                     std::optional<mlx::core::array>* selected_experts = nullptr);
bool mlx_native_gguf_supported(int ggml_type, int rows, int width) noexcept;
std::optional<std::size_t> mlx_native_gguf_packed_bytes(int ggml_type, int rows, int width) noexcept;
MlxNativeGgufWeight mlx_native_gguf_pack(const mlx::core::array& packed, int ggml_type, int rows, int width,
                                         int row_bytes);
MlxNativeGgufWeight mlx_native_affine_pack(const mlx::core::array& values, const mlx::core::array& scales,
                                           const mlx::core::array& biases, int bits, int group_size);
bool mlx_native_affine_supported(int bits, int group_size, int outputs, int width) noexcept;
// Returns no arrays when the regular projection segments should be used.
std::vector<mlx::core::array> mlx_native_gguf_gdn_project(std::span<const MlxNativeGgufWeight> weights,
                                                          const mlx::core::array& input);
std::vector<mlx::core::array> mlx_native_gguf_project(std::span<const MlxNativeGgufWeight> weights,
                                                      const mlx::core::array& input,
                                                      std::optional<mlx::core::Dtype> output_dtype = std::nullopt);
mlx::core::array mlx_native_gguf_swiglu(const MlxNativeGgufWeight& gate, const MlxNativeGgufWeight& up,
                                        const mlx::core::array& input);
mlx::core::array mlx_native_gguf_ffn(const MlxNativeGgufWeight& gate, const MlxNativeGgufWeight& up,
                                     const MlxNativeGgufWeight& down, const mlx::core::array& input,
                                     std::optional<mlx::core::Dtype> activation_dtype = std::nullopt);

} // namespace tyloi::metal
