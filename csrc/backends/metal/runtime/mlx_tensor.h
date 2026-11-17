#pragma once

#include "engine/tensor/tensor.h"
#include "mlx_grouped_linear.h"
#include "mlx_mx.h"
#include "mlx_tq.h"
#include "mlx_gguf.h"
#include "mlx_affine.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <mlx/mlx.h>

namespace tyloi::metal {

class MfqContainer;

// Opt-in memory-for-bandwidth mode. When enabled before model loading,
// ordinary packed linear and embedding tensors are materialized once as FP16
// and their packed runtime objects are released. MFE expert containers keep
// their dedicated representation.
void set_mlx_predequantize_fp16(bool enabled) noexcept;
bool mlx_predequantize_fp16_enabled() noexcept;

class MlxFp16WeightScope {
public:
    explicit MlxFp16WeightScope(bool enabled) noexcept;
    ~MlxFp16WeightScope();
    MlxFp16WeightScope(const MlxFp16WeightScope&) = delete;
    MlxFp16WeightScope& operator=(const MlxFp16WeightScope&) = delete;
private:
    bool enabled_;
};

mlx::core::array load_dense_array(
    const std::string& dtype,
    std::span<const std::uint8_t> blob);

class MlxChannelFp8Weight {
public:
    std::vector<std::shared_ptr<tyloi::TensorStorage>> backings() const { return backings_; }
    static MlxChannelFp8Weight from_blob(std::span<const std::uint8_t> blob);

    int input_size() const noexcept { return values_.shape(1) * 4; }
    int output_size() const noexcept { return values_.shape(0); }
    struct Activation {
        mlx::core::array values;
        mlx::core::array scales;
    };
    bool dynamic_activations() const noexcept { return dynamic_activations_; }
    static Activation quantize(const mlx::core::array& input);
    mlx::core::array matmul(const mlx::core::array& input) const;
    mlx::core::array matmul(const mlx::core::array& input, const Activation& activation) const;
    std::optional<mlx::core::array> fused_swiglu(
        const MlxChannelFp8Weight& up, const mlx::core::array& input) const;
    mlx::core::array embedding(const mlx::core::array& rows, mlx::core::Dtype dtype) const;

private:
    mlx::core::array product(const mlx::core::array& source) const;
    MlxChannelFp8Weight(mlx::core::array values, mlx::core::array unit_scales,
        mlx::core::array channel_scales, bool dynamic_activations);

    mlx::core::array values_;
    mlx::core::array unit_scales_;
    mlx::core::array channel_scales_;
    bool dynamic_activations_;
    std::vector<std::shared_ptr<tyloi::TensorStorage>> backings_;
};

class MlxLinear {
public:
    std::vector<std::shared_ptr<tyloi::TensorStorage>> backings() const;
    enum class GgufAccess { general, projection_only, row_lookup };

    static MlxLinear load(
        const MfqContainer& model,
        const std::string& name,
        GgufAccess gguf_access = GgufAccess::general);

    explicit MlxLinear(MlxMxWeight weight);
    explicit MlxLinear(MlxTqWeight weight);
    explicit MlxLinear(MlxGgufWeight weight);
    explicit MlxLinear(MlxAffineWeight weight);
    explicit MlxLinear(MlxChannelFp8Weight weight);
#if TYLOINFER_ENABLE_MFQ_COMPAT
    explicit MlxLinear(MlxNintWeight weight);
    explicit MlxLinear(MlxNint8ZeroWeight weight);
    explicit MlxLinear(MlxVqWeight weight);
    explicit MlxLinear(MlxFp8SqWeight weight);
    explicit MlxLinear(MlxMxfp4SqWeight weight);
#endif
    explicit MlxLinear(mlx::core::array weight);
    mlx::core::array operator()(const mlx::core::array& input) const;
    mlx::core::array project_rows(const mlx::core::array& input, const mlx::core::array& rows) const;

    // Project one shared-expert activation and combine it with routed MoE
    // rows. NINT uses a register-resident projection/reduce/gate epilogue;
    // other formats retain the exact composed implementation.
    mlx::core::array moe_shared(
        const mlx::core::array& input,
        const mlx::core::array& routed_pairs,
        const mlx::core::array& route_weights,
        const mlx::core::array& gate_logits) const;

    // Returns a token id when the packed layout has a fused single-row
    // LM-head/greedy implementation; otherwise returns std::nullopt.
    std::optional<mlx::core::array> greedy_argmax(
        const mlx::core::array& input) const;

    // Diagonal grouped-projection layout:
    // input [...,groups,K] -> [...,groups,OUT/groups].
    mlx::core::array grouped_row_matmul(
        const mlx::core::array& input,
        int group_count) const;
    void prepare_grouped_row_matmul(int group_count) const;

    // Diagonal grouped projection whose input is still in adjacent-pair RoPE
    // space: value [...,heads,head_dim] -> output [...,groups,OUT/groups].
    // Packed formats use their fused inverse-RoPE kernel when its geometry is
    // supported; every other format follows the same exact composed fallback.
    mlx::core::array grouped_row_matmul_inverse_rope(
        const mlx::core::array& value,
        int group_count,
        const mlx::core::array& cosine,
        const mlx::core::array& sine,
        int head_dimension,
        int rotary_dimension) const;

    int input_size() const noexcept {
        return input_size_;
    }
    int output_size() const noexcept {
        return output_size_;
    }
    bool packed() const noexcept {
        return !std::holds_alternative<tyloi::Tensor>(weight_);
    }
    std::optional<MlxGroupedLinearWeightRef>
    grouped_weight_ref() const noexcept;
    const MlxMxWeight* mx_weight_ref() const noexcept;
#if TYLOINFER_ENABLE_MFQ_COMPAT
    const MlxNintWeight* nint_weight_ref() const noexcept;
#endif
    const MlxTqWeight* tq_weight_ref() const noexcept;
    const MlxAffineWeight* affine_weight_ref() const noexcept;
    const MlxGgufWeight* gguf_weight_ref() const noexcept;
    const MlxChannelFp8Weight* channel_fp8_weight_ref() const noexcept;
    void prepare_grouped_gguf();
    const mlx::core::array* dense_weight_ref() const noexcept;

    void materialize_fp16();

private:
    std::variant<
#if TYLOINFER_ENABLE_MFQ_COMPAT
        MlxNintWeight,
        MlxNint8ZeroWeight,
        MlxVqWeight,
        MlxFp8SqWeight,
        MlxMxfp4SqWeight,
#endif
        MlxMxWeight,
        MlxTqWeight,
        MlxGgufWeight,
        MlxAffineWeight,
        MlxChannelFp8Weight,
        tyloi::Tensor> weight_;
    int input_size_ = 0;
    int output_size_ = 0;
};

class MlxEmbedding {
public:
    static MlxEmbedding load(
        const MfqContainer& model,
        const std::string& name,
        std::optional<mlx::core::Dtype> activation_dtype = std::nullopt);

    explicit MlxEmbedding(MlxMxWeight weight);
    explicit MlxEmbedding(MlxTqWeight weight);
    explicit MlxEmbedding(MlxGgufWeight weight);
    explicit MlxEmbedding(MlxAffineWeight weight);
#if TYLOINFER_ENABLE_MFQ_COMPAT
    explicit MlxEmbedding(MlxNintWeight weight);
    explicit MlxEmbedding(MlxNint8ZeroWeight weight);
    explicit MlxEmbedding(MlxVqWeight weight);
    explicit MlxEmbedding(MlxFp8SqWeight weight);
    explicit MlxEmbedding(MlxMxfp4SqWeight weight);
#endif
    explicit MlxEmbedding(mlx::core::array weight);
    mlx::core::array operator()(const mlx::core::array& token_ids,
        mlx::core::Dtype dtype = mlx::core::float16) const;
    mlx::core::array project(const mlx::core::array& input) const;

    int vocabulary_size() const noexcept {
        return vocabulary_size_;
    }
    int hidden_size() const noexcept {
        return hidden_size_;
    }
    mlx::core::Dtype preferred_activation_dtype() const noexcept;
    void set_activation_dtype(mlx::core::Dtype dtype);

    void materialize_fp16();

private:
    std::variant<
#if TYLOINFER_ENABLE_MFQ_COMPAT
        MlxNintWeight,
        MlxNint8ZeroWeight,
        MlxVqWeight,
        MlxFp8SqWeight,
        MlxMxfp4SqWeight,
#endif
        MlxMxWeight,
        MlxTqWeight,
        MlxGgufWeight,
        MlxAffineWeight,
        tyloi::Tensor> weight_;
    int vocabulary_size_ = 0;
    int hidden_size_ = 0;
    std::optional<mlx::core::Dtype> activation_dtype_;
};

} // namespace tyloi::metal
