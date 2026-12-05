#include "mlx_qwen35_linear_attention.h"

#include "engine/ops/ops.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "mlx_gguf.h"
#include "engine/backends/metal/native/profile.h"
#include "mlx_kernel_prepare.h"
#include "mlx_resident_budget.h"
#include "engine/state/recurrent/layout.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::metal {
namespace {

using mlx::core::Shape;
using mlx::core::array;

int checked_int(std::int64_t value, const char* name) {
    if (value <= 0 ||
        value > static_cast<std::int64_t>(
            std::numeric_limits<int>::max())) {
        throw std::runtime_error(
            std::string("invalid Qwen3.5 linear-attention ") + name);
    }
    return static_cast<int>(value);
}

array load_dense(
    const MfqContainer& model,
    const std::string& name) {
    const auto& record = model.record(name);
    if (record.dtype != "BF16" &&
        record.dtype != "F16" &&
        record.dtype != "F32") {
        throw std::runtime_error(
            "Qwen3.5 linear-attention tensor must be dense BF16/F16/F32: " +
            name);
    }
    return load_dense_array(record.dtype, model.read(name));
}

array load_dense_vector(
    const MfqContainer& model,
    const std::string& name) {
    auto result = load_dense(model, name);
    if (result.ndim() != 1) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention tensor must be a vector: " +
            name);
    }
    return result.dtype() == mlx::core::float32
        ? mlx::core::contiguous(result)
        : mlx::core::contiguous(
            mlx::core::astype(result, mlx::core::float32));
}

std::optional<array> load_optional_dense_vector(
    const MfqContainer& model,
    const std::optional<std::string>& name) {
    if (!name.has_value() || !model.contains(*name)) {
        return std::nullopt;
    }
    return load_dense_vector(model, *name);
}

std::optional<MlxLinear> load_optional_linear(
    const MfqContainer& model,
    const std::optional<std::string>& name,
    MlxLinear::GgufAccess gguf_access) {
    if (!name.has_value() || !model.contains(*name)) {
        return std::nullopt;
    }
    return MlxLinear::load(model, *name, gguf_access);
}

bool is_conv_weight_shape(
    const array& weight,
    int channels,
    int kernel) {
    return
        (weight.ndim() == 2 &&
         ((weight.shape(0) == channels &&
           weight.shape(1) == kernel) ||
          (weight.shape(0) == kernel &&
           weight.shape(1) == channels))) ||
        (weight.ndim() == 3 &&
         weight.shape(0) == channels &&
         weight.shape(1) == 1 &&
         weight.shape(2) == kernel);
}

void validate_position_shape(
    const array& positions,
    int tokens) {
    const bool valid_rank =
        positions.ndim() == 1 ||
        (positions.ndim() == 2 &&
         (positions.shape(0) == 1 ||
          positions.shape(0) == 3));
    if (!valid_rank) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention positions must have "
            "[tokens], [1,tokens], or [3,tokens] shape");
    }
    if (positions.shape(-1) != tokens) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention position length must match "
            "the token count");
    }
}

} // namespace

MlxQwen35LinearAttentionBlock
MlxQwen35LinearAttentionBlock::load(
    const MfqContainer& model,
    const Config& config,
    const Qwen35TensorNames& names,
    std::size_t layer_index,
    MlxLinear::GgufAccess gguf_access) {
    if (layer_index >=
        static_cast<std::size_t>(config.num_hidden_layers)) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention layer index is out of range");
    }
    if (!config.layer_types.empty() &&
        config.layer_types.at(layer_index) != "linear_attention") {
        throw std::runtime_error(
            "Qwen3.5 layer is not a linear-attention layer");
    }

    const auto resolved = names.layer(layer_index);
    auto split_qk =
        load_optional_linear(model, resolved.linear_qk, gguf_access);
    auto split_value =
        load_optional_linear(model, resolved.linear_value, gguf_access);
    const bool split_input =
        split_qk.has_value() && split_value.has_value();
    if (split_qk.has_value() != split_value.has_value()) {
        throw std::runtime_error(
            "Qwen3.5 split linear-attention input is incomplete");
    }

    std::optional<MlxLinear> combined_qkv;
    if (!split_input) {
        combined_qkv =
            MlxLinear::load(model, resolved.linear_qkv, gguf_access);
    }

    auto convolution_weight =
        load_dense(model, resolved.linear_conv);
    auto convolution_bias =
        load_optional_dense_vector(
            model,
            resolved.linear_conv_bias);
    return MlxQwen35LinearAttentionBlock(
        config,
        config.legacy_tensor_layout.qwen_gdn_gguf_layout,
        load_qwen35_rms_norm(
            model,
            resolved.attention_norm,
            config.rms_norm_eps,
            config.legacy_tensor_layout.norm_weight_offset),
        std::move(combined_qkv),
        std::move(split_qk),
        std::move(split_value),
        MlxLinear::load(model, resolved.linear_z, gguf_access),
        MlxLinear::load(model, resolved.linear_alpha, gguf_access),
        MlxLinear::load(model, resolved.linear_beta, gguf_access),
        std::move(convolution_weight),
        std::move(convolution_bias),
        load_dense_vector(model, resolved.linear_dt_bias),
        load_dense_vector(model, resolved.linear_a),
        MlxRmsNorm(
            load_dense_vector(model, resolved.linear_norm),
            static_cast<float>(config.rms_norm_eps)),
        MlxLinear::load(model, resolved.linear_output, gguf_access),
        load_qwen35_rms_norm(
            model,
            resolved.ffn_norm,
            config.rms_norm_eps,
            config.legacy_tensor_layout.norm_weight_offset),
        MlxQwen35DenseSwiGlu::load(model, resolved, gguf_access));
}

MlxQwen35LinearAttentionBlock::MlxQwen35LinearAttentionBlock(
    Config config,
    bool gguf_layout,
    MlxRmsNorm attention_norm,
    std::optional<MlxLinear> combined_qkv,
    std::optional<MlxLinear> split_qk,
    std::optional<MlxLinear> split_value,
    MlxLinear z,
    MlxLinear alpha,
    MlxLinear beta,
    array convolution_weight,
    std::optional<array> convolution_bias,
    array dt_bias,
    array a,
    MlxRmsNorm linear_norm,
    MlxLinear output,
    MlxRmsNorm ffn_norm,
    MlxQwen35DenseSwiGlu ffn)
    : config_(std::move(config)),
      gguf_layout_(gguf_layout),
      split_input_(
          split_qk.has_value() && split_value.has_value()),
      attention_norm_(std::move(attention_norm)),
      combined_qkv_(std::move(combined_qkv)),
      split_qk_(std::move(split_qk)),
      split_value_(std::move(split_value)),
      z_(std::move(z)),
      alpha_(std::move(alpha)),
      beta_(std::move(beta)),
      convolution_weight_(
          mlx::core::contiguous(std::move(convolution_weight))),
      convolution_bias_(
          convolution_bias.has_value()
              ? std::optional<array>(
                    mlx::core::contiguous(
                        std::move(*convolution_bias)))
              : std::nullopt),
      dt_bias_(
          mlx::core::contiguous(
              mlx::core::astype(
                  std::move(dt_bias),
                  mlx::core::float32))),
      a_(
          mlx::core::contiguous(
              mlx::core::astype(
                  std::move(a),
                  mlx::core::float32))),
      linear_norm_(std::move(linear_norm)),
      output_(std::move(output)),
      ffn_norm_(std::move(ffn_norm)),
      ffn_(std::move(ffn)) {
    cache_.view().transposed = false;
    validate_components();

    // ``a`` is a model constant.  Keeping the log-to-decay conversion in
    // forward() rebuilt 48 Exp/Negative primitives for every decode token.
    // Materialize the converted value once and reuse it across the lifetime
    // of the block instead.
    if (config_.legacy_tensor_layout.linear_attention_a_is_log) {
        a_ = mlx::core::contiguous(
            -mlx::core::exp(a_));
        a_.eval();
    }

    const auto* alpha_weight = alpha_->dense_weight_ref();
    const auto* beta_weight = beta_->dense_weight_ref();
    if (alpha_weight != nullptr && beta_weight != nullptr &&
        alpha_weight->dtype() == beta_weight->dtype()) {
        alpha_beta_.emplace(mlx::core::contiguous(
            mlx::core::concatenate(
                {*alpha_weight, *beta_weight}, 0)));
        alpha_.reset();
        beta_.reset();
    }

    std::vector<const MlxLinear*> projections;
    if (split_input_) {
        projections.push_back(&*split_qk_);
        projections.push_back(&*split_value_);
    } else {
        projections.push_back(&*combined_qkv_);
    }
    projections.push_back(&z_);
    const std::size_t alpha_offset = projections.size();
    if (alpha_beta_) {
        projections.push_back(&*alpha_beta_);
    } else {
        projections.push_back(&*alpha_);
        projections.push_back(&*beta_);
    }
    input_projections_.emplace(std::move(projections));
    alpha_beta_grouped_ = alpha_beta_.has_value() ||
        input_projections_->projections_share_group(alpha_offset, 2);
    if (auto* preparation = MlxKernelPreparation::current(); preparation &&
        config_.linear_key_head_dim == 128 && config_.linear_value_head_dim == 128 &&
        config_.linear_conv_kernel_dim == 4 && !convolution_bias_) {
        for (const int tokens : {1, 2}) preparation->collect([&] {
            const int keys = static_cast<int>(config_.linear_key_heads());
            const int values = static_cast<int>(config_.linear_value_heads());
            const auto dtype = preparation->activation_dtype();
            const auto* quantized_output = output_.gguf_weight_ref();
            const bool bf16_projection = tokens == 1 && dtype == mlx::core::float16 && quantized_output &&
                !quantized_output->has_hadamard() && quantized_output->native_weight_ref();
            const auto qk = mlx::core::zeros(Shape{1, tokens, keys * 256}, dtype);
            const auto value = mlx::core::zeros(Shape{1, tokens, values * 128}, dtype);
            const auto gate = mlx::core::zeros(Shape{1, tokens, values}, mlx::core::float32);
            const auto convolution = mlx::core::zeros(Shape{1, 3, (keys * 2 + values) * 128}, mlx::core::float32);
            const auto recurrent = mlx::core::zeros(Shape{1, values, 128, 128}, mlx::core::float32);
            const auto decoded = gated_delta_decode_step(qk, value, value, gate, gate,
                convolution, recurrent, convolution_weight_, dt_bias_, a_, linear_norm_.weight(),
                keys, values, 128, static_cast<float>(config_.rms_norm_eps), linear_norm_.eps(),
                true, gguf_layout_, bf16_projection ? mlx::core::bfloat16 : dtype, false, bf16_projection);
            preparation->add(decoded.output);
            if (tokens == 2) {
                const auto scalar = mlx::core::zeros(Shape{1, values, tokens}, mlx::core::float32);
                MlxGatedDeltaSpeculativeState transaction{
                    convolution, recurrent, qk, value, scalar, scalar, 0, 1, 1, tokens};
                auto restored = replay_gated_delta_speculative_prefix(transaction, 0, convolution_weight_,
                    keys, values, 128, 128, std::nullopt, static_cast<float>(config_.rms_norm_eps), false, gguf_layout_);
                preparation->add(restored.convolution_state);
                preparation->add(restored.recurrent_state);
            }
        });
    }
}

void MlxQwen35LinearAttentionBlock::
validate_components() const {
    const int hidden =
        checked_int(config_.hidden_size, "hidden_size");
    const int intermediate =
        checked_int(
            config_.intermediate_size,
            "intermediate_size");
    const int key_heads =
        checked_int(
            config_.linear_key_heads(),
            "linear key head count");
    const int value_heads =
        checked_int(
            config_.linear_value_heads(),
            "linear value head count");
    const int key_dimension =
        checked_int(
            config_.linear_key_head_dim,
            "linear key head dimension");
    const int value_dimension =
        checked_int(
            config_.linear_value_head_dim,
            "linear value head dimension");
    const int key_size =
        checked_int(
            config_.linear_k_size(),
            "linear key size");
    const int value_size =
        checked_int(
            config_.linear_v_size(),
            "linear value size");
    const int channels =
        checked_int(
            config_.linear_qkv_size(),
            "linear QKV size");
    const int kernel =
        checked_int(
            config_.linear_conv_kernel_dim,
            "linear convolution width");
    checked_int(
        config_.max_position_embeddings,
        "maximum position count");

    if (kernel < 2 ||
        key_dimension != value_dimension ||
        value_heads % key_heads != 0 ||
        !std::isfinite(config_.rms_norm_eps) ||
        config_.rms_norm_eps <= 0.0) {
        throw std::runtime_error(
            "invalid Qwen3.5 Gated DeltaNet configuration");
    }

    const bool has_combined = combined_qkv_.has_value();
    const bool has_split_qk = split_qk_.has_value();
    const bool has_split_value = split_value_.has_value();
    if (has_split_qk != has_split_value ||
        split_input_ != (has_split_qk && has_split_value) ||
        has_combined == split_input_) {
        throw std::runtime_error(
            "Qwen3.5 Gated DeltaNet requires exactly one "
            "combined or split input projection layout");
    }
    if (has_combined &&
        (combined_qkv_->input_size() != hidden ||
         combined_qkv_->output_size() != channels)) {
        throw std::runtime_error(
            "Qwen3.5 combined QKV projection size mismatch");
    }
    if (split_input_ &&
        (split_qk_->input_size() != hidden ||
         split_qk_->output_size() != 2 * key_size ||
         split_value_->input_size() != hidden ||
         split_value_->output_size() != value_size)) {
        throw std::runtime_error(
            "Qwen3.5 split QK/V projection size mismatch");
    }

    if (attention_norm_.width() != hidden ||
        ffn_norm_.width() != hidden ||
        z_.input_size() != hidden ||
        z_.output_size() != value_size ||
        alpha_->input_size() != hidden ||
        alpha_->output_size() != value_heads ||
        beta_->input_size() != hidden ||
        beta_->output_size() != value_heads ||
        dt_bias_.ndim() != 1 ||
        dt_bias_.shape(0) != value_heads ||
        a_.ndim() != 1 ||
        a_.shape(0) != value_heads ||
        linear_norm_.width() != value_dimension ||
        output_.input_size() != value_size ||
        output_.output_size() != hidden ||
        ffn_.input_size() != hidden ||
        ffn_.intermediate_size() != intermediate ||
        ffn_.output_size() != hidden) {
        throw std::runtime_error(
            "Qwen3.5 Gated DeltaNet component size mismatch");
    }
    if (!is_conv_weight_shape(
            convolution_weight_,
            channels,
            kernel) ||
        (convolution_bias_.has_value() &&
         (convolution_bias_->ndim() != 1 ||
          convolution_bias_->shape(0) != channels))) {
        throw std::runtime_error(
            "Qwen3.5 Gated DeltaNet convolution size mismatch");
    }
}

void MlxQwen35LinearAttentionBlock::reset_cache(int batch) {
    if (batch <= 0) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention cache batch must be positive");
    }
    const int channels =
        checked_int(
            config_.linear_qkv_size(),
            "linear QKV size");
    const int kernel =
        checked_int(
            config_.linear_conv_kernel_dim,
            "linear convolution width");
    const int value_heads =
        checked_int(
            config_.linear_value_heads(),
            "linear value head count");
    const int dimension =
        checked_int(
            config_.linear_value_head_dim,
            "linear value head dimension");
    if (!zero_state_.defined() ||
        zero_cache_batch_ != batch) {
        const auto layout = tyloi::state::recurrent_layout(
            batch, channels, kernel, value_heads, dimension, dimension, false);
        MlxResidentBudgetScope::reserve(layout.bytes);
        tyloi::state::Recurrent::State zero{{}, {}, false};
        const auto options = tyloi::TensorOptions().device(tyloi::DeviceType::metal).dtype(tyloi::kFloat32);
        zero.convolution = tyloi::ops::zeros(layout.convolution, options);
        zero.recurrent = tyloi::ops::zeros(layout.recurrent, options);
        zero_state_ = std::move(zero);
        zero_cache_batch_ = batch;
    }
    tyloi::state::Recurrent::State state{
        tyloi::metal::tensor(tyloi::metal::as_array(zero_state_.convolution)),
        tyloi::metal::tensor(tyloi::metal::as_array(zero_state_.recurrent)),
        zero_state_.transposed};
    cache_.view() = std::move(state);
    cache_position_ = 0;
    cache_batch_ = batch;
    commit_speculative();
    report_cache_resources();
}

std::optional<array> MlxQwen35LinearAttentionBlock::convolution_state() const {
    if (!cache_.view().convolution.defined()) return std::nullopt;
    return tyloi::metal::as_array(cache_.view().convolution);
}

std::optional<array> MlxQwen35LinearAttentionBlock::recurrent_state() const {
    if (!cache_.view().recurrent.defined()) return std::nullopt;
    return tyloi::metal::as_array(cache_.view().recurrent);
}

void MlxQwen35LinearAttentionBlock::report_cache_resources() noexcept {
    std::size_t bytes = 0;
    const auto count = [&bytes](const auto& live, const auto& zero) {
        if (live.defined()) bytes += tyloi::metal::as_array(live).nbytes();
        if (zero.defined() && (!live.defined() || tyloi::metal::as_array(live).id() != tyloi::metal::as_array(zero).id()))
            bytes += tyloi::metal::as_array(zero).nbytes();
    };
    count(cache_.view().convolution, zero_state_.convolution);
    count(cache_.view().recurrent, zero_state_.recurrent);
    resources_.set({bytes, bytes ? static_cast<std::size_t>(cache_batch_) : 0});
}

void MlxQwen35LinearAttentionBlock::materialize_cache() {
    if (cache_.view().defined()) {
        mlx::core::eval(
            tyloi::metal::as_array(cache_.view().convolution),
            tyloi::metal::as_array(cache_.view().recurrent));
    }
}

void MlxQwen35LinearAttentionBlock::clear_cache() noexcept {
    cache_.view() = {{}, {}, false};
    cache_.commit();
    zero_state_ = {{}, {}, false};
    zero_cache_batch_ = 0;
    cache_position_ = 0;
    cache_batch_ = 0;
    projected_ = {};
    report_cache_resources();
}

MlxQwen35LinearAttentionCacheSnapshot
MlxQwen35LinearAttentionBlock::snapshot_cache(bool detached) const {
    if (!cache_.view().defined() ||
        cache_position_ <= 0 || cache_batch_ <= 0) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention cache is unavailable");
    }
    const auto snapshot = detached
        ? (cache_.pending() ? tyloi::state::Recurrent::clone(cache_.view()) : cache_.snapshot())
        : cache_.view();
    auto convolution = tyloi::metal::as_array(snapshot.convolution);
    auto recurrent = tyloi::metal::as_array(snapshot.recurrent);
    if (detached) tyloi::metal::eval_with_timing({convolution, recurrent});
    return {
        std::move(convolution),
        std::move(recurrent),
        cache_position_,
        cache_batch_,
    };
}

void MlxQwen35LinearAttentionBlock::restore_cache(
    const MlxQwen35LinearAttentionCacheSnapshot& snapshot, bool detached) {
    const int channels = static_cast<int>(config_.linear_qkv_size());
    const int kernel = static_cast<int>(config_.linear_conv_kernel_dim);
    const int value_heads = static_cast<int>(config_.linear_value_heads());
    const int dimension = static_cast<int>(config_.linear_value_head_dim);
    if (snapshot.batch <= 0 || snapshot.position <= 0 ||
        snapshot.position > config_.max_position_embeddings ||
        snapshot.convolution_state.shape() !=
            Shape{snapshot.batch, kernel - 1, channels} ||
        snapshot.recurrent_state.shape() !=
            Shape{snapshot.batch, value_heads, dimension, dimension} ||
        snapshot.convolution_state.dtype() != mlx::core::float32 ||
        snapshot.recurrent_state.dtype() != mlx::core::float32) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention cache snapshot topology mismatch");
    }
    auto convolution = detached ? mlx::core::array(tyloi::metal::as_array(
        tyloi::ops::clone(tyloi::metal::tensor(snapshot.convolution_state)))) : snapshot.convolution_state;
    auto recurrent = detached ? mlx::core::array(tyloi::metal::as_array(
        tyloi::ops::clone(tyloi::metal::tensor(snapshot.recurrent_state)))) : snapshot.recurrent_state;
    if (detached) mlx::core::eval(convolution, recurrent);
    tyloi::state::Recurrent::State state{
        tyloi::metal::tensor(std::move(convolution)),
        tyloi::metal::tensor(std::move(recurrent)), false};
    cache_.view() = std::move(state);
    cache_position_ = snapshot.position;
    cache_batch_ = snapshot.batch;
    commit_speculative();
    report_cache_resources();
}

array MlxQwen35LinearAttentionBlock::forward(
    const array& input,
    bool use_cache) {
    if (input.ndim() != 3 ||
        input.shape(0) <= 0 ||
        input.shape(1) <= 0 ||
        input.shape(2) != config_.hidden_size) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention input must have a non-empty "
            "[batch,tokens,hidden] shape");
    }
    if (use_cache && !cache_.view().convolution.defined()) {
        reset_cache(input.shape(0));
    }
    return forward(
        input,
        use_cache ? cache_position_ : 0,
        use_cache);
}

array MlxQwen35LinearAttentionBlock::forward(
    const array& input,
    int position_offset,
    bool use_cache) {
    auto residual = input + forward_attention(input, position_offset, use_cache);
    tyloi::metal::profile_eval("qwen35.linear_attention.output", residual);
    residual = residual + forward_feed_forward(residual);
    tyloi::metal::profile_eval("qwen35.ffn", residual);
    return residual;
}

array MlxQwen35LinearAttentionBlock::forward_attention(
    const array& input,
    int position_offset,
    bool use_cache) {
    if (input.ndim() != 3 ||
        input.shape(0) <= 0 ||
        input.shape(1) <= 0 ||
        input.shape(2) != config_.hidden_size) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention input must have a non-empty "
            "[batch,tokens,hidden] shape");
    }
    const int batch = input.shape(0);
    const int tokens = input.shape(1);
    if (position_offset < 0 ||
        position_offset >
            config_.max_position_embeddings - tokens) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention position range is invalid");
    }

    if (use_cache) {
        if (!cache_.view().defined()) {
            if (position_offset != 0) {
                throw std::runtime_error(
                    "Qwen3.5 linear-attention cache must start "
                    "at position zero");
            }
            reset_cache(batch);
        }
        if (cache_batch_ != batch) {
            throw std::runtime_error(
                "Qwen3.5 linear-attention cache batch mismatch");
        }
        if (cache_position_ != position_offset) {
            throw std::runtime_error(
                "Qwen3.5 linear-attention cache append must "
                "be contiguous");
        }
    }

    const int key_size =
        static_cast<int>(config_.linear_k_size());
    const int value_size =
        static_cast<int>(config_.linear_v_size());
    const int channels =
        static_cast<int>(config_.linear_qkv_size());
    const int key_heads =
        static_cast<int>(config_.linear_key_heads());
    const int value_heads =
        static_cast<int>(config_.linear_value_heads());
    const int dimension =
        static_cast<int>(config_.linear_value_head_dim);
    const int kernel =
        static_cast<int>(config_.linear_conv_kernel_dim);
    const auto activation_dtype = input.dtype();

    auto input_projections = input_projections_->forward_normalized(input, attention_norm_);
    std::size_t projection_offset = 0;
    array qk = input;
    array value_input = input;
    if (split_input_) {
        qk = std::move(input_projections.at(projection_offset++));
        value_input = std::move(
            input_projections.at(projection_offset++));
    } else {
        auto projected = std::move(
            input_projections.at(projection_offset++));
        auto pieces = mlx::core::split(
            projected,
            Shape{2 * key_size},
            -1);
        qk = std::move(pieces.at(0));
        value_input = std::move(pieces.at(1));
    }
    auto z = std::move(input_projections.at(projection_offset++));
    array alpha = input;
    array beta_logits = input;
    if (alpha_beta_) {
        auto pieces = mlx::core::split(
            std::move(input_projections.at(projection_offset++)),
            Shape{value_heads},
            -1);
        alpha = mlx::core::reshape(
            mlx::core::astype(
                std::move(pieces.at(0)), mlx::core::float32),
            Shape{batch, tokens, value_heads});
        beta_logits = mlx::core::reshape(
            mlx::core::astype(
                std::move(pieces.at(1)), mlx::core::float32),
            Shape{batch, tokens, value_heads});
    } else {
        alpha = mlx::core::reshape(
            mlx::core::astype(
                std::move(input_projections.at(projection_offset++)),
                mlx::core::float32),
            Shape{batch, tokens, value_heads});
        beta_logits = mlx::core::reshape(
            mlx::core::astype(
                std::move(input_projections.at(projection_offset++)),
                mlx::core::float32),
            Shape{batch, tokens, value_heads});
    }
    if (use_cache && batch == 1 && tokens <= 8 && dimension == 128 &&
        config_.linear_key_head_dim == 128 && kernel == 4 && !convolution_bias_ &&
        (!cache_.pending() || tokens > 1)) {
        const auto* quantized_output = output_.gguf_weight_ref();
        const bool bf16_projection = tokens == 1 && activation_dtype == mlx::core::float16 && quantized_output &&
            !quantized_output->has_hadamard() && quantized_output->native_weight_ref();
        auto decoded = gated_delta_decode_step(qk, value_input, z, alpha, beta_logits,
            tyloi::metal::as_array(cache_.view().convolution), tyloi::metal::as_array(cache_.view().recurrent), convolution_weight_, dt_bias_, a_,
            linear_norm_.weight(), key_heads, value_heads, dimension,
            static_cast<float>(config_.rms_norm_eps), linear_norm_.eps(), true,
            gguf_layout_, bf16_projection ? mlx::core::bfloat16 : activation_dtype, false, bf16_projection);
        if (cache_.pending() && cache_.checkpoint().start == position_offset &&
            cache_.checkpoint().tokens == tokens) {
            projected_.qk = tyloi::metal::tensor(qk);
            projected_.value = tyloi::metal::tensor(value_input);
            projected_.gate = decoded.gate ? tyloi::metal::tensor(std::move(*decoded.gate)) : tyloi::Tensor{};
            projected_.beta = decoded.beta ? tyloi::metal::tensor(std::move(*decoded.beta)) : tyloi::Tensor{};
        }
        cache_.view().convolution = tyloi::metal::tensor(std::move(decoded.convolution_state));
        cache_.view().recurrent = tyloi::metal::tensor(std::move(decoded.recurrent_state));
        cache_position_ += tokens;
        report_cache_resources();
        tyloi::metal::profile_eval("qwen35.linear_attention.fused_decode", decoded.output);
        auto projected = output_(decoded.output);
        if (projected.dtype() != activation_dtype)
            projected = mlx::core::astype(projected, activation_dtype);
        return projected;
    }
    const auto beta = mlx::core::sigmoid(beta_logits);
    if (tyloi::profiling::active()) {
        tyloi::metal::profile_eval(
            "qwen35.linear_attention.projections",
            {qk, value_input, z, alpha, beta});
    }

    const auto gate_input =
        alpha +
        mlx::core::reshape(
            dt_bias_,
            Shape{1, 1, value_heads});
    const auto softplus =
        mlx::core::maximum(
            gate_input,
            array(0.0f)) +
        mlx::core::log1p(
            mlx::core::exp(
                -mlx::core::abs(gate_input)));
    const auto gate =
        softplus *
        mlx::core::reshape(a_, Shape{1, 1, value_heads});
    const auto recurrent_gate = mlx::core::transpose(gate, {0, 2, 1});
    const auto recurrent_beta = mlx::core::transpose(beta, {0, 2, 1});

    // A speculative verify runs the entire [confirmed, drafts...] window as
    // one chunk.  Keep the already-computed recurrent inputs so rejection
    // can restore the pre-forward state and replay only the retained prefix,
    // without running the transformer block (or the whole backbone) again.
    if (use_cache && cache_.pending() &&
        cache_.checkpoint().start == position_offset && cache_.checkpoint().tokens == tokens) {
        projected_.qk = tyloi::metal::tensor(qk);
        projected_.value = tyloi::metal::tensor(value_input);
        projected_.gate = tyloi::metal::tensor(recurrent_gate);
        projected_.beta = tyloi::metal::tensor(recurrent_beta);
    }

    const auto zero_convolution_state =
        mlx::core::zeros(
            Shape{batch, kernel - 1, channels},
            mlx::core::float32);
    const auto& convolution_state = use_cache
        ? tyloi::metal::as_array(cache_.view().convolution)
        : zero_convolution_state;
    auto convolved = linear_conv_qkv(
        convolution_state,
        qk,
        value_input,
        convolution_weight_,
        key_heads,
        value_heads,
        static_cast<int>(config_.linear_key_head_dim),
        dimension,
        convolution_bias_,
        static_cast<float>(config_.rms_norm_eps));
    if (tyloi::profiling::active()) {
        tyloi::metal::profile_eval(
            "qwen35.linear_attention.conv",
            {convolved.query, convolved.key, convolved.value,
             convolved.state});
    }
    auto recurrent = gated_delta_net(
        convolved.query,
        convolved.key,
        convolved.value,
        recurrent_gate,
        recurrent_beta,
        use_cache ? recurrent_state() : std::nullopt,
        false,
        gguf_layout_);
    if (tyloi::profiling::active()) {
        tyloi::metal::profile_eval(
            "qwen35.linear_attention.recurrent",
            {recurrent.output, recurrent.state});
    }

    if (use_cache) {
        cache_.view().convolution = tyloi::metal::tensor(convolved.state);
        cache_.view().recurrent = tyloi::metal::tensor(recurrent.state);
        cache_position_ += tokens;
        report_cache_resources();
    }

    auto normalized_value = linear_norm_(recurrent.output);
    normalized_value = mlx::core::reshape(
        mlx::core::transpose(
            normalized_value,
            {0, 2, 1, 3}),
        Shape{batch, tokens, value_size});
    z = mlx::core::reshape(
        z,
        Shape{batch, tokens, value_size});
    const auto gated_value =
        normalized_value *
        (z * mlx::core::sigmoid(z));
    return output_(mlx::core::astype(gated_value, activation_dtype));
}

array MlxQwen35LinearAttentionBlock::forward_speculative(
    const array& input,
    int position_offset,
    int confirmed_tokens) {
    return forward_speculative_impl(input, position_offset, confirmed_tokens, false);
}

array MlxQwen35LinearAttentionBlock::forward_attention_speculative(
    const array& input,
    int position_offset,
    int confirmed_tokens) {
    return forward_speculative_impl(input, position_offset, confirmed_tokens, true);
}

array MlxQwen35LinearAttentionBlock::forward_speculative_impl(
    const array& input,
    int position_offset,
    int confirmed_tokens,
    bool attention_only) {
    if (input.ndim() != 3 || input.shape(0) <= 0 ||
        input.shape(1) <= confirmed_tokens || confirmed_tokens <= 0 ||
        input.shape(2) != config_.hidden_size) {
        throw std::runtime_error(
            "Qwen3.5 speculative linear-attention input is invalid");
    }
    const int batch = input.shape(0);
    const int tokens = input.shape(1);
    if (!cache_.view().defined()) {
        if (position_offset != 0) {
            throw std::runtime_error(
                "Qwen3.5 speculative cache must start at position zero");
        }
        reset_cache(batch);
    }
    if (cache_batch_ != batch || cache_position_ != position_offset) {
        throw std::runtime_error(
            "Qwen3.5 speculative cache append must be contiguous");
    }
    if (!cache_.view().defined()) {
        throw std::runtime_error(
            "Qwen3.5 speculative recurrent checkpoint is unavailable");
    }
    commit_speculative();
    tyloi::state::Recurrent::State checkpoint{
        tyloi::metal::tensor(tyloi::metal::as_array(cache_.view().convolution)),
        tyloi::metal::tensor(tyloi::metal::as_array(cache_.view().recurrent)), false};
    cache_.begin(position_offset, confirmed_tokens, tokens, std::move(checkpoint));
    projected_.batch = batch;
    projected_.tokens = tokens;
    projected_.split = true;
    try {
        return attention_only ? forward_attention(input, position_offset, true)
                              : forward(input, position_offset, true);
    } catch (...) {
        const auto saved = cache_.checkpoint();
        cache_.view() = saved.state;
        cache_position_ = static_cast<int>(saved.start);
        cache_batch_ = static_cast<int>(projected_.batch);
        commit_speculative();
        report_cache_resources();
        throw;
    }
}

void MlxQwen35LinearAttentionBlock::commit_speculative() noexcept {
    cache_.commit();
    projected_ = {};
}

void MlxQwen35LinearAttentionBlock::rollback_speculative(
    int accepted_tokens) {
    if (!cache_.pending()) {
        throw std::runtime_error(
            "Qwen3.5 speculative recurrent checkpoint is unavailable");
    }
    const auto saved = cache_.checkpoint();
    const auto optional_array = [](const tyloi::Tensor& value) -> std::optional<array> {
        return value.defined() ? std::optional<array>(tyloi::metal::as_array(value)) : std::nullopt;
    };
    MlxGatedDeltaSpeculativeState replay{
        tyloi::metal::as_array(saved.state.convolution), tyloi::metal::as_array(saved.state.recurrent),
        optional_array(projected_.qk), optional_array(projected_.value),
        optional_array(projected_.gate), optional_array(projected_.beta),
        static_cast<int>(saved.start), static_cast<int>(projected_.batch),
        static_cast<int>(saved.confirmed), static_cast<int>(saved.tokens)};
    const int key_heads = static_cast<int>(config_.linear_key_heads());
    const int value_heads = static_cast<int>(config_.linear_value_heads());
    const int dimension =
        static_cast<int>(config_.linear_value_head_dim);
    auto restored = replay_gated_delta_speculative_prefix(
        replay,
        accepted_tokens,
        convolution_weight_,
        key_heads,
        value_heads,
        static_cast<int>(config_.linear_key_head_dim),
        dimension,
        convolution_bias_,
        static_cast<float>(config_.rms_norm_eps),
        false,
        gguf_layout_);
    tyloi::state::Recurrent::State state{
        tyloi::metal::tensor(std::move(restored.convolution_state)),
        tyloi::metal::tensor(std::move(restored.recurrent_state)), false};
    cache_.view() = std::move(state);
    cache_position_ = restored.position;
    cache_batch_ = static_cast<int>(projected_.batch);
    commit_speculative();
    report_cache_resources();
}

array MlxQwen35LinearAttentionBlock::forward(
    const array& input,
    const array& positions,
    bool use_cache) {
    if (input.ndim() != 3 ||
        input.shape(0) <= 0 ||
        input.shape(1) <= 0 ||
        input.shape(2) != config_.hidden_size) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention input must have a non-empty "
            "[batch,tokens,hidden] shape");
    }
    validate_position_shape(positions, input.shape(1));
    if (use_cache && !cache_.view().convolution.defined()) {
        reset_cache(input.shape(0));
    }
    return forward(
        input,
        positions,
        use_cache ? cache_position_ : 0,
        use_cache);
}

array MlxQwen35LinearAttentionBlock::forward(
    const array& input,
    const array& positions,
    int position_offset,
    bool use_cache) {
    if (input.ndim() != 3 ||
        input.shape(0) <= 0 ||
        input.shape(1) <= 0 ||
        input.shape(2) != config_.hidden_size) {
        throw std::runtime_error(
            "Qwen3.5 linear-attention input must have a non-empty "
            "[batch,tokens,hidden] shape");
    }
    validate_position_shape(positions, input.shape(1));
    return forward(input, position_offset, use_cache);
}

} // namespace tyloi::metal
