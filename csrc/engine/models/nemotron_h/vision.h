#pragma once

#include "engine/generation/sequence.h"
#include "engine/models/common/vision/block.h"
#include "engine/models/input.h"
#include "engine/models/nemotron_h/vision_config.h"
#include "engine/models/source/model_graph.h"
#include "engine/ops/ops.h"
#include "engine/requests/media.h"
#include "engine/state/media.h"
#include "engine/weights/loader.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::cuda::nemotron_h {

struct Model;
using tyloi::models::nemotron_h::RadioVisionConfig;

// RADIO patch generator + encoder: normalized row-major patches of one image
// in, the tower's patch features out (cls/register prefix removed, exactly like
// `RadioModel.forward`'s `features`).
//
// The tower is a plain pre-LayerNorm ViT: biased q/k/v stored as one fused
// tensor, full self-attention over the patch grid, no positional rotation, no
// QK norm, and LayerScale folded away because released checkpoints carry no
// layer_scale parameter.
class RadioEncoder {
  public:
    static RadioEncoder load(const ::tyloi::weights::Loader& weights, const RadioVisionConfig& config) {
        config.validate();
        RadioEncoder result;
        result.patch_projection = weights.weight("vision.patch_embedding.weight");
        result.position_embedding = weights.native("vision.position_embedding.weight");
        result.cls_register_token = weights.native("vision.cls_register_token.weight");
        if (result.patch_projection.representation<tensor::DenseTensor>() == nullptr) {
            throw std::runtime_error("Nemotron-H RADIO patch projection must stay dense: the tower is exported "
                                     "in BF16");
        }
        if (result.patch_projection.size(0) != config.hidden_size ||
            result.patch_projection.size(1) != config.patch_width()) {
            throw std::runtime_error("Nemotron-H RADIO patch projection is not [hidden, patch_width]");
        }
        const auto side = config.position_side();
        if (result.position_embedding.dim() != 3 || result.position_embedding.size(0) != 1 ||
            result.position_embedding.size(1) != side * side ||
            result.position_embedding.size(2) != config.hidden_size) {
            throw std::runtime_error("Nemotron-H RADIO position embedding does not match max_img_size");
        }
        if (result.cls_register_token.dim() != 2 || result.cls_register_token.size(0) != config.summary_tokens() ||
            result.cls_register_token.size(1) != config.hidden_size) {
            throw std::runtime_error("Nemotron-H RADIO cls/register table disagrees with its config");
        }
        result.layers.reserve(static_cast<std::size_t>(config.depth));
        for (std::int64_t index = 0; index < config.depth; ++index) {
            result.layers.push_back(load_layer(weights, config, index));
        }
        return result;
    }

    // `patches` is [rows * columns, patch_width] row-major normalized pixels.
    tensor::Tensor encode(const tensor::Tensor& patches, int64_t rows, int64_t columns,
                          const RadioVisionConfig& config) const {
        if (rows <= 0 || columns <= 0 || rows > config.position_side() || columns > config.position_side()) {
            throw std::runtime_error("Nemotron-H RADIO image patch grid is invalid");
        }
        const auto count = rows * columns;
        if (patches.dim() != 2 || patches.size(0) != count || patches.size(1) != config.patch_width()) {
            throw std::runtime_error("Nemotron-H RADIO pixel patches disagree with the image grid");
        }
        const auto dtype = position_embedding.scalar_type();
        auto cast_patches = tyloi::ops::cast(patches, dtype);
        if (patch_projection.dim() != 2)
            throw std::invalid_argument("linear weight must be a matrix");
        auto hidden = tyloi::ops::contiguous(
            tyloi::ops::cast(tyloi::ops::matmul(cast_patches, tyloi::ops::transpose(patch_projection, 0, 1)), dtype));
        hidden = tyloi::ops::add(hidden, tyloi::ops::cast(interpolated_positions(rows, columns, config), dtype));
        auto prefix = tyloi::ops::contiguous(
            tyloi::ops::expand(tyloi::ops::unsqueeze(tyloi::ops::cast(cls_register_token, dtype), 0),
                               {1, config.summary_tokens(), config.hidden_size}));
        auto patches_batch = tyloi::ops::unsqueeze(hidden, 0);
        hidden = tyloi::ops::contiguous(tyloi::ops::cat(std::array<tensor::Tensor, 2>{prefix, patches_batch}, 1));
        for (const auto& block : layers)
            hidden = block.forward(hidden);
        return tyloi::ops::contiguous(
            tyloi::ops::slice(hidden, 1, config.summary_tokens(), config.summary_tokens() + count));
    }

  private:
    using Layer = models::vision::PreNormBlock;

    static std::array<weights::BiasWeight, 3> split_fused_qkv(const weights::BiasWeight& fused, int64_t width) {
        if (width <= 0 || fused.weight.size(0) != 3 * width) {
            throw std::runtime_error("fused vision qkv projection is not [3*w, hidden]");
        }
        return {weights::bias_rows(fused, 0, width), weights::bias_rows(fused, width, width),
                weights::bias_rows(fused, 2 * width, width)};
    }

    static Layer load_layer(const ::tyloi::weights::Loader& weights, const RadioVisionConfig& config,
                            std::int64_t index) {
        const std::string prefix = "vision.block." + std::to_string(index);
        const auto fused = weights.biased(prefix + ".attention.qkv.weight", prefix + ".attention.qkv.bias");
        const auto split = split_fused_qkv(fused, config.hidden_size);
        Layer block;
        block.query = split[0];
        block.key = split[1];
        block.value = split[2];
        block.output = weights.biased(prefix + ".attention.output.weight", prefix + ".attention.output.bias");
        block.norm1_weight = weights.native(prefix + ".norm1.weight");
        block.norm1_bias = weights.native(prefix + ".norm1.bias");
        block.norm2_weight = weights.native(prefix + ".norm2.weight");
        block.norm2_bias = weights.native(prefix + ".norm2.bias");
        block.fc1 = weights.biased(prefix + ".mlp.up.weight", prefix + ".mlp.up.bias");
        block.fc2 = weights.biased(prefix + ".mlp.down.weight", prefix + ".mlp.down.bias");
        block.heads = config.num_heads;
        block.head_dim = config.head_dim();
        block.layer_norm_eps = config.layer_norm_eps;
        const bool geometry_ok =
            block.output.weight.size(0) == config.hidden_size && block.output.weight.size(1) == config.hidden_size &&
            block.fc1.weight.size(0) == config.intermediate_size && block.fc1.weight.size(1) == config.hidden_size &&
            block.fc2.weight.size(0) == config.hidden_size && block.fc2.weight.size(1) == config.intermediate_size;
        if (!geometry_ok) {
            throw std::runtime_error("Nemotron-H RADIO block " + std::to_string(index) +
                                     " geometry disagrees with its config");
        }
        return block;
    }

    // Cropped-position embedding: bilinear interpolation of the square table
    // onto this image's patch grid, gathered with the four-tap index/weight
    // table so no host-to-device reshape is needed.
    tensor::Tensor interpolated_positions(int64_t rows, int64_t columns, const RadioVisionConfig& config) const {
        const auto interpolation = tyloi::models::nemotron_h::make_radio_position_interpolation(
            static_cast<std::int32_t>(rows), static_cast<std::int32_t>(columns),
            static_cast<std::int32_t>(config.position_side()));
        const auto table = tyloi::ops::reshape(position_embedding,
                                               {config.position_side() * config.position_side(), config.hidden_size});
        auto index = tyloi::ops::tensor(interpolation.indices, tensor::Device{tensor::DeviceType::cpu, 0});
        index = tyloi::ops::cast(index, tensor::kInt32, table.device());
        index = tyloi::ops::cast(index, tensor::kInt64);
        auto weights = tyloi::ops::tensor(interpolation.weights, tensor::Device{tensor::DeviceType::cpu, 0});
        weights = tyloi::ops::reshape(weights, {interpolation.patch_count, 4, 1});
        weights = tyloi::ops::cast(weights, tensor::kFloat32, table.device());
        return tyloi::ops::contiguous(tyloi::ops::sum(
            tyloi::ops::multiply(
                tyloi::ops::reshape(tyloi::ops::index_select(table, 0, tyloi::ops::reshape(index, {-1})),
                                    {interpolation.patch_count, 4, config.hidden_size}),
                weights),
            1));
    }

    tensor::Tensor patch_projection;
    tensor::Tensor position_embedding;
    tensor::Tensor cls_register_token;
    std::vector<Layer> layers;
};

// Vision-to-language projector: `vision_final_layernorm` -> pixel shuffle
// (downsample 0.5, `ps_version v2`) -> `mlp1` (RMSNorm, up, relu-squared, down).
class RadioProjector {
  public:
    static RadioProjector load(const ::tyloi::weights::Loader& weights, const RadioVisionConfig& config) {
        RadioProjector result;
        result.norm_weight = weights.native("vision.projector.norm.weight");
        result.norm_bias = weights.native("vision.projector.norm.bias");
        result.mlp_norm = weights.native("vision.projector.mlp.norm.weight");
        result.up = weights.biased("vision.projector.mlp.up.weight");
        result.down = weights.biased("vision.projector.mlp.down.weight");
        if (result.norm_weight.numel() != config.hidden_size || result.norm_bias.numel() != config.hidden_size ||
            result.mlp_norm.numel() != config.shuffle_width() || result.up.weight.size(1) != config.shuffle_width() ||
            result.up.weight.size(0) != config.projector_intermediate_size ||
            result.down.weight.size(1) != config.projector_intermediate_size ||
            result.down.weight.size(0) != config.text_hidden_size) {
            throw std::runtime_error("Nemotron-H RADIO projector geometry disagrees with its config");
        }
        return result;
    }

    // `features` is [1, rows * columns, hidden]; the result is
    // [rows * columns / 4, text_hidden_size] in pixel-shuffle token order.
    tensor::Tensor project(const tensor::Tensor& features, int64_t rows, int64_t columns,
                           const RadioVisionConfig& config) const {
        const auto stride = config.downsample_factor;
        if (rows <= 0 || columns <= 0 || rows % stride || columns % stride) {
            throw std::runtime_error("Nemotron-H RADIO patch grid does not divide the pixel shuffle factor");
        }
        const auto patches = rows * columns;
        if (features.dim() != 3 || features.size(0) != 1 || features.size(1) != patches ||
            features.size(2) != config.hidden_size) {
            throw std::runtime_error("Nemotron-H RADIO tower features have an invalid shape");
        }
        const auto dtype = features.scalar_type();
        auto hidden = tyloi::ops::contiguous(
            tyloi::ops::cast(tyloi::ops::layer_norm(features, tyloi::ops::cast(norm_weight, dtype),
                                                    tyloi::ops::cast(norm_bias, dtype), config.layer_norm_eps),
                             dtype));
        // Pixel shuffle with `ps_version v2`: regroup each 2x2 patch block into
        // one token (4 * hidden features) in row-pair / column-pair order.  The
        // v1 variant skips the final permute and transposes the token grid, so
        // the trailing transpose is not redundant.
        hidden = tyloi::ops::reshape(hidden, {1, rows, columns / stride, stride * config.hidden_size});
        hidden = tyloi::ops::contiguous(tyloi::ops::transpose(hidden, 1, 2));
        hidden =
            tyloi::ops::reshape(hidden, {1, columns / stride, rows / stride, stride * stride * config.hidden_size});
        hidden = tyloi::ops::contiguous(tyloi::ops::transpose(hidden, 1, 2));
        hidden = tyloi::ops::reshape(hidden, {1, patches / (stride * stride), config.shuffle_width()});
        auto normalized = tyloi::ops::cast(
            tyloi::ops::reshape(tyloi::ops::rms_norm(tyloi::ops::reshape(tyloi::ops::cast(hidden, tensor::kFloat32),
                                                                         {-1, config.shuffle_width()}),
                                                     tyloi::ops::cast(mlp_norm, tensor::kFloat32),
                                                     config.projector_norm_eps, 0.0),
                                {1, patches / (stride * stride), config.shuffle_width()}),
            dtype);
        auto projected = tyloi::ops::relu_squared(tyloi::ops::linear(normalized, up.weight, up.bias));
        return tyloi::ops::contiguous(tyloi::ops::reshape(tyloi::ops::linear(projected, down.weight, down.bias),
                                                          {patches / (stride * stride), config.text_hidden_size}));
    }

  private:
    tensor::Tensor norm_weight;
    tensor::Tensor norm_bias;
    tensor::Tensor mlp_norm;
    weights::BiasWeight up;
    weights::BiasWeight down;
};

// One image's patch grid from the media payload.  Rows and columns are patch
// counts before the pixel shuffle.
struct RadioImageGrid {
    std::int64_t rows = 0;
    std::int64_t columns = 0;
    std::int64_t tokens = 0;
};

// RADIO prompt component: encodes every image of a media payload and rewrites
// the `<image>` placeholder rows of the prompt embeddings.  Nemotron-H has no
// multimodal position policy (the text backbone is NoPE), so the returned
// positions are plain token offsets and only address the text cache.
class Vision {
  public:
    static Vision load(const weights::Loader& weights, const ModelGraphComponent& component,
                       const RadioVisionConfig& config);
    StepSequence<models::Prepared> prepare(const Model& language, cache::Media& images,
                                           const std::vector<int64_t>& tokens,
                                           const engine::MultimodalInput& media) const;

  private:
    Vision(const weights::Loader& weights, const RadioVisionConfig& config)
        : encoder_(RadioEncoder::load(weights, config)), projector_(RadioProjector::load(weights, config)),
          config_(config) {}

    std::vector<RadioImageGrid> validated_grids(const engine::MultimodalInput& media) const;
    std::vector<int64_t> placeholder_indices(const std::vector<int64_t>& tokens,
                                             const std::vector<RadioImageGrid>& grids) const;
    StepSequence<tensor::Tensor> encode(const engine::MultimodalInput& media, const std::vector<RadioImageGrid>& grids,
                                        tensor::Device device) const;

    RadioEncoder encoder_;
    RadioProjector projector_;
    RadioVisionConfig config_;
};

} // namespace tyloi::cuda::nemotron_h
