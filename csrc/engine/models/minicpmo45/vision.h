#pragma once

#include "engine/backends/cuda/ops/projection/bias.h"
#include "engine/backends/cuda/ops/norm/layer.h"
#include <cstring>
#include "engine/weights/loader.h"
#include "engine/models/common/vision/block.h"
#include "engine/models/minicpmo45/media.h"
#include "engine/ops/ops.h"

#include "engine/generation/sequence.h"
#include "backend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

inline constexpr const char* MINICPMO45_RESAMPLER_POS_EMBED_ASSET =
    "__mfq_asset__/minicpmo45-resampler-pos-embed-v1.bf16";

inline tyloi::tensor::DenseTensor
minicpmo45_embedding(const tyloi::tensor::Tensor& embedding, tyloi::tensor::DenseTensor ids,
                     tyloi::tensor::ScalarType output_dtype = tyloi::tensor::kBFloat16) {
    ids = ids.contiguous().to(tyloi::tensor::kCUDA, tyloi::tensor::kInt64);
    auto output = quant_embedding_lookup(embedding, ids);
    return output.to(output_dtype).contiguous();
}

inline tyloi::tensor::DenseTensor minicpmo45_layer_norm(tyloi::tensor::DenseTensor input,
                                                        const tyloi::tensor::Tensor& weight,
                                                        const tyloi::tensor::Tensor& bias, double eps) {
    return tyloi::cuda::vision_layer_norm(std::move(input), weight.dense(), bias.dense(), eps);
}

struct MiniCPMO45VisionEncoder {
    using Layer = tyloi::models::vision::PreNormBlock;

    static Layer load_layer(const tyloi::weights::Loader& weights, int index, int64_t heads, int64_t head_dim) {
        const std::string prefix = "vision.block." + std::to_string(index);
        Layer result;
        result.query = weights.biased(prefix + ".attention.query.weight", prefix + ".attention.query.bias");
        result.key = weights.biased(prefix + ".attention.key.weight", prefix + ".attention.key.bias");
        result.value = weights.biased(prefix + ".attention.value.weight", prefix + ".attention.value.bias");
        result.output = weights.biased(prefix + ".attention.output.weight", prefix + ".attention.output.bias");
        result.norm1_weight = weights.native(prefix + ".norm1.weight");
        result.norm1_bias = weights.native(prefix + ".norm1.bias");
        result.norm2_weight = weights.native(prefix + ".norm2.weight");
        result.norm2_bias = weights.native(prefix + ".norm2.bias");
        result.fc1 = weights.biased(prefix + ".mlp.up.weight", prefix + ".mlp.up.bias");
        result.fc2 = weights.biased(prefix + ".mlp.down.weight", prefix + ".mlp.down.bias");
        result.heads = heads;
        result.head_dim = head_dim;
        result.approximate_gelu = true;
        return result;
    }

    tyloi::tensor::Tensor patch_weight, patch_bias, position_embedding;
    // SigLIP blocks: 16 heads of 1152/16 = 72 features each.
    std::vector<Layer> layers;
    tyloi::tensor::Tensor post_norm_weight, post_norm_bias;
    int64_t patch_size = 14;
    int64_t position_side = 70;

    static MiniCPMO45VisionEncoder load(const tyloi::weights::Loader& weights) {
        MiniCPMO45VisionEncoder result;
        result.patch_weight = weights.native("vision.patch_embedding.weight");
        result.patch_bias = weights.native("vision.patch_embedding.bias");
        result.position_embedding = weights.native("vision.position_embedding.weight");
        result.post_norm_weight = weights.native("vision.output_norm.weight");
        result.post_norm_bias = weights.native("vision.output_norm.bias");
        result.layers.reserve(27);
        for (int index = 0; index < 27; ++index) {
            result.layers.push_back(load_layer(weights, index, 16, 72));
        }
        if (result.patch_weight.dim() != 4 || result.patch_weight.size(0) != 1152 || result.patch_weight.size(1) != 3 ||
            result.patch_weight.size(2) != 14 || result.patch_weight.size(3) != 14 ||
            result.position_embedding.dim() != 2 || result.position_embedding.size(0) != 4900 ||
            result.position_embedding.size(1) != 1152) {
            throw std::runtime_error("MiniCPM-o SigLIP tensor shapes disagree with version 4.5");
        }
        return result;
    }

    tyloi::StepSequence<tyloi::tensor::Tensor> forward_steps(tyloi::tensor::Tensor pixels_value,
                                                             tyloi::tensor::Tensor patch_mask_value,
                                                             tyloi::tensor::Tensor target_sizes_value) const {
        if (!pixels_value.defined() || !patch_mask_value.defined() || !target_sizes_value.defined())
            throw std::runtime_error("MiniCPM-o vision input geometry is invalid");
        auto pixels = pixels_value.dense();
        auto patch_mask = patch_mask_value.dense();
        auto target_sizes = target_sizes_value.dense();
        if (patch_mask.dim() == 3) {
            patch_mask = patch_mask.flatten(1);
        }
        if (pixels.dim() != 4 || pixels.size(1) != 3 || patch_mask.dim() != 2 || target_sizes.dim() != 2 ||
            target_sizes.size(1) != 2 || pixels.size(0) != patch_mask.size(0) ||
            pixels.size(0) != target_sizes.size(0) || target_sizes.device().is_cuda()) {
            throw std::runtime_error("MiniCPM-o vision input geometry is invalid");
        }
        using DenseTensor = tyloi::tensor::DenseTensor;
        tyloi::tensor::Tensor attention_mask;
        tyloi::tensor::DenseTensor hidden;
        {
            const auto& patch_weight_value = patch_weight.dense();
            const auto& patch_bias_value = patch_bias.dense();
            hidden = ::tyloi::cuda::conv2d(pixels.to(patch_weight_value.scalar_type()), patch_weight_value,
                                           patch_bias_value, std::vector<int64_t>{patch_size, patch_size},
                                           std::vector<int64_t>{0, 0}, std::vector<int64_t>{1, 1}, 1)
                         .flatten(2)
                         .transpose(1, 2)
                         .contiguous();

            if (hidden.size(1) != patch_mask.size(1)) {
                throw std::runtime_error("MiniCPM-o patch mask length does not match patch convolution");
            }
            auto sizes = target_sizes.to(tyloi::tensor::kCPU, tyloi::tensor::kInt64).contiguous();
            auto mask_cpu = patch_mask.to(tyloi::tensor::kCPU, tyloi::tensor::kBool).contiguous();
            const auto* size_data = sizes.data_ptr<int64_t>();
            const auto* mask_data = mask_cpu.data_ptr<bool>();
            auto layout = tyloi::models::minicpmo45::patch_positions(hidden.size(0), hidden.size(1), position_side,
                                                                     size_data, mask_data);
            auto& position_ids = layout.ids;
            const bool all_patches_active = layout.all_active;
            auto ids =
                ::tyloi::cuda::from_blob(position_ids.data(), std::vector<int64_t>{hidden.size(0), hidden.size(1)},
                                         tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kInt64))
                    .clone()
                    .to(tyloi::tensor::kCUDA);
            const auto& position_value = position_embedding.dense();
            hidden = hidden + position_value.index_select(0, ids.reshape({-1})).reshape(hidden.sizes());

            if (!all_patches_active) {
                auto invalid =
                    patch_mask.to(tyloi::tensor::kCUDA, tyloi::tensor::kBool).logical_not().unsqueeze(1).unsqueeze(2);
                attention_mask = ::tyloi::cuda::zeros({hidden.size(0), 1, hidden.size(1), hidden.size(1)},
                                                      hidden.options().dtype(tyloi::tensor::kFloat32))
                                     .masked_fill(invalid, -std::numeric_limits<float>::infinity());
            }
        }
        co_yield tyloi::StepState::advanced;
        tyloi::tensor::Tensor states(std::move(hidden));
        for (const auto& layer : layers) {
            states = layer.forward(states, attention_mask);
            co_yield tyloi::StepState::advanced;
        }
        co_yield tyloi::tensor::Tensor(minicpmo45_layer_norm(states.dense(), post_norm_weight, post_norm_bias, 1e-6));
    }

    tyloi::tensor::Tensor forward(tyloi::tensor::Tensor pixels, tyloi::tensor::Tensor mask,
                                  tyloi::tensor::Tensor sizes) const {
        return tyloi::finish_steps(forward_steps(std::move(pixels), std::move(mask), std::move(sizes)));
    }
};

struct MiniCPMO45Resampler {
    tyloi::tensor::Tensor query, position_embedding;
    tyloi::weights::BiasWeight kv_projection;
    tyloi::tensor::Tensor q_norm_weight, q_norm_bias, kv_norm_weight, kv_norm_bias;
    tyloi::tensor::Tensor post_norm_weight, post_norm_bias;
    tyloi::tensor::Tensor in_projection_weight, in_projection_bias;
    tyloi::tensor::Tensor out_projection_weight, out_projection_bias, final_projection;
    int64_t heads = 32;
    int64_t head_dim = 128;

    static MiniCPMO45Resampler load(const tyloi::weights::Loader& weights) {
        MiniCPMO45Resampler result;
        if (!weights.source.has_asset(MINICPMO45_RESAMPLER_POS_EMBED_ASSET)) {
            throw std::runtime_error("MiniCPM-o MFQ is missing the exact Resampler position asset; "
                                     "repack it with the current runtime assets tool");
        }
        auto position_blob = tyloi::weights::read_asset(weights.source, MINICPMO45_RESAMPLER_POS_EMBED_ASSET);
        constexpr size_t position_header_bytes = 20;
        constexpr size_t position_value_bytes = static_cast<size_t>(70) * 70 * 4096 * sizeof(uint16_t);
        if (position_blob.size() != position_header_bytes + position_value_bytes ||
            std::memcmp(position_blob.data(), "MFQRSPB1", 8) != 0) {
            throw std::runtime_error("MiniCPM-o Resampler position asset has an invalid format");
        }
        size_t position_offset = 8;
        const auto read_u32_from = [](const auto& bytes, std::size_t& offset) {
            if (offset > bytes.size() || bytes.size() - offset < sizeof(uint32_t))
                throw std::invalid_argument("truncated vision position metadata");
            uint32_t value;
            std::memcpy(&value, bytes.data() + offset, sizeof(value));
            offset += sizeof(value);
            return value;
        };
        const uint32_t position_height = read_u32_from(position_blob, position_offset);
        const uint32_t position_width = read_u32_from(position_blob, position_offset);
        const uint32_t position_dim = read_u32_from(position_blob, position_offset);
        if (position_height != 70 || position_width != 70 || position_dim != 4096 ||
            position_offset != position_header_bytes) {
            throw std::runtime_error("MiniCPM-o Resampler position asset shape is not 70x70x4096");
        }
        {
            MfqCudaGuard guard(weights.placement.target.index);
            auto position =
                ::tyloi::cuda::from_blob(position_blob.data() + position_offset, std::vector<int64_t>{70, 70, 4096},
                                         tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kBFloat16))
                    .clone()
                    .to(tyloi::tensor::kCUDA)
                    .contiguous();
            result.position_embedding = std::make_shared<tyloi::tensor::DenseTensor>(std::move(position));
        }
        result.query = weights.native("vision.resampler.query");
        result.kv_projection = weights.biased("vision.resampler.key_value.weight");
        result.q_norm_weight = weights.native("vision.resampler.query_norm.weight");
        result.q_norm_bias = weights.native("vision.resampler.query_norm.bias");
        result.kv_norm_weight = weights.native("vision.resampler.key_value_norm.weight");
        result.kv_norm_bias = weights.native("vision.resampler.key_value_norm.bias");
        result.post_norm_weight = weights.native("vision.resampler.output_norm.weight");
        result.post_norm_bias = weights.native("vision.resampler.output_norm.bias");
        result.in_projection_weight = weights.native("vision.resampler.attention.qkv.weight");
        result.in_projection_bias = weights.native("vision.resampler.attention.qkv.bias");
        result.out_projection_weight = weights.native("vision.resampler.attention.output.weight");
        result.out_projection_bias = weights.native("vision.resampler.attention.output.bias");
        result.final_projection = weights.native("vision.resampler.output.weight");
        if (result.query.dim() != 2 || result.query.size(0) != 64 || result.query.size(1) != 4096 ||
            result.in_projection_weight.dim() != 2 || result.in_projection_weight.size(0) != 12288 ||
            result.in_projection_weight.size(1) != 4096) {
            throw std::runtime_error("MiniCPM-o Resampler tensor shapes disagree with version 4.5");
        }
        return result;
    }

    tyloi::tensor::Tensor forward(tyloi::tensor::Tensor input_value, tyloi::tensor::Tensor target_sizes_value) const {
        if (!input_value.defined() || !target_sizes_value.defined())
            throw std::runtime_error("MiniCPM-o Resampler input geometry is invalid");
        const auto& input = input_value.dense();
        const auto& target_sizes = target_sizes_value.dense();
        if (input.dim() != 3 || input.size(2) != 1152 || target_sizes.dim() != 2 || target_sizes.size(1) != 2 ||
            target_sizes.size(0) != input.size(0) || target_sizes.device().is_cuda() ||
            input.scalar_type() != tyloi::tensor::kBFloat16) {
            throw std::runtime_error("MiniCPM-o Resampler input geometry is invalid");
        }
        const int64_t batch = input.size(0);
        const int64_t length = input.size(1);
        auto sizes = target_sizes.to(tyloi::tensor::kCPU, tyloi::tensor::kInt64).contiguous();
        const auto* size_data = sizes.data_ptr<int64_t>();
        std::vector<tyloi::tensor::DenseTensor> positions;
        positions.reserve(static_cast<size_t>(batch));
        std::vector<uint8_t> key_padding(static_cast<size_t>(batch * length), uint8_t{1});
        for (int64_t index = 0; index < batch; ++index) {
            const int64_t height = size_data[2 * index];
            const int64_t width = size_data[2 * index + 1];
            const int64_t patches = height * width;
            if (height <= 0 || width <= 0 || height > position_embedding.size(0) ||
                width > position_embedding.size(1) || patches > length) {
                throw std::runtime_error("MiniCPM-o Resampler target size is invalid");
            }
            const auto& position_value = position_embedding.dense();
            auto position =
                position_value.narrow(0, 0, height).narrow(1, 0, width).contiguous().reshape({patches, 4096});
            if (patches < length) {
                position = ::tyloi::cuda::cat(
                    {position, ::tyloi::cuda::zeros({length - patches, 4096}, position.options())}, 0);
            }
            positions.push_back(position);
            for (int64_t patch = 0; patch < patches; ++patch) {
                key_padding[static_cast<size_t>(index * length + patch)] = 0;
            }
        }
        auto position = ::tyloi::cuda::stack(positions, 0);
        auto key_padding_mask = ::tyloi::cuda::from_blob(key_padding.data(), std::vector<int64_t>{batch, length},
                                                         tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kUInt8))
                                    .clone()
                                    .to(tyloi::tensor::kCUDA, tyloi::tensor::kBool);
        const auto dtype = input.scalar_type();
        auto project = [&](tyloi::tensor::DenseTensor value, int64_t offset) {
            const auto& projection_weight = in_projection_weight.dense();
            const auto& projection_bias = in_projection_bias.dense();
            auto weight = projection_weight.narrow(0, offset, 4096);
            auto bias = projection_bias.narrow(0, offset, 4096);
            return mfq_linear(value.to(weight.scalar_type()), weight, bias).to(dtype).contiguous();
        };
        auto kv = tyloi::ops::linear(input, kv_projection.weight, kv_projection.bias).dense();
        kv = minicpmo45_layer_norm(kv, kv_norm_weight, kv_norm_bias, 1e-6);
        auto normalized = minicpmo45_layer_norm(query.dense(), q_norm_weight, q_norm_bias, 1e-6);
        auto repeated_query =
            normalized.unsqueeze(0).expand({batch, normalized.size(0), normalized.size(1)}).contiguous();
        auto q = project(repeated_query, 0).reshape({batch, 64, heads, head_dim}).transpose(1, 2).contiguous();
        auto k = project(kv + position, 4096).reshape({batch, length, heads, head_dim}).transpose(1, 2).contiguous();
        auto v = project(kv, 8192).reshape({batch, length, heads, head_dim}).transpose(1, 2).contiguous();
        auto mask =
            ::tyloi::cuda::zeros({batch, 1, 1, length},
                                 tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(dtype))
                .masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), -std::numeric_limits<float>::infinity())
                .expand({batch, heads, 1, length})
                .reshape({batch * heads, 1, length});
        auto q_flat = q.reshape({batch * heads, 64, head_dim});
        auto k_flat = k.reshape({batch * heads, length, head_dim});
        auto v_flat = v.reshape({batch * heads, length, head_dim});
        auto attention_weights = ::tyloi::cuda::baddbmm(mask, q_flat * std::sqrt(1.0 / static_cast<double>(head_dim)),
                                                        k_flat.transpose(1, 2));
        attention_weights = ::tyloi::cuda::softmax(attention_weights, -1);
        auto attended = ::tyloi::cuda::bmm(attention_weights, v_flat)
                            .reshape({batch, heads, 64, head_dim})
                            .transpose(1, 2)
                            .reshape({batch, 64, 4096});
        const auto& output_weight = out_projection_weight.dense();
        const auto& output_bias = out_projection_bias.dense();
        attended =
            mfq_linear(attended.to(output_weight.scalar_type()), output_weight, output_bias).to(dtype).contiguous();
        attended = minicpmo45_layer_norm(attended, post_norm_weight, post_norm_bias, 1e-6);
        const auto& weight = final_projection.dense();
        return ::tyloi::cuda::matmul(attended.to(weight.scalar_type()), weight).to(dtype).contiguous();
    }
};
