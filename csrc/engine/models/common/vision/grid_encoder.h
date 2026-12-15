#pragma once
#include "engine/models/input.h"
#include "engine/generation/sequence.h"

#include "engine/weights/fields.h"
#include "engine/ops/ops.h"
#include "engine/models/common/vision/grid_vision.h"
#include "engine/requests/media.h"
#include "engine/state/media.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi { class ModelSource; struct ModelGraphComponent; }
namespace tyloi::models { class CausalModel; }
namespace tyloi::weights { struct Loader; }

namespace tyloi::models::grid {

struct Norm {
    ::tyloi::Tensor weight, bias;
    double epsilon = 1e-6;

    template <class Visitor>
    void visit_tensors(Visitor visit) const {
        if (weight && weight.defined()) ::tyloi::weights::fields::tensors(weight, visit);
        if (bias && bias.defined()) ::tyloi::weights::fields::tensors(bias, visit);
    }
    void to_device(::tyloi::Device device) {
        if (weight && weight.defined()) ::tyloi::weights::fields::to_device(weight, device);
        if (bias && bias.defined()) ::tyloi::weights::fields::to_device(bias, device);
    }
    ::tyloi::Tensor operator()(const ::tyloi::Tensor& input) const {
        if (input.dim() == 0 || !weight || !weight.defined() || input.size(-1) != weight.size(0))
            throw std::runtime_error("grid-ViT LayerNorm input width mismatch");
        if (!bias || !bias.defined())
            throw std::runtime_error("grid-ViT LayerNorm bias is undefined");
        return tyloi::ops::layer_norm(input, weight, bias, epsilon);
    }
};

class Encoder {
  public:
    static Encoder load(const ::tyloi::weights::Loader& weights, ::tyloi::weights::Cache& cache,
                                      const GridVisionConfig &config);

    tyloi::StepSequence<::tyloi::Tensor> encode(
                                   ::tyloi::Tensor pixels, std::vector<GridShape> grids) const;

    const GridVisionConfig &config() const noexcept { return config_; }
    bool host_weights() const noexcept {
        return patch_weight_.device().is_cpu();
    }

  private:
    struct Attention {
        weights::BiasWeight qkv;
        weights::BiasWeight output;
        std::int64_t hidden = 0;
        std::int64_t heads = 0;
        std::int64_t head_dim = 0;
        double theta = 10'000.0;

        ::tyloi::Tensor operator()(const tyloi::Tensor& input,
            const std::vector<std::int32_t>& positions,
            const std::vector<std::int32_t>& segment_lengths) const {
            const std::int64_t tokens = input.size(0);
            auto projected = tyloi::ops::reshape(tyloi::ops::affine(input, qkv.weight, qkv.bias), {tokens, 3, heads, head_dim});
            auto query = tyloi::ops::axial_rope(tyloi::ops::select(projected, 1, 0), positions, theta);
            auto key = tyloi::ops::axial_rope(tyloi::ops::select(projected, 1, 1), positions, theta);
            auto value = tyloi::ops::select(projected, 1, 2);
            auto attended = tyloi::ops::segmented_attention(query, key, value, segment_lengths);
            return tyloi::ops::affine(tyloi::ops::reshape(attended, {tokens, hidden}), output.weight, output.bias);
        }
    };

    struct Layer {
        Norm norm1;
        Attention attention;
        Norm norm2;
        weights::BiasWeight mlp_up, mlp_down;

        template <class Visitor>
        void visit_tensors(Visitor visit) const {
            ::tyloi::weights::fields::tensors(norm1, visit);
            ::tyloi::weights::fields::tensors(norm2, visit);
            ::tyloi::weights::fields::tensors(attention.qkv, visit);
            ::tyloi::weights::fields::tensors(attention.output, visit);
            ::tyloi::weights::fields::tensors(mlp_up, visit);
            ::tyloi::weights::fields::tensors(mlp_down, visit);
        }

        void to_device(::tyloi::Device device) {
            norm1.to_device(device);
            norm2.to_device(device);
            ::tyloi::weights::fields::to_device(attention.qkv, device);
            ::tyloi::weights::fields::to_device(attention.output, device);
            ::tyloi::weights::fields::to_device(mlp_up, device);
            ::tyloi::weights::fields::to_device(mlp_down, device);
        }

        ::tyloi::Tensor operator()(::tyloi::Tensor input,
                          const std::vector<std::int32_t>& positions,
                          const std::vector<std::int32_t>& segment_lengths) const {
            auto branch = attention(norm1(input), positions, segment_lengths);
            input = tyloi::ops::add(input, tyloi::ops::cast(branch, input.scalar_type()));
            branch = tyloi::ops::affine(tyloi::ops::gelu(
                tyloi::ops::affine(norm2(input), mlp_up.weight, mlp_up.bias), true),
                mlp_down.weight, mlp_down.bias);
            return tyloi::ops::add(input, tyloi::ops::cast(branch, input.scalar_type()));
        }
    };

    Encoder(::tyloi::weights::Cache& weights, GridVisionConfig config,
                          ::tyloi::Tensor patch_weight, ::tyloi::Tensor patch_bias,
                          ::tyloi::Tensor position_weight, std::vector<Layer> blocks);

    ::tyloi::weights::Cache& weights_;
    GridVisionConfig config_;
    ::tyloi::Tensor patch_weight_, patch_bias_, position_weight_;
    std::vector<Layer> blocks_;
};

class Vision {
  public:
    static Vision
    load(const ::tyloi::weights::Loader& weights, ::tyloi::weights::Cache& cache,
         const GridVisionConfig &vision, int64_t image_token_id, int64_t video_token_id,
         std::string input_contract, std::string position_policy, bool resident = false);

    bool supports_qwen_video(::tyloi::Device device) const noexcept {
        const auto& c = encoder_.config();
        return device.is_cuda() && c.in_channels == 3 && c.patch_size == 16 &&
               c.temporal_patch_size == 2 && c.spatial_merge_size == 2;
    }

    static Vision load_qwen4(const weights::Loader& weights, const ModelSource& source,
        const ModelGraphComponent& component, int64_t hidden, int64_t vocab, bool resident);

    StepSequence<Prepared> prepare(const CausalModel& language, cache::Media& images, Device target,
        const std::vector<int64_t>& token_ids, const MfqMultimodalInput& media) const;

    const std::string &input_contract() const noexcept { return input_contract_; }
    const std::string &position_policy() const noexcept { return position_policy_; }

  private:
    StepSequence<Tensor> encode(const MfqMultimodalInput& media, GridShape grid, Device target) const;
    Tensor project(const Tensor& patches, Device target) const;
    Vision(::tyloi::weights::Cache& weights, Encoder encoder, Norm merger_norm,
                                  tyloi::weights::BiasWeight merger_up, tyloi::weights::BiasWeight merger_down,
                                  int64_t image_token_id, int64_t video_token_id,
                                  std::string input_contract, std::string position_policy);

    ::tyloi::weights::Cache& weights_;
    Encoder encoder_;
    Norm merger_norm_;
    weights::BiasWeight merger_up_;
    weights::BiasWeight merger_down_;
    int64_t image_token_id_ = -1;
    int64_t video_token_id_ = -1;
    std::string input_contract_;
    std::string position_policy_;
};

} // namespace tyloi::models::grid
