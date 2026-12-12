#include "engine/weights/cache/metal_mfe.h"
#include "engine/backends/metal/ops/mfq/mlx_moe.h"
#include "mlx_deepseek_v41_moe.h"

#include "engine/backends/metal/native/profile.h"
#include "mlx_kernel_prepare.h"
#include "mlx_moe_ops.h"
#include "mlx_gguf_prefill.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::metal {
namespace {

using mlx::core::Shape;
using mlx::core::array;

int checked_int(std::int64_t value, const char* name) {
    if (value <= 0 || value > std::numeric_limits<int>::max()) {
        throw std::runtime_error(
            std::string("DeepSeek-V4.1 ") + name + " is out of range");
    }
    return static_cast<int>(value);
}

MlxMfeWeight moe_weight(
    const MfqContainer& model,
    const std::string& name) {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

array limited_swiglu(
    const array& gate,
    const array& up,
    float limit) {
    if (limit > 0.0f) return moe_limited_swiglu_pair(gate, up, limit);
    auto result = moe_swiglu_pair(gate, up);
    return gate.dtype() == mlx::core::bfloat16
        ? mlx::core::astype(result, mlx::core::bfloat16) : result;
}

} // namespace

MlxDeepseekV41Moe MlxDeepseekV41Moe::load(
    const MfqContainer& model,
    const DeepseekV41Config& config,
    const std::string& prefix,
    bool predictor,
    std::shared_ptr<MlxMoeSsdExpertCache> ssd_expert_cache,
    std::shared_ptr<MlxMfeOffloadCache> mfe_offload_cache,
    std::size_t expert_cache_layer,
    std::shared_ptr<MlxTqExpertCache> tq_expert_cache,
    std::shared_ptr<MlxGgufExpertCache> gguf_expert_cache) {
    const int experts = checked_int(
        predictor ? config.dspark_n_experts : config.n_experts,
        "expert count");
    const int top_k = checked_int(
        predictor ? config.dspark_top_k : config.top_k,
        "route count");
    const auto expert_prefix = prefix + ".experts.";
    const bool has_gate = model.contains(
        expert_prefix + "gate.weight");
    const bool has_up = model.contains(
        expert_prefix + "up.weight");
    if (has_gate != has_up) {
        throw std::runtime_error(
            "DeepSeek-V4.1 split Gate/Up residency is incomplete");
    }
    const bool split_gate_up = has_gate;
    const auto gate_up_name = split_gate_up
        ? expert_prefix + "gate.weight"
        : expert_prefix + "gate_up.weight";
    const auto up_name = split_gate_up
        ? std::optional<std::string>(expert_prefix + "up.weight")
        : std::nullopt;
    const auto down_name = expert_prefix + "down.weight";
    if (tyloi::mfq_compat_enabled && mfe_offload_cache &&
        (!mfe_offload_cache->can_offload(gate_up_name)
         || (up_name && !mfe_offload_cache->can_offload(*up_name))
         || !mfe_offload_cache->can_offload(down_name))) {
        throw std::runtime_error(
            "DeepSeek-V4.1 expert projection cannot be offloaded; "
            "refusing to bypass the configured cache budget: " + prefix);
    }
    std::optional<MlxMfeWeight> gate_up;
    std::optional<MlxRoutedLinear> gate;
    std::optional<MlxRoutedLinear> up;
    std::optional<MlxRoutedLinear> down;
    std::optional<TqWeights> tq;
    std::optional<GgufWeights> gguf;
    if (is_gguf_dtype(model.record(gate_up_name).dtype)) {
        if (!up_name || !is_gguf_dtype(model.record(*up_name).dtype) ||
            !is_gguf_dtype(model.record(down_name).dtype) || ssd_expert_cache || mfe_offload_cache || tq_expert_cache)
            throw std::invalid_argument("GGUF MoE requires native split Gate, Up and Down tensors");
        if (gguf_expert_cache) {
            gguf_expert_cache->validate_layer(expert_cache_layer, experts,
                checked_int(config.hidden, "hidden size"), checked_int(config.moe_inter, "expert intermediate size"));
        } else {
            gguf.emplace(GgufWeights{MlxGgufWeight::load(model, gate_up_name),
                MlxGgufWeight::load(model, *up_name), MlxGgufWeight::load(model, down_name)});
        }
    } else if (gguf_expert_cache) {
        throw std::invalid_argument("GGUF cache cannot load non-GGUF experts");
    } else if (model.record(gate_up_name).dtype == "TQ") {
        if (!up_name || model.record(*up_name).dtype != "TQ" || model.record(down_name).dtype != "TQ")
            throw std::runtime_error("TQ MoE requires separate Gate, Up and Down tensors");
        if (ssd_expert_cache || mfe_offload_cache)
            throw std::runtime_error("TQ requires resident expert tensors");
        if (tq_expert_cache) {
            tq_expert_cache->validate_layer(expert_cache_layer, experts,
                checked_int(config.hidden, "hidden size"), checked_int(config.moe_inter, "expert intermediate size"));
        } else {
            tq.emplace(TqWeights{MlxTqWeight::load(model, gate_up_name),
                MlxTqWeight::load(model, *up_name), MlxTqWeight::load(model, down_name)});
        }
    } else if (tyloi::mfq_compat_enabled && !ssd_expert_cache && !mfe_offload_cache) {
        if (tq_expert_cache) throw std::invalid_argument("TQ cache cannot load non-TQ experts");
        if (split_gate_up) {
            gate.emplace(moe_weight(model, gate_up_name));
            up.emplace(moe_weight(model, *up_name));
        } else {
            gate_up.emplace(moe_weight(model, gate_up_name));
        }
        down.emplace(moe_weight(model, down_name));
    }
    return MlxDeepseekV41Moe(
        checked_int(config.hidden, "hidden size"),
        checked_int(config.moe_inter, "expert intermediate size"),
        experts,
        top_k,
        config.norm_topk_prob,
        static_cast<float>(config.routed_scaling),
        static_cast<float>(config.swiglu_limit),
        MlxLinear::load(model, prefix + ".router.weight"),
        load_dense_array(
            model.record(prefix + ".router.bias").dtype,
            model.map_record(prefix + ".router.bias").view()),
        model.contains(prefix + ".router.vision_bias")
            ? std::optional<array>(load_dense_array(
                  model.record(prefix + ".router.vision_bias").dtype,
                  model.map_record(prefix + ".router.vision_bias").view()))
            : std::nullopt,
        MlxLinear::load(model, prefix + ".shared_expert.gate.weight"),
        MlxLinear::load(model, prefix + ".shared_expert.up.weight"),
        MlxLinear::load(model, prefix + ".shared_expert.down.weight"),
        std::move(gate_up),
        std::move(gate),
        std::move(up),
        std::move(down),
        std::move(ssd_expert_cache),
        std::move(mfe_offload_cache),
        gate_up_name,
        std::move(up_name),
        down_name,
        expert_cache_layer, std::move(tq), std::move(tq_expert_cache), std::move(gguf), std::move(gguf_expert_cache));
}

MlxDeepseekV41Moe::MlxDeepseekV41Moe(
    int hidden,
    int intermediate,
    int experts,
    int top_k,
    bool normalize,
    float scale,
    float swiglu_limit,
    MlxLinear router,
    array router_bias,
    std::optional<array> vision_bias,
    MlxLinear shared_gate,
    MlxLinear shared_up,
    MlxLinear shared_down,
    std::optional<MlxMfeWeight> routed_gate_up,
    std::optional<MlxRoutedLinear> routed_gate,
    std::optional<MlxRoutedLinear> routed_up,
    std::optional<MlxRoutedLinear> routed_down,
    std::shared_ptr<MlxMoeSsdExpertCache> ssd_expert_cache,
    std::shared_ptr<MlxMfeOffloadCache> mfe_offload_cache,
    std::string streamed_gate_up_name,
    std::optional<std::string> streamed_up_name,
    std::string streamed_down_name,
    std::size_t expert_cache_layer,
    std::optional<TqWeights> tq,
    std::shared_ptr<MlxTqExpertCache> tq_expert_cache,
    std::optional<GgufWeights> gguf,
    std::shared_ptr<MlxGgufExpertCache> gguf_expert_cache)
    : hidden_(hidden),
      intermediate_(intermediate),
      experts_(experts),
      top_k_(top_k),
      normalize_(normalize),
      scale_(scale),
      swiglu_limit_(swiglu_limit),
      router_(std::move(router)),
      router_bias_(mlx::core::reshape(
          mlx::core::astype(router_bias, mlx::core::float32), Shape{experts})),
      vision_bias_(std::move(vision_bias)),
      shared_gate_(std::move(shared_gate)),
      shared_up_(std::move(shared_up)),
      shared_down_(std::move(shared_down)),
      routed_gate_up_(std::move(routed_gate_up)),
      routed_gate_(std::move(routed_gate)),
      routed_up_(std::move(routed_up)),
      routed_down_(std::move(routed_down)),
      tq_(std::move(tq)),
      tq_expert_cache_(std::move(tq_expert_cache)),
      gguf_(std::move(gguf)),
      gguf_expert_cache_(std::move(gguf_expert_cache)),
      ssd_expert_cache_(std::move(ssd_expert_cache)),
      mfe_offload_cache_(std::move(mfe_offload_cache)),
      streamed_gate_up_name_(std::move(streamed_gate_up_name)),
      streamed_up_name_(std::move(streamed_up_name)),
      streamed_down_name_(std::move(streamed_down_name)),
      expert_cache_layer_(expert_cache_layer) {
    const bool cached = static_cast<bool>(ssd_expert_cache_)
        || static_cast<bool>(mfe_offload_cache_) || static_cast<bool>(tq_expert_cache_) || static_cast<bool>(gguf_expert_cache_);
    const bool split_resident = routed_gate_.has_value()
        && routed_up_.has_value();
    const bool combined_resident = routed_gate_up_.has_value();
    const bool routed_geometry = !tyloi::mfq_compat_enabled || (combined_resident
        ? routed_gate_up_->experts() == experts_
            && routed_gate_up_->neuron_len() == hidden_
            && ((routed_gate_up_->projections() == 2
                 && routed_gate_up_->out_per_expert() == intermediate_)
                || (routed_gate_up_->projections() == 1
                    && routed_gate_up_->out_per_expert()
                        == 2 * intermediate_))
        : split_resident
            ? routed_gate_->weight().experts() == experts_
                && routed_gate_->weight().neuron_len() == hidden_
                && routed_gate_->weight().out_per_expert() == intermediate_
                && routed_up_->weight().experts() == experts_
                && routed_up_->weight().neuron_len() == hidden_
                && routed_up_->weight().out_per_expert() == intermediate_
            : true);
    if (top_k_ > experts_ || router_.input_size() != hidden_ ||
        router_.output_size() != experts_ ||
        shared_gate_.input_size() != hidden_ ||
        shared_gate_.output_size() != intermediate_ ||
        shared_up_.input_size() != hidden_ ||
        shared_up_.output_size() != intermediate_ ||
        shared_down_.input_size() != intermediate_ ||
        shared_down_.output_size() != hidden_ ||
        routed_gate_.has_value() != routed_up_.has_value() ||
        (combined_resident && split_resident) ||
        routed_down_.has_value() !=
            (combined_resident || split_resident) ||
        (combined_resident || split_resident || tq_.has_value() || gguf_.has_value()) == cached ||
        (int(bool(ssd_expert_cache_)) + int(bool(mfe_offload_cache_)) + int(bool(tq_expert_cache_)) + int(bool(gguf_expert_cache_)) > 1) ||
        !routed_geometry ||
        (tyloi::mfq_compat_enabled && routed_down_ && (
        routed_down_->weight().experts() != experts_ ||
        routed_down_->weight().neuron_len() != intermediate_ ||
        routed_down_->weight().out_per_expert() != hidden_))) {
        throw std::runtime_error("DeepSeek-V4.1 MoE tensor geometry disagrees");
    }
    if (tq_) {
        const auto& gate = tq_->gate;
        const auto& down = tq_->down;
        if (gate.experts() != experts_ || gate.input_size() != hidden_
            || gate.output_size() != intermediate_
            || down.experts() != experts_ || down.input_size() != intermediate_ || down.output_size() != hidden_
            || tq_->up.experts() != experts_ || tq_->up.input_size() != hidden_
            || tq_->up.output_size() != intermediate_)
            throw std::runtime_error("DeepSeek TQ expert geometry differs");
        tq_->prepare(top_k_, swiglu_limit_);
    }
    if (tq_expert_cache_) tq_expert_cache_->prepare_layer(expert_cache_layer_, top_k_, swiglu_limit_);
    if (gguf_) {
        for (int p = 0; p < 3; ++p) {
            const auto& weight = gguf_->at(p);
            if (weight.expert_count() != experts_ || weight.input_size() != (p == 2 ? intermediate_ : hidden_) ||
                weight.output_size() != (p == 2 ? hidden_ : intermediate_))
                throw std::runtime_error("DeepSeek GGUF expert geometry differs");
        }
        if (auto* preparation = MlxKernelPreparation::current()) {
            preparation->collect([&] {
                for (const auto rows : preparation->row_buckets()) {
                    const auto input = mlx::core::zeros({rows, hidden_}, preparation->activation_dtype());
                    const auto ids = mlx::core::reshape(mlx::core::remainder(mlx::core::arange(rows * top_k_, mlx::core::int32),
                        mlx::core::array(experts_, mlx::core::int32)), {rows, top_k_});
                    preparation->add(gguf_routed_ffn(*gguf_, input, ids,
                        mlx::core::zeros({rows, top_k_}, mlx::core::float32), swiglu_limit_, true));
                }
            });
        }
    }
    if (gguf_expert_cache_) gguf_expert_cache_->prepare_layer(expert_cache_layer_, top_k_, swiglu_limit_);
    if (tyloi::mfq_compat_enabled && mfe_offload_cache_) {
        const auto gate = mfe_offload_cache_->projection_info(
            streamed_gate_up_name_);
        const auto down = mfe_offload_cache_->projection_info(
            streamed_down_name_);
        bool gate_matches = gate.experts == experts_
            && gate.neuron_len == hidden_;
        if (streamed_up_name_) {
            const auto up = mfe_offload_cache_->projection_info(
                *streamed_up_name_);
            gate_matches = gate_matches
                && gate.out_per_expert == intermediate_
                && up.experts == experts_
                && up.neuron_len == hidden_
                && up.out_per_expert == intermediate_;
        } else {
            gate_matches = gate_matches
                && gate.out_per_expert == 2 * intermediate_;
        }
        if (!gate_matches
            || down.experts != experts_
            || down.neuron_len != intermediate_
            || down.out_per_expert != hidden_) {
            throw std::runtime_error(
                "DeepSeek-V4.1 streamed MoE geometry disagrees");
        }
        mfe_offload_cache_->activate_record(streamed_gate_up_name_);
        if (streamed_up_name_) mfe_offload_cache_->activate_record(*streamed_up_name_);
        mfe_offload_cache_->activate_record(streamed_down_name_);
        if (streamed_up_name_) mfe_offload_cache_->prepare_swiglu_pair(
            streamed_gate_up_name_, *streamed_up_name_, top_k_);
    }
    if (vision_bias_.has_value()) {
        *vision_bias_ = mlx::core::reshape(
            mlx::core::astype(*vision_bias_, mlx::core::float32), Shape{experts_});
    }
    projection_batch_.emplace(
        std::vector<const MlxLinear*>{
            &router_, &shared_gate_, &shared_up_,
        });
    shared_gate_up_batch_.emplace(
        std::vector<const MlxLinear*>{
            &shared_gate_, &shared_up_,
        });
}

std::size_t MlxDeepseekV41Moe::resident_routed_bytes() const noexcept {
    if (gguf_) return gguf_->at(0).packed_nbytes() + gguf_->at(1).packed_nbytes() + gguf_->at(2).packed_nbytes();
    if (tq_) return tq_->gate.packed_nbytes() + tq_->up.packed_nbytes() + tq_->down.packed_nbytes();
    return 0;
}

void MlxDeepseekV41Moe::validate_offload(
    const std::shared_ptr<MlxMfeOffloadCache>& cache) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

void MlxDeepseekV41Moe::use_offload(
    const std::shared_ptr<MlxMfeOffloadCache>& cache) {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

int MlxDeepseekV41Moe::recommended_prefill_chunk_size() const noexcept {
    return 0;
}

void MlxDeepseekV41Moe::validate_tq_offload(const std::shared_ptr<MlxTqExpertCache>& cache) const {
    if (!tq_ && !tq_expert_cache_) throw std::invalid_argument("TQ cache cannot replace non-TQ experts");
    cache->validate_layer(expert_cache_layer_, experts_, hidden_, intermediate_);
}

void MlxDeepseekV41Moe::use_tq_offload(const std::shared_ptr<MlxTqExpertCache>& cache) {
    validate_tq_offload(cache);
    tq_.reset();
    tq_expert_cache_ = cache;
}

void MlxDeepseekV41Moe::validate_gguf_offload(const std::shared_ptr<MlxGgufExpertCache>& cache) const {
    if (!gguf_ && !gguf_expert_cache_) throw std::invalid_argument("GGUF cache cannot replace non-GGUF experts");
    cache->validate_layer(expert_cache_layer_, experts_, hidden_, intermediate_);
}

void MlxDeepseekV41Moe::use_gguf_offload(const std::shared_ptr<MlxGgufExpertCache>& cache) {
    validate_gguf_offload(cache);
    gguf_.reset();
    gguf_expert_cache_ = cache;
}

std::optional<MlxMfeCachedRoute> MlxDeepseekV41Moe::cached_route() const {
    return std::nullopt;
}

std::optional<MlxSsdPrefetchedExpertLayer>
MlxDeepseekV41Moe::prefetch_routed(std::size_t rows) const {
    return std::nullopt;
}

MlxDeepseekV41MoeResult MlxDeepseekV41Moe::forward(
    const array& input,
    const std::optional<array>& image_mask,
    MlxSsdPrefetchedExpertLayer* prefetched,
    MlxMfeCachedRoute* deferred_route) const {
    if (input.ndim() < 2 || input.shape(-1) != hidden_) {
        throw std::invalid_argument("DeepSeek-V4.1 MoE input shape mismatch");
    }
    const int rows = static_cast<int>(
        input.size() / static_cast<std::size_t>(hidden_));
    auto source = mlx::core::reshape(input, Shape{rows, hidden_});
    const auto* dense_router = router_.dense_weight_ref();
    const bool fused_router = image_mask == std::nullopt &&
        top_k_ == 6 && normalize_ && dense_router != nullptr &&
        moe_dense_router_topk_supported(source, *dense_router);
    const auto router_logits = [&] {
        if (image_mask && dense_router) {
            return mlx::core::matmul(
                mlx::core::astype(source, mlx::core::float32),
                mlx::core::transpose(mlx::core::astype(*dense_router, mlx::core::float32)));
        }
        return router_(source);
    };

    std::optional<array> logits;
    array shared_hidden(0.0f);
    if (shared_gate_up_batch_ &&
        shared_gate_up_batch_->supports_fused_swiglu(source)) {
        shared_hidden = shared_gate_up_batch_->swiglu(
            source, swiglu_limit_);
        if (!fused_router) {
            logits = router_logits();
        }
    } else if (!fused_router && !image_mask && projection_batch_) {
        auto projections = (*projection_batch_)(source);
        logits = std::move(projections.at(0));
        shared_hidden = limited_swiglu(
            projections.at(1), projections.at(2), swiglu_limit_);
    } else if (shared_gate_up_batch_) {
        auto projections = (*shared_gate_up_batch_)(source);
        shared_hidden = limited_swiglu(
            projections.at(0), projections.at(1), swiglu_limit_);
        if (!fused_router) {
            logits = router_logits();
        }
    } else {
        shared_hidden = limited_swiglu(
            shared_gate_(source), shared_up_(source), swiglu_limit_);
        if (!fused_router) {
            logits = router_logits();
        }
    }

    auto routes = fused_router
        ? moe_dense_router_topk(
              source,
              *dense_router,
              router_bias_,
              std::nullopt,
              1e-20f,
              scale_)
        : moe_topk(
              *logits,
              top_k_,
              false,
              true,
              normalize_,
              false,
              router_bias_,
              std::nullopt,
              1e-20f,
              scale_);
    if (image_mask.has_value()) {
        if (!vision_bias_.has_value() || image_mask->size() != static_cast<std::size_t>(rows)) {
            throw std::invalid_argument(
                "DeepSeek-V4.1 visual router mask/bias mismatch");
        }
        auto visual = moe_topk(
            *logits,
            top_k_,
            false,
            true,
            normalize_,
            false,
            *vision_bias_,
            std::nullopt,
            1e-20f,
            scale_);
        auto mask = mlx::core::expand_dims(
            mlx::core::reshape(
                mlx::core::astype(*image_mask, mlx::core::bool_),
                Shape{rows}),
            -1);
        routes.ids = mlx::core::where(mask, visual.ids, routes.ids);
        routes.weights = mlx::core::where(mask, visual.weights, routes.weights);
    }

    auto shared = shared_down_(shared_hidden);
    array routed(0.0f);
    if (gguf_expert_cache_) {
        routed = gguf_expert_cache_->apply_ffn(expert_cache_layer_, source, routes.ids, routes.weights, &shared, swiglu_limit_);
    } else if (gguf_) {
        routed = gguf_routed_ffn(*gguf_, source, routes.ids, routes.weights, swiglu_limit_, true);
    } else if (tq_expert_cache_) {
        routed = tq_expert_cache_->apply_ffn(expert_cache_layer_, source, routes.ids,
            routes.weights, swiglu_limit_, false, &shared);
    } else if (tq_) {
        routed = tq_->routed_ffn(source, routes.ids, routes.weights, swiglu_limit_);
    } else {
        throw std::runtime_error("No TQ expert weights are available");
    }
    return {
        mlx::core::reshape(std::move(routed), input.shape()),
        mlx::core::reshape(std::move(shared), input.shape()),
    };
}

} // namespace tyloi::metal
