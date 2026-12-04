#include "engine/weights/cache/metal_mfe.h"
#include "mlx_deepseek_v4_moe.h"

#include "engine/backends/metal/native/profile.h"
#include "engine/backends/metal/native/device.h"
#include "mlx_moe_ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <time.h>
#include <utility>
#include <vector>

namespace tyloi::metal {
namespace {

using mlx::core::Shape;
using mlx::core::array;

double current_thread_cpu_seconds() noexcept {
    timespec value{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) != 0) {
        return 0.0;
    }
    return static_cast<double>(value.tv_sec) +
        static_cast<double>(value.tv_nsec) * 1.0e-9;
}

bool ssd_device_route_enabled() noexcept {
    const char* value = std::getenv("TYLOINFER_SSD_DEVICE_ROUTE");
    return value != nullptr && std::string_view(value) != "0";
}

bool mxfp4_pair_blocks_enabled(int route_count) noexcept {
    // The crossover was validated on M3 Ultra. Small tails retain MLX's
    // lower-overhead gather-QMM path, and other Apple GPU families stay on
    // the portable implementation until measured independently.
    if (route_count < 16384) return false;
    const char* value = std::getenv(
        "TYLOINFER_DSV4_MXFP4_PAIR_BLOCKS");
    if (value == nullptr) {
        return mlx_apple_chip_is("Apple M3 Ultra");
    }
    const auto setting = std::string_view(value);
    return setting == "1" || setting == "true" || setting == "on";
}

int checked_int(std::size_t value, const char* name) {
    if (value >
        static_cast<std::size_t>(
            std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            std::string("DeepSeek-V4 MoE ") + name
            + " exceeds MLX limits");
    }
    return static_cast<int>(value);
}

array load_dense(
    const MfqContainer& model,
    const std::string& name,
    mlx::core::Dtype dtype) {
    const auto& record = model.record(name);
    const bool integer_target =
        dtype == mlx::core::int32;
    const bool supported = integer_target
        ? (record.dtype == "I32" || record.dtype == "I64")
        : (record.dtype == "BF16" ||
           record.dtype == "F16" ||
           record.dtype == "F32");
    if (!supported) {
        throw std::runtime_error(
            "DeepSeek-V4 dense tensor has incompatible dtype: "
            + name);
    }
    const auto mapped = model.map_record(name);
    auto value = load_dense_array(
        record.dtype,
        mapped.view());
    if (value.dtype() != dtype) {
        value = mlx::core::astype(value, dtype);
    }
    return mlx::core::contiguous(value);
}

MlxRoutedLinear load_routed(
    const MfqContainer& model,
    const std::string& name,
    bool allow_automatic_mxfp4_nax_prefill = true) {
    const auto& record = model.record(name);
    if (record.dtype != "MFE") {
        throw std::runtime_error(
            "DeepSeek-V4 routed expert tensor must use MFE: "
            + name);
    }
    const auto mapped = model.map_record(name);
    auto weight = MlxMfeWeight::from_blob(mapped.view());
    if (!allow_automatic_mxfp4_nax_prefill) {
        weight = weight.with_automatic_mxfp4_nax_prefill(false);
    }
    return MlxRoutedLinear(std::move(weight));
}

array bool_vector(
    const std::optional<array>& value,
    int experts) {
    if (!value.has_value()) {
        return mlx::core::ones(
            Shape{experts},
            mlx::core::bool_);
    }
    auto result = mlx::core::contiguous(
        mlx::core::reshape(
            mlx::core::astype(
                *value,
                mlx::core::bool_),
            Shape{checked_int(
                value->size(),
                "availability size")}));
    if (result.shape() != Shape{experts}) {
        throw std::invalid_argument(
            "DeepSeek-V4 expert availability shape mismatch");
    }
    return result;
}

int count_available(const array& value) {
    auto bytes = mlx::core::contiguous(
        mlx::core::astype(
            value,
            mlx::core::uint8));
    tyloi::metal::eval_with_timing(bytes);
    return static_cast<int>(
        std::count(
            bytes.data<std::uint8_t>(),
            bytes.data<std::uint8_t>() + bytes.size(),
        std::uint8_t{1}));
}

array streamed_availability(
    const std::optional<array>& requested,
    MlxMfeOffloadCache& offload,
    const std::vector<std::string>& projection_names,
    int experts) {
    auto result = bool_vector(requested, experts);
    for (const auto& name : projection_names) {
        const auto available = offload.availability(name);
        if (available.size() !=
            static_cast<std::size_t>(experts)) {
            throw std::runtime_error(
                "DeepSeek-V4 streamed expert "
                "availability size mismatch");
        }
        const array available_array(
            available.begin(),
            Shape{experts});
        result = mlx::core::logical_and(
            std::move(result),
            mlx::core::astype(
                available_array,
                mlx::core::bool_));
    }
    return result;
}

array limited_swiglu_pair(
    array gate,
    array up,
    float limit) {
    return moe_limited_swiglu_pair(
        std::move(gate),
        std::move(up),
        limit);
}

} // namespace

MlxDeepseekV4Moe MlxDeepseekV4Moe::load_tq(
    const MfqContainer& model, const DeepseekV4Config& config,
    const std::string& prefix, std::optional<array> router_bias,
    std::optional<array> token_experts, std::optional<array> available,
    std::optional<array> visual_router_bias,
    std::shared_ptr<MlxTqExpertCache> tq_expert_cache, std::size_t layer) {
    for (const char* role : {"gate", "up", "down"})
        if (model.record(prefix + ".experts." + role + ".weight").dtype != "TQ")
            throw std::runtime_error("DeepSeek-V4 requires separate TQ Gate, Up and Down banks");
    std::optional<MlxTqExpertWeights> weights;
    if (!tq_expert_cache) weights.emplace(MlxTqExpertWeights{
        MlxTqWeight::load(model, prefix + ".experts.gate.weight"),
        MlxTqWeight::load(model, prefix + ".experts.up.weight"),
        MlxTqWeight::load(model, prefix + ".experts.down.weight")});
    return MlxDeepseekV4Moe(config,
        MlxLinear::load(model, prefix + ".router.weight"),
        MlxLinear::load(model, prefix + ".shared_expert.gate.weight"),
        MlxLinear::load(model, prefix + ".shared_expert.up.weight"),
        MlxLinear::load(model, prefix + ".shared_expert.down.weight"),
        std::nullopt, std::nullopt, std::nullopt, std::nullopt, nullptr, nullptr, layer,
        {}, {}, {}, {}, std::move(router_bias), std::move(token_experts),
        std::move(available), std::move(visual_router_bias), std::move(weights), std::move(tq_expert_cache));
}

MlxDeepseekV4Moe MlxDeepseekV4Moe::load(
    const MfqContainer& model,
    const DeepseekV4Config& config,
    std::size_t layer,
    const std::optional<array>& available,
    std::shared_ptr<MlxMfeOffloadCache>
        offload,
    std::shared_ptr<MlxMoeSsdExpertCache>
        ssd_expert_cache,
    std::shared_ptr<MlxTqExpertCache> tq_expert_cache) {
    config.validate();
    if (layer >=
        static_cast<std::size_t>(config.n_layers)) {
        throw std::out_of_range(
            "DeepSeek-V4 MoE layer index is out of range");
    }
    const auto name =
        [layer](const char* suffix) {
            return DeepseekV4TensorNames::layer(
                layer,
                suffix);
        };
    std::optional<array> router_bias;
    std::optional<array> token_experts;
    std::optional<array> visual_router_bias;
    if (layer <
        static_cast<std::size_t>(
            config.n_hash_layers)) {
        token_experts = load_dense(
            model,
            name("mlp.router.token_to_expert"),
            mlx::core::int32);
    } else {
        router_bias = load_dense(
            model,
            name("mlp.router.bias"),
            mlx::core::float32);
    }
    if (config.has_vision()) {
        visual_router_bias = load_dense(
            model,
            name("mlp.router.vision_bias"),
            mlx::core::float32);
    }
    auto gate_up_name =
        name("mlp.experts.gate_up.weight");
    auto gate_name =
        name("mlp.experts.gate.weight");
    auto up_name =
        name("mlp.experts.up.weight");
    auto down_name =
        name("mlp.experts.down.weight");
    const bool has_split_gate =
        model.contains(gate_name);
    const bool has_split_up =
        model.contains(up_name);
    if (has_split_gate != has_split_up) {
        throw std::runtime_error(
            "DeepSeek-V4 split routed Gate/Up records "
            "are incomplete at layer " +
            std::to_string(layer));
    }
    const bool split_gate_up = has_split_gate;
    if (split_gate_up && model.record(gate_name).dtype == "TQ") {
        if (offload || ssd_expert_cache)
            throw std::runtime_error("DeepSeek-V4 TQ experts require a TQ cache provider");
        return load_tq(model, config, "model.block." + std::to_string(layer) + ".mlp",
            std::move(router_bias), std::move(token_experts), available, std::move(visual_router_bias),
            std::move(tq_expert_cache), layer);
    }
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

MlxDeepseekV4Moe MlxDeepseekV4Moe::load_named(
    const MfqContainer& model,
    const DeepseekV4Config& config,
    const std::string& prefix,
    const std::optional<array>& available,
    std::shared_ptr<MlxMfeOffloadCache> offload,
    std::size_t expert_cache_layer,
    std::shared_ptr<MlxMoeSsdExpertCache> ssd_expert_cache,
    std::shared_ptr<MlxTqExpertCache> tq_expert_cache) {
    config.validate();
    if (prefix.empty()) {
        throw std::invalid_argument(
            "DeepSeek-V4 named MoE prefix cannot be empty");
    }
    const auto name = [&prefix](std::string_view suffix) {
        return prefix + "." + std::string(suffix);
    };
    auto gate_up_name = name("mlp.experts.gate_up.weight");
    auto gate_name = name("mlp.experts.gate.weight");
    auto up_name = name("mlp.experts.up.weight");
    auto down_name = name("mlp.experts.down.weight");
    const bool split = model.contains(gate_name);
    if (split != model.contains(up_name)) {
        throw std::runtime_error(
            "DeepSeek-V4 named MoE has an incomplete split Gate/Up pair");
    }
    if (split && model.record(gate_name).dtype == "TQ") {
        if (offload || ssd_expert_cache)
            throw std::runtime_error("DeepSeek-V4 TQ experts require a TQ cache provider");
        auto visual_bias = model.contains(name("mlp.router.vision_bias"))
            ? std::optional<array>(load_dense(model, name("mlp.router.vision_bias"), mlx::core::float32))
            : std::nullopt;
        return load_tq(model, config, prefix + ".mlp",
            model.contains(name("mlp.router.bias"))
                ? std::optional<array>(load_dense(model, name("mlp.router.bias"), mlx::core::float32))
                : std::nullopt,
            std::nullopt, available, std::move(visual_bias), std::move(tq_expert_cache), expert_cache_layer);
    }
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

MlxDeepseekV4Moe::MlxDeepseekV4Moe(
    DeepseekV4Config config,
    MlxLinear router,
    MlxLinear shared_gate,
    MlxLinear shared_up,
    MlxLinear shared_down,
    MlxRoutedLinear routed_gate_up,
    MlxRoutedLinear routed_down,
    std::optional<array> router_bias,
    std::optional<array> token_experts,
    std::optional<array> available,
    std::optional<array> visual_router_bias)
    : MlxDeepseekV4Moe(
          std::move(config),
          std::move(router),
          std::move(shared_gate),
          std::move(shared_up),
          std::move(shared_down),
          std::optional<MlxRoutedLinear>(
              std::move(routed_gate_up)),
          std::nullopt,
          std::nullopt,
          std::optional<MlxRoutedLinear>(
              std::move(routed_down)),
          nullptr,
          nullptr,
          0,
          {},
          {},
          {},
          {},
          std::move(router_bias),
          std::move(token_experts),
          std::move(available),
          std::move(visual_router_bias)) {}

MlxDeepseekV4Moe::MlxDeepseekV4Moe(
    DeepseekV4Config config,
    MlxLinear router,
    MlxLinear shared_gate,
    MlxLinear shared_up,
    MlxLinear shared_down,
    std::optional<MlxRoutedLinear>
        routed_gate_up,
    std::optional<MlxRoutedLinear>
        routed_gate,
    std::optional<MlxRoutedLinear>
        routed_up,
    std::optional<MlxRoutedLinear>
        routed_down,
    std::shared_ptr<MlxMfeOffloadCache>
        expert_offload,
    std::shared_ptr<MlxMoeSsdExpertCache>
        ssd_expert_cache,
    std::size_t layer,
    std::string streamed_gate_up_name,
    std::string streamed_gate_name,
    std::string streamed_up_name,
    std::string streamed_down_name,
    std::optional<array> router_bias,
    std::optional<array> token_experts,
    std::optional<array> available,
    std::optional<array> visual_router_bias,
    std::optional<MlxTqExpertWeights> tq,
    std::shared_ptr<MlxTqExpertCache> tq_expert_cache)
    : config_(std::move(config)),
      router_(std::move(router)),
      shared_gate_(std::move(shared_gate)),
      shared_up_(std::move(shared_up)),
      shared_down_(std::move(shared_down)),
      routed_gate_up_(std::move(routed_gate_up)),
      routed_gate_(std::move(routed_gate)),
      routed_up_(std::move(routed_up)),
      routed_down_(std::move(routed_down)),
      tq_(std::move(tq)),
      tq_expert_cache_(std::move(tq_expert_cache)),
      expert_offload_(
          std::move(expert_offload)),
      ssd_expert_cache_(
          std::move(ssd_expert_cache)),
      layer_(layer),
      streamed_gate_up_name_(
          std::move(streamed_gate_up_name)),
      streamed_gate_name_(
          std::move(streamed_gate_name)),
      streamed_up_name_(
          std::move(streamed_up_name)),
      streamed_down_name_(
          std::move(streamed_down_name)),
      router_bias_(std::move(router_bias)),
      visual_router_bias_(std::move(visual_router_bias)),
      token_experts_(std::move(token_experts)),
      available_(bool_vector(
          available,
          checked_int(
              static_cast<std::size_t>(config_.n_experts),
              "expert count"))) {
    config_.validate();
    const int hidden = checked_int(
        static_cast<std::size_t>(config_.hidden),
        "hidden width");
    const int experts = checked_int(
        static_cast<std::size_t>(config_.n_experts),
        "expert count");
    const int shared = checked_int(
        static_cast<std::size_t>(
            config_.shared_intermediate_size()),
        "shared expert width");
    const int routed = checked_int(
        static_cast<std::size_t>(config_.moe_inter),
        "routed expert width");
    const int routed_gate_up_width = checked_int(
        static_cast<std::size_t>(config_.moe_inter) * 2,
        "routed gate/up width");
    if (router_.input_size() != hidden ||
        router_.output_size() != experts ||
        shared_gate_.input_size() != hidden ||
        shared_gate_.output_size() != shared ||
        shared_up_.input_size() != hidden ||
        shared_up_.output_size() != shared ||
        shared_down_.input_size() != shared ||
        shared_down_.output_size() != hidden) {
        throw std::invalid_argument(
            "DeepSeek-V4 MoE component dimensions mismatch");
    }
    const bool split_resident =
        routed_gate_.has_value()
        && routed_up_.has_value();
    if (routed_gate_.has_value() !=
        routed_up_.has_value()) {
        throw std::invalid_argument(
            "DeepSeek-V4 split routed Gate/Up "
            "residency is incomplete");
    }
    const bool combined_resident =
        routed_gate_up_.has_value();
    const bool full_resident =
        routed_down_.has_value()
        && (combined_resident != split_resident);
    const bool mfe_streamed =
        static_cast<bool>(expert_offload_);
    const bool ssd_streamed =
        static_cast<bool>(ssd_expert_cache_);
    const int residency_modes =
        static_cast<int>(full_resident)
        + static_cast<int>(mfe_streamed)
        + static_cast<int>(ssd_streamed)
        + static_cast<int>(tq_.has_value())
        + static_cast<int>(bool(tq_expert_cache_));
    if (
        routed_down_.has_value()
            != (combined_resident || split_resident)
        || (combined_resident && split_resident)
        || residency_modes != 1
    ) {
        throw std::invalid_argument(
            "DeepSeek-V4 MoE requires exactly one "
            "routed expert residency mode");
    }
    if (tq_expert_cache_) {
        tq_expert_cache_->validate_layer(layer_, experts, hidden, routed);
        tq_expert_cache_->prepare_layer(layer_, int(config_.top_k), float(config_.swiglu_limit));
    } else if (tq_) {
        if (tq_->gate.experts() != experts || tq_->up.experts() != experts || tq_->down.experts() != experts ||
            tq_->gate.input_size() != hidden || tq_->up.input_size() != hidden ||
            tq_->gate.output_size() != routed || tq_->up.output_size() != routed ||
            tq_->down.input_size() != routed || tq_->down.output_size() != hidden)
            throw std::invalid_argument("DeepSeek-V4 TQ expert bank dimensions mismatch");
        tq_->prepare(int(config_.top_k), float(config_.swiglu_limit));
    } else if (tyloi::mfq_compat_enabled && full_resident) {
        const bool gate_up_matches =
            combined_resident
            ? routed_gate_up_->weight().experts()
                    == experts
                && routed_gate_up_->weight().neuron_len()
                    == hidden
                && routed_gate_up_->weight()
                    .out_per_expert()
                    == routed_gate_up_width
            : routed_gate_->weight().experts()
                    == experts
                && routed_gate_->weight().neuron_len()
                    == hidden
                && routed_gate_->weight()
                    .out_per_expert()
                    == routed
                && routed_up_->weight().experts()
                    == experts
                && routed_up_->weight().neuron_len()
                    == hidden
                && routed_up_->weight()
                    .out_per_expert()
                    == routed;
        if (!gate_up_matches
            || routed_down_->weight().experts()
                    != experts
            || routed_down_->weight().neuron_len()
                    != routed
            || routed_down_->weight()
                    .out_per_expert()
                != hidden
        ) {
            throw std::invalid_argument(
                "DeepSeek-V4 MoE routed component "
                "dimensions mismatch");
        }
    } else if (tyloi::mfq_compat_enabled && mfe_streamed) {
        const bool split_streamed =
            !streamed_gate_name_.empty()
            || !streamed_up_name_.empty();
        if (streamed_gate_name_.empty() !=
            streamed_up_name_.empty()) {
            throw std::invalid_argument(
                "DeepSeek-V4 split streamed Gate/Up "
                "record names are incomplete");
        }
        if (streamed_down_name_.empty()
            || (streamed_gate_up_name_.empty()
                == !split_streamed)) {
            throw std::invalid_argument(
                "DeepSeek-V4 streamed expert record "
                "names cannot be empty");
        }
        const auto down =
            expert_offload_->projection_info(
                streamed_down_name_);
        bool gate_up_matches = false;
        if (split_streamed) {
            const auto gate =
                expert_offload_->projection_info(
                    streamed_gate_name_);
            const auto up =
                expert_offload_->projection_info(
                    streamed_up_name_);
            gate_up_matches =
                gate.experts == experts
                && gate.neuron_len == hidden
                && gate.out_per_expert == routed
                && up.experts == experts
                && up.neuron_len == hidden
                && up.out_per_expert == routed;
        } else {
            const auto gate =
                expert_offload_->projection_info(
                    streamed_gate_up_name_);
            gate_up_matches =
                gate.experts == experts
                && gate.neuron_len == hidden
                && gate.out_per_expert
                    == routed_gate_up_width;
        }
        if (!gate_up_matches
            || down.experts != experts
            || down.neuron_len != routed
            || down.out_per_expert != hidden
        ) {
            throw std::invalid_argument(
                "DeepSeek-V4 streamed routed component "
                "dimensions mismatch");
        }
        for (const auto& name : {streamed_gate_up_name_, streamed_gate_name_,
                streamed_up_name_, streamed_down_name_})
            if (!name.empty()) expert_offload_->activate_record(name);
    } else {
        if (layer_ >= static_cast<std::size_t>(
                config_.n_layers + config_.n_mtp_layers)) {
            throw std::invalid_argument(
                "SSD expert cache layer index is out of range");
        }
    }
    const auto router_scale =
        static_cast<float>(config_.routed_scaling);
    const auto swiglu_limit =
        static_cast<float>(config_.swiglu_limit);
    if (!std::isfinite(router_scale) ||
        !std::isfinite(swiglu_limit)) {
        throw std::invalid_argument(
            "DeepSeek-V4 MoE parameters exceed float range");
    }
    available_count_ = available.has_value()
        ? count_available(available_)
        : experts;
    if (available_count_ <
        checked_int(
            static_cast<std::size_t>(config_.top_k),
            "route count")) {
        throw std::invalid_argument(
            "DeepSeek-V4 MoE has fewer available experts "
            "than routes");
    }
    if (router_bias_.has_value()) {
        *router_bias_ = mlx::core::contiguous(
            mlx::core::reshape(
                mlx::core::astype(
                    *router_bias_,
                    mlx::core::float32),
                Shape{checked_int(
                    router_bias_->size(),
                    "router bias size")}));
        if (router_bias_->shape() != Shape{experts}) {
            throw std::invalid_argument(
                "DeepSeek-V4 router bias shape mismatch");
        }
    }
    if (visual_router_bias_.has_value()) {
        *visual_router_bias_ = mlx::core::contiguous(
            mlx::core::reshape(
                mlx::core::astype(
                    *visual_router_bias_,
                    mlx::core::float32),
                Shape{checked_int(
                    visual_router_bias_->size(),
                    "visual router bias size")}));
        if (visual_router_bias_->shape() != Shape{experts}) {
            throw std::invalid_argument(
                "DeepSeek-V4 visual router bias shape mismatch");
        }
    }
    if (config_.has_vision() != visual_router_bias_.has_value()) {
        throw std::invalid_argument(
            "DeepSeek-V4 visual routing bias does not match model config");
    }
    if (token_experts_.has_value()) {
        *token_experts_ = mlx::core::contiguous(
            mlx::core::astype(
                *token_experts_,
                mlx::core::int32));
        if (token_experts_->shape() !=
            Shape{
                checked_int(
                    static_cast<std::size_t>(config_.vocab),
                    "vocabulary size"),
                checked_int(
                    static_cast<std::size_t>(config_.top_k),
                    "route count"),
            }) {
            throw std::invalid_argument(
                "DeepSeek-V4 token-to-expert table shape mismatch");
        }
    }
    if (static_cast<bool>(router_bias_) ==
        static_cast<bool>(token_experts_)) {
        throw std::invalid_argument(
            "DeepSeek-V4 MoE requires exactly one routing mode");
    }
    projection_batch_.emplace(
        std::vector<const MlxLinear*>{
            &router_,
            &shared_gate_,
            &shared_up_,
        });
    const char* grouped_gate_up_env = std::getenv(
        "TYLOINFER_METAL_DSV4_SHARED_GATE_UP_GROUPED");
    const bool grouped_gate_up_enabled =
        grouped_gate_up_env == nullptr
        || std::string_view(grouped_gate_up_env) != "0";
    const char* fused_swiglu_env = std::getenv(
        "TYLOINFER_METAL_DSV4_SHARED_SWIGLU_FUSED");
    fused_shared_swiglu_ =
        fused_swiglu_env == nullptr
        || std::string_view(fused_swiglu_env) != "0";
    const char* fused_router_env = std::getenv(
        "TYLOINFER_METAL_DSV4_DENSE_ROUTER_FUSED");
    fused_dense_router_ =
        fused_router_env == nullptr
        || std::string_view(fused_router_env) != "0";
    if (grouped_gate_up_enabled) {
        shared_gate_up_batch_.emplace(
            std::vector<const MlxLinear*>{
                &shared_gate_,
                &shared_up_,
            });
    }
}

int MlxDeepseekV4Moe::recommended_prefill_chunk_size() const noexcept {
    return 0;
}

std::vector<array>
MlxDeepseekV4Moe::project_shared(
    const array& input,
    float swiglu_limit,
    bool project_router) const {
    if (
        shared_gate_up_batch_.has_value()
        && fused_shared_swiglu_
        && shared_gate_up_batch_->supports_fused_swiglu(input)
    ) {
        auto shared_hidden = shared_gate_up_batch_->swiglu(
            input,
            swiglu_limit);
        if (project_router) {
            return {
                router_(input),
                std::move(shared_hidden),
            };
        }
        return {std::move(shared_hidden)};
    }
    if (project_router &&
        projection_batch_.has_value()) {
        auto outputs = (*projection_batch_)(input);
        return {
            std::move(outputs.at(0)),
            std::move(outputs.at(1)),
            std::move(outputs.at(2)),
        };
    }
    if (
        shared_gate_up_batch_.has_value()
    ) {
        auto outputs = (*shared_gate_up_batch_)(input);
        if (project_router) {
            return {
                router_(input),
                std::move(outputs.at(0)),
                std::move(outputs.at(1)),
            };
        }
        return {
            std::move(outputs.at(0)),
            std::move(outputs.at(1)),
        };
    }
    if (project_router) {
        return {
            router_(input),
            shared_gate_(input),
            shared_up_(input),
        };
    }
    return {
        shared_gate_(input),
        shared_up_(input),
    };
}

MlxDeepseekV4MoeBranches
MlxDeepseekV4Moe::forward_branches(
    const array& input,
    const array& token_ids) const {
    return forward_branches(input, token_ids, nullptr);
}

std::optional<MlxSsdPrefetchedExpertLayer>
MlxDeepseekV4Moe::prefetch_routed(std::size_t rows) const {
    return std::nullopt;
}

MlxDeepseekV4MoeBranches
MlxDeepseekV4Moe::forward_branches(
    const array& input,
    const array& token_ids,
    MlxSsdPrefetchedExpertLayer* prefetched) const {
    return forward_branches(
        input,
        token_ids,
        prefetched,
        visual_router_bias_.has_value());
}

MlxDeepseekV4MoeBranches
MlxDeepseekV4Moe::forward_branches(
    const array& input,
    const array& token_ids,
    MlxSsdPrefetchedExpertLayer* prefetched,
    bool may_contain_visual_tokens) const {
    const int hidden = checked_int(
        static_cast<std::size_t>(config_.hidden),
        "hidden width");
    if (input.ndim() < 2 ||
        input.shape(-1) != hidden ||
        input.size() == 0) {
        throw std::invalid_argument(
            "DeepSeek-V4 MoE input shape mismatch");
    }
    const int rows = checked_int(
        input.size() / static_cast<std::size_t>(hidden),
        "row count");
    if (token_ids.size() !=
        static_cast<std::size_t>(rows)) {
        throw std::invalid_argument(
            "DeepSeek-V4 token id count mismatch");
    }
    auto source = mlx::core::contiguous(
        mlx::core::reshape(
            input,
            Shape{rows, hidden}));
    auto flat_token_ids = token_ids;
    if (flat_token_ids.dtype() != mlx::core::int32 &&
        flat_token_ids.dtype() != mlx::core::uint32) {
        flat_token_ids = mlx::core::astype(
            flat_token_ids,
            mlx::core::int32);
    }
    flat_token_ids = mlx::core::reshape(
        flat_token_ids, Shape{rows});
    std::optional<array> image_mask;
    if (visual_router_bias_.has_value() && may_contain_visual_tokens) {
        image_mask = mlx::core::greater_equal(
            flat_token_ids,
            array(
                checked_int(
                    static_cast<std::size_t>(config_.vocab),
                    "vocabulary size"),
                mlx::core::int32));
    }
    if (tyloi::mfq_compat_enabled && prefetched != nullptr && prefetched->layer() != layer_) {
        throw std::invalid_argument(
            "DeepSeek-V4 SSD prefetch layer mismatch");
    }
    // Synthetic image rows exist only in multimodal prefill. Propagate that
    // semantic fact from the model instead of inspecting token IDs on the CPU:
    // MTP verification IDs are device-composed and must not force a sync or
    // disable the fused Router+TopK path used by generated text.
    const bool text_only_rows =
        !visual_router_bias_.has_value() ||
        !may_contain_visual_tokens;
    const auto* dense_router = router_.dense_weight_ref();
    const bool use_fused_dense_router =
        fused_dense_router_
        && !token_experts_.has_value()
        && text_only_rows
        && dense_router != nullptr
        && config_.n_experts == 256
        && config_.top_k == 6
        && config_.norm_topk_prob
        && moe_dense_router_topk_supported(
            source,
            *dense_router);
    const bool use_fused_hash_router =
        fused_dense_router_
        && token_experts_.has_value()
        && text_only_rows
        && available_count_ == config_.n_experts
        && config_.norm_topk_prob
        && dense_router != nullptr
        && moe_dense_hash_router_supported(
            source,
            *dense_router,
            flat_token_ids,
            *token_experts_);
    std::optional<MlxSsdExpertPageTableSnapshot>
        device_route_snapshot;
    const bool route_transaction =
        tyloi::mfq_compat_enabled && ssd_expert_cache_ &&
        ssd_expert_cache_->route_transaction_active();
    const bool transaction_rows_supported =
        route_transaction && rows >= 1 && rows <= 6;
    const bool standalone_device_route =
        rows == 1 && ssd_device_route_enabled();
    if (tyloi::mfq_compat_enabled && ssd_expert_cache_ && prefetched == nullptr &&
        (transaction_rows_supported || standalone_device_route) &&
        (use_fused_dense_router || use_fused_hash_router ||
         route_transaction)) {
        device_route_snapshot.emplace(
            ssd_expert_cache_->snapshot_page_table(layer_));
    }
    auto projections = project_shared(
        source,
        static_cast<float>(config_.swiglu_limit),
        !use_fused_dense_router && !use_fused_hash_router);
    if (tyloi::mfq_compat_enabled && prefetched != nullptr) {
        // The SSD workers are already reading the routed bank. Submit the
        // independent shared/router projections while those reads are in
        // flight, then wait only for the residual storage latency below.
        tyloi::metal::eval_with_timing(projections);
    }
    if (tyloi::profiling::active()) {
        tyloi::metal::profile_eval(
            "moe.shared_router_projections",
            projections);
    }
    std::optional<array> logits;
    std::size_t shared_offset = 0;
    if (!use_fused_dense_router && !use_fused_hash_router) {
        logits.emplace(std::move(projections[0]));
        shared_offset = 1;
    }
    std::optional<array> fused_shared_hidden;
    const auto shared_projection_count =
        projections.size() - shared_offset;
    if (shared_projection_count == 1) {
        fused_shared_hidden.emplace(
            std::move(projections[shared_offset]));
    } else if (shared_projection_count != 2) {
        throw std::logic_error(
            "DeepSeek-V4 shared projection count is invalid");
    }
    array expert_ids = mlx::core::zeros(
        Shape{
            rows,
            checked_int(
                static_cast<std::size_t>(config_.top_k),
                "route count"),
        },
        mlx::core::int32);
    array expert_weights = mlx::core::zeros(
        expert_ids.shape(),
        mlx::core::float32);
    bool packed_expert_ids = false;
    if (use_fused_hash_router) {
        if (tyloi::mfq_compat_enabled && device_route_snapshot.has_value()) {
            auto routing = moe_dense_hash_router_packed(
                source,
                *dense_router,
                flat_token_ids,
                *token_experts_,
                device_route_snapshot->slot_ids(),
                1e-20f,
                static_cast<float>(config_.routed_scaling));
            expert_ids = std::move(routing.ids);
            expert_weights = std::move(routing.weights);
            packed_expert_ids = true;
        } else {
            auto routing = moe_dense_hash_router(
                source,
                *dense_router,
                flat_token_ids,
                *token_experts_,
                1e-20f,
                static_cast<float>(config_.routed_scaling));
            expert_ids = std::move(routing.ids);
            expert_weights = std::move(routing.weights);
        }
    } else if (use_fused_dense_router) {
        if (tyloi::mfq_compat_enabled && device_route_snapshot.has_value()) {
            auto routing = moe_dense_router_topk_packed(
                source,
                *dense_router,
                device_route_snapshot->slot_ids(),
                router_bias_,
                available_,
                1e-20f,
                static_cast<float>(config_.routed_scaling));
            expert_ids = std::move(routing.ids);
            expert_weights = std::move(routing.weights);
            packed_expert_ids = true;
        } else {
            auto routing = moe_dense_router_topk(
                source,
                *dense_router,
                router_bias_,
                available_,
                1e-20f,
                static_cast<float>(config_.routed_scaling));
            expert_ids = std::move(routing.ids);
            expert_weights = std::move(routing.weights);
        }
    } else if (token_experts_.has_value()) {
        auto ids = flat_token_ids;
        if (image_mask.has_value()) {
            ids = mlx::core::where(
                *image_mask,
                mlx::core::zeros_like(ids),
                ids);
        }
        expert_ids = mlx::core::take(
            *token_experts_,
            ids,
            0);
        const int candidate_count = std::min(
            {
                16,
                available_count_,
                checked_int(
                    static_cast<std::size_t>(
                        config_.n_experts),
                    "expert count"),
                std::max(
                    checked_int(
                        static_cast<std::size_t>(
                            2 * config_.top_k),
                        "candidate count"),
                    checked_int(
                        static_cast<std::size_t>(
                            config_.top_k),
                        "route count")),
            });
        const auto candidates = moe_topk(
            *logits,
            candidate_count,
            false,
            true,
            false,
            false,
            std::nullopt,
            available_);
        expert_ids = moe_repair_hash_ids(
            expert_ids,
            candidates.ids,
            available_);
        if (image_mask.has_value()) {
            auto visual = moe_topk(
                *logits,
                checked_int(
                    static_cast<std::size_t>(config_.top_k),
                    "route count"),
                false,
                true,
                config_.norm_topk_prob,
                false,
                visual_router_bias_,
                available_,
                1e-20f,
                static_cast<float>(config_.routed_scaling));
            expert_ids = mlx::core::where(
                mlx::core::expand_dims(*image_mask, -1),
                visual.ids,
                expert_ids);
        }
        expert_weights =
            moe_selected_sqrtsoftplus_weights(
                *logits,
                expert_ids,
                config_.norm_topk_prob,
                1e-20f,
                static_cast<float>(
                    config_.routed_scaling));
    } else {
        auto routing = moe_topk(
            *logits,
            checked_int(
                static_cast<std::size_t>(config_.top_k),
                "route count"),
            false,
            true,
            config_.norm_topk_prob,
            false,
            router_bias_,
            available_,
            1e-20f,
            static_cast<float>(
                config_.routed_scaling));
        expert_ids = std::move(routing.ids);
        expert_weights = std::move(routing.weights);
        if (image_mask.has_value()) {
            auto visual = moe_topk(
                *logits,
                checked_int(
                    static_cast<std::size_t>(config_.top_k),
                    "route count"),
                false,
                true,
                config_.norm_topk_prob,
                false,
                visual_router_bias_,
                available_,
                1e-20f,
                static_cast<float>(config_.routed_scaling));
            const auto route_mask =
                mlx::core::expand_dims(*image_mask, -1);
            expert_ids = mlx::core::where(
                route_mask, visual.ids, expert_ids);
            expert_weights = mlx::core::where(
                route_mask, visual.weights, expert_weights);
        }
    }
    if (tyloi::mfq_compat_enabled && device_route_snapshot.has_value() && !packed_expert_ids) {
        const auto slots = mlx::core::take(
            device_route_snapshot->slot_ids(),
            expert_ids,
            0);
        expert_ids = mlx::core::bitwise_or(
            expert_ids,
            mlx::core::left_shift(
                mlx::core::add(
                    slots,
                    array(1, mlx::core::int32)),
                array(8, mlx::core::int32)));
        packed_expert_ids = true;
    }
    if (tyloi::profiling::active()) {
        tyloi::metal::profile_eval(
            "moe.routing",
            std::vector<array>{
                expert_ids,
                expert_weights,
            });
    }

    const auto build_shared = [&]() {
        auto shared_hidden = [&]() {
            if (fused_shared_hidden.has_value()) {
                return std::move(*fused_shared_hidden);
            }
            auto shared_gate_up = mlx::core::concatenate(
                {
                    std::move(projections[shared_offset]),
                    std::move(projections[shared_offset + 1]),
                },
                -1);
            auto result = moe_limited_swiglu_split(
                shared_gate_up,
                static_cast<float>(config_.swiglu_limit));
            tyloi::metal::profile_eval(
                "moe.shared_swiglu",
                result);
            return result;
        }();
        auto result = shared_down_(shared_hidden);
        tyloi::metal::profile_eval(
            "moe.shared_down",
            result);
        return result;
    };
    std::optional<array> shared;

    array routed = mlx::core::zeros(
        Shape{rows, hidden},
        source.dtype());
    if (tq_ || tq_expert_cache_) {
        if (tq_expert_cache_) shared.emplace(build_shared());
        routed = tq_expert_cache_ ? tq_expert_cache_->apply_ffn(layer_, source, expert_ids,
            expert_weights, static_cast<float>(config_.swiglu_limit), false, &*shared)
            : tq_->routed_ffn(source, expert_ids, expert_weights, static_cast<float>(config_.swiglu_limit));
    }
    if (!shared.has_value()) {
        shared.emplace(build_shared());
    }
    Shape output_shape(
        input.shape().begin(),
        input.shape().end() - 1);
    output_shape.push_back(hidden);
    return {
        mlx::core::reshape(
            std::move(routed),
            output_shape),
        mlx::core::reshape(
            std::move(*shared),
            std::move(output_shape)),
        std::move(expert_ids),
        std::move(expert_weights),
    };
}

MlxDeepseekV4MoeResult
MlxDeepseekV4Moe::forward_with_routing(
    const array& input,
    const array& token_ids) const {
    auto branches = forward_branches(
        input,
        token_ids);
    auto output = branches.routed + branches.shared;
    tyloi::metal::profile_eval(
        "moe.output_add",
        output);
    return {
        std::move(output),
        std::move(branches.expert_ids),
        std::move(branches.expert_weights),
    };
}

array MlxDeepseekV4Moe::forward(
    const array& input,
    const array& token_ids) const {
    return forward_with_routing(
        input,
        token_ids).output;
}

} // namespace tyloi::metal
