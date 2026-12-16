#include "engine/models/common/mtp.h"
#include "engine/backends/cuda/native/collectives.h"
#include "engine/backends/cuda/native/scope.h"
#include "engine/models/session/snapshot.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/models/common/load.h"
#include "engine/models/common/ffn.h"
#include "engine/backends/cuda/ops/norm/rms.h"
#include "engine/weights/loader.h"
#include "weights.h"
#include "model.h"
#include "load.h"
#include "state.h"
#include "forward.h"
#include "engine/backends/cuda/executor/options.h"

#include "engine/backends/cuda/ops/attention/gdn/launch.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/attention/scan.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda::nemotron_h {
namespace {

using DenseTensor = ::tyloi::DenseTensor;

std::pair<int64_t, int64_t> mamba_widths(int64_t heads, int64_t head_dim,
                                         int64_t groups, int64_t state_size, int64_t kernel) {
    if (heads <= 0 || head_dim <= 0 || groups <= 0 || state_size <= 0 || kernel <= 0)
        throw std::invalid_argument("invalid Nemotron-H mamba dimensions");
    const auto limit = std::numeric_limits<int64_t>::max();
    if (heads > limit / head_dim || groups > limit / state_size)
        throw std::overflow_error("Nemotron-H mamba width overflow");
    const auto inner = heads * head_dim;
    const auto grouped = groups * state_size;
    if (grouped > (limit - inner) / 2)
        throw std::overflow_error("Nemotron-H mamba width overflow");
    const auto conv = inner + 2 * grouped;
    if (inner > limit - conv || heads > limit - conv - inner)
        throw std::overflow_error("Nemotron-H mamba width overflow");
    return {inner, conv};
}

// Mamba-2 has the same state lifetime as GDN but different equations: the
// depthwise convolution state and the selective-scan state are separate, and
// the gated norm runs after the scan (norm_before_gate=false).
// project() returns {gate(z), convolution input(xBC), raw per-head dt};
// convolve() turns that input into {x, B, C} and advances the convolution
// state; scan() returns {y, final recurrent state} and updates the recurrent
// state in place when it is a single decode step. commit() receives the final
// state produced by a prefill scan (undefined for decode).
template <class DenseTensor, class Project, class Convolve, class Scan, class GatedNorm, class Output,
          class Commit>
DenseTensor selective_state_attention(bool cache, Project project, Convolve convolve, Scan scan,
                                GatedNorm norm_gate, Output output, Commit commit) {
    auto projected = project();
    if (projected.size() != 3)
        throw std::runtime_error("Mamba-2 projection requires z, xBC and dt");
    auto signals = convolve(projected);
    auto scanned = scan(signals, projected[2]);
    auto result = output(norm_gate(scanned[0], projected[0]));
    if (cache)
        commit(scanned[1]);
    return result;
}

// The canonical graph returns the last K-1 convolution inputs for the next
// call. Runtime CUDA graphs retain this storage address across requests.
DenseTensor next_convolution_state(const DenseTensor& conv_input, int64_t kernel) {
    return conv_input.narrow(1, conv_input.size(1) - (kernel - 1), kernel - 1).contiguous();
}

} // namespace

static DenseTensor mamba_forward(const Mamba& weights, MambaState& activity,
                            DenseTensor x) {
    const auto& [layer, mamba_heads, mamba_head_dim, ssm_state_size, mamba_groups, conv_kernel,
                 rms_norm_eps, time_step_limit_lo, time_step_limit_hi, mixer_norm, in_proj,
                 conv_weight_value, conv_bias_value, a_log_value, d_value, dt_bias_value, scan_norm_value, out_proj] = weights;
    auto& [mixer, speculative_xbc, speculative_dt] = activity;
    auto measure = [&](const char* name, auto&& operation) {
        return tyloi::ops::measure(name, x.device(), std::forward<decltype(operation)>(operation));
    };
    const auto project = [&](const DenseTensor& input, const ::tyloi::Tensor& weight) {
        return tyloi::ops::project(::tyloi::Tensor(input), weight).dense();
    };
    auto& state = mixer.view();
    const int64_t B = x.size(0), T = x.size(1), H = x.size(2);
    const int64_t heads = mamba_heads;
    const int64_t head_dim = mamba_head_dim;
    const int64_t groups = mamba_groups;
    const int64_t state_width = ssm_state_size;
    const auto [inner, conv_width] = mamba_widths(heads, head_dim, groups, state_width, conv_kernel);
    const int64_t projection_width = conv_width + inner + heads;
    const auto f32 = ::tyloi::TensorOptions()
                         .device(::tyloi::kCUDA)
                         .dtype(::tyloi::kFloat32);
    if (!mixer.defined()) {
        state = {
            ::tyloi::cuda::zeros({B, conv_kernel - 1, conv_width}, f32),
            ::tyloi::cuda::zeros({B, heads, head_dim, state_width}, f32), false};
    }
    if (!(state.convolution.size(0) == B &&
                          state.convolution.size(1) == conv_kernel - 1 &&
                          state.convolution.size(2) == conv_width &&
                          state.recurrent.size(0) == B && state.recurrent.size(1) == heads &&
                          state.recurrent.size(2) == head_dim &&
                          state.recurrent.size(3) == state_width))
        throw std::runtime_error("mamba state geometry changed");
    std::optional<DenseTensor> empty_bias;
    const auto& bias = conv_bias_value && conv_bias_value.defined()
                          ? conv_bias_value.dense()
                          : empty_bias.emplace(::tyloi::cuda::empty({0}, f32));
    auto xn = measure("mamba.norm", [&] {
        auto normalized = tyloi::ops::rms_norm(
            ::tyloi::Tensor(x.reshape({B * T, H})), mixer_norm, rms_norm_eps, 0.0);
        return tyloi::ops::reshape(normalized, {B, T, H}).dense();
    });
    auto mixed = selective_state_attention<DenseTensor>(
                true,
                [&]() {
                    auto projected = measure("mamba.in_proj", [&] {
                        return project(xn, in_proj).to(::tyloi::kFloat32);
                    });
                    if (!(projected.size(-1) == projection_width))
                        throw std::runtime_error("mamba fused projection width disagrees with config");
                    auto gate = projected.narrow(2, 0, inner).contiguous();
                    auto xbc = projected.narrow(2, inner, conv_width).contiguous();
                    auto dt = projected.narrow(2, inner + conv_width, heads).contiguous();
                    if (mixer.pending()) {
                        speculative_xbc = xbc;
                        speculative_dt = dt;
                    }
                    return std::array<DenseTensor, 3>{std::move(gate), std::move(xbc), std::move(dt)};
                },
                [&](const std::array<DenseTensor, 3>& projected) {
                    const auto& xbc = projected[1];
                    auto convolved = measure("mamba.conv", [&] {
                        const auto& conv_weight = conv_weight_value.dense();
                        if (T == 1)
                            return ssm_conv_silu_decode_cuda(state.convolution.dense(), xbc, conv_weight,
                                                             bias);
                        auto conv_input = ::tyloi::cuda::cat({state.convolution.dense(), xbc}, 1);
                        state.convolution.dense().copy_(next_convolution_state(conv_input, conv_kernel));
                        return ssm_conv_silu_cuda(conv_input, conv_weight, bias, T);
                    });
                    auto x = convolved.narrow(2, 0, inner)
                                 .reshape({B, T, heads, head_dim})
                                 .contiguous();
                    auto b = convolved.narrow(2, inner, groups * state_width)
                                 .reshape({B, T, groups, state_width})
                                 .contiguous();
                    auto c = convolved.narrow(2, inner + groups * state_width, groups * state_width)
                                 .reshape({B, T, groups, state_width})
                                 .contiguous();
                    return std::array<DenseTensor, 3>{std::move(x), std::move(b), std::move(c)};
                },
                [&](const std::array<DenseTensor, 3>& signals, const DenseTensor& dt) {
                    return measure("mamba.scan", [&] {
                        const auto& dt_bias = dt_bias_value.dense();
                        const auto& a_log = a_log_value.dense();
                        const auto& d = d_value.dense();
                        if (T == 1) {
                            auto y = selective_state_scan_decode_cuda(
                                state.recurrent.dense(), signals[0].select(1, 0).contiguous(),
                                dt.select(1, 0).contiguous(), dt_bias, a_log,
                                signals[1].select(1, 0).contiguous(),
                                signals[2].select(1, 0).contiguous(), d, time_step_limit_lo,
                                time_step_limit_hi);
                            return std::array<DenseTensor, 2>{y.unsqueeze(1), DenseTensor()};
                        }
                        auto scanned = selective_state_scan_prefill_cuda(
                            signals[0], dt, dt_bias, a_log, signals[1], signals[2], d,
                            state.recurrent.dense(), time_step_limit_lo, time_step_limit_hi);
                        return std::array<DenseTensor, 2>{std::move(scanned[0]), std::move(scanned[1])};
                    });
                },
                [&](DenseTensor scanned, DenseTensor gate) {
                    return measure("mamba.gated_norm", [&] {
                        const auto& scan_norm = scan_norm_value.dense();
                        return grouped_gated_rms_norm_cuda(
                                   scanned.reshape({B * T, inner}),
                                   gate.reshape({B * T, inner}), scan_norm,
                                   inner / groups, rms_norm_eps)
                            .reshape({B, T, inner});
                    });
                },
                [&](DenseTensor normalized) {
                    return measure(
                        "mamba.out_proj",
                        [&] { return project(normalized, out_proj); });
                },
                [&](const DenseTensor& final_state) {
                    if (final_state.defined())
                        state.recurrent.dense().copy_(final_state);
                });
    xn = {};
    auto rr = x.reshape({-1, H});
    auto mm = mixed.reshape({-1, H});
    if (mm.scalar_type() != rr.scalar_type())
        mm = mm.to(rr.scalar_type()).contiguous();
    return tyloi::ops::add_residual(::tyloi::Tensor(rr), ::tyloi::Tensor(mm)).dense()
        .reshape({B, T, H});
}

static void clear_speculative(MambaState& activity) noexcept {
    activity.speculative_xbc = DenseTensor();
    activity.speculative_dt = DenseTensor();
    activity.mixer.commit();
}

static void replay_recurrent(const Mamba& weights, MambaState& activity, int64_t retained_tokens) {
    const auto& [layer, mamba_heads, mamba_head_dim, ssm_state_size, mamba_groups, conv_kernel,
                 rms_norm_eps, time_step_limit_lo, time_step_limit_hi, mixer_norm, in_proj,
                 conv_weight_value, conv_bias_value, a_log_value, d_value, dt_bias_value, scan_norm, out_proj] = weights;
    auto& [mixer, speculative_xbc, speculative_dt] = activity;
    if (!(retained_tokens > 0 &&
                          speculative_xbc.defined() && speculative_dt.defined() &&
                          retained_tokens <= speculative_xbc.size(1) &&
                          retained_tokens <= speculative_dt.size(1)))
        throw std::runtime_error("invalid mamba recurrent replay");
    auto& state = mixer.view();
    const int64_t B = speculative_xbc.size(0);
    const int64_t inner = mamba_heads * mamba_head_dim;
    const int64_t groups = mamba_groups;
    const int64_t state_width = ssm_state_size;
    const auto xbc = speculative_xbc.narrow(1, 0, retained_tokens).contiguous();
    const auto dt = speculative_dt.narrow(1, 0, retained_tokens).contiguous();
    std::optional<DenseTensor> empty_bias;
    const auto& bias = conv_bias_value && conv_bias_value.defined()
                          ? conv_bias_value.dense()
                          : empty_bias.emplace(::tyloi::cuda::empty(
                                {0}, ::tyloi::TensorOptions()
                                         .device(::tyloi::kCUDA)
                                         .dtype(::tyloi::kFloat32)));
    auto conv_input = ::tyloi::cuda::cat({state.convolution.dense(), xbc}, 1);
    state.convolution.dense().copy_(next_convolution_state(conv_input, conv_kernel));
    const auto& conv_weight = conv_weight_value.dense();
    auto convolved = ssm_conv_silu_cuda(conv_input, conv_weight, bias, retained_tokens);
    auto x = convolved.narrow(2, 0, inner)
                 .reshape({B, retained_tokens, mamba_heads, mamba_head_dim})
                 .contiguous();
    auto b = convolved.narrow(2, inner, groups * state_width)
                 .reshape({B, retained_tokens, groups, state_width})
                 .contiguous();
    auto c = convolved.narrow(2, inner + groups * state_width, groups * state_width)
                 .reshape({B, retained_tokens, groups, state_width})
                 .contiguous();
    const auto& dt_bias = dt_bias_value.dense();
    const auto& a_log = a_log_value.dense();
    const auto& d = d_value.dense();
    auto scanned = selective_state_scan_prefill_cuda(x, dt, dt_bias, a_log, b, c, d,
                                                     state.recurrent.dense(), time_step_limit_lo,
                                                     time_step_limit_hi);
    state.recurrent.dense().copy_(scanned[1]);
}

static void rollback_speculative(const Mamba& weights, MambaState& activity, int64_t keep_position) {
    auto& mixer = activity.mixer;
    try {
        const int64_t retained = mixer.rewind(keep_position);
        // Only the convolution and scan states are replayed; the normalized
        // output and the projection are not recomputed.
        replay_recurrent(weights, activity, retained);
        clear_speculative(activity);
    } catch (...) {
        mixer.abort();
        clear_speculative(activity);
        throw;
    }
}

static DenseTensor moe_forward(const Moe& weights, DenseTensor x) {
    const auto& [layer, rms_norm_eps, ffn_norm, ffn] = weights;
    const int64_t B = x.size(0), T = x.size(1), H = x.size(2);
    auto measure = [&](const char* name, auto&& operation) {
        return tyloi::ops::measure(name, x.device(), std::forward<decltype(operation)>(operation));
    };
    auto xn = measure("moe.norm", [&] {
        auto normalized = tyloi::ops::rms_norm(
            ::tyloi::Tensor(x.reshape({B * T, H})), ffn_norm, rms_norm_eps, 0.0);
        return tyloi::ops::reshape(normalized, {B, T, H}).dense();
    });
    auto mixed = measure("moe.ffn", [&] {
        return tyloi::models::feed_forward(ffn, ::tyloi::Tensor(xn.reshape({B * T, H}))).dense().reshape({B, T, H});
    });
    xn = {};
    auto rr = x.reshape({-1, H});
    auto mm = mixed.reshape({-1, H});
    if (mm.scalar_type() != rr.scalar_type())
        mm = mm.to(rr.scalar_type()).contiguous();
    return tyloi::ops::add_residual(::tyloi::Tensor(rr), ::tyloi::Tensor(mm)).dense()
        .reshape({B, T, H});
}

static DenseTensor attention_residual(DenseTensor residual, DenseTensor attention_output,
                                 int64_t batch, int64_t tokens, int64_t hidden) {
    auto rr = residual.reshape({-1, hidden});
    auto aa = attention_output.reshape({-1, hidden});
    return tyloi::ops::measure("attention.residual", residual.device(), [&] {
        return tyloi::ops::add_residual(::tyloi::Tensor(rr), ::tyloi::Tensor(aa),
            tyloi::ops::ResidualMode::configured).dense()
            .reshape({batch, tokens, hidden});
    });
}

static DenseTensor normalize_ids(Collectives& collectives, int primary, DenseTensor ids) {
    if (!(ids.dim() == 1 || ids.dim() == 2))
        throw std::runtime_error("token IDs must have shape [tokens] or [batch,tokens]");
    if (ids.dim() == 1) ids = ids.unsqueeze(0);
    if (!(ids.size(0) > 0 && ids.size(1) > 0))
        throw std::runtime_error("token IDs must not be empty");
    return collectives.copy(ids.to(::tyloi::kInt64), primary).contiguous();
}

::tyloi::Tensor Model::embedding(const tyloi::Tensor& ids, int primary) const {
    if (!(ids.dim() == 1 || ids.dim() == 2))
        throw std::runtime_error("token IDs must have shape [tokens] or [batch,tokens]");
    auto shaped = ids.dim() == 1 ? tyloi::Tensor(tyloi::ops::unsqueeze(ids, 0)) : tyloi::Tensor{};
    const auto& input = shaped ? shaped : ids;
    if (!(input.size(0) > 0 && input.size(1) > 0))
        throw std::runtime_error("token IDs must not be empty");
    auto normalized = tyloi::ops::contiguous(tyloi::ops::copy(
        tyloi::ops::cast(input, tyloi::ScalarType::int64),
        tyloi::Device{tyloi::DeviceType::cuda, primary}));
    return tyloi::ops::measure("model.embed", normalized.device(), [&] {
        return tyloi::ops::embedding(normalized, embed);
    });
}

::tyloi::Tensor Model::normalize(const ::tyloi::Tensor& hidden, std::int64_t batch, std::int64_t tokens) const {
    auto shaped = tyloi::ops::reshape(hidden, {batch, tokens, metadata.hidden_size});
    return tyloi::ops::measure("model.output_norm", shaped.device(), [&] {
        return tyloi::ops::rms_norm(shaped, output_norm, metadata.rms_norm_eps, metadata.norm_weight_offset);
    });
}
::tyloi::Tensor Model::softcap(const ::tyloi::Tensor& value) const {
    return tyloi::ops::softcap(value, metadata.final_logit_softcapping);
}
::tyloi::Tensor Model::logits(const ::tyloi::Tensor& hidden, bool capped, tyloi::models::LogitPrecision precision) const {
    auto projection_input = precision == tyloi::models::LogitPrecision::model
        ? tyloi::ops::contiguous(tyloi::ops::cast(hidden, tyloi::kFloat16)) : hidden;
    auto value = tyloi::ops::measure("model.lm_head", hidden.device(), [&] {
        return tyloi::ops::project(projection_input, lm_head);
    });
    return capped ? softcap(value) : value;
}

bool Model::supports_speculation() const noexcept {
    return nemotron_h::supports_speculation(*this);
}

bool supports_speculation(const Model& model) noexcept {
    return !model.layers.empty() &&
           std::all_of(model.layers.begin(), model.layers.end(), [](const Layer& layer) {
               const auto* full = std::get_if<::tyloi::models::FullAttention>(&layer.weights);
               return full == nullptr || !full->sliding;
           });
}

DenseTensor forward_layer(const Layer& layer, LayerState& state, DenseTensor input,
                     const ::tyloi::models::AttentionStep& step, std::int64_t confirmed,
                     const tyloi::models::ForwardOptions& mode) {
    MfqCudaGuard guard(layer.device);
    if (const auto* mamba = std::get_if<Mamba>(&layer.weights)) {
        auto& activity = std::get<MambaState>(state);
        const auto run = [&] {
            return mamba_forward(*mamba, activity, std::move(input));
        };
        if (confirmed == 0) return run();
        if (!(input.is_cuda() && !activity.mixer.pending() && confirmed > 0 &&
                               confirmed < input.size(1) && activity.mixer.defined()))
            throw std::runtime_error("invalid Nemotron-H speculative mamba transaction");
        activity.mixer.begin(step.cache_position, confirmed, input.size(1));
        try {
            return run();
        } catch (...) {
            activity.mixer.abort();
            clear_speculative(activity);
            throw;
        }
    }
    if (const auto* moe = std::get_if<Moe>(&layer.weights))
        return moe_forward(*moe, std::move(input));
    const auto& attention = std::get<::tyloi::models::FullAttention>(layer.weights);
    auto& cache = std::get<tyloi::state::KvView>(state);
    const auto B = input.size(0), T = input.size(1), H = input.size(2);
    if (!(confirmed == 0 || !attention.sliding))
        throw std::runtime_error("block does not support speculative verification");
    const auto capacity = attention.sliding ? attention.attention_window
        : (mode.kv_capacity > 0 ? std::max<std::int64_t>(step.cache_position + T, mode.kv_capacity)
                                : attention.max_position_embeddings);
    if (!cache.defined())
        cache = tyloi::state::allocate_kv(B, attention.kv_heads, capacity,
                        attention.attention_head_dim, attention.sliding,
                        input.device(), attention.official_bf16 ? ::tyloi::kBFloat16 :
                        ::tyloi::kFloat16, attention.kv_quantization);
    cache.quantization = attention.kv_quantization;
    auto output = attention.forward(::tyloi::Tensor(std::move(input)), step,
        cache, attention.attention_rope,
        attention.layer == mode.trace_layer ? mode.trace : nullptr);
    return attention_residual(output[0].dense(), output[1].dense(), B, T, H);
}

::tyloi::Tensor Model::forward(tyloi::models::Input input, tyloi::models::State& state_value,
                               const tyloi::models::ForwardOptions& mode) const {
    if (input.suffix) throw std::invalid_argument("Nemotron-H does not support speculative suffix forwarding");
    auto& state = dynamic_cast<State&>(state_value);
    MfqCudaGuard guard(mode.primary);
    auto ids = input.ids.dim() == 1 ? tyloi::ops::unsqueeze(input.ids, 0) : input.ids;
    if (!(ids.dim() == 2 && ids.size(0) > 0 && ids.size(1) > 0))
        throw std::runtime_error("token IDs must have shape [tokens] or [batch,tokens]");
    ids = tyloi::ops::contiguous(tyloi::ops::cast(ids, tyloi::kInt64, tyloi::Device(tyloi::kCUDA, mode.primary)));
    auto embeddings = input.embeddings ? input.embeddings : embedding(ids, mode.primary);
    const auto B = ids.size(0), T = ids.size(1);
    if (!(embeddings.dim() == 3 && embeddings.size(0) == B &&
        embeddings.size(1) == T && embeddings.size(2) == metadata.hidden_size))
        throw std::runtime_error("inputs_embeds shape must match [batch,tokens,hidden_size]");
    if (!(state.speculative_start < 0))
        throw std::runtime_error("commit or roll back the pending speculative pass before forwarding");
    if (!(input.confirmed >= 0 &&
        (input.confirmed == 0 || (input.confirmed < T && B == 1 && state.cache_pos > 0 &&
        !input.positions && !input.cache_positions && supports_speculation()))))
        throw std::runtime_error("unsupported speculative backbone geometry");
    if (input.confirmed > 0) {
        if (!(state.cache_pos + T <= metadata.max_position_embeddings))
            throw std::runtime_error("speculative pass exceeds context capacity");
        state.speculative_start = state.cache_pos;
        state.speculative_confirmed = input.confirmed;
    }
    if (state.cache_pos == 0) state.reset(B);
    const tyloi::Device primary(tyloi::kCUDA, mode.primary);
    const auto positions = [&](const tyloi::Tensor& value) {
        return tyloi::ops::contiguous(tyloi::ops::cast(value, tyloi::kInt64, primary));
    };
    auto physical = input.cache_positions ? positions(input.cache_positions) :
        tyloi::ops::arange(state.cache_pos, state.cache_pos + T, primary);
    auto semantic = input.positions ? positions(input.positions) :
        (state.decode_position_delta == 0 ? physical : tyloi::ops::add(physical, state.decode_position_delta));
    if (!((physical.dim() == 1 && physical.numel() == T) ||
        (physical.dim() == 2 && physical.size(0) == B && physical.size(1) == T)))
        throw std::runtime_error("cache_positions must have shape [tokens] or [batch,tokens]");
    if (!((semantic.dim() == 1 && semantic.size(0) == T) ||
        (semantic.dim() == 2 && semantic.size(0) == B && semantic.size(1) == T)))
        throw std::runtime_error("position_ids must have shape [tokens] or [batch,tokens]");
    if (!input.lengths && state.cache_pos > 0 && T == 1) {
        const std::array<std::int64_t, 1> shape{B};
        input.lengths = tyloi::ops::full(shape, state.cache_pos + 1, primary);
    }
    ::tyloi::models::AttentionStep step{semantic, input.lengths, input.cache_positions ? physical : tyloi::Tensor{},
        state.cache_pos, input.kv_length, input.attention_parts};
    auto hidden = tyloi::ops::contiguous(tyloi::ops::copy(embeddings, primary));
    const auto trace = [&](const tyloi::Tensor& value) {
        if (input.trace) input.trace->push_back(tyloi::ops::clone(
            tyloi::ops::cast(tyloi::ops::copy(value, primary), tyloi::kFloat32)));
    };
    trace(hidden);
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& layer = layers[index];
        MfqCudaGuard layer_guard(layer.device);
        const tyloi::Device device(tyloi::kCUDA, layer.device);
        auto local = step;
        local.positions = tyloi::ops::copy(step.positions, device);
        if (step.sequence_lengths) local.sequence_lengths = tyloi::ops::copy(step.sequence_lengths, device);
        if (step.cache_positions) local.cache_positions = tyloi::ops::copy(step.cache_positions, device);
        hidden = forward_layer(layer, state.layers[index], tyloi::ops::copy(hidden, device).dense(),
                               local, input.confirmed, mode);
        trace(hidden);
    }
    if (!input.positions || input.advance) state.cache_pos += T;
    hidden = tyloi::ops::copy(hidden, primary);
    auto finalized = normalize(hidden, B, T);
    if (input.raw_hidden) *input.raw_hidden = finalized;
    return finalized;
}


template <class MambaWeights> void convert_mamba_weights(MambaWeights& block) {
    block.conv_weight = std::make_shared<DenseTensor>(block.conv_weight.dense().to(::tyloi::kFloat32).contiguous());
    block.a_log = std::make_shared<DenseTensor>(block.a_log.dense().to(::tyloi::kFloat32).contiguous());
    block.d = std::make_shared<DenseTensor>(block.d.dense().to(::tyloi::kFloat32).contiguous());
    block.dt_bias = std::make_shared<DenseTensor>(block.dt_bias.dense().to(::tyloi::kFloat32).contiguous());
    block.scan_norm = std::make_shared<DenseTensor>(block.scan_norm.dense().to(::tyloi::kFloat32).contiguous());
    if (block.conv_bias && block.conv_bias.defined())
        block.conv_bias = std::make_shared<DenseTensor>(block.conv_bias.dense().to(::tyloi::kFloat32).contiguous());
}

void validate_components(const tyloi::ModelGraph& graph) {
    for (const auto& component : graph.components)
        if (component.kind != "text" && component.kind != "vision" && component.kind != "predictor")
            throw std::runtime_error("Nemotron-H CUDA does not support component: " + component.kind);
    if (const auto* vision = graph.component("vision"); vision &&
        (vision->tensor_root != "vision" || vision->implementation != "radio" ||
         vision->input_contract != tyloi::kRadioCpeInputContract || !vision->position_policy.empty()))
        throw std::runtime_error(
            "Nemotron-H CUDA vision requires the radio/radio_cpe vision component");
    if (const auto* predictor = graph.component("predictor"); predictor &&
        (predictor->tensor_root != "predictor" || predictor->implementation != "nemotron_h_mtp"))
        throw std::runtime_error(
            "Nemotron-H CUDA multi-token prediction requires the nemotron_h_mtp predictor "
            "implementation under the predictor tensor root");
}

Layer load_layer(const ::tyloi::weights::Loader& weights,
                 const Config& config, int layer, const std::string& type,
                 tyloi::models::DenseFfnRole role, std::string_view tensor_root) {
    MfqCudaGuard guard(weights.placement.target.index);
    Layer result;
    result.device = weights.placement.target.index;
    TransformerWeightLoader loader{weights};
    switch (Config::mixer_kind(type)) {
        case tyloi::models::nemotron_h::MixerKind::linear_attention: {
            auto& mamba = result.weights.emplace<Mamba>();
            tyloi::models::nemotron_h::load_linear_attention(mamba, loader, config, layer, tensor_root);
            convert_mamba_weights(mamba);
            break;
        }
        case tyloi::models::nemotron_h::MixerKind::full_attention: {
            auto& attention = result.weights.emplace<::tyloi::models::FullAttention>();
            attention.kv_quantization = cuda_kv_quantization();
            tyloi::models::nemotron_h::load_attention(attention, loader, config, layer, tensor_root);
            break;
        }
        case tyloi::models::nemotron_h::MixerKind::moe: {
            auto& moe = result.weights.emplace<Moe>();
            tyloi::models::nemotron_h::load_moe(moe, loader, config, layer, tensor_root);
            break;
        }
        case tyloi::models::nemotron_h::MixerKind::mlp: {
            auto& moe = result.weights.emplace<Moe>();
            tyloi::models::nemotron_h::load_dense_mlp(moe, loader, config, layer, tensor_root);
            auto& ffn = std::get<tyloi::models::Mlp>(moe.ffn);
            ffn = tyloi::models::assemble_mlp(weights, std::move(ffn), role);
            break;
        }
    }
    return result;
}

Model read(std::shared_ptr<const tyloi::ModelSource> source, std::string_view definition,
           std::int64_t context) {
    ::tyloi::models::validate_model_source(*source);
    Model model;
    model.source = std::move(source);
    model.graph = tyloi::models::graph(*model.source);
    if (!(model.graph.backbone == "nemotron_h"))
        throw std::runtime_error("model backbone does not match the requested causal model");
    tyloi::models::nemotron_h::load_config(definition, model.graph, model.config, model.metadata);
    validate_components(model.graph);
    if (!(model.config.num_hidden_layers == model.graph.topology.text_layers))
        throw std::runtime_error("model graph/config text-layer topology mismatch");
    if (context > 0) {
        if (!(context <= model.metadata.max_position_embeddings))
            throw std::runtime_error("--ctx-size exceeds max_position_embeddings");
        model.config.max_position_embeddings = context;
        model.metadata.max_position_embeddings = context;
    }
    return model;
}

void load(Model& model, const ::tyloi::weights::Loader& weights,
          LayerPlacementConfig& placement, int gpu_layers, bool expert_parallel,
          bool load_layers, bool load_input_output) {
    const auto& config = model.config;
    if (expert_parallel && config.num_routed_experts <= 0)
        throw std::runtime_error("--expert-parallel requires a model with routed experts");
    placement.prepare(config.num_hidden_layers);
    model.primary = placement.primary_device();
    const int cpu_layers = gpu_layers < 0 ? 0 :
        static_cast<int>(std::max<int64_t>(config.num_hidden_layers - gpu_layers, 0));
    if (cpu_layers > 0) {
        if (weights.placement.tensor.enabled() || expert_parallel || placement.enabled())
            throw std::runtime_error(
                "--n-gpu-layers cannot be combined with tensor/expert/layer parallelism");
        throw std::runtime_error("--n-gpu-layers currently supports dense Qwen-style blocks only");
    }
    MfqCudaGuard guard(placement.primary_device());
    if (load_input_output) {
        const bool separate = !config.tie_word_embeddings && weights.has("model.output.weight");
        model.embed = weights.embedding("model.token_embedding.weight", separate);
        model.output_norm = weights.tensor("model.output_norm.weight");
        model.lm_head = separate ? weights.weight("model.output.weight", TensorParallelAxis::Output)
            : weights.placement.tensor.enabled()
                ? weights.weight("model.token_embedding.weight", TensorParallelAxis::Output)
                : model.embed;
        if (load_layers) {
            model.layers.reserve(static_cast<std::size_t>(config.num_hidden_layers));
            for (int index = 0; index < config.num_hidden_layers; ++index) {
                const auto progress = weights.track_layer(index, config.num_hidden_layers);
                const int device = placement.device_for_layer(index);
                MfqCudaGuard layer_guard(device);
                const auto& type = model.metadata.layer_types.at(static_cast<std::size_t>(index));
                std::cerr << "loading layer " << index << ' ' << type << " CUDA" << std::endl;
                model.layers.push_back(load_layer(weights.for_layer(::tyloi::Device(::tyloi::kCUDA, device)),
                                                  config, index, type,
                                                  tyloi::models::DenseFfnRole::target_layer));
            }
        }
    } else {
        if (load_layers) throw std::invalid_argument("streamed model setup requires deferred blocks");
        model.output_norm = weights.tensor("model.output_norm.weight");
    }
}

State::State(const Model& model) : layers(model.layers.size()), model_(&model) {
    layout_.reserve(model.layers.size());
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& layer = model.layers[index];
        if (const auto* mamba = std::get_if<Mamba>(&layer.weights)) {
            layout_.push_back({layer.device, MambaLayout{mamba->mamba_heads, mamba->mamba_head_dim,
                mamba->ssm_state_size, mamba->mamba_groups, mamba->conv_kernel
                , mamba
                }});
            layers[index].emplace<MambaState>();
        } else if (const auto* full = std::get_if<::tyloi::models::FullAttention>(&layer.weights)) {
            layout_.push_back({layer.device, FullLayout{full->kv_heads, full->attention_head_dim,
                full->sliding ? full->attention_window : full->max_position_embeddings,
                full->sliding, full->official_bf16 ? ::tyloi::kBFloat16 :
                ::tyloi::kFloat16, full->kv_quantization}});
            layers[index].emplace<tyloi::state::KvView>();
        } else {
            layout_.push_back({layer.device, std::monostate{}});
        }
    }
}

void State::preallocate() {
    if (!::tyloi::cuda::options::kv_vram_preallocated()) return;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto* cache = std::get_if<tyloi::state::KvView>(&layers[index]);
        if (cache == nullptr || cache->defined()) continue;
        const auto& layer = layout_[index];
        const auto& full = std::get<FullLayout>(layer.mixer);
        MfqCudaGuard guard(layer.device);
        *cache = tyloi::state::allocate_kv(1, full.heads, full.capacity,
            full.head_dim, full.sliding,
            ::tyloi::Device(::tyloi::kCUDA, layer.device),
            full.dtype, full.quantization);
    }
}

std::vector<std::pair<tyloi::Device, std::size_t>> State::preallocate_growth() const {
    if (!::tyloi::cuda::options::kv_vram_preallocated()) return {};
    std::vector<std::pair<tyloi::Device, std::size_t>> result;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto* cache = std::get_if<tyloi::state::KvView>(&layers[index]);
        if (!cache || cache->defined()) continue;
        const auto& layer = layout_[index];
        const auto& full = std::get<FullLayout>(layer.mixer);
        const tyloi::Device device(tyloi::kCUDA, layer.device);
        const auto bytes = tyloi::state::kv_bytes(1, full.heads, full.capacity,
            full.head_dim, full.sliding, full.dtype, full.quantization);
        auto entry = std::find_if(result.begin(), result.end(),
            [device](const auto& value) { return value.first == device; });
        if (entry == result.end()) result.emplace_back(device, bytes);
        else {
            if (entry->second > std::numeric_limits<std::size_t>::max() - bytes)
                throw std::overflow_error("Nemotron-H preallocation byte count overflow");
            entry->second += bytes;
        }
    }
    return result;
}

void State::reset(std::int64_t next_batch) {
    cache_pos = decode_position_delta = 0;
    speculative_start = -1;
    speculative_confirmed = 0;
    batch = next_batch;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        MfqCudaGuard guard(layout_[index].device);
        if (auto* cache = std::get_if<tyloi::state::KvView>(&layers[index])) {
            if (cache->defined() && cache->batch != next_batch) *cache = {};
        } else if (auto* mamba = std::get_if<MambaState>(&layers[index])) {
            mamba->speculative_xbc = DenseTensor();
            mamba->speculative_dt = DenseTensor();
            mamba->mixer.reset(next_batch);
        }
    }
}

void State::commit_speculative() {
    if (!(speculative_start >= 0))
        throw std::runtime_error("no speculative transaction");
    for (std::size_t index = 0; index < layers.size(); ++index) {
        MfqCudaGuard guard(layout_[index].device);
        if (auto* mamba = std::get_if<MambaState>(&layers[index]))
            clear_speculative(*mamba);
    }
    speculative_start = -1;
    speculative_confirmed = 0;
}

std::vector<std::pair<tyloi::Device, std::size_t>> State::growth(
        const tyloi::models::Input& input, const tyloi::models::ForwardOptions& options) const {
    const auto [input_batch, tokens] = input.shape();
    if (input.suffix || input_batch != batch || input.confirmed < 0 ||
        (input.confirmed > 0 && (input.confirmed >= tokens || batch != 1 || cache_pos <= 0 ||
                                 input.positions || input.cache_positions)) ||
        batch <= 0 || tokens <= 0 || cache_pos < 0 || speculative_start >= 0)
        throw std::invalid_argument("invalid Nemotron-H state allocation request");
    if (cache_pos > std::numeric_limits<std::int64_t>::max() - tokens)
        throw std::overflow_error("Nemotron-H state position overflow");
    const auto end = cache_pos + tokens;
    std::vector<std::pair<tyloi::Device, std::size_t>> result;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& layout = layout_[index];
        if (layout.device < 0) throw std::invalid_argument("invalid Nemotron-H state device");
        const tyloi::Device device(tyloi::kCUDA, layout.device);
        std::size_t bytes = 0;
        if (const auto* full = std::get_if<FullLayout>(&layout.mixer)) {
            if (input.confirmed > 0 && full->sliding)
                throw std::invalid_argument("Nemotron-H sliding attention cannot verify speculative tokens");
            if (std::get<tyloi::state::KvView>(layers[index]).defined()) continue;
            const auto capacity = full->sliding ? full->capacity :
                (options.kv_capacity > 0 ? std::max(end, options.kv_capacity) : full->capacity);
            bytes = tyloi::state::kv_bytes(batch, full->heads, capacity, full->head_dim,
                                          full->sliding, full->dtype, full->quantization);
        } else if (const auto* mamba = std::get_if<MambaLayout>(&layout.mixer)) {
            const auto& mixer = std::get<MambaState>(layers[index]).mixer;
            if (mixer.pending()) throw std::invalid_argument("Nemotron-H speculative state is pending");
            const auto [inner, width] = mamba_widths(mamba->heads, mamba->head_dim,
                                                    mamba->groups, mamba->state_size, mamba->conv_kernel);
            (void)inner;
            if (mixer.defined() && input.confirmed == 0) continue;
            if (input.confirmed > 0 && !mixer.defined())
                throw std::invalid_argument("Nemotron-H verification requires existing mamba state");
            const std::array<std::int64_t, 3> conv{batch, mamba->conv_kernel - 1, width};
            const std::array<std::int64_t, 4> recurrent{batch, mamba->heads, mamba->head_dim, mamba->state_size};
            bytes = tyloi::make_contiguous_view(nullptr, conv, tyloi::kFloat32, device).nbytes();
            const auto recurrent_bytes = tyloi::make_contiguous_view(nullptr, recurrent, tyloi::kFloat32, device).nbytes();
            if (bytes > std::numeric_limits<std::size_t>::max() - recurrent_bytes)
                throw std::overflow_error("Nemotron-H state byte count overflow");
            bytes += recurrent_bytes;
            if (input.confirmed > 0) {
                const std::array<std::int64_t, 3> xbc{batch, tokens, width};
                const std::array<std::int64_t, 3> dt{batch, tokens, mamba->heads};
                for (const auto value : {tyloi::make_contiguous_view(nullptr, xbc, tyloi::kFloat32, device).nbytes(),
                                         tyloi::make_contiguous_view(nullptr, dt, tyloi::kFloat32, device).nbytes()}) {
                    if (bytes > std::numeric_limits<std::size_t>::max() - value)
                        throw std::overflow_error("Nemotron-H state byte count overflow");
                    bytes += value;
                }
            }
        } else continue;
        auto entry = std::find_if(result.begin(), result.end(),
                                  [device](const auto& item) { return item.first == device; });
        if (entry == result.end()) result.emplace_back(device, bytes);
        else {
            if (entry->second > std::numeric_limits<std::size_t>::max() - bytes)
                throw std::overflow_error("Nemotron-H state byte count overflow");
            entry->second += bytes;
        }
    }
    return result;
}

void State::rollback_speculative(std::int64_t accepted) {
    if (!(speculative_start >= 0 && accepted >= 0))
        throw std::runtime_error("no speculative transaction");
    const auto keep = speculative_start + speculative_confirmed + accepted;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto* activity = std::get_if<MambaState>(&layers[index]);
        if (!activity) continue;
        MfqCudaGuard guard(layout_[index].device);
        nemotron_h::rollback_speculative(*std::get<MambaLayout>(layout_[index].mixer).weights, *activity, keep);
    }
    cache_pos = keep;
    speculative_start = -1;
    speculative_confirmed = 0;
}

std::vector<::tyloi::Tensor> State::storage() const {
    std::vector<::tyloi::Tensor> result;
    for (const auto& value : images.storage())
        if (value.defined()) result.push_back(value);
    const auto append = [&result](const ::tyloi::Tensor& tensor) {
        if (tensor && tensor.defined()) result.push_back(tensor);
    };
    for (const auto& layer : layers) {
        if (const auto* cache = std::get_if<tyloi::state::KvView>(&layer)) {
            if (cache->paged()) {
                append(cache->key_chunk_ptrs);
                append(cache->value_chunk_ptrs);
                append(cache->page_table);
            } else {
                append(cache->physical_key);
                append(cache->physical_value);
            }
        } else if (const auto* mamba = std::get_if<MambaState>(&layer)) {
            append(mamba->mixer.view().convolution);
            append(mamba->mixer.view().recurrent);
        }
    }
    return result;
}

std::vector<::tyloi::Tensor*> State::graph_state() {
    std::vector<::tyloi::Tensor*> result;
    for (auto& layer : layers) {
        auto* mamba = std::get_if<MambaState>(&layer);
        if (mamba == nullptr) continue;
        if (!(!mamba->mixer.pending() && mamba->mixer.defined()))
            throw std::runtime_error("decode warmup requires confirmed mamba state");
        result.push_back(&mamba->mixer.view().convolution);
        result.push_back(&mamba->mixer.view().recurrent);
    }
    return result;
}

TextSessionStateKind State::text_session_state_kind() const {
    if (layers.empty() || layers.size() != layout_.size()) return TextSessionStateKind::Unsupported;
    bool all_full = true;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& mixer = layout_[index].mixer;
        if (std::holds_alternative<FullLayout>(mixer) && std::holds_alternative<tyloi::state::KvView>(layers[index]))
            continue;
        all_full = false;
        if ((std::holds_alternative<MambaLayout>(mixer) &&
             std::holds_alternative<MambaState>(layers[index])) ||
            (std::holds_alternative<std::monostate>(mixer) &&
             std::holds_alternative<std::monostate>(layers[index])))
            continue;
        return TextSessionStateKind::Unsupported;
    }
    return all_full ? TextSessionStateKind::FullAttention : TextSessionStateKind::HybridAttention;
}

bool State::supports_text_session_state() const {
    return text_session_state_kind() != TextSessionStateKind::Unsupported;
}

bool State::supports_paged_text_session_state() const {
    return text_session_state_kind() == TextSessionStateKind::FullAttention &&
           std::all_of(layout_.begin(), layout_.end(), [](const Layout& layer) {
               return !std::get<FullLayout>(layer.mixer).sliding;
           });
}

TextSessionState State::capture_text_session_state(const std::vector<std::int64_t>& tokens) const {
    const auto kind = text_session_state_kind();
    if (kind == TextSessionStateKind::Unsupported)
        throw std::runtime_error("text session state is unsupported by this block layout");
    if (cache_pos <= 0 || static_cast<std::size_t>(cache_pos) != tokens.size())
        throw std::runtime_error("text session token count does not match the model cache");
    TextSessionState saved;
    saved.tokens = tokens;
    saved.cache_pos = cache_pos;
    saved.decode_position_delta = decode_position_delta;
    if (kind == TextSessionStateKind::FullAttention) {
        saved.payload = std::vector<KvSnapshot>{};
        auto& snapshots = std::get<std::vector<KvSnapshot>>(saved.payload);
        snapshots.reserve(layers.size());
        for (std::size_t index = 0; index < layers.size(); ++index) {
            MfqCudaGuard guard(layout_[index].device);
            snapshots.push_back(capture_kv(std::get<tyloi::state::KvView>(layers[index]), cache_pos, saved.bytes));
        }
        return saved;
    }
    saved.payload = std::vector<HybridBlockSessionState>{};
    auto& snapshots = std::get<std::vector<HybridBlockSessionState>>(saved.payload);
    snapshots.reserve(layers.size());
    for (std::size_t index = 0; index < layers.size(); ++index) {
        MfqCudaGuard guard(layout_[index].device);
        HybridBlockSessionState snapshot;
        if (const auto* cache = std::get_if<tyloi::state::KvView>(&layers[index])) {
            snapshot.kind = HybridBlockSessionStateKind::FullAttention;
            snapshot.full_attention = capture_kv(*cache, cache_pos, saved.bytes);
        } else if (const auto* mamba = std::get_if<MambaState>(&layers[index])) {
            if (mamba->mixer.pending() || !mamba->mixer.defined())
                throw std::runtime_error("Nemotron-H mamba session state is unavailable");
            snapshot.kind = HybridBlockSessionStateKind::Recurrent;
            const auto mixer = mamba->mixer.snapshot();
            snapshot.convolution = mixer.convolution;
            snapshot.recurrent = mixer.recurrent;
            snapshot.transposed = mixer.transposed;
            saved.bytes += session_tensor_bytes(snapshot.convolution);
            saved.bytes += session_tensor_bytes(snapshot.recurrent);
        } else {
            snapshot.kind = HybridBlockSessionStateKind::Stateless;
        }
        snapshots.push_back(std::move(snapshot));
    }
    return saved;
}

void State::restore_text_session_state(const TextSessionState& saved) {
    const auto kind = text_session_state_kind();
    if (kind != TextSessionStateKind::HybridAttention ||
        saved.kind() != TextSessionStateKind::HybridAttention) {
        const auto* snapshots = std::get_if<std::vector<KvSnapshot>>(&saved.payload);
        if (kind != TextSessionStateKind::FullAttention || saved.kind() != kind || saved.cache_pos <= 0 ||
            static_cast<std::size_t>(saved.cache_pos) != saved.tokens.size() ||
            snapshots == nullptr || snapshots->size() != layers.size())
            throw CudaSessionStateError("full-attention text session state is incompatible");
        for (const auto& snapshot : *snapshots) validate_kv(snapshot);
        for (std::size_t index = 0; index < layers.size(); ++index) {
            MfqCudaGuard guard(layout_[index].device);
            const auto& full = std::get<FullLayout>(layout_[index].mixer);
            restore_kv(std::get<tyloi::state::KvView>(layers[index]), (*snapshots)[index],
                       full.head_dim, full.dtype, full.quantization);
        }
    } else {
        const auto* snapshots = std::get_if<std::vector<HybridBlockSessionState>>(&saved.payload);
        if (kind != TextSessionStateKind::HybridAttention || saved.kind() != kind ||
            saved.cache_pos <= 0 || static_cast<std::size_t>(saved.cache_pos) != saved.tokens.size() ||
            snapshots == nullptr || snapshots->size() != layers.size())
            throw CudaSessionStateError("Nemotron-H session state is incompatible");
        for (std::size_t index = 0; index < layers.size(); ++index) {
            const auto& snapshot = (*snapshots)[index];
            const auto& layout = layout_[index];
            MfqCudaGuard guard(layout.device);
            if (snapshot.kind == HybridBlockSessionStateKind::FullAttention) {
                if (!std::holds_alternative<tyloi::state::KvView>(layers[index]))
                    throw CudaSessionStateError("Nemotron-H full-attention layer changed");
                validate_kv(snapshot.full_attention);
                continue;
            }
            if (snapshot.kind == HybridBlockSessionStateKind::Stateless) {
                if (!std::holds_alternative<std::monostate>(layers[index]))
                    throw CudaSessionStateError("Nemotron-H stateless layer changed");
                continue;
            }
            const auto* mamba = std::get_if<MambaLayout>(&layout.mixer);
            const auto width = mamba != nullptr ? mamba->heads * mamba->head_dim +
                2 * mamba->groups * mamba->state_size : 0;
            const auto* conv = snapshot.convolution.representation<DenseTensor>();
            const auto* recurrent = snapshot.recurrent.representation<DenseTensor>();
            if (snapshot.kind != HybridBlockSessionStateKind::Recurrent || mamba == nullptr ||
                !std::holds_alternative<MambaState>(layers[index]) ||
                !conv || !recurrent || !conv->defined() || !recurrent->defined() ||
                conv->scalar_type() != ::tyloi::kFloat32 ||
                recurrent->scalar_type() != ::tyloi::kFloat32 ||
                conv->dim() != 3 || conv->size(0) != 1 ||
                conv->size(1) != mamba->conv_kernel - 1 || conv->size(2) != width ||
                recurrent->dim() != 4 || recurrent->size(0) != 1 ||
                recurrent->size(1) != mamba->heads || recurrent->size(2) != mamba->head_dim ||
                recurrent->size(3) != mamba->state_size || !conv->is_cuda() || !recurrent->is_cuda() ||
                conv->get_device() != layout.device || recurrent->get_device() != layout.device)
                throw CudaSessionStateError("Nemotron-H mamba session topology changed");
        }
        for (std::size_t index = 0; index < layers.size(); ++index) {
            const auto& snapshot = (*snapshots)[index];
            MfqCudaGuard guard(layout_[index].device);
            if (auto* cache = std::get_if<tyloi::state::KvView>(&layers[index])) {
                const auto& full = std::get<FullLayout>(layout_[index].mixer);
                restore_kv(*cache, snapshot.full_attention, full.head_dim, full.dtype, full.quantization);
            } else if (auto* mamba = std::get_if<MambaState>(&layers[index])) {
                mamba->mixer.restore(tyloi::state::Recurrent::State{
                    snapshot.convolution.dense(),
                    snapshot.recurrent.dense(), snapshot.transposed});
                clear_speculative(*mamba);
            }
        }
    }
    cache_pos = saved.cache_pos;
    decode_position_delta = saved.decode_position_delta;
    batch = 1;
}


class State::SessionRestore final : public tyloi::models::Restore {
public:
    SessionRestore(State& state, const TextSessionState& saved, const tyloi::models::Mtp* predictor)
        : state_(state), saved_(saved) {
        const auto kind = state_.text_session_state_kind();
        if (kind == TextSessionStateKind::Unsupported || saved_.kind() != kind || saved_.cache_pos <= 0 ||
            saved_.tokens.size() != static_cast<std::size_t>(saved_.cache_pos) ||
            saved_.cache_pos > state_.model_->metadata.max_position_embeddings || state_.speculative_start >= 0)
            throw CudaSessionStateError("Nemotron-H session state is incompatible");
        const auto* full = std::get_if<std::vector<KvSnapshot>>(&saved_.payload);
        const auto* hybrid = std::get_if<std::vector<HybridBlockSessionState>>(&saved_.payload);
        if ((kind == TextSessionStateKind::FullAttention && (!full || full->size() != state_.layers.size())) ||
            (kind == TextSessionStateKind::HybridAttention && (!hybrid || hybrid->size() != state_.layers.size())))
            throw CudaSessionStateError("Nemotron-H session layer count differs");
        for (std::size_t i = 0; i < state_.layers.size(); ++i) {
            const auto& layout = state_.layout_[i];
            if (const auto* attention = std::get_if<FullLayout>(&layout.mixer)) {
                if (hybrid && (*hybrid)[i].kind != HybridBlockSessionStateKind::FullAttention)
                    throw CudaSessionStateError("Nemotron-H full-attention layer changed");
                const auto& kv = full ? (*full)[i] : (*hybrid)[i].full_attention;
                validate_kv(kv);
                const auto expected = tyloi::state::kv_layout(1, attention->heads, kv.capacity,
                    attention->head_dim, attention->sliding, attention->dtype, attention->quantization);
                const auto dtype = expected.storage_dtype;
                if (kv.target_device() != tyloi::Device(tyloi::kCUDA, layout.device) ||
                    kv.ring != attention->sliding || kv.k.size(0) != 1 || kv.k.size(1) != attention->heads ||
                    kv.k.scalar_type() != dtype || kv.k.size(3) != expected.key_width ||
                    kv.v.size(3) != expected.value_width ||
                    (attention->sliding ? (kv.capacity != attention->capacity || kv.k.size(2) != kv.capacity) :
                        (kv.capacity > attention->capacity || kv.capacity < saved_.cache_pos || kv.k.size(2) != saved_.cache_pos)))
                    throw CudaSessionStateError("Nemotron-H attention session geometry changed");
            } else if (const auto* mamba = std::get_if<MambaLayout>(&layout.mixer)) {
                if (!hybrid || (*hybrid)[i].kind != HybridBlockSessionStateKind::Recurrent)
                    throw CudaSessionStateError("Nemotron-H recurrent layer changed");
                const auto& item = (*hybrid)[i];
                const auto [inner, width] = mamba_widths(mamba->heads, mamba->head_dim,
                    mamba->groups, mamba->state_size, mamba->conv_kernel);
                (void)inner;
                const auto device = tyloi::Device(tyloi::kCUDA, layout.device);
                if (!item.convolution.defined() || !item.recurrent.defined() ||
                    !item.convolution.representation<DenseTensor>() || !item.recurrent.representation<DenseTensor>() ||
                    item.convolution.device() != device || item.recurrent.device() != device ||
                    item.convolution.scalar_type() != tyloi::kFloat32 || item.recurrent.scalar_type() != tyloi::kFloat32 ||
                    item.convolution.dim() != 3 || item.convolution.size(0) != 1 ||
                    item.convolution.size(1) != mamba->conv_kernel - 1 || item.convolution.size(2) != width ||
                    item.recurrent.dim() != 4 || item.recurrent.size(0) != 1 || item.recurrent.size(1) != mamba->heads ||
                    item.recurrent.size(2) != mamba->head_dim || item.recurrent.size(3) != mamba->state_size)
                    throw CudaSessionStateError("Nemotron-H recurrent session geometry changed");
            } else if (!hybrid || (*hybrid)[i].kind != HybridBlockSessionStateKind::Stateless)
                throw CudaSessionStateError("Nemotron-H stateless layer changed");
        }
        if (predictor) {
            if (!state_.predictor || !state_.predictor->belongs_to(*predictor) || !saved_.mtp ||
                !predictor->supports_session_state(*state_.predictor) ||
                !predictor->session_boundary(saved_.cache_pos, saved_.mtp->cache_pos))
                throw CudaSessionStateError("Nemotron-H predictor session boundary changed");
            predictor_ = predictor->prepare_restore(*state_.predictor, *saved_.mtp);
            if (!predictor_) throw CudaSessionStateError("Nemotron-H predictor session is unsupported");
        }
    }
    std::vector<std::pair<tyloi::Device, std::size_t>> growth() const override {
        std::vector<std::pair<tyloi::Device, std::size_t>> result;
        const auto* full = std::get_if<std::vector<KvSnapshot>>(&saved_.payload);
        const auto* hybrid = std::get_if<std::vector<HybridBlockSessionState>>(&saved_.payload);
        for (std::size_t i = 0; i < state_.layers.size(); ++i) {
            if (std::holds_alternative<FullLayout>(state_.layout_[i].mixer)) {
                add_kv_restore_growth(result, full ? (*full)[i] : (*hybrid)[i].full_attention);
            } else if (std::holds_alternative<MambaLayout>(state_.layout_[i].mixer)) {
                const auto device = tyloi::Device(tyloi::kCUDA, state_.layout_[i].device);
                const auto& item = (*hybrid)[i];
                for (const auto& tensor : {item.convolution, item.recurrent}) {
                    const auto bytes = restore_tensor_bytes({}, tensor);
                    auto it = std::find_if(result.begin(), result.end(), [device](const auto& value) { return value.first == device; });
                    if (it == result.end()) result.emplace_back(device, bytes);
                    else {
                        if (it->second > std::numeric_limits<std::size_t>::max() - bytes)
                            throw std::overflow_error("Nemotron-H session growth overflow");
                        it->second += bytes;
                    }
                }
            }
        }
        if (predictor_) for (const auto& [device, bytes] : predictor_->growth()) {
            auto it = std::find_if(result.begin(), result.end(), [device](const auto& value) { return value.first == device; });
            if (it == result.end()) result.emplace_back(device, bytes);
            else {
                if (it->second > std::numeric_limits<std::size_t>::max() - bytes)
                    throw std::overflow_error("Nemotron-H session growth overflow");
                it->second += bytes;
            }
        }
        return result;
    }
    void stage() override {
        candidate_ = std::make_unique<State>(*state_.model_);
        candidate_->restore_text_session_state(saved_);
        if (predictor_) predictor_->stage();
    }
    std::vector<tyloi::Tensor> storage() const override {
        auto result = candidate_ ? candidate_->storage() : std::vector<tyloi::Tensor>{};
        if (predictor_) {
            auto extra = predictor_->storage();
            result.insert(result.end(), extra.begin(), extra.end());
        }
        return result;
    }
    tyloi::Tensor target_hidden() const override { return predictor_ ? predictor_->target_hidden() : tyloi::Tensor{}; }
    void publish() noexcept override {
        state_.layers.swap(candidate_->layers);
        std::swap(state_.cache_pos, candidate_->cache_pos);
        std::swap(state_.decode_position_delta, candidate_->decode_position_delta);
        std::swap(state_.batch, candidate_->batch);
        std::swap(state_.speculative_start, candidate_->speculative_start);
        std::swap(state_.speculative_confirmed, candidate_->speculative_confirmed);
        if (predictor_) predictor_->publish();
    }
private:
    State& state_;
    TextSessionState saved_;
    std::unique_ptr<State> candidate_;
    std::unique_ptr<tyloi::models::Restore> predictor_;
};

std::unique_ptr<tyloi::models::Restore> State::prepare_restore(
        const TextSessionState& saved, const tyloi::models::Mtp* predictor_model) {
    return std::make_unique<SessionRestore>(*this, saved, predictor_model);
}

} // namespace tyloi::cuda::nemotron_h
