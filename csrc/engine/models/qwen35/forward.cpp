#include "engine/models/qwen35/model.h"
#include "engine/models/qwen35/forward.h"
#include "engine/models/qwen35/state.h"
#include "engine/models/common/ffn.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/common/prefill_rows.h"
#include "engine/config.h"
#include "engine/ops/mhc.h"
#include "engine/weights/layout/prefetch.h"

#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#endif

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen35 {
namespace {

tensor::Tensor normalize_ids(tensor::Tensor ids, tensor::Device primary) {
    if (!(ids.dim() == 1 || ids.dim() == 2))
        throw std::runtime_error("token IDs must have shape [tokens] or [batch,tokens]");
    if (ids.dim() == 1)
        ids = ops::unsqueeze(ids, 0);
    if (!(ids.size(0) > 0 && ids.size(1) > 0))
        throw std::runtime_error("token IDs must not be empty");
    return ops::contiguous(ops::copy(ops::cast(ids, tensor::kInt64), primary));
}

const ops::RopeTable& rope_for(const Model& model, const Layer& layer) {
    if (layer.device.is_cpu())
        return model.cpu_rope;
    const auto found = model.device_ropes.find(layer.device.index);
    return found == model.device_ropes.end() ? model.rope : found->second;
}

models::AttentionStep layer_step(const Layer& layer, const models::AttentionStep& step) {
    auto local = step;
    local.positions = ops::contiguous(ops::copy(step.positions, layer.device));
    if (step.sequence_lengths.defined())
        local.sequence_lengths = ops::contiguous(ops::copy(step.sequence_lengths, layer.device));
    if (step.cache_positions.defined())
        local.cache_positions = ops::contiguous(ops::copy(step.cache_positions, layer.device));
    return local;
}

void prepare_linear_state(const models::LinearAttention& attention, LinearState& state, const tensor::Tensor& input,
                          bool transposed) {
    if (state.mixer.defined())
        return;
    const weights::Resident resident;
    const auto batch = input.size(0);
    const auto width = 2 * attention.key_heads * attention.key_dim + attention.value_heads * attention.value_dim;
    const auto options = input.options().dtype(tensor::kFloat32);
    state.mixer.view() = {ops::zeros({batch, attention.conv_kernel - 1, width}, options),
                          ops::zeros({batch, attention.value_heads, attention.value_dim, attention.value_dim}, options),
                          !input.device().is_cpu() && transposed};
}

void clear_linear_speculative(LinearState& state) noexcept {
    state.projected = {};
    state.mixer.commit();
}

struct PreparedRow {
    State* state = nullptr;
    models::Input input;
    tensor::Tensor embeddings;
    models::AttentionStep step;
    std::int64_t batch = 0;
    std::int64_t tokens = 0;
};

PreparedRow prepare_row(const Model& model, ForwardRow row, const models::ForwardOptions& options, bool prepare_pages,
                        bool capture = false) {
    if (!(row.state != nullptr))
        throw std::runtime_error("Qwen3.5 forward row has no state");
    if (!(row.state->belongs_to(model)))
        throw std::runtime_error("Qwen3.5 state belongs to another model");
    auto& state = *row.state;
    auto input = std::move(row.input);
    if (input.suffix)
        throw std::runtime_error("Qwen3.5 does not support speculative suffix forwarding");
    const tensor::Device primary{model.device.type, options.primary};
    const auto [B, T] = input.shape();
    auto ids = input.ids && input.ids.defined() ? normalize_ids(input.ids, primary) : tensor::Tensor{};
    auto embeddings =
        input.embeddings && input.embeddings.defined() ? input.embeddings : model.embedding(ids, options.primary);
    if (!(embeddings.dim() == 3 && embeddings.size(0) == B && embeddings.size(1) == T &&
          embeddings.size(2) == model.metadata.hidden_size))
        throw std::runtime_error("inputs_embeds shape must match [batch,tokens,hidden_size]");
    if (!(B > 0 && T > 0))
        throw std::runtime_error("Qwen3.5 input batch and tokens must be positive");
    if (!(input.confirmed >= 0 && (input.confirmed == 0 || (input.confirmed < T && B == 1 && state.cache_pos > 0 &&
                                                            (capture || (!input.positions && !input.cache_positions)) &&
                                                            model.supports_speculation()))))
        throw std::runtime_error("unsupported speculative backbone geometry");
    if (!(state.speculative_start < 0))
        throw std::runtime_error("commit or roll back the pending speculative pass before forwarding");
    if (!(state.cache_pos + T <= model.metadata.max_position_embeddings))
        throw std::runtime_error("Qwen3.5 history exceeds context capacity");
    if (input.bidirectional_prefix) {
        if (input.bidirectional_prefix < 1 || capture || input.confirmed || B != 1 ||
            // Grid MRoPE changes semantic positions, never the physical state window.
            (input.positions && !input.embeddings) || input.cache_positions || input.lengths ||
            (state.cache_pos == 0 ? input.bidirectional_prefix > T : input.bidirectional_prefix != state.cache_pos))
            throw std::invalid_argument("bidirectional attention requires a complete state window");
    }
    if (input.discard_history && (capture || model.config.loop || state.cache_pos != 0))
        throw std::invalid_argument("discarding history requires a fresh complete attention window");
    if (state.cache_pos == 0)
        state.reset(B);
    else if (state.batch != B)
        throw std::runtime_error("Qwen3.5 cache batch does not match input batch");
    if (prepare_pages && !input.discard_history)
        state.prepare_pages(state.cache_pos + T);
    if (input.lengths)
        if (!(input.lengths.dim() == 1 && input.lengths.size(0) == B))
            throw std::runtime_error("sequence lengths must have shape [batch]");
    auto physical = input.cache_positions ? ops::copy(ops::cast(input.cache_positions, tensor::kInt64), primary)
                                          : ops::arange(state.cache_pos, state.cache_pos + T, primary);
    physical = ops::contiguous(physical);
    if (!((physical.dim() == 1 && physical.numel() == T) ||
          (physical.dim() == 2 && physical.size(0) == B && physical.size(1) == T)))
        throw std::runtime_error("cache_positions must have shape [tokens] or [batch,tokens]");
    const bool has_mrope = model.rope.sections && model.rope.sections.numel() > 0;
    auto semantic =
        input.positions
            ? ops::copy(ops::cast(input.positions, tensor::kInt64), primary)
            : (state.decode_position_delta == 0 ? physical : ops::add(physical, state.decode_position_delta));
    semantic = ops::contiguous(semantic);
    const auto rank = semantic.dim();
    if (!(Config::valid_positions(rank, rank > 1 ? semantic.size(0) : 0, semantic.size(-1), B, T, has_mrope)))
        throw std::runtime_error(
            "position_ids must have shape [tokens], [batch,tokens], or configured grid-MRoPE [3,tokens]");
    tensor::Tensor lengths;
    if (input.lengths)
        lengths = ops::contiguous(ops::copy(ops::cast(input.lengths, tensor::kInt64), primary));
    else if (state.cache_pos > 0 && T == 1) {
        const std::array<std::int64_t, 1> shape{B};
        lengths = ops::full(shape, state.cache_pos + 1, primary);
    }
    models::AttentionStep step{semantic,
                               lengths,
                               has_mrope || input.positions || input.cache_positions ? physical : tensor::Tensor{},
                               state.cache_pos,
                               input.kv_length,
                               input.attention_parts};
    step.bidirectional_prefix = input.bidirectional_prefix;
    step.sequential_kv = !input.positions && !input.cache_positions && state.decode_position_delta == 0;
    if (capture)
        step.contiguous_tail = true;
    if (input.confirmed > 0) {
        state.speculative_start = state.cache_pos;
        state.speculative_confirmed = input.confirmed;
    }
    return {&state, std::move(input), std::move(embeddings), std::move(step), B, T};
}

using AttentionResult = ::tyloi::models::LinearOutput;

static std::vector<models::LinearView> linear_views(std::span<State* const> states, std::size_t layer) {
    std::vector<models::LinearView> views;
    views.reserve(states.size());
    for (auto* state : states) {
        auto* linear = std::get_if<LinearState>(&state->layers[layer]);
        if (!linear || !linear->mixer.defined() || linear->mixer.pending())
            return {};
        views.push_back(linear->mixer.decode_view());
    }
    return views;
}

std::array<tensor::Tensor, 2> prepare_ffn(const Linear& layer, const AttentionResult& attention) {
    return ops::recurrent_norm(attention.residual, attention.output, layer.ffn_norm, layer.attention.rms_norm_eps,
                               layer.attention.norm_weight_offset);
}

} // namespace

static models::AttentionRow full_attention_row(const models::FullAttention& attention, LayerState& state,
                                               models::AttentionStep step, const models::ForwardOptions& options,
                                               tensor::Device device, std::int64_t batch, std::int64_t tokens) {
    auto* cache = std::get_if<tyloi::state::KvView>(&state);
    if (!cache)
        throw std::runtime_error("Qwen3.5 full layer state kind mismatch");
    if (!cache->defined()) {
        const auto capacity = kv_capacity_for(
            attention.sliding, attention.sliding ? attention.attention_window : attention.max_position_embeddings,
            step.cache_position + tokens, options.kv_capacity);
        *cache = tyloi::state::allocate_kv(
            batch, attention.kv_heads, capacity, attention.attention_head_dim, attention.sliding, device,
            attention.official_bf16 ? tensor::kBFloat16 : tensor::kFloat16, attention.kv_quantization);
    }
    cache->quantization = attention.kv_quantization;
    step.contiguous_tail &= !cache->paged() && !cache->quantization.enabled();
    return {std::move(step), *cache};
}

static AttentionResult forward_attention(const Layer& layer, LayerState& state, tensor::Tensor input,
                                         const ::tyloi::models::AttentionStep& step, std::int64_t confirmed_prefix,
                                         const tyloi::ops::RopeTable& rope, const models::ForwardOptions& options,
                                         bool transposed, bool scaled_readout = true,
                                         std::optional<LinearProjection> projected = {},
                                         const state::Recurrent::State* checkpoint = nullptr) {
    ops::DeviceScope scope(layer.device);
    auto local_step = layer_step(layer, step);
    input = ops::contiguous(ops::copy(input, layer.device));
    const auto* full = std::get_if<Full>(&layer.weights);
    auto* trace = full != nullptr && options.trace_layer >= 0 && options.trace_layer == full->attention.layer
                      ? options.trace
                      : nullptr;
    if (full != nullptr) {
        const auto& attention = full->attention;
        const auto row = full_attention_row(attention, state, std::move(local_step), options, input.device(),
                                            input.size(0), input.size(1));
        auto output = attention.forward(input, row.step, row.cache, rope, trace);
        return {std::move(output[0]), std::move(output[1]), {}};
    }
    const auto* linear = std::get_if<Linear>(&layer.weights);
    auto* linear_state = std::get_if<LinearState>(&state);
    if (!(linear != nullptr && linear_state != nullptr))
        throw std::runtime_error("Qwen3.5 linear layer state kind mismatch");
    const auto& attention = linear->attention;
    prepare_linear_state(attention, *linear_state, input, transposed);
    if (confirmed_prefix == 0) {
        if (linear_state->mixer.pending())
            throw std::runtime_error("linear attention has a pending speculative pass");
    } else {
        if (!(!input.device().is_cpu() && !linear_state->mixer.pending() && linear_state->mixer.defined() &&
              confirmed_prefix > 0 && confirmed_prefix < input.size(1)))
            throw std::runtime_error("invalid Qwen3.5 speculative linear-attention transaction");
        if (checkpoint)
            linear_state->mixer.begin(local_step.cache_position, confirmed_prefix, input.size(1), *checkpoint);
        else
            linear_state->mixer.begin(local_step.cache_position, confirmed_prefix, input.size(1));
    }
    const auto captured = confirmed_prefix > 0 ? &linear_state->projected : nullptr;
    try {
        const auto view = linear_state->mixer.decode_view();
        const auto ffn_norm = scaled_readout ? linear->ffn_norm : tensor::Tensor{};
        return projected ? attention.forward_gated(input, view, std::move(*projected), captured)
                         : attention.forward(input, view, captured, ffn_norm);
    } catch (...) {
        if (confirmed_prefix > 0) {
            linear_state->mixer.abort();
            clear_linear_speculative(*linear_state);
        }
        throw;
    }
}

static tensor::Tensor finish_layer(const Layer& layer, AttentionResult attention,
                                   const models::ForwardOptions& options) {
    ops::DeviceScope scope(layer.device);
    const auto* full = std::get_if<Full>(&layer.weights);
    if (full != nullptr) {
        auto* trace =
            options.trace_layer >= 0 && options.trace_layer == full->attention.layer ? options.trace : nullptr;
        return ::tyloi::models::full_ffn(full->ffn, full->ffn_norm, std::move(attention.residual),
                                         std::move(attention.output), full->attention.rms_norm_eps,
                                         full->attention.norm_weight_offset, full->attention.official_bf16,
                                         full->attention.attention_output_gate, trace, options.serial_experts);
    }
    const auto* linear = std::get_if<Linear>(&layer.weights);
    if (!(linear != nullptr))
        throw std::runtime_error("Qwen3.5 layer weight kind mismatch");
    if (attention.normalized)
        return ::tyloi::models::linear_ffn(
            linear->ffn, {std::move(attention.residual), std::move(attention.normalized)}, options.serial_experts);
    return ::tyloi::models::linear_ffn(linear->ffn, linear->ffn_norm, attention.residual, attention.output,
                                       linear->attention.rms_norm_eps, linear->attention.norm_weight_offset,
                                       options.serial_experts);
}

static ops::TwoStreamMix begin_loop_ffn(const Layer& layer, const LoopConfig& config, tensor::Tensor& streams,
                                        const tensor::Tensor& hidden, LayerState& state, const PreparedRow& row,
                                        const ops::RopeTable& rope, const models::ForwardOptions& options,
                                        const state::Recurrent::State* checkpoint = nullptr) {
    streams = ops::contiguous(streams ? ops::copy(streams, layer.device)
                                      : ops::repeat(ops::unsqueeze(ops::copy(hidden, layer.device), 2), {1, 1, 2, 1}));
    const auto& weights = *layer.loop_mix;
    const auto route = [&](const tensor::Tensor& fn, const tensor::Tensor& bias) {
        return ops::mix_two_streams(streams, fn, bias, config.pre_scale, config.iterations, config.fixed_identity);
    };
    const auto attention = route(weights.attention, weights.attention_bias);
    auto output = forward_attention(layer, state, attention.branch, row.step, row.input.confirmed, rope, options,
                                    row.state->transposed(), false, {}, checkpoint)
                      .output;
    streams = ops::merge_two_streams(streams, ops::contiguous(ops::cast(output, streams.scalar_type())), attention);
    return route(weights.ffn, weights.ffn_bias);
}

static tensor::Tensor loop_ffn(const Layer& layer, const Config& config, const tensor::Tensor& input) {
    return std::visit(
        [&](const auto& weights) {
            if (const auto* dense = std::get_if<models::Mlp>(&weights.ffn); dense && !dense->important_neurons)
                if (auto output = ops::Ffn::normalized(input, weights.ffn_norm, config.rms_norm_eps,
                                                       config.legacy_tensor_layout.norm_weight_offset, dense->gate_up(),
                                                       dense->down(), dense->activation, dense->swiglu_limit))
                    return std::move(*output);
            auto normalized = ops::rms_norm(input, weights.ffn_norm, config.rms_norm_eps,
                                            config.legacy_tensor_layout.norm_weight_offset, input.scalar_type());
            return models::feed_forward(weights.ffn, normalized);
        },
        layer.weights);
}

static tensor::Tensor end_loop_layer(const LoopConfig& config, std::size_t index, tensor::Tensor& streams,
                                     const ops::TwoStreamMix& route, const tensor::Tensor& output, bool materialize) {
    streams = ops::merge_two_streams(streams, ops::contiguous(ops::cast(output, streams.scalar_type())), route);
    const bool final_stream = config.layers.physical_layer(index) + 1 == config.mhc_end;
    tensor::Tensor hidden;
    if (materialize || final_stream)
        hidden = ops::cast(ops::mean(ops::cast(streams, tensor::kFloat32), 2), streams.scalar_type());
    if (final_stream)
        streams = {};
    return hidden;
}

static bool enters_layer_without_streams(const Model& model, std::size_t index) {
    return index + 1 == model.layers.size() || !model.layers[index + 1].loop_mix;
}

static StepSequence<models::Decoded> forward_one(const Model& model, State& selected, models::Input input,
                                                 const models::ForwardOptions& options, bool capture,
                                                 std::span<const state::Recurrent::State> checkpoints = {},
                                                 std::int64_t compute = 0) {
    const tensor::Device primary{model.device.type, options.primary};
    std::optional<ops::DeviceScope> scope(std::in_place, primary);
    auto prepared = prepare_row(model, ForwardRow{&selected, std::move(input)}, options, !capture, capture);
    auto& state = *prepared.state;
    auto layer_options = options;
    if (prepared.input.discard_history)
        layer_options.kv_capacity = prepared.tokens;
    const auto targets = model.mtp && (capture || prepared.input.raw_hidden) ? model.mtp->target_layers()
                                                                             : std::span<const std::int64_t>{};
    TargetTaps taps(targets, 1, primary);
    auto hidden = ops::contiguous(ops::copy(prepared.embeddings, primary));
    prepared.embeddings = {};
    const bool tiled =
        compute > 0 && prepared.tokens > compute && !model.config.loop && !capture && prepared.input.confirmed == 0;
    auto snapshot = [&](const tensor::Tensor& value) {
        return ops::clone(ops::contiguous(ops::cast(ops::copy(value, primary), tensor::kFloat32)));
    };
    if (prepared.input.trace)
        prepared.input.trace->push_back(snapshot(hidden));
    tensor::Tensor loop_streams;
    try {
        for (std::size_t index = 0; index < model.layers.size(); ++index) {
            if (model.layer_stream) {
                scope.reset();
                co_yield LayerEvent{LayerEvent::Phase::begin, LayerEvent::Mode::single,
                                    static_cast<std::int64_t>(index)};
                scope.emplace(primary);
            }
            const auto& layer = model.layers[index];
            if (layer.loop_mix) {
                ops::DeviceScope layer_scope(layer.device);
                auto route = begin_loop_ffn(layer, *model.config.loop, loop_streams, hidden, state.layers[index],
                                            prepared, rope_for(model, layer), options);
                auto output = loop_ffn(layer, model.config, route.branch);
                const bool materialize =
                    prepared.input.trace || taps.contains(index) || enters_layer_without_streams(model, index);
                hidden = end_loop_layer(*model.config.loop, index, loop_streams, route, output, materialize);
            } else {
                auto* layer_state = &state.layers[index];
                std::optional<LayerState> temporary;
                if (prepared.input.discard_history) {
                    temporary.emplace();
                    if (std::holds_alternative<LinearState>(*layer_state))
                        temporary->emplace<LinearState>();
                    layer_state = &*temporary;
                }
                const auto* checkpoint =
                    checkpoints.empty() || !checkpoints[index].defined() ? nullptr : &checkpoints[index];
                if (tiled) {
                    ops::DeviceScope layer_scope(layer.device);
                    const auto& rope = rope_for(model, layer);
                    const auto complete =
                        prepared.step.bidirectional_prefix ? prepared.step.cache_position + prepared.tokens : 0;
                    ops::AttentionWindow window;
                    if (const auto* full = std::get_if<Full>(&layer.weights); full && complete > 0) {
                        const auto row = full_attention_row(full->attention, *layer_state, prepared.step, layer_options,
                                                            layer.device, prepared.batch, prepared.tokens);
                        for (std::int64_t first = 0; first < prepared.tokens; first += compute) {
                            const auto last = std::min(first + compute, prepared.tokens);
                            auto part = ops::contiguous(ops::copy(ops::slice(hidden, 1, first, last), layer.device));
                            full->attention.forward(part,
                                                    layer_step(layer, prefill_row_step(prepared.step, first, last)),
                                                    row.cache, rope, nullptr, true);
                        }
                    }
                    hidden = map_prefill_rows(
                        hidden, compute, [&](const tensor::Tensor& part, std::int64_t first, std::int64_t last) {
                            auto step = prefill_row_step(prepared.step, first, last, complete);
                            if (complete > 0)
                                step.window = &window;
                            auto attention = forward_attention(layer, *layer_state, part, step, 0, rope, layer_options,
                                                               state.transposed());
                            return finish_layer(layer, std::move(attention), layer_options);
                        });
                } else {
                    auto attention = forward_attention(layer, *layer_state, hidden, prepared.step,
                                                       prepared.input.confirmed, rope_for(model, layer), layer_options,
                                                       state.transposed(), true, {}, checkpoint);
                    hidden = finish_layer(layer, std::move(attention), layer_options);
                }
            }
            taps.capture(static_cast<std::int64_t>(index), hidden);
            ops::schedule_layer(hidden ? hidden : loop_streams, index);
            if (!capture && std::get_if<Linear>(&layer.weights) != nullptr && prepared.input.confirmed > 0) {
                auto& linear = std::get<LinearState>(state.layers[index]);
                ++linear.speculative_projection_batches;
                ++linear.speculative_ffn_batches;
            }
            if (prepared.input.trace)
                prepared.input.trace->push_back(snapshot(hidden));
            if (model.layer_stream) {
                scope.reset();
                co_yield LayerEvent{LayerEvent::Phase::end, LayerEvent::Mode::single};
                scope.emplace(primary);
            }
        }
    } catch (...) {
        state.abort_speculative();
        throw;
    }
    if (!capture && !prepared.input.discard_history && (!prepared.input.positions || prepared.input.advance))
        state.cache_pos += prepared.tokens;
    hidden = ops::contiguous(ops::copy(hidden, primary));
    models::Decoded result;
    result.hidden = model.normalize(hidden, prepared.batch, prepared.tokens);
    result.raw = taps.finish(model.config.loop ? result.hidden : std::move(hidden));
    if (prepared.input.raw_hidden)
        *prepared.input.raw_hidden = result.raw;
    scope.reset();
    co_yield std::move(result);
}

tensor::Tensor Model::forward(models::Input input, models::State& value, const models::ForwardOptions& options) const {
    auto* selected = dynamic_cast<State*>(&value);
    if (!(selected && selected->belongs_to(*this)))
        throw std::runtime_error("Qwen3.5 state belongs to another model");
    return finish_steps(forward_one(*this, *selected, std::move(input), options, false)).hidden;
}

models::PrefillPlan Model::prefill_plan(const models::State& state, const models::PrefillOptions& policy) const {
    models::PrefillPlan result{.discard_history = policy.discard_history && state.position() == 0 && !config.loop};
    if (device.is_cuda() && !config.loop && (layer_stream || result.discard_history) && policy.compute > 0 &&
        policy.tokens > policy.compute) {
        result.workspace_tokens = policy.compute;
        result.retained_bytes = prefill_retained_rows_bytes(policy.tokens, metadata.hidden_size, sizeof(float));
        std::size_t attention_bytes = 0;
        for (const auto& layer : layers)
            if (const auto* full = std::get_if<Full>(&layer.weights))
                attention_bytes =
                    std::max(attention_bytes,
                             prefill_retained_rows_bytes(policy.tokens + state.position(),
                                                         full->attention.kv_heads * full->attention.attention_head_dim,
                                                         sizeof(float) + 2 * sizeof(std::uint16_t), 1));
        result.retained_bytes = engine::prefill_budget_add(result.retained_bytes, attention_bytes);
    }
    return result;
}

StepSequence<models::Prefill> Model::prefill(models::Input input, models::State& state,
                                             const models::ForwardOptions& options,
                                             const models::PrefillOptions& policy) const {
    if (!layer_stream && !input.discard_history)
        co_return;
    auto* selected = dynamic_cast<State*>(&state);
    if (!(selected && selected->belongs_to(*this)))
        throw std::runtime_error("Qwen3.5 state belongs to another model");
    const auto plan = prefill_plan(state, policy);
    auto job = forward_one(*this, *selected, std::move(input), options, false, {}, plan.workspace_tokens);
    while (auto step = job.next()) {
        if (step.layer)
            co_yield *step.layer;
        else if (step.value) {
            models::Prefill result;
            result.hidden = std::move(step.value->hidden);
            result.raw = std::move(step.value->raw);
            co_yield std::move(result);
        }
    }
}

models::Decoded capture_forward(const Model& model, State& state, models::Input input,
                                const models::ForwardOptions& options) {
    const tensor::Device primary{model.device.type, options.primary};
    const auto [batch, tokens] = input.shape();
    const auto stable = [primary](const tensor::Tensor& tensor) {
        return tensor.defined() && tensor.device() == primary && tensor.scalar_type() == tensor::kInt64 &&
               tensor.is_contiguous();
    };
    if (!(primary.is_cuda() && state.belongs_to(model) && state.cache_pos > 0 && state.batch == 1 && batch == 1 &&
          tokens <= 8 && input.confirmed >= 0 && input.confirmed < tokens &&
          input.kv_length >= state.cache_pos + tokens && input.attention_parts > 0 && stable(input.positions) &&
          stable(input.cache_positions) && stable(input.lengths)))
        throw std::runtime_error("invalid Qwen3.5 capture geometry");
    if (!(state.layers.size() == model.layers.size()))
        throw std::runtime_error("invalid Qwen3.5 capture state");
    for (std::size_t index = 0; index < state.layers.size(); ++index) {
        if (!(model.layers[index].device == primary))
            throw std::runtime_error("Qwen3.5 capture requires one CUDA device");
        if (const auto* cache = std::get_if<tyloi::state::KvView>(&state.layers[index])) {
            if (!(cache->defined() && !cache->paged() && !cache->ring && cache->batch == batch &&
                  cache->physical_key.device() == primary && cache->physical_value.device() == primary &&
                  cache->physical_key.dim() == 4 && cache->physical_value.dim() == 4 &&
                  cache->physical_key.size(2) >= input.kv_length && cache->physical_value.size(2) >= input.kv_length))
                throw std::runtime_error("Qwen3.5 capture requires preallocated nonpaged KV state");
        } else {
            const auto& mixer = std::get<LinearState>(state.layers[index]).mixer;
            if (!(mixer.defined() && !mixer.pending() && mixer.view().convolution.device() == primary &&
                  mixer.view().recurrent.device() == primary))
                throw std::runtime_error("Qwen3.5 capture requires prefilled recurrent state");
        }
    }
#if TYLOINFER_HAS_CUDA
    if (input.confirmed > 0) {
        std::vector<const state::Recurrent*> mixers(state.layers.size(), nullptr);
        for (std::size_t index = 0; index < state.layers.size(); ++index)
            if (const auto* linear = std::get_if<LinearState>(&state.layers[index]))
                mixers[index] = &linear->mixer;
        const auto checkpoints = cuda::snapshot_recurrent_states(mixers);
        return finish_steps(forward_one(model, state, std::move(input), options, true, checkpoints));
    }
#endif
    return finish_steps(forward_one(model, state, std::move(input), options, true));
}

std::vector<tensor::Tensor> prepare_linear_decode_rows(const Model& model, std::span<State* const> states) {
    std::vector<tensor::Tensor> addresses(model.layers.size());
    if (states.size() < 2)
        return addresses;
    for (std::size_t index = 0; index < model.layers.size(); ++index) {
        const auto& layer = model.layers[index];
        const auto* linear = std::get_if<Linear>(&layer.weights);
        if (!linear || layer.device.is_cpu())
            continue;
        ops::DeviceScope scope(layer.device);
        addresses[index] = linear->attention.prepare_decode_rows(linear_views(states, index));
    }
    return addresses;
}

StepSequence<std::vector<models::Decoded>> forward_batch(const Model& model, std::vector<ForwardRow> rows,
                                                         const models::ForwardOptions& options, bool advance,
                                                         bool capture, std::span<const tensor::Tensor> linear_addresses,
                                                         tensor::Tensor* normalized_batch,
                                                         std::span<const state::Recurrent::State> checkpoints) {
    if (rows.empty())
        throw std::runtime_error("Qwen3.5 packed forward requires at least one row");
    if (!checkpoints.empty() && checkpoints.size() != rows.size() * model.layers.size())
        throw std::invalid_argument("recurrent checkpoint geometry mismatch");
    const tensor::Device primary{model.device.type, options.primary};
    ops::DeviceScope scope(primary);
    std::vector<PreparedRow> prepared;
    try {
        prepared.reserve(rows.size());
        for (auto& row : rows) {
            auto value = prepare_row(model, std::move(row), options, advance, capture);
            if (!(value.batch == 1))
                throw std::runtime_error("Qwen3.5 packed forward requires B=1 rows");
            prepared.push_back(std::move(value));
        }

        std::vector<tensor::Tensor> hidden;
        hidden.reserve(prepared.size());
        for (auto& row : prepared)
            hidden.push_back(ops::contiguous(ops::copy(row.embeddings, primary)));
        const auto snapshot = [&](const tensor::Tensor& value) {
            return ops::clone(ops::contiguous(ops::cast(ops::copy(value, primary), tensor::kFloat32)));
        };
        for (std::size_t row_index = 0; row_index < prepared.size(); ++row_index)
            if (prepared[row_index].input.trace)
                prepared[row_index].input.trace->push_back(snapshot(hidden[row_index]));

        std::vector<tensor::Tensor> loop_streams(prepared.size());
        tensor::Tensor packed_loop_streams;
        std::vector<std::int64_t> offsets(prepared.size() + 1, 0);
        for (std::size_t index = 0; index < prepared.size(); ++index)
            offsets[index + 1] = offsets[index] + prepared[index].tokens;
        const auto* draft = model.predictor();
        const bool want_taps =
            draft && !draft->target_layers().empty() &&
            std::ranges::any_of(prepared, [](const auto& row) { return bool(row.state->predictor); });
        const auto targets = want_taps ? draft->target_layers() : std::span<const std::int64_t>{};
        const auto tap_tail = want_taps && !normalized_batch ? draft->target_context_window() : 0;
        std::vector<std::uint8_t> tap_rows;
        if (tap_tail)
            for (const auto& row : prepared)
                tap_rows.push_back(bool(row.state->predictor));
        PackedTargetTaps taps(targets, 1, primary, offsets, tap_tail, tap_rows);
        std::vector<State*> ordinary_rows;
        if (prepared.size() > 1 && std::all_of(prepared.begin(), prepared.end(), [](const auto& row) {
                return row.tokens == 1 && row.input.confirmed == 0 && row.step.cache_position > 0;
            })) {
            for (const auto& row : prepared)
                ordinary_rows.push_back(row.state);
        }
        std::vector<tensor::Tensor> eager_addresses;
        if (!ordinary_rows.empty() && linear_addresses.empty()) {
            eager_addresses = prepare_linear_decode_rows(model, ordinary_rows);
            linear_addresses = eager_addresses;
        }
        tensor::Tensor packed_hidden;
        models::AttentionRowBatch attention_batch;
        const bool tracing = std::ranges::any_of(prepared, [](const auto& row) { return row.input.trace; });
        const bool packed_verification = prepared.size() > 1 && std::ranges::any_of(prepared, [](const auto& row) {
                                             return row.input.confirmed > 0;
                                         });
        const auto window = prepared.front().tokens;
        const auto lanes = static_cast<std::int64_t>(prepared.size());
        const bool equal_verification = packed_verification && std::ranges::all_of(prepared, [&](const auto& row) {
                                            return row.tokens == window && row.input.confirmed == 1;
                                        });
        if (model.device.is_metal() && equal_verification && !capture && linear_addresses.empty()) {
            std::vector<State*> states;
            for (const auto& row : prepared)
                states.push_back(row.state);
            eager_addresses = prepare_linear_decode_rows(model, states);
            linear_addresses = eager_addresses;
        }
        const auto publish_hidden = [&](const tensor::Tensor& packed, std::int64_t layer) {
            taps.capture(layer, packed);
            ops::schedule_layer(packed, layer);
            for (std::size_t index = 0; index < prepared.size(); ++index) {
                hidden[index] = ops::slice(packed, 1, offsets[index], offsets[index + 1]);
                if (prepared[index].input.trace)
                    prepared[index].input.trace->push_back(snapshot(hidden[index]));
            }
        };

        for (std::size_t layer_index = 0; layer_index < model.layers.size(); ++layer_index) {
            co_yield LayerEvent{LayerEvent::Phase::begin, LayerEvent::Mode::packed};
            const auto& layer = model.layers[layer_index];
            ops::DeviceScope layer_scope(layer.device);
            const auto& rope = rope_for(model, layer);
            const auto checkpoint = [&](std::size_t row) -> const state::Recurrent::State* {
                if (checkpoints.empty())
                    return nullptr;
                const auto& saved = checkpoints[layer_index * prepared.size() + row];
                return saved.defined() ? &saved : nullptr;
            };
            const auto attend_rows = [&](tensor::Tensor input) -> AttentionResult {
                const auto count = static_cast<std::int64_t>(ordinary_rows.size());
                const auto as_batch = [&] {
                    return ops::reshape(ops::copy(input, layer.device), {count, 1, input.size(-1)});
                };
                const auto as_packed = [count](const tensor::Tensor& value) {
                    return ops::reshape(value, {1, count, value.size(-1)});
                };
                if (const auto* full = std::get_if<Full>(&layer.weights)) {
                    std::vector<models::AttentionRow> lanes;
                    lanes.reserve(ordinary_rows.size());
                    for (auto& row : prepared)
                        lanes.push_back(full_attention_row(full->attention, row.state->layers[layer_index],
                                                           layer_step(layer, row.step), options, layer.device, 1, 1));
                    auto* trace = options.trace_layer >= 0 && options.trace_layer == full->attention.layer
                                      ? options.trace
                                      : nullptr;
                    auto output = full->attention.forward_rows(as_batch(), lanes, rope, attention_batch, trace);
                    return {as_packed(output[0]), as_packed(output[1]), {}};
                }
                if (layer_index < linear_addresses.size() && linear_addresses[layer_index]) {
                    const auto& linear = std::get<Linear>(layer.weights);
                    auto& mixer = std::get<LinearState>(ordinary_rows.front()->layers[layer_index]).mixer;
                    auto joined =
                        linear.attention.forward_rows(as_batch(), mixer.decode_view(), linear_addresses[layer_index]);
                    if (joined.output)
                        return {as_packed(joined.residual), as_packed(joined.output), {}};
                }
                return {};
            };
            const auto attend_packed = [&](const tensor::Tensor& branch, bool scaled_readout) -> AttentionResult {
                const auto packed_input = [&] {
                    return branch ? branch : packed_hidden ? packed_hidden : ops::cat(hidden, 1);
                };
                AttentionResult packed_attention;
                if (!ordinary_rows.empty()) {
                    packed_attention = attend_rows(packed_input());
                    if (packed_attention.output)
                        return packed_attention;
                }
                std::optional<LinearProjection> projected;
                if (packed_verification) {
                    auto input = ops::contiguous(ops::copy(packed_input(), layer.device));
                    if (const auto* full = std::get_if<Full>(&layer.weights)) {
                        std::vector<models::AttentionRow> lanes;
                        lanes.reserve(prepared.size());
                        for (auto& row : prepared)
                            lanes.push_back(full_attention_row(full->attention, row.state->layers[layer_index],
                                                               layer_step(layer, row.step), options, layer.device, 1,
                                                               row.tokens));
                        auto* trace = options.trace_layer >= 0 && options.trace_layer == full->attention.layer
                                          ? options.trace
                                          : nullptr;
                        auto output =
                            full->attention.forward_packed(input, lanes, offsets, rope, attention_batch, trace);
                        packed_attention = {std::move(output[0]), std::move(output[1]), {}};
                    } else {
                        const auto& linear = std::get<Linear>(layer.weights).attention;
                        projected = linear.project_inputs(input, true);
                        if (equal_verification && linear.verify_window(lanes, window) &&
                            layer_index < linear_addresses.size() && linear_addresses[layer_index]) {
                            for (std::size_t i = 0; i < prepared.size(); ++i) {
                                const auto& row = prepared[i];
                                auto& mixer = std::get<LinearState>(row.state->layers[layer_index]).mixer;
                                if (const auto* saved = checkpoint(i))
                                    mixer.begin(row.step.cache_position, 1, window, *saved);
                                else
                                    mixer.begin(row.step.cache_position, 1, window);
                            }
                            auto& first = std::get<LinearState>(prepared.front().state->layers[layer_index]).mixer;
                            models::LinearInputs journal;
                            auto joined = linear.forward_verify_rows(
                                ops::reshape(input, {lanes, window, input.size(-1)}), first.decode_view(),
                                projected->windows(lanes, window), journal, linear_addresses[layer_index]);
                            if (joined.output) {
                                for (std::int64_t lane = 0; lane < lanes; ++lane) {
                                    auto& state = std::get<LinearState>(prepared[lane].state->layers[layer_index]);
                                    state.projected = {
                                        {},
                                        {},
                                        ops::slice(journal.qkv, 0, lane, lane + 1),
                                        journal.gate ? ops::slice(journal.gate, 0, lane, lane + 1) : tensor::Tensor{},
                                        journal.beta ? ops::slice(journal.beta, 0, lane, lane + 1) : tensor::Tensor{},
                                        1,
                                        window,
                                        false,
                                        journal.updates
                                            ? ops::reshape(ops::slice(journal.updates, 0, lane, lane + 1),
                                                           {window, linear.value_heads, journal.updates.size(-1)})
                                            : tensor::Tensor{}};
                                }
                                packed_attention = {
                                    std::move(input),
                                    ops::reshape(joined.output, {1, offsets.back(), joined.output.size(-1)}),
                                    {}};
                            } else {
                                for (const auto& row : prepared)
                                    std::get<LinearState>(row.state->layers[layer_index]).mixer.commit();
                            }
                        }
                    }
                }
                if (!packed_attention.output) {
                    std::vector<AttentionResult> attended;
                    attended.reserve(prepared.size());
                    for (std::size_t row_index = 0; row_index < prepared.size(); ++row_index) {
                        attended.push_back(forward_attention(
                            layer, prepared[row_index].state->layers[layer_index],
                            branch ? ops::slice(branch, 1, offsets[row_index], offsets[row_index + 1])
                                   : std::move(hidden[row_index]),
                            prepared[row_index].step, prepared[row_index].input.confirmed, rope, options,
                            prepared[row_index].state->transposed(), scaled_readout,
                            projected ? std::optional(projected->slice(offsets[row_index], offsets[row_index + 1]))
                                      : std::nullopt,
                            checkpoint(row_index)));
                    }
                    const bool normalized = std::any_of(attended.begin(), attended.end(), [](const auto& attention) {
                        return attention.normalized.defined();
                    });
                    std::vector<tensor::Tensor> residuals, values;
                    residuals.reserve(attended.size());
                    values.reserve(attended.size());
                    for (auto& attention : attended) {
                        if (normalized && !attention.normalized) {
                            auto pair = prepare_ffn(std::get<Linear>(layer.weights), attention);
                            attention = {std::move(pair[0]), {}, std::move(pair[1])};
                        }
                        residuals.push_back(std::move(attention.residual));
                        values.push_back(normalized ? std::move(attention.normalized) : std::move(attention.output));
                    }
                    packed_attention = {
                        residuals.size() == 1 ? std::move(residuals.front()) : ops::cat(residuals, 1), {}, {}};
                    (normalized ? packed_attention.normalized : packed_attention.output) =
                        values.size() == 1 ? std::move(values.front()) : ops::cat(values, 1);
                    if (projected)
                        packed_attention.output =
                            std::get<Linear>(layer.weights).attention.project_output(packed_attention.output);
                }
                return packed_attention;
            };
            if (layer.loop_mix && (!ordinary_rows.empty() || packed_verification)) {
                const auto& config = *model.config.loop;
                const auto& weights = *layer.loop_mix;
                if (packed_loop_streams)
                    packed_loop_streams = ops::copy(packed_loop_streams, layer.device);
                else {
                    const auto input = ops::copy(packed_hidden ? packed_hidden : ops::cat(hidden, 1), layer.device);
                    packed_loop_streams = ops::repeat(ops::unsqueeze(input, 2), {1, 1, 2, 1});
                }
                const auto route = [&](const tensor::Tensor& fn, const tensor::Tensor& bias) {
                    return ops::mix_two_streams(packed_loop_streams, fn, bias, config.pre_scale, config.iterations,
                                                config.fixed_identity);
                };
                const auto attention = route(weights.attention, weights.attention_bias);
                auto output = attend_packed(attention.branch, false).output;
                packed_loop_streams = ops::merge_two_streams(
                    packed_loop_streams, ops::contiguous(ops::cast(output, packed_loop_streams.scalar_type())),
                    attention);
                const auto ffn = route(weights.ffn, weights.ffn_bias);
                packed_hidden = end_loop_layer(
                    config, layer_index, packed_loop_streams, ffn, loop_ffn(layer, model.config, ffn.branch),
                    tracing || taps.contains(layer_index) || enters_layer_without_streams(model, layer_index));
                if (packed_hidden)
                    publish_hidden(packed_hidden, layer_index);
                else
                    ops::schedule_layer(packed_loop_streams, layer_index);
                co_yield LayerEvent{LayerEvent::Phase::end, LayerEvent::Mode::packed};
                continue;
            }
            if (layer.loop_mix) {
                packed_hidden = {};
                std::vector<ops::TwoStreamMix> routes;
                std::vector<tensor::Tensor> branches;
                routes.reserve(prepared.size());
                branches.reserve(prepared.size());
                for (std::size_t index = 0; index < prepared.size(); ++index) {
                    auto& row = prepared[index];
                    routes.push_back(begin_loop_ffn(layer, *model.config.loop, loop_streams[index], hidden[index],
                                                    row.state->layers[layer_index], row, rope, options,
                                                    checkpoint(index)));
                    branches.push_back(routes.back().branch);
                }
                const auto packed =
                    loop_ffn(layer, model.config, branches.size() == 1 ? branches.front() : ops::cat(branches, 1));
                for (std::size_t index = 0; index < routes.size(); ++index) {
                    hidden[index] = end_loop_layer(*model.config.loop, layer_index, loop_streams[index], routes[index],
                                                   ops::slice(packed, 1, offsets[index], offsets[index + 1]),
                                                   prepared[index].input.trace || taps.contains(layer_index) ||
                                                       enters_layer_without_streams(model, layer_index));
                    if (prepared[index].input.trace)
                        prepared[index].input.trace->push_back(snapshot(hidden[index]));
                }
                if (taps.contains(layer_index))
                    taps.capture(layer_index, hidden.size() == 1 ? hidden.front() : ops::cat(hidden, 1));
                for (std::size_t index = 0; index < hidden.size(); ++index)
                    ops::schedule_layer(hidden[index] ? hidden[index] : loop_streams[index], layer_index);
                co_yield LayerEvent{LayerEvent::Phase::end, LayerEvent::Mode::packed};
                continue;
            }
            const bool scaled_readout = layer.device.is_cuda() && std::holds_alternative<Linear>(layer.weights) &&
                                        std::all_of(hidden.begin(), hidden.end(), [](const auto& value) {
                                            return value.scalar_type() == tensor::kFloat16;
                                        });
            auto packed_attention = attend_packed({}, scaled_readout);
            auto packed = finish_layer(layer, std::move(packed_attention), options);
            packed_hidden = packed;
            if (std::get_if<Linear>(&layer.weights) != nullptr) {
                for (auto& row : prepared) {
                    if (capture || row.input.confirmed == 0)
                        continue;
                    auto& linear = std::get<LinearState>(row.state->layers[layer_index]);
                    ++linear.speculative_projection_batches;
                    ++linear.speculative_ffn_batches;
                }
            }
            publish_hidden(packed, layer_index);
            co_yield LayerEvent{LayerEvent::Phase::end, LayerEvent::Mode::packed};
        }

        for (auto& row : prepared) {
            if (advance && (!row.input.positions || row.input.advance))
                row.state->cache_pos += row.tokens;
        }
        auto raw_packed = std::move(packed_hidden);
        if (!raw_packed)
            raw_packed = hidden.size() == 1 ? std::move(hidden.front()) : ops::cat(hidden, 1);
        raw_packed = ops::contiguous(ops::copy(raw_packed, primary));
        auto finalized = model.normalize(raw_packed, 1, offsets.back());
        const auto features = taps.finish();
        if (normalized_batch)
            *normalized_batch = finalized;
        std::vector<models::Decoded> result;
        result.reserve(prepared.size());
        for (std::size_t row_index = 0; row_index < prepared.size(); ++row_index) {
            models::Decoded decoded;
            decoded.hidden = ops::slice(finalized, 1, offsets[row_index], offsets[row_index + 1]);
            if (taps)
                decoded.raw = taps.row(features, row_index);
            else
                decoded.raw = model.config.loop ? decoded.hidden
                                                : ops::slice(raw_packed, 1, offsets[row_index], offsets[row_index + 1]);
            if (prepared[row_index].input.raw_hidden) {
                *prepared[row_index].input.raw_hidden = decoded.raw;
            }
            result.push_back(std::move(decoded));
        }
        co_yield std::move(result);
    } catch (...) {
        for (auto& row : prepared)
            if (row.state)
                row.state->abort_speculative();
        throw;
    }
}

bool Model::supports_speculation() const noexcept {
    return !layer_stream && !layers.empty() && std::all_of(layers.begin(), layers.end(), [](const Layer& layer) {
        if (const auto* full = std::get_if<Full>(&layer.weights))
            return !full->attention.sliding;
        return true;
    });
}

#if !TYLOINFER_HAS_CUDA
StepSequence<models::Decoded> Model::decode(models::Input, models::State&, const models::ForwardOptions&,
                                            const models::DecodeOptions&) const {
    return {};
}
#endif

void replay_layers(const Model& model, State& state, std::int64_t retained) {
    for (std::size_t index = 0; index < state.layers.size(); ++index) {
        auto* linear = std::get_if<LinearState>(&state.layers[index]);
        if (linear == nullptr)
            continue;
        const auto& block = model.layers[index];
        ops::DeviceScope scope(block.device);
        const auto* layer = std::get_if<Linear>(&block.weights);
        if (!(layer != nullptr))
            throw std::runtime_error("Qwen3.5 recurrent layer weight kind mismatch");
        layer->attention.replay(linear->mixer.decode_view(), linear->projected, retained);
    }
}

StepSequence<bool> Model::replay(State& state, std::int64_t accepted, [[maybe_unused]] bool capture) const {
    if (!state.belongs_to(*this))
        throw std::runtime_error("Qwen3.5 state belongs to another model");
    if (!(state.speculative_start >= 0 && accepted >= 0))
        throw std::runtime_error("no speculative transaction");
    struct Rollback {
        State& state;
        ~Rollback() {
            if (state.speculating())
                state.abort_speculative();
        }
    } rollback{state};
    const auto keep = state.rewind(accepted, true);
    const auto retained = keep - state.speculative_start;
    std::optional<bool> graph_result;
#if TYLOINFER_HAS_CUDA
    auto graph = replay_graph(*this, state, retained, capture);
    while (auto step = graph.next()) {
        if (step.graph)
            co_yield std::move(*step.graph);
        else if (step.value)
            graph_result = *step.value;
    }
#endif
    if (!graph_result.has_value())
        replay_layers(*this, state, retained);
    state.finish_speculative(false);
    state.cache_pos = keep;
    co_yield graph_result.value_or(false);
}

} // namespace tyloi::models::qwen35
