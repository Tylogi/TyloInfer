#include "engine/error.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "support.h"
#include "engine/models/qwen4/batch.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/common/mtp.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include <stdexcept>
#include "engine/ops/ops.h"
#include "engine/ops/residual.h"
#include "engine/ops/gdn.h"
#include "engine/ops/qsa.h"
#include "engine/generation/sequence.h"
#include "engine/generation/prefill/budget.h"
#include "engine/util/log.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <optional>
#include <tuple>
#include "engine/models/qwen4/runtime_family.h"

namespace tyloi::models::qwen4 {
using namespace ::tyloi::cuda;

// Keep a layer's weights and attention staging available across compute tiles.
// Attention and PLE still advance in causal token order.
tyloi::models::PrefillPlan qwen4::Model::prefill_plan(const tyloi::models::State& value,
                                                      const tyloi::models::PrefillOptions& policy) const {
    const auto& state = checked_state<State>(value, *this);
    if (policy.tokens <= 128 || policy.tokens > 16384 || state.speculative_start >= 0 || policy.transformed ||
        policy.compute <= 8 || policy.first != 0 || (policy.last != 0 && policy.last != policy.tokens))
        return {false, 8192};
    // Layer-major only amortizes layer staging across multiple compute tiles.
    if (policy.tokens <= policy.compute)
        return {false, 8192};
    for (const auto& block : layers)
        if (block->device.is_cpu() || block->device.index != device.index)
            return {false, 8192};
    return {true, policy.tokens};
}

tyloi::StepSequence<tyloi::models::Prefill> qwen4::Model::prefill(tyloi::models::Input input,
                                                                  tyloi::models::State& value,
                                                                  const tyloi::models::ForwardOptions& options,
                                                                  const tyloi::models::PrefillOptions& policy) const {
    if (!prefill_plan(value, policy).layered)
        co_return;
    auto& state = checked_state<State>(value, *this);
    const auto& model = *this;
    auto ids_handle = input.ids;
    auto compute_chunk = policy.compute;
    const bool raw_hidden = input.raw_hidden != nullptr;
    const bool raw_hidden_host = policy.raw_host;
    const auto tap_layers =
        raw_hidden && model.predictor() ? model.predictor()->target_layers() : std::span<const int64_t>{};
    auto ids = ids_handle.dense();
    if (!(ids.dim() == 2 && ids.size(0) == 1 && prefill_plan(state, policy).layered))
        throw std::runtime_error(
            "layer-major prefill requires a bounded single-device Qwen4 chunk and whole-layer cache");
    if (!(compute_chunk > 8))
        throw std::runtime_error("layer-major compute chunk must exceed decode width");
    const auto tokens = ids.size(1);
    compute_chunk = std::min(compute_chunk, tokens);
    const auto cache_start = state.cache_pos;
    const auto maximum = model.metadata.max_position_embeddings;
    if (!(tokens > 0 && cache_start >= 0 && cache_start <= maximum && tokens <= maximum - cache_start))
        throw std::runtime_error("Qwen4 requires unpadded causal cache positions");
    const tensor::Device cpu(tensor::kCPU);
    std::size_t ple_host = 0, previous = 0;
    for (const auto& block : model.layers) {
        std::size_t current = 0;
        if (block->ple && block->ple->graph_supported()) {
            for (const auto& [target, bytes] : block->ple->graph_stage_growth(compute_chunk, model.device))
                if (target.is_cpu())
                    current = ::tyloi::engine::prefill_budget_add(current, bytes);
        }
        ple_host = std::max(ple_host, ::tyloi::engine::prefill_budget_add(previous, current));
        previous = current;
    }
    const auto raw_rows = tap_layers.empty() ? model.config.streams : int64_t(tap_layers.size());
    const auto raw_host =
        raw_hidden && raw_hidden_host
            ? tensor::make_contiguous_view(nullptr, std::array<int64_t, 3>{tokens, model.config.hidden, raw_rows},
                                           tensor::kFloat32, cpu)
                  .nbytes()
            : 0;
    std::vector<tyloi::ops::Qsa::State*> qsa_states;
    for (const auto& layer : state.layers)
        if (layer->qsa)
            qsa_states.push_back(layer->qsa.get());
    std::optional<tyloi::ops::Qsa::HostLoan> host_workspace(std::in_place, qsa_states, std::max(ple_host, raw_host),
                                                            cache_start + tokens, compute_chunk);
    auto growth = state.growth(input, options);
    cuda::add_graph_growth(growth, cpu, std::size_t(tokens) * sizeof(int64_t));
    cuda::add_graph_growth(growth, cpu, host_workspace->bytes());
    co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, std::move(growth)};

    ids = model.device_ids(ids).dense();
    auto capture = tyloi::ops::ProfileCapture::prefill_once(tokens);
    const auto reserve = std::size_t(1) << 30;
    const auto row_bytes = std::size_t(model.config.hidden) * model.config.streams * sizeof(float) * 8;
    const auto sequence_reserve =
        std::size_t(tokens) * model.config.hidden * sizeof(float) * (model.config.streams * 3 + tap_layers.size() * 2);
    capture.suspend();
    co_yield tyloi::Workspace{reserve + sequence_reserve, nullptr,
                              tyloi::Workspace::Tile{tokens, row_bytes, &compute_chunk}};
    capture.resume();
    tyloi::cuda::ResidentAllocationScope persistent_preamble;
    if (cache_start == 0)
        state.reset(1);
    state.begin_forward();
    auto current = ::tyloi::cuda::arange(cache_start, cache_start + tokens, ids.options());
    if (state.decode_position_delta)
        current = current + state.decode_position_delta;
    auto prepared = std::move(current);
    if ((prepared.dim() == 2 || prepared.dim() == 3) && prepared.size(0) == 4)
        prepared = prepared.narrow(0, 1, 3);
    auto prepared_full =
        state.positions.defined() ? ::tyloi::cuda::cat({state.positions.dense(), prepared}, -1) : prepared;
    if (!((prepared.dim() == 1 || (prepared.dim() == 2 && prepared.size(0) == 3) ||
           (prepared.dim() == 3 && prepared.size(0) == 3 && prepared.size(1) == 1)) &&
          prepared.size(-1) == tokens))
        throw std::runtime_error("Qwen4 positions require [T], [3,T], [4,T], [3,B,T] or [4,B,T]");
    auto cpu_ids = ids.to(tensor::kCPU, tensor::kInt64).contiguous();
    host_workspace->prepare();
    const auto first_ids = cpu_ids.narrow(1, 0, compute_chunk);
    const auto prefetch = [&](std::size_t layer) {
        if (layer < model.layers.size() && model.layers[layer]->ple)
            model.layers[layer]->ple->prefetch_tokens(state.layers[layer]->ple, first_ids);
    };
    prefetch(0);
    persistent_preamble.finish();
    tensor::DenseTensor hidden = ::tyloi::cuda::empty({1, tokens, model.metadata.hidden_size * model.metadata.hc_mult},
                                                      ids.options().dtype(tensor::kFloat16));
    for (int64_t begin = 0; begin < tokens; begin += compute_chunk) {
        capture.suspend();
        co_yield tyloi::StepState::advanced;
        capture.resume();
        const auto count = std::min(compute_chunk, tokens - begin);
        auto input =
            model.repeat_hidden(model.embed_tokens(ids.narrow(1, begin, count)), model.metadata.hc_mult).dense();
        if (!(input.scalar_type() == hidden.scalar_type() && input.size(-1) == hidden.size(-1)))
            throw std::runtime_error("layer-major embedding geometry changed");
        hidden.narrow(1, begin, count).copy_(input);
    }
    const bool batch_experts = model.config.experts;
    const bool bulk_gr = batch_experts && tokens <= 16384;
    // Limit whole-sequence QKV staging while MTP weights are resident.
    const bool bulk_gdn = bulk_gr && tokens <= 9216;
    const auto projection_rows = batch_experts ? std::min<int64_t>(1024, compute_chunk) : 0;

    const auto started =
        util::log_enabled(util::LogLevel::debug) ? std::optional{std::chrono::steady_clock::now()} : std::nullopt;
    const auto tap_plan = target_tap_plan(model.config.variant);
    std::optional<models::TargetTaps> taps(std::in_place, tap_layers, tap_plan.streams(model.metadata.hc_mult),
                                           model.device);
    tensor::DenseTensor pending_branch, pending_gate;
    int layer = 0;
    for (auto& block : model.layers) {
        auto& layer_state = *state.layers[layer];
        std::optional<tyloi::ops::Qsa::LayerPrefill> attention_workspace;
        if (layer_state.qsa && tokens > compute_chunk)
            attention_workspace.emplace(*layer_state.qsa, cache_start + tokens);
        capture.suspend();
        co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::begin, tyloi::LayerEvent::Mode::tiled};
        capture.resume();
        prefetch(std::size_t(layer) + 1);
        tensor::DenseTensor next_hidden = hidden;
        tensor::DenseTensor ffn_inputs, ffn_gate;
        tyloi::ops::Residual::Result attention_result;
        tensor::DenseTensor attention_output, tap_input;
        if (bulk_gr) {
            auto& qwen_block = *block;
            tensor::DenseTensor source = hidden;
            if (qwen_block.ple) {
                for (int64_t begin = 0; begin < tokens; begin += compute_chunk) {
                    capture.suspend();
                    co_yield tyloi::StepState::advanced;
                    capture.resume();
                    const auto count = std::min(compute_chunk, tokens - begin);
                    auto chunk_ids = ids.narrow(1, begin, count);
                    auto host_ids = cpu_ids.narrow(1, begin, count);
                    if (begin)
                        qwen_block.ple->prefetch_tokens(layer_state.ple, host_ids);
                    auto input =
                        qwen4::prefill_ple(qwen_block, layer_state, hidden.narrow(1, begin, count), chunk_ids, host_ids)
                            .dense();
                    if (begin == 0)
                        source = ::tyloi::cuda::empty(hidden.sizes(), input.options());
                    source.narrow(1, begin, count).copy_(input);
                }
            }
            {
                tyloi::ops::ProfileRange range("prefill.gr_attention");
                if (pending_branch.defined()) {
                    try {
                        attention_result = qwen_block.attention_gr.pre_after(pending_branch, source, pending_gate);
                    } catch (const engine::ResourceExhausted&) {
                        // Optional fusion must not exclude the original in-place
                        // post path when its extra live output cannot be admitted.
                        source =
                            model.layers[layer - 1]->ffn_gr.post(pending_branch, source, pending_gate, source).dense();
                        attention_result = qwen_block.attention_gr.pre(source);
                    }
                } else
                    attention_result = qwen_block.attention_gr.pre(source);
                pending_branch = {};
                pending_gate = {};
                range.finish();
            }
            tap_plan.capture_input(*taps, layer, attention_result.mixed);
            if (bulk_gdn && qwen_block.gdn) {
                capture.suspend();
                co_yield tyloi::StepState::advanced;
                capture.resume();
                const tyloi::ops::Gdn::ProjectionScope projection_rows(compute_chunk);
                tyloi::ops::ProfileRange range("prefill.gdn");
                attention_output = qwen_block.gdn->forward(layer_state.gdn, attention_result.mixed, true, 0).dense();
                range.finish();
            }
        }
        for (int64_t begin = 0; begin < tokens; begin += compute_chunk) {
            capture.suspend();
            co_yield tyloi::StepState::advanced;
            capture.resume();
            if (bulk_gdn && block->gdn)
                continue;
            const auto count = std::min(compute_chunk, tokens - begin);
            capture.resume();
            auto chunk_ids = ids.narrow(1, begin, count);
            auto host_ids = cpu_ids.narrow(1, begin, count);
            auto positions = prepared.narrow(-1, begin, count);
            auto full_positions = prepared_full.narrow(-1, 0, cache_start + begin + count);
            if (!bulk_gr && begin && block->ple)
                block->ple->prefetch_tokens(layer_state.ple, host_ids);
            auto input = hidden.narrow(1, begin, count);
            tensor::DenseTensor output;
            tensor::Tensor attention_input;
            auto* capture_input = bulk_gr ? nullptr : tap_plan.input_slot(*taps, layer, attention_input);
            if (bulk_gr) {
                auto& qwen_block = *block;
                auto attention_chunk =
                    qwen4::prefill_attention_core(qwen_block, layer_state,
                                                  attention_result.mixed.dense().narrow(1, begin, count), positions,
                                                  full_positions)
                        .dense();
                if (!attention_output.defined()) {
                    auto shape = attention_chunk.sizes().vec();
                    shape[1] = tokens;
                    attention_output = ::tyloi::cuda::empty(shape, attention_chunk.options());
                }
                attention_output.narrow(1, begin, count).copy_(attention_chunk);
                continue;
            } else if (batch_experts) {
                auto& qwen_block = *block;
                auto mix = qwen4::prefill_attention(qwen_block, layer_state, input, chunk_ids, host_ids, positions,
                                                    full_positions, capture_input);
                if (!ffn_inputs.defined()) {
                    ffn_inputs = ::tyloi::cuda::empty({1, tokens, model.hidden_size()},
                                                      mix.mixed.dense().options().dtype(tensor::kFloat16));
                    ffn_gate = ::tyloi::cuda::empty({1, tokens, mix.gate.size(-1)}, mix.gate.dense().options());
                }
                // The MoE casts the router/FFN source to half at this boundary.
                ffn_inputs.narrow(1, begin, count).copy_(mix.mixed.dense().to(tensor::kFloat16));
                ffn_gate.narrow(1, begin, count).copy_(mix.gate.dense());
                output = mix.residual.dense();
            } else
                output = qwen4::forward(*block, layer_state, input, chunk_ids, positions, full_positions, 0, host_ids,
                                        begin, tokens, capture_input)
                             .dense();
            if (capture_input) {
                if (!tap_input.defined()) {
                    auto shape = attention_input.dense().sizes().vec();
                    shape[1] = tokens;
                    tap_input = ::tyloi::cuda::empty(shape, attention_input.dense().options());
                }
                tap_input.narrow(1, begin, count).copy_(attention_input.dense());
            }
            // Retain the original rounding at every layer boundary. The next
            // chunk is independent of this input once its cache writes retire.
            if (!(output.sizes() == input.sizes()))
                throw std::runtime_error("layer-major decoder changed hidden shape");
            if (begin == 0 && output.scalar_type() != hidden.scalar_type()) {
                next_hidden = ::tyloi::cuda::empty(hidden.sizes(), output.options());
            }
            if (!(output.scalar_type() == next_hidden.scalar_type()))
                throw std::runtime_error("layer-major decoder output dtype changed within a layer");
            next_hidden.narrow(1, begin, count).copy_(output);
        }
        if (!bulk_gr)
            tap_plan.capture_input(*taps, layer, tap_input);
        tap_input = {};
        attention_workspace.reset();
        // Attention's decoded matrices are no longer needed by FFN. Keep
        // reuse within each phase, without retaining both sets at peak memory.
        if (tokens > 9216) {
            capture.suspend();
            co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::clear};
            capture.resume();
        }
        if (bulk_gr) {
            auto& qwen_block = *block;
            tyloi::ops::Residual::Result mix;
            {
                tyloi::ops::ProfileRange range("prefill.gr_ffn_pre");
                mix = qwen_block.ffn_gr.pre_after(attention_output, attention_result.residual, attention_result.gate);
                range.finish();
            }
            ffn_inputs = mix.mixed.dense().to(tensor::kFloat16);
            ffn_gate = mix.gate.dense();
            next_hidden = mix.residual.dense();
            attention_result = {};
            attention_output = {};
        }
        if (tokens > 9216) {
            capture.suspend();
            co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::clear};
            capture.resume();
        }
        // The new residual owns the next layer's values. Prior hidden readers
        // have already been submitted before this stream-ordered release.
        if (tokens > 9216)
            hidden = {};
        if (batch_experts) {
            auto& qwen_block = *block;
            tensor::DenseTensor ffn_output;
            for (int64_t begin = 0; begin < tokens;) {
                capture.suspend();
                co_yield tyloi::StepState::advanced;
                capture.resume();
                auto count = std::min<int64_t>(8192, tokens - begin);
                const auto tail = tokens - begin - count;
                // Keep tiny tails in the prefill path to retain shared prefill images.
                if (tail > 0 && tail <= 8)
                    count -= 16 - tail;
                tyloi::ops::ProfileRange range("prefill.ffn");
                auto part = tyloi::models::qwen4::feed_forward(qwen_block, ffn_inputs.narrow(1, begin, count),
                                                               projection_rows, begin, tokens)
                                .dense();
                range.finish();
                if (count == tokens) {
                    ffn_output = std::move(part);
                    break;
                }
                if (!ffn_output.defined()) {
                    auto shape = part.sizes().vec();
                    shape[1] = tokens;
                    ffn_output = ::tyloi::cuda::empty(shape, part.options());
                }
                ffn_output.narrow(1, begin, count).copy_(part);
                begin += count;
            }
            if (!ffn_output.defined())
                throw std::runtime_error("expert prefill produced no output");
            // Keep the branch and gate until the following HC preparation can
            // perform the same FP32 post before normalizing. PLE boundaries and
            // the last layer still materialize the ordinary hidden tensor.
            const bool defer_post = model.config.variant == Variant::released && bulk_gr &&
                                    layer + 1 < int(model.layers.size()) && !model.layers[layer + 1]->ple &&
                                    ffn_output.scalar_type() == tensor::kFloat32 && ffn_output.is_contiguous() &&
                                    ffn_gate.scalar_type() == tensor::kFloat32 && ffn_gate.is_contiguous() &&
                                    model.layers[layer + 1]->attention_gr.can_chain(next_hidden);
            if (defer_post) {
                pending_branch = std::move(ffn_output);
                pending_gate = ffn_gate;
            } else {
                tensor::DenseTensor post_hidden = next_hidden;
                for (int64_t begin = 0; begin < tokens; begin += compute_chunk) {
                    capture.suspend();
                    co_yield tyloi::StepState::advanced;
                    capture.resume();
                    const auto count = std::min(compute_chunk, tokens - begin);
                    const auto destination = post_hidden.narrow(1, begin, count);
                    auto output = qwen_block.ffn_gr
                                      .post(ffn_output.narrow(1, begin, count), next_hidden.narrow(1, begin, count),
                                            ffn_gate.narrow(1, begin, count), destination)
                                      .dense();
                    if (output.data_ptr() == destination.data_ptr())
                        continue;
                    if (begin == 0 && output.scalar_type() != next_hidden.scalar_type())
                        post_hidden = ::tyloi::cuda::empty(next_hidden.sizes(), output.options());
                    if (!(output.scalar_type() == post_hidden.scalar_type()))
                        throw std::runtime_error("expert-batched residual dtype changed");
                    post_hidden.narrow(1, begin, count).copy_(output);
                }
                next_hidden = std::move(post_hidden);
            }
        }
        hidden = std::move(next_hidden);
        // A single-stream tap needs its own copy before the next layer overwrites hidden.
        if (tap_plan.needs_output(*taps, layer))
            tap_plan.capture_output(*taps, layer, model.metadata.hc_mult == 1 ? hidden.clone() : hidden);
        capture.suspend();
        co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::end};
        capture.resume();
        ++layer;
        if (started && (layer % 4 == 0 || layer == int(model.layers.size()))) {
            tyloi::models::Prefill report;
            report.phase = tyloi::models::Prefill::Phase::progress;
            report.progress = tyloi::models::Prefill::Progress{
                model.device, tokens, compute_chunk, layer, static_cast<std::int64_t>(model.layers.size()), *started};
            capture.suspend();
            co_yield std::move(report);
            capture.resume();
        }
    }
    capture.resume();
    const auto begin = ((tokens - 1) / compute_chunk) * compute_chunk;
    auto finalized = qwen4_finalize_hidden(model, hidden.narrow(1, begin, tokens - begin), 1, tokens - begin);
    finalized = qwen4_last_hidden(std::move(finalized)).unsqueeze(1);
    tensor::Tensor raw;
    if (raw_hidden) {
        raw = taps->finish(hidden);
        if (raw_hidden_host)
            raw = raw.dense().to(tensor::kCPU);
    }
    taps.reset();
    hidden = {};
    tyloi::models::Prefill result;
    result.mode = tyloi::models::Prefill::Mode::layered;
    result.phase = tyloi::models::Prefill::Phase::computed;
    capture.suspend();
    co_yield result;
    capture.resume();
    result.hidden = std::move(finalized);
    result.raw = std::move(raw);
    capture.suspend();
    host_workspace->collect();
    co_yield tyloi::Workspace{0, &result.hidden, std::nullopt, raw_hidden && !raw_hidden_host ? &result.raw : nullptr};
    capture.resume();
    state.finish_forward(prepared_full, 1, tokens);
    state.cache_pos = cache_start + tokens;
    host_workspace.reset();
    result.phase = tyloi::models::Prefill::Phase::complete;
    capture.suspend();
    co_yield std::move(result);
    capture.resume();
}

} // namespace tyloi::models::qwen4
