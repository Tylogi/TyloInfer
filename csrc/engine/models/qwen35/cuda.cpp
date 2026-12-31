#include "engine/models/qwen35/forward.h"
#include "engine/models/qwen35/model.h"
#include "engine/models/qwen35/state.h"
#include "engine/backends/cuda/executor/gdn_recorded_replay_batch.h"
#include "engine/backends/cuda/executor/graph/decode.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/ops/attention/scratch.h"
#include "engine/backends/cuda/ops/attention/kv/graph.h"
#include "engine/generation/prefill/budget.h"

#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace tyloi::models::qwen35 {

struct DecodeGraphs {
    struct Checkpoint {
        std::size_t layer;
        tyloi::state::Recurrent::State initial;
        models::LinearInputs projected;
    };
    struct Cell {
        explicit Cell(cudaStream_t stream) : window(stream) {}

        tensor::Tensor ids, positions, lengths;
        models::Decoded output;
        std::vector<Checkpoint> checkpoints;
        std::unique_ptr<cuda::RecordedGdnReplayBatch> replay;
        cuda::DecodeWindow window;
        std::map<std::int64_t, std::unique_ptr<cuda::DecodeWindow>> rollbacks;
    };

    DecodeGraphs(cuda::StreamHandle stream, std::int64_t extent) : stream(std::move(stream)), extent(extent) {}

    using Key = std::tuple<std::int64_t, std::int64_t, models::DecodeOptions::Readout>;
    cuda::StreamHandle stream;
    const std::int64_t extent;
    std::shared_ptr<cuda::GraphPoolLease> pool;
    std::vector<tensor::DenseTensor> replay_workspace;
    std::map<Key, std::unique_ptr<Cell>> cells;
    Cell* active = nullptr;
};

namespace {

std::int64_t capacity(const Model& model, const State& state) {
    auto limit = std::min<std::int64_t>(model.metadata.max_position_embeddings, std::numeric_limits<int>::max());
    if (state.layers.size() != model.layers.size())
        return 0;
    for (std::size_t i = 0; i < model.layers.size(); ++i) {
        const auto& layer = model.layers[i];
        if (layer.device != model.device)
            return 0;
        if (const auto* full = std::get_if<Full>(&layer.weights)) {
            const auto* cache = std::get_if<tyloi::state::KvView>(&state.layers[i]);
            const auto& attention = full->attention;
            if (!cache || attention.sliding || !cuda::supports_contiguous_kv_graph(*cache, model.device) ||
                cache->batch != state.batch || cache->heads != attention.kv_heads ||
                cache->head_dim != attention.attention_head_dim ||
                cache->dtype != (attention.official_bf16 ? tensor::kBFloat16 : tensor::kFloat16) ||
                cache->quantization != attention.kv_quantization)
                return 0;
            limit = std::min(limit, cache->physical_key.size(2));
        } else {
            const auto* linear = std::get_if<LinearState>(&state.layers[i]);
            if (!linear || !linear->mixer.defined() || linear->mixer.pending())
                return 0;
        }
    }
    return limit;
}

std::optional<cuda::RecordedGdnReplayBatch::Plan>
plan_replay(const Model& model, State& state, const DecodeGraphs& graphs, const DecodeGraphs::Cell& cell) {
    std::vector<cuda::RecordedGdnReplayBatch::Layer> layers;
    for (const auto& checkpoint : cell.checkpoints) {
        if (!checkpoint.projected.updates)
            return std::nullopt;
        const auto index = checkpoint.layer;
        const auto& view = std::get<LinearState>(state.layers[index]).mixer.view();
        const auto& attention = std::get<Linear>(model.layers[index].weights).attention;
        // State::rewind restores the initial convolution before this batch runs.
        layers.push_back({checkpoint.projected.qkv.dense(), checkpoint.projected.updates.dense(),
                          view.convolution.dense(), view.convolution.dense(), view.recurrent.dense(),
                          int(attention.key_heads), view.transposed, attention.tiled_v_heads});
    }
    return cuda::RecordedGdnReplayBatch::plan(std::move(layers), graphs.replay_workspace);
}

} // namespace

StepSequence<models::Decoded> Model::decode(models::Input input, models::State& value,
                                            const models::ForwardOptions& forward,
                                            const models::DecodeOptions& options) const {
    auto* state = dynamic_cast<State*>(&value);
    if (layer_stream || !options.enabled || options.projection != models::DecodeOptions::Projection::hidden || !state ||
        !state->belongs_to(*this) || state->batch != 1 || state->cache_pos <= 0 || state->speculating() ||
        state->decode_position_delta != 0 || metadata.num_experts || !device.is_cuda() ||
        forward.primary != device.index || forward.trace || !input.ids || input.ids.device() != device ||
        input.ids.dim() != 2 || input.ids.size(0) != 1 ||
        (input.ids.scalar_type() != tensor::kInt32 && input.ids.scalar_type() != tensor::kInt64) || input.embeddings ||
        input.positions || input.cache_positions || input.lengths || input.image_mask || input.trace || input.suffix ||
        input.kv_length || input.attention_parts || (rope.sections && rope.sections.numel()) ||
        !mfq_cuda_graph_capture_supported())
        co_return;

    const auto start = state->cache_pos;
    const auto tokens = input.ids.size(1);
    const auto confirmed = input.confirmed;
    const auto limit = capacity(*this, *state);
    if (tokens < 1 || tokens > 8 || tokens > limit - start || confirmed < 0 || confirmed >= tokens)
        co_return;

    const auto end = start + tokens;
    const auto extent = std::clamp(options.reserve_until > 0 ? options.reserve_until : limit, end, limit);
    const DecodeGraphs::Key key{tokens, confirmed, options.readout};
    const auto stream = mfq_get_current_cuda_stream(device.index);
    auto& graphs = state->decode_graphs;
    if (graphs && (graphs->stream.stream() != stream.stream() || graphs->extent != extent))
        graphs.reset();
    if (!graphs)
        graphs = std::make_shared<DecodeGraphs>(stream, extent);
    graphs->active = nullptr;
    auto& slot = graphs->cells[key];
    if (slot && !slot->window.matches(state->storage()))
        slot.reset();
    const bool capture = !slot;
    if (capture) {
        co_yield GraphPhase::ready;
        std::size_t bytes = (2 * tokens + 1) * sizeof(std::int64_t);
        const auto tensors = state->graph_state();
        for (const auto* tensor : tensors)
            bytes = engine::prefill_budget_add(bytes, tensor->nbytes());
        std::vector<std::pair<tensor::Device, std::size_t>> growth{{device, bytes}};
        co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
        if (!graphs->pool)
            graphs->pool = cuda::GraphPoolLease::acquire(cuda::default_context(device.index), stream.stream());
        slot = std::make_unique<DecodeGraphs::Cell>(stream.stream());
        const auto opts = tensor::TensorOptions().device(device).dtype(tensor::kInt64);
        slot->ids = slot->window.buffer({1, tokens}, opts);
        slot->positions = slot->window.buffer({tokens}, opts);
        slot->lengths = slot->window.buffer({1}, opts);
    }

    auto& cell = *slot;
    ops::copy_into(cell.ids, ops::cast(input.ids, tensor::kInt64));
    ops::copy_into(cell.positions, ops::arange(start, end, device));
    ops::fill(cell.lengths, end);

    if (capture) {
        models::Input packet;
        packet.ids = cell.ids;
        packet.positions = packet.cache_positions = cell.positions;
        packet.lengths = cell.lengths;
        packet.confirmed = confirmed;
        packet.kv_length = extent;
        packet.attention_parts = ::decode_graph_attention_parts(extent, cuda::AttentionScratch::kMaxParts);
        struct Saved {
            tensor::Tensor* live;
            tensor::Tensor copy;
        };
        std::vector<Saved> saved;
        for (auto* tensor : state->graph_state())
            saved.push_back({tensor, ops::clone(*tensor)});
        const auto restore = [&] {
            if (state->speculating())
                state->finish_speculative(false);
            for (const auto& item : saved)
                ops::copy_into(*item.live, item.copy);
        };
        try {
            auto recording = cell.window.begin_capture();
            while (recording->next()) {
                std::exception_ptr failure;
                bool warm = false;
                try {
                    cell.output = capture_forward(*this, *state, packet, forward);
                    {
                        auto readout = ops::dense_scope(nullptr, device);
                        cell.output.logits = logits(cell.output.hidden);
                    }
                    if (options.readout != models::DecodeOptions::Readout::none) {
                        auto rows = ops::reshape(cell.output.logits, {tokens, -1});
                        auto ids = ops::reshape(ops::sample_greedy(ops::contiguous(rows)), {tokens});
                        if (options.readout == models::DecodeOptions::Readout::verification) {
                            auto draft = ops::reshape(ops::slice(cell.ids, 1, 1, tokens), {tokens - 1});
                            const std::array<tensor::Tensor, 2> packet{draft, ids};
                            ids = ops::cat(packet, 0);
                        }
                        cell.output.ids = std::move(ids);
                    }
                    if (confirmed > 0) {
                        for (std::size_t i = 0; i < state->layers.size(); ++i) {
                            if (const auto* linear = std::get_if<LinearState>(&state->layers[i]))
                                cell.checkpoints.push_back({i, linear->mixer.checkpoint().state, linear->projected});
                        }
                    }
                    warm = recording->finish();
                } catch (...) {
                    failure = std::current_exception();
                }
                if (failure) {
                    if (!recording->retry(failure))
                        std::rethrow_exception(failure);
                    warm = true;
                }
                restore();
                if (warm) {
                    cell.output = {};
                    cell.checkpoints.clear();
                    recording->release_warm_outputs();
                    recording->pause();
                    const auto phase = recording->admission_phase();
                    co_yield GraphRequest{phase, nullptr, recording->growth(), true};
                    recording->resume();
                }
            }
            recording->complete();
        } catch (...) {
            restore();
            throw;
        }
        cell.window.retain(state->storage());
        if (auto plan = plan_replay(*this, *state, *graphs, cell)) {
            saved.clear();
            co_yield GraphRequest{GraphPhase::admit, nullptr, plan->growth(), true};
            cell.replay = cuda::RecordedGdnReplayBatch::materialize(std::move(*plan), graphs->replay_workspace);
        }
    }

    models::Decoded result = cell.output;
    try {
        if (!cell.window.enqueue_if_device_only())
            cell.window.run();
        if (confirmed > 0) {
            state->speculative_start = start;
            state->speculative_confirmed = confirmed;
            for (const auto& checkpoint : cell.checkpoints) {
                auto& linear = std::get<LinearState>(state->layers[checkpoint.layer]);
                linear.mixer.begin(start, confirmed, tokens, checkpoint.initial);
                linear.projected = checkpoint.projected;
                ++linear.speculative_projection_batches;
                ++linear.speculative_ffn_batches;
            }
        }
        state->cache_pos = end;
        graphs->active = &cell;
        result.raw = input.raw_hidden ? ops::clone(result.raw) : tensor::Tensor{};
        result.initialized = capture;
    } catch (...) {
        if (state->speculating())
            state->abort_speculative();
        state->release_graphs();
        throw;
    }
    co_yield std::move(result);
}

StepSequence<bool> replay_graph(const Model& model, State& state, std::int64_t retained, bool capture) {
    const auto& graphs = state.decode_graphs;
    if (!graphs || !graphs->active ||
        graphs->stream.stream() != mfq_get_current_cuda_stream(graphs->stream.device_index()).stream())
        co_return;
    auto& cell = *graphs->active;
    if (cell.checkpoints.empty())
        co_return;
    for (const auto& checkpoint : cell.checkpoints) {
        const auto& linear = std::get<LinearState>(state.layers[checkpoint.layer]);
        const auto& recorded = checkpoint.projected;
        const auto& current = linear.projected;
        if (!recorded.qkv.same_view(current.qkv) || !recorded.updates.same_view(current.updates) ||
            !recorded.qk.same_view(current.qk) || !recorded.value.same_view(current.value) ||
            !recorded.gate.same_view(current.gate) || !recorded.beta.same_view(current.beta))
            co_return;
    }
    if (cell.replay) {
        cell.replay->run(retained);
        co_yield false;
        co_return;
    }
    if (!capture)
        co_return;

    auto owners = state.storage();
    auto& slot = cell.rollbacks[retained];
    if (slot && !slot->matches(owners))
        slot.reset();
    const bool initialize = !slot;
    if (initialize) {
        co_yield GraphPhase::ready;
        auto window = std::make_unique<cuda::DecodeWindow>(graphs->stream.stream());
        const auto accepted = retained - state.speculative_confirmed;
        auto recording = window->begin_capture();
        while (recording->next()) {
            std::exception_ptr failure;
            bool warm = false;
            try {
                replay_layers(model, state, retained);
                warm = recording->finish();
            } catch (...) {
                failure = std::current_exception();
            }
            if (failure) {
                if (!recording->retry(failure))
                    std::rethrow_exception(failure);
                warm = true;
            }
            if (warm) {
                // Each pass must consume the same initial recurrence.
                state.rewind(accepted);
                recording->pause();
                co_yield GraphRequest{GraphPhase::admit, nullptr, recording->growth(), true};
                recording->resume();
            }
        }
        recording->complete();
        window->retain(owners);
        slot = std::move(window);
    }
    if (!slot->enqueue_if_device_only())
        slot->run();
    co_yield initialize;
}

} // namespace tyloi::models::qwen35
