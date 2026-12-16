#include "engine/backends/metal/native/device.h"
#include "engine/ops/gdn.h"
#include "engine/ops/ops.h"
#include "engine/ops/tree.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/common/mlx_linear_attention.h"
#include "engine/weights/memory.h"
#include "backends/metal/runtime/mlx_kernel_prepare.h"

#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

namespace tyloi::ops {
namespace mx = mlx::core;
namespace {
thread_local std::int64_t projection_rows = 0;

std::size_t add(std::size_t left, std::size_t right) {
    if (left > std::numeric_limits<std::size_t>::max() - right)
        throw std::overflow_error("GDN growth overflow");
    return left + right;
}
std::size_t multiply(std::size_t value, std::size_t count) {
    if (count && value > std::numeric_limits<std::size_t>::max() / count)
        throw std::overflow_error("GDN growth overflow");
    return value * count;
}
std::size_t bytes(std::initializer_list<std::int64_t> shape, Device target) {
    return make_contiguous_view(nullptr, shape, kFloat32, target).nbytes();
}
Tensor slice_rows(const Tensor& value, std::int64_t first, std::int64_t count) {
    return ops::slice(value, 1, first, first + count);
}
Tensor join(const std::vector<Tensor>& values, std::int64_t dim) {
    if (values.empty()) throw std::invalid_argument("empty GDN projection list");
    return values.size() == 1 ? values.front() : ops::cat(values, dim);
}
void require_metal(const Tensor& value, const char* what) {
    if (!value.defined() || value.device() != Device(DeviceType::metal))
        throw std::invalid_argument(what);
}
}

struct Gdn::State::Impl {
    std::optional<metal::MlxGatedDeltaSpeculativeState> journal;
    struct Tree {
        std::vector<int> parents;
        mx::array qk, value, keys, values, decay, beta;
    };
    std::optional<Tree> tree;
    struct BatchTree {
        std::vector<int> parents;
        metal::MlxGatedDeltaTreeState packed;
    };
    std::optional<BatchTree> batch_tree;
    std::weak_ptr<mx::Primitive> carry;
    std::vector<int> path;
    int slot = 0, first = 0;
};
struct Gdn::Impl {
    GdnWeights weights;
    std::int64_t keys, values, width, kernel;
    double eps;
    bool silu_gate;
    Device target;
    Tensor decay;

    Impl(GdnWeights w, std::int64_t k, std::int64_t v, std::int64_t d,
         std::int64_t conv, double epsilon, bool silu, Device device)
        : weights(std::move(w)), keys(k), values(v), width(d), kernel(conv),
          eps(epsilon), silu_gate(silu), target(device) {
        if (target != Device(DeviceType::metal))
            throw std::invalid_argument("Metal GDN requires Metal device 0");
        if (keys <= 0 || values <= 0 || values % keys ||
            (width != 32 && width != 64 && width != 128) || kernel <= 1 ||
            !std::isfinite(eps) || eps <= 0 || keys > (INT32_MAX - values) / 2 ||
            width > INT32_MAX / (2 * keys + values) || kernel > INT32_MAX ||
            (weights.qkv_count != 1 && weights.qkv_count != 3) ||
            weights.input_projection.size() != weights.qkv_count + 3)
            throw std::invalid_argument("invalid Metal GDN geometry or projections");
        require_metal(weights.conv, "Metal GDN requires Metal convolution weights");
        require_metal(weights.dt_bias, "Metal GDN requires Metal time bias");
        require_metal(weights.a_log, "Metal GDN requires Metal decay weights");
        require_metal(weights.norm, "Metal GDN requires Metal norm weights");
        auto scale = -mx::exp(metal::as_array(weights.a_log));
        scale.eval();
        decay = metal::tensor(std::move(scale));
        tyloi::weights::observe_weight(decay);
    }
    std::int64_t channels() const { return (2 * keys + values) * width; }
    std::size_t conv_bytes(std::int64_t batch) const { return bytes({batch, kernel - 1, channels()}, target); }
    std::size_t recurrent_bytes(std::int64_t batch) const { return bytes({batch, values, width, width}, target); }
};

Gdn::State::State() : impl_(std::make_unique<Impl>()) {}
Gdn::State::~State() = default;
Gdn::State::State(State&&) noexcept = default;
Gdn::State& Gdn::State::operator=(State&&) noexcept = default;
Gdn::Gdn(GdnWeights weights, std::int64_t key_heads, std::int64_t value_heads,
        std::int64_t width, std::int64_t kernel, double eps, bool silu_gate, Device target)
    : impl_(std::make_unique<Impl>(std::move(weights), key_heads, value_heads, width, kernel, eps, silu_gate, target)) {
    if (auto* preparation = metal::MlxKernelPreparation::current()) preparation->collect([&] {
        const auto hidden = int(impl_->weights.input_projection.front().size(-1));
        for (const auto dtype : {mx::float16, mx::bfloat16}) {
            for (const auto tokens : preparation->row_buckets()) {
                State state;
                auto input = metal::tensor(mx::zeros({1, tokens, hidden}, dtype));
                preparation->add(metal::as_array(forward_chunk(state, input, false)));
            }
            for (const int lanes : {1, 2, 3, 4}) for (int tokens = 1; tokens <= 8; ++tokens) {
                std::vector<State> states(lanes);
                std::vector<RequestRow> rows;
                for (auto& state : states) {
                    initialize_request_cache(state, false);
                    rows.push_back({&state, metal::tensor(mx::zeros({1, tokens, hidden}, dtype)), {}, tokens > 1 ? 1 : 0, 0});
                }
                for (const auto& output : forward_batch(rows)) preparation->add(metal::as_array(output));
                for (auto& state : states) {
                    preparation->add(metal::as_array(state.conv));
                    preparation->add(metal::as_array(state.recurrent));
                    if (tokens > 1) {
                        rollback(state, tokens - 1);
                        preparation->add(metal::as_array(state.conv));
                        preparation->add(metal::as_array(state.recurrent));
                    }
                }
            }
            if (supports_tree()) for (const int lanes : {1, 2, 3, 4}) for (const int tokens : {1, 3, 8, 16}) {
                if (tokens == 16 && lanes != 3 &&
                        !(lanes > 1 && impl_->keys == 16 && impl_->values == 32 &&
                          metal::mlx_apple_chip_is("Apple M5 Max"))) continue;
                std::vector<State> states(lanes);
                std::vector<int> parents(tokens);
                for (int i = 0; i < tokens; ++i) parents[i] = i ? std::min(i - 1, 6) : -1;
                std::vector<TreeRow> rows;
                for (auto& state : states) {
                    initialize_request_cache(state, false);
                    rows.push_back({&state, metal::tensor(mx::zeros({1, tokens, hidden}, dtype)), {}, parents});
                }
                for (const auto& output : forward_tree_batch(rows)) preparation->add(metal::as_array(output));
                for (auto& state : states) {
                    resolve_tree(state, tokens - 1);
                    preparation->add(metal::as_array(state.conv));
                    preparation->add(metal::as_array(state.recurrent));
                }
            }
        }
    });
}
Gdn::~Gdn() = default;
Gdn::Gdn(Gdn&&) noexcept = default;
Gdn& Gdn::operator=(Gdn&&) noexcept = default;
Gdn::ProjectionScope::ProjectionScope(std::int64_t rows) : previous_(projection_rows) { projection_rows = rows; }
Gdn::ProjectionScope::~ProjectionScope() { projection_rows = previous_; }

void Gdn::commit(State& state) const {
    state.impl_->journal.reset();
    state.impl_->tree.reset();
    state.impl_->batch_tree.reset();
    state.impl_->carry.reset();
    state.impl_->path.clear();
    state.saved_conv = {}; state.saved_state = {};
    state.saved_prefix_conv.clear(); state.saved_prefix_state.clear(); state.saved_prefix_position = -1;
}
void Gdn::reset(State& state, bool retain) const {
    commit(state);
    if (retain) {
        if (state.conv.defined()) metal::replace(state.conv, mx::zeros_like(metal::as_array(state.conv)));
        if (state.recurrent.defined()) metal::replace(state.recurrent, mx::zeros_like(metal::as_array(state.recurrent)));
    } else { state.conv = {}; state.recurrent = {}; }
}
void Gdn::rollback(State& state, std::int64_t keep) const {
    if (state.impl_->journal) {
        const auto& journal = *state.impl_->journal;
        const auto accepted = keep < 0 ? 0 : keep - journal.position - journal.confirmed_tokens;
        if (accepted < 0 || accepted > journal.total_tokens - journal.confirmed_tokens)
            throw std::out_of_range("GDN prefix checkpoint is out of range");
        auto restored = metal::replay_gated_delta_speculative_prefix(journal, int(accepted),
            metal::as_array(impl_->weights.conv), int(impl_->keys), int(impl_->values),
            int(impl_->width), int(impl_->width), std::nullopt, 1e-6f, true, impl_->weights.tiled_heads);
        state.conv = metal::tensor(std::move(restored.convolution_state));
        state.recurrent = metal::tensor(std::move(restored.recurrent_state));
        commit(state);
        return;
    }
    if (!state.saved_conv.defined() || !state.saved_state.defined())
        throw std::logic_error("GDN has no speculative checkpoint");
    Tensor conv = state.saved_conv, recurrent = state.saved_state;
    if (keep >= 0 && state.saved_prefix_position >= 0) {
        const auto index = keep - state.saved_prefix_position;
        if (index < 0 || std::size_t(index) >= state.saved_prefix_conv.size() ||
            state.saved_prefix_conv.size() != state.saved_prefix_state.size())
            throw std::out_of_range("GDN prefix checkpoint is out of range");
        conv = state.saved_prefix_conv[index]; recurrent = state.saved_prefix_state[index];
    }
    state.conv = std::move(conv); state.recurrent = std::move(recurrent);
    commit(state);
}
void Gdn::initialize_request_cache(State& state, bool) const {
    if (state.conv.defined() != state.recurrent.defined())
        throw std::logic_error("incomplete GDN request state");
    if (state.conv.defined()) return;
    const auto options = TensorOptions().dtype(kFloat32).device(impl_->target);
    auto conv = ops::zeros({1, impl_->kernel - 1, impl_->channels()}, options);
    auto recurrent = ops::zeros({1, impl_->values, impl_->width, impl_->width}, options);
    state.conv = std::move(conv);
    state.recurrent = std::move(recurrent);
}
std::size_t Gdn::growth_bytes(const State& state) const {
    return add(state.conv.defined() ? 0 : impl_->conv_bytes(1),
        state.recurrent.defined() ? 0 : impl_->recurrent_bytes(1));
}
std::pair<std::size_t, std::size_t> Gdn::ordinary_growth_bytes(
        const State& state, std::int64_t batch, std::int64_t tokens) const {
    if (batch <= 0 || tokens <= 0 || tokens > INT32_MAX - impl_->kernel ||
        (state.conv.defined() && state.conv.size(0) != batch) ||
        (state.recurrent.defined() && state.recurrent.size(0) != batch))
        throw std::invalid_argument("invalid Metal GDN execution geometry");
    const auto conv = impl_->conv_bytes(batch), recurrent = impl_->recurrent_bytes(batch);
    const auto retained = add(state.conv.defined() ? 0 : conv, state.recurrent.defined() ? 0 : recurrent);
    // Lazy convolution, gate preparation and recurrence retain their intermediate arrays until submission.
    auto temporary = add(conv, multiply(recurrent, 2));
    temporary = add(temporary, bytes({batch, tokens + impl_->kernel - 1, impl_->channels()}, impl_->target));
    temporary = add(temporary, multiply(bytes({batch, tokens, impl_->channels()}, impl_->target), 3));
    temporary = add(temporary, multiply(bytes({batch, tokens, impl_->values}, impl_->target), 2));
    return {retained, temporary};
}
std::size_t Gdn::checkpoint_growth_bytes(const State& state, std::int64_t batch,
        std::int64_t tokens, std::int64_t confirmed) const {
    if (batch <= 0 || tokens <= 0 || confirmed <= 0 || confirmed >= tokens)
        throw std::invalid_argument("invalid GDN checkpoint geometry");
    if (tokens <= 8 && (!state.conv.defined() || !state.recurrent.defined()))
        throw std::invalid_argument("GDN verification requires committed recurrent state");
    return multiply(add(impl_->conv_bytes(batch), impl_->recurrent_bytes(batch)),
        tokens <= 8 ? std::size_t(tokens - confirmed) : 1);
}
std::size_t Gdn::request_cache_growth_bytes(const State& state) const { return growth_bytes(state); }
void Gdn::restore_session(State& state, const Tensor& conv, const Tensor& recurrent, bool retain) const {
    require_metal(conv, "GDN session convolution must be on Metal");
    require_metal(recurrent, "GDN session recurrence must be on Metal");
    if (conv.dim() != 3 || recurrent.dim() != 4 || conv.size(0) != recurrent.size(0) ||
        conv.size(1) != impl_->kernel - 1 || conv.size(2) != impl_->channels() ||
        recurrent.size(1) != impl_->values || recurrent.size(2) != impl_->width ||
        recurrent.size(3) != impl_->width || conv.scalar_type() != kFloat32 || recurrent.scalar_type() != kFloat32)
        throw std::invalid_argument("GDN session geometry mismatch");
    if (retain) {
        if (!state.conv.defined() || !state.recurrent.defined() ||
            state.conv.size(0) != conv.size(0) || state.recurrent.size(0) != recurrent.size(0))
            throw std::invalid_argument("GDN retained session geometry mismatch");
        commit(state); ops::copy_into(state.conv, conv); ops::copy_into(state.recurrent, recurrent);
    } else {
        commit(state); state.conv = ops::clone(conv); state.recurrent = ops::clone(recurrent);
    }
}
Tensor Gdn::recurrent_state(const State& state) const {
    return state.recurrent.defined() ? ops::transpose(state.recurrent, -1, -2) : Tensor{};
}
std::vector<Tensor*> Gdn::graph_state(State&) const { throw std::logic_error("Metal GDN graph capture is unsupported"); }
std::vector<Tensor> Gdn::storage(const State& state) const {
    std::vector<Tensor> result;
    const auto add_value = [&](const Tensor& value) { if (value.defined()) result.push_back(value); };
    add_value(state.conv); add_value(state.recurrent); add_value(state.saved_conv); add_value(state.saved_state);
    for (const auto& value : state.saved_prefix_conv) add_value(value);
    for (const auto& value : state.saved_prefix_state) add_value(value);
    if (const auto& journal = state.impl_->journal) {
        for (const auto* value : {&journal->qk, &journal->value, &journal->gate, &journal->beta})
            if (*value) result.push_back(metal::tensor(**value));
    }
    if (const auto& tree = state.impl_->batch_tree) result.push_back(metal::tensor(tree->packed.tape));
    if (const auto& tree = state.impl_->tree)
        for (const auto* value : {&tree->qk, &tree->value, &tree->keys, &tree->values, &tree->decay, &tree->beta})
            result.push_back(metal::tensor(*value));
    return result;
}
std::vector<Tensor> Gdn::project_inputs(const Tensor& input) const {
    require_metal(input, "GDN input must be on Metal");
    const auto project = [&](const Tensor& value) {
        return ops::project_group(value, impl_->weights.input_projection, impl_->weights.qkv_count);
    };
    if (projection_rows <= 0 || input.dim() != 3 || input.size(0) != 1 || input.size(1) <= projection_rows)
        return project(input);
    std::array<std::vector<Tensor>, 4> parts;
    for (std::int64_t offset = 0; offset < input.size(1); offset += projection_rows) {
        auto values = project(slice_rows(input, offset, std::min(projection_rows, input.size(1) - offset)));
        for (std::size_t i = 0; i < parts.size(); ++i) parts[i].push_back(std::move(values[i]));
    }
    std::vector<Tensor> result;
    for (const auto& part : parts) result.push_back(join(part, 1));
    return result;
}
Tensor Gdn::project_output(const Tensor& value) const { return ops::project(value, impl_->weights.output); }
std::vector<Tensor> Gdn::prepare_independent_layers(std::span<const IndependentRows>) {
    throw std::logic_error("Metal GDN independent batches are unsupported");
}
Tensor Gdn::forward_independent_batch(State&, const Tensor&, const std::vector<Tensor>&, const Tensor&) const {
    throw std::logic_error("Metal GDN independent batches are unsupported");
}
  Tensor Gdn::prepare_graph_addresses(std::span<const GraphRow>, std::int64_t) const { return {}; }
  Tensor Gdn::forward_graph_batch(std::span<const GraphRow>, const Tensor&,
          const std::vector<Tensor>&, const Tensor&, bool) const { return {}; }
  Tensor Gdn::forward_graph(State&, const Tensor&, std::int64_t, std::vector<Tensor>&,
        std::vector<Tensor>&, const std::vector<Tensor>&, bool) const {
    throw std::logic_error("Metal GDN graph capture is unsupported");
}
void Gdn::bind_graph_checkpoint(State&, const std::vector<Tensor>&, const std::vector<Tensor>&, std::int64_t) const {
    throw std::logic_error("Metal GDN graph capture is unsupported");
}
bool Gdn::records_verification(const State&, std::int64_t) const { return false; }
Tensor Gdn::verify_readonly(const State&, const Tensor&, VerificationRecord&) const {
    throw std::logic_error("Metal GDN does not record verification in CUDA graphs");
}
Tensor Gdn::forward_chunk(State& state, const Tensor& input, bool cache,
        std::vector<Tensor> projections, bool project_result, Tensor checkpoint_conv,
        Tensor checkpoint_state, bool* snapshot_written) const {
    if (snapshot_written) *snapshot_written = false;
    if (state.impl_->tree || state.impl_->batch_tree) throw std::logic_error("resolve the previous GDN tree");
    require_metal(input, "GDN input must be on Metal");
    if (input.dim() != 3 || input.size(0) <= 0 || input.size(1) <= 0 ||
        input.size(0) > INT32_MAX || input.size(1) > INT32_MAX)
        throw std::invalid_argument("GDN input must have nonempty [batch,tokens,width] geometry");
    if (checkpoint_conv.defined() != checkpoint_state.defined())
        throw std::invalid_argument("GDN checkpoint tensors must be supplied together");
    if (!cache && checkpoint_conv.defined())
        throw std::invalid_argument("GDN checkpoint requires caching");
    const auto b = int(input.size(0)), t = int(input.size(1));
    const auto nk = int(impl_->keys), nv = int(impl_->values), d = int(impl_->width);
    const auto channels = int(impl_->channels());
    if (cache && (state.conv.defined() != state.recurrent.defined()))
        throw std::logic_error("incomplete GDN request state");
    if (cache && state.conv.defined() &&
        (state.conv.size(0) != b || state.recurrent.size(0) != b))
        throw std::invalid_argument("GDN batch size changed");
    if (projections.empty()) projections = project_inputs(input);
    if (projections.size() != 4)
        throw std::invalid_argument("GDN requires qkv, gate, alpha and beta projections");
    for (const auto& value : projections) require_metal(value, "GDN projections must be on Metal");
    if (projections[0].dim() != 3 || projections[0].size(0) != b || projections[0].size(1) != t ||
        projections[0].size(2) != channels || projections[1].dim() != 3 ||
        projections[1].size(0) != b || projections[1].size(1) != t || projections[1].size(2) != nv * d ||
        projections[2].numel() != std::int64_t(b) * t * nv ||
        projections[3].numel() != std::int64_t(b) * t * nv)
        throw std::invalid_argument("GDN projection geometry mismatch");
    const auto initial_conv = cache && state.conv.defined() ? metal::as_array(state.conv) :
        mx::zeros({b, int(impl_->kernel - 1), channels}, mx::float32);
    const auto initial_recurrent = cache && state.recurrent.defined() ? metal::as_array(state.recurrent) :
        mx::zeros({b, nv, d, d}, mx::float32);
    auto pieces = mx::split(metal::as_array(projections[0]), mx::Shape{2 * nk * d}, -1);
    const auto alpha = mx::reshape(metal::as_array(projections[2]), {b, t, nv});
    const auto beta = mx::reshape(metal::as_array(projections[3]), {b, t, nv});
    if (b == 1 && t <= 8 && d == 128 && impl_->kernel == 4) {
        auto decoded = metal::gated_delta_decode_step(pieces[0], pieces[1],
            metal::as_array(projections[1]), alpha, beta, initial_conv, initial_recurrent,
            metal::as_array(impl_->weights.conv), metal::as_array(impl_->weights.dt_bias),
            metal::as_array(impl_->decay), metal::as_array(impl_->weights.norm), nk, nv, d,
            1e-6f, float(impl_->eps), impl_->silu_gate, impl_->weights.tiled_heads,
            metal::as_array(input).dtype(), true);
        auto output = metal::tensor(std::move(decoded.output));
        if (project_result) output = project_output(output);
        if (cache) {
            state.conv = metal::tensor(std::move(decoded.convolution_state));
            state.recurrent = metal::tensor(std::move(decoded.recurrent_state));
            if (checkpoint_conv.defined()) {
                ops::copy_into(checkpoint_conv, state.conv);
                ops::copy_into(checkpoint_state, state.recurrent);
                if (snapshot_written) *snapshot_written = true;
            }
        }
        return output;
    }
    auto gates = metal::gated_delta_gates(alpha, beta, metal::as_array(impl_->weights.dt_bias),
        metal::as_array(impl_->decay));
    auto convolved = metal::linear_conv_qkv(initial_conv, pieces[0], pieces[1],
        metal::as_array(impl_->weights.conv), nk, nv, d, d, std::nullopt, 1e-6f);
    auto recurrent = metal::gated_delta_net(convolved.query, convolved.key, convolved.value,
        gates.gate, gates.beta, initial_recurrent, true, impl_->weights.tiled_heads);
    auto normalized = metal::gated_delta_output_norm(recurrent.output, metal::as_array(projections[1]),
        metal::as_array(impl_->weights.norm), float(impl_->eps), impl_->silu_gate, metal::as_array(input).dtype());
    Tensor output = metal::tensor(std::move(normalized));
    if (project_result) output = project_output(output);
    if (cache) {
        state.conv = metal::tensor(std::move(convolved.state));
        state.recurrent = metal::tensor(std::move(recurrent.state));
        if (checkpoint_conv.defined()) {
            ops::copy_into(checkpoint_conv, state.conv);
            ops::copy_into(checkpoint_state, state.recurrent);
            if (snapshot_written) *snapshot_written = true;
        }
    }
    return output;
}

Tensor Gdn::forward(State& state, const Tensor& input, bool cache,
        std::int64_t confirmed, std::int64_t cache_position) const {
    require_metal(input, "GDN input must be on Metal");
    if (input.dim() != 3 || input.size(0) <= 0 || input.size(1) <= 0 || confirmed < 0 ||
        confirmed > input.size(1) || (confirmed && !cache))
        throw std::invalid_argument("invalid GDN verification window");
    const auto tokens = input.size(1);
    if (!confirmed || confirmed == tokens) return forward_chunk(state, input, cache);
    if (state.saved_conv.defined()) throw std::logic_error("resolve the previous GDN checkpoint");
    if (input.size(0) == 1 && tokens <= 8 && impl_->width == 128 && impl_->kernel == 4 &&
        cache_position >= 0 && state.conv && state.recurrent) {
        const RequestRow row{&state, input, {}, confirmed, cache_position};
        return forward_batch(std::span(&row, 1)).front();
    }
    return forward_sequence(state, input, confirmed, cache_position, {}, true);
}

Tensor Gdn::forward_sequence(State& state, const Tensor& input, std::int64_t confirmed,
        std::int64_t cache_position, std::vector<Tensor> projected, bool project_result) const {
    const auto tokens = input.size(1);
    if (cache_position > std::numeric_limits<std::int64_t>::max() - tokens)
        throw std::overflow_error("GDN checkpoint position overflow");
    const bool prefixes = cache_position >= 0 && tokens <= 8;
    if (prefixes && (!state.conv.defined() || !state.recurrent.defined()))
        throw std::invalid_argument("GDN verification requires committed recurrent state");
    if (projected.empty()) projected = project_inputs(input);
    const auto run = [&](std::int64_t first, std::int64_t count) {
        std::vector<Tensor> part;
        part.reserve(projected.size());
        for (const auto& value : projected) part.push_back(slice_rows(value, first, count));
        return forward_chunk(state, slice_rows(input, first, count), true, std::move(part), false);
    };
    std::vector<Tensor> outputs;
    outputs.push_back(run(0, confirmed));
    state.saved_conv = state.conv; state.saved_state = state.recurrent;
    if (prefixes) {
        state.saved_prefix_position = cache_position + confirmed;
        state.saved_prefix_conv.push_back(state.conv); state.saved_prefix_state.push_back(state.recurrent);
    }
    try {
        for (std::int64_t pos = confirmed; pos < tokens;) {
            const auto count = prefixes ? std::int64_t(1) : tokens - pos;
            outputs.push_back(run(pos, count)); pos += count;
            if (prefixes && pos < tokens) {
                state.saved_prefix_conv.push_back(state.conv);
                state.saved_prefix_state.push_back(state.recurrent);
            }
        }
        auto output = join(outputs, 1);
        return project_result ? project_output(output) : output;
    } catch (...) { rollback(state); throw; }
}

std::vector<Tensor> Gdn::forward_batch(std::span<const RequestRow> rows, bool project_result) const {
    std::vector<Tensor> result(rows.size());
    std::map<std::int64_t, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        if (!row.state || !row.input || row.input.dim() != 3 || row.input.size(0) != 1 ||
            row.input.size(1) < 1 || row.confirmed < 0 || row.confirmed > row.input.size(1))
            throw std::invalid_argument("invalid independent GDN row");
        require_metal(row.input, "GDN batch input must be on Metal");
        if (row.confirmed && row.position > INT32_MAX - row.input.size(1))
            throw std::overflow_error("GDN checkpoint position exceeds int32");
        if (row.state->saved_conv || row.state->impl_->journal || row.state->impl_->tree || row.state->impl_->batch_tree)
            throw std::logic_error("resolve the previous GDN checkpoint");
        if (row.confirmed == row.input.size(1)) {
            result[i] = forward_chunk(*row.state, row.input, true, row.projections, project_result);
        } else if (row.input.size(1) <= 8 && impl_->width == 128 && impl_->kernel == 4 &&
            row.state->conv && row.state->recurrent && (!row.confirmed || row.position >= 0)) {
            groups[row.input.size(1)].push_back(i);
        } else if (row.confirmed) {
            result[i] = forward_sequence(*row.state, row.input, row.confirmed, row.position,
                row.projections, project_result);
        } else result[i] = forward_chunk(*row.state, row.input, true, row.projections, project_result);
    }
    for (const auto& [tokens, indices] : groups) {
        std::vector<metal::MlxGatedDeltaDecodeInput> inputs;
        inputs.reserve(indices.size());
        const auto dtype = metal::as_array(rows[indices.front()].input).dtype();
        for (auto index : indices) {
            const auto& row = rows[index];
            auto projected = row.projections.empty() ? project_inputs(row.input) : row.projections;
            if (projected.size() != 4 || metal::as_array(row.input).dtype() != dtype)
                throw std::invalid_argument("incompatible independent GDN projections");
            auto pieces = mx::split(metal::as_array(projected[0]), mx::Shape{int(2 * impl_->keys * impl_->width)}, -1);
            inputs.push_back({pieces[0], pieces[1], metal::as_array(projected[1]),
                mx::reshape(metal::as_array(projected[2]), {1, int(tokens), int(impl_->values)}),
                mx::reshape(metal::as_array(projected[3]), {1, int(tokens), int(impl_->values)}),
                metal::as_array(row.state->conv), metal::as_array(row.state->recurrent)});
        }
        auto output = metal::gated_delta_decode_steps(inputs, metal::as_array(impl_->weights.conv),
            metal::as_array(impl_->weights.dt_bias), metal::as_array(impl_->decay),
            metal::as_array(impl_->weights.norm), int(impl_->keys), int(impl_->values), int(impl_->width),
            1e-6f, float(impl_->eps), impl_->silu_gate, impl_->weights.tiled_heads, dtype, true);
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto index = indices[i];
            const auto& row = rows[index];
            auto& state = *row.state;
            if (row.confirmed) {
                state.impl_->journal.emplace(metal::MlxGatedDeltaSpeculativeState{
                    inputs[i].convolution_state, inputs[i].recurrent_state, inputs[i].qk, inputs[i].value,
                    output[i].gate, output[i].beta, int(row.position), 1, int(row.confirmed), int(tokens)});
                state.saved_conv = state.conv; state.saved_state = state.recurrent;
            }
            state.conv = metal::tensor(std::move(output[i].convolution_state));
            state.recurrent = metal::tensor(std::move(output[i].recurrent_state));
            result[index] = metal::tensor(std::move(output[i].output));
            if (project_result) result[index] = project_output(result[index]);
        }
    }
    return result;
}

bool Gdn::supports_tree() const noexcept { return impl_->width == 128 && impl_->kernel == 4; }

std::vector<Tensor> Gdn::forward_tree_batch(std::span<const TreeRow> rows, bool project_result,
        std::span<const Tensor> packed_projections, Tensor* packed_output) const {
    if (rows.empty()) return {};
    if (!supports_tree()) throw std::invalid_argument("unsupported GDN tree geometry");
    std::set<State*> owners;
    std::array<std::vector<mx::array>, 4> fields;
    std::vector<metal::MlxGatedDeltaTreeLane> lanes;
    std::vector<int> offsets{0};
    if (!packed_projections.empty()) {
        std::int64_t total = 0;
        for (const auto& row : rows) total += row.parents.size();
        if (packed_projections.size() != 4) throw std::invalid_argument("invalid packed GDN projections");
        for (const auto& value : packed_projections)
            if (!value.is_metal() || value.dim() != 3 || value.size(0) != 1 || value.size(1) != total)
                throw std::invalid_argument("invalid packed GDN projection rows");
    }
    for (const auto& row : rows) {
        tree_depths(row.parents, 16, 8);
        if (!row.state || !owners.insert(row.state).second || !row.input.is_metal() ||
                row.input.dim() != 3 || row.input.size(0) != 1 ||
                row.input.size(1) != std::int64_t(row.parents.size()) ||
                row.input.scalar_type() != rows.front().input.scalar_type())
            throw std::invalid_argument("invalid independent GDN tree row");
        const auto& state = *row.state;
        if (!state.conv || !state.recurrent || state.saved_conv || state.impl_->journal ||
                state.impl_->tree || state.impl_->batch_tree)
            throw std::logic_error("GDN tree requires a committed recurrent state");
        if (packed_projections.empty()) {
            auto projected = row.projections.empty() ? project_inputs(row.input) : row.projections;
            if (projected.size() != 4) throw std::invalid_argument("invalid GDN tree projections");
            for (std::size_t i = 0; i < projected.size(); ++i) {
                const auto& value = projected[i];
                if (!value.is_metal() || value.dim() != 3 || value.size(0) != 1 ||
                    value.size(1) != row.input.size(1))
                    throw std::invalid_argument("invalid GDN tree projection rows");
                fields[i].push_back(metal::as_array(value));
            }
        }
        lanes.push_back({row.parents, metal::as_array(state.conv), metal::as_array(state.recurrent)});
        offsets.push_back(offsets.back() + int(row.parents.size()));
    }
    const auto field = [&](std::size_t index) -> mx::array {
        if (!packed_projections.empty()) return metal::as_array(packed_projections[index]);
        return fields[index].size() == 1 ? fields[index].front() : mx::concatenate(fields[index], 1);
    };
    // Keep the projection packed. The previous accepted path and the new
    // tree share a state read in each value head's threadgroup.
    const auto* gates = std::getenv("TYLOINFER_METAL_GDN_GATES");
    // During load, collect both the folded and the unfused small tree.
    // A wide sibling may need the latter after splitting a mixed batch.
    const bool prepare_split = metal::MlxKernelPreparation::collecting() && rows.front().parents.size() == 3;
    const bool fuse = !prepare_split && rows.size() >= 2 && rows.size() <= 8 && impl_->keys == 16 && impl_->values == 32 &&
        (!gates || std::string_view(gates) != "0") && metal::mlx_apple_chip_is("Apple M5 Max") &&
        metal::metal_threadgroup_supported(256, 20864) &&
        std::ranges::all_of(rows, [](const auto& row) { return row.parents.size() <= 8; });
    std::vector<mx::array> packed;
    if (fuse) {
        packed = {field(0), field(1), field(2), field(3)};
    } else {
        auto qkv = mx::split(field(0), mx::Shape{int(2 * impl_->keys * impl_->width)}, -1);
        packed = {qkv[0], qkv[1], field(1), field(2), field(3)};
    }
    const auto view = [&](const mx::array& array, std::size_t begin, std::size_t end) {
        if (!begin && end == rows.size()) return array;
        return mx::slice(array, {0, offsets[begin], 0}, {1, offsets[end], array.shape(2)});
    };

    // The recurrent kernel takes up to four independent histories. Keep
    // wider batches packed and leave the final projection over all rows.
    // Split a five-lane tail 3+2 to avoid an extra single-lane kernel.
    const auto dtype = metal::as_array(rows.front().input).dtype();

    std::vector<metal::MlxGatedDeltaPending> pending;
    std::vector<metal::MlxGatedDeltaTreeState> parts;
    if (fuse) {
        pending.reserve(rows.size());
        parts.reserve(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& request = *rows[i].state->impl_;
            auto& lane = lanes[i];
            // Only unwrap our own still-lazy pair. Another consumer may have
            // evaluated either output, or replaced it during prefix restore.
            const auto fold = request.carry.lock();
            if (fold && lane.convolution.status() == mx::array::Status::unscheduled &&
                    lane.recurrent.status() == mx::array::Status::unscheduled &&
                    lane.convolution.primitive_ptr() == fold && lane.recurrent.primitive_ptr() == fold &&
                    lane.recurrent.inputs().size() == 4) {
                const auto& inputs = lane.recurrent.inputs();
                pending.push_back({inputs[2], request.path, request.slot, request.first});
                lane.convolution = inputs[0];
                auto state = inputs[1];
                lane.recurrent = std::move(state);
            } else {
                // The zero-length path never reads this buffer.
                pending.push_back({lane.convolution, {}});
            }
        }
    }
    std::vector<metal::MlxGatedDeltaTreeResult> tapes;
    tapes.reserve(rows.size());
    std::vector<Tensor> outputs;
    outputs.reserve((rows.size() + 3) / 4);
    for (std::size_t begin = 0; begin < rows.size();) {
        const auto count = rows.size() - begin;
        // Each launch binds at most four distinct sets of state buffers.
        // Reuse whole blocks when requests arrive from the same prior batch.
        auto end = begin + std::min<std::size_t>(4, count == 5 ? 3 : count);
        if (fuse && count > 4 && metal::gated_delta_blocks(
                std::span(lanes).subspan(begin), std::span(pending).subspan(begin)).count <= 4)
            end = rows.size();
        std::vector<mx::array> chunk;
        if (begin || end < rows.size()) {
            chunk.reserve(packed.size());
            for (const auto& value : packed) chunk.push_back(view(value, begin, end));
        }
        auto output = metal::gated_delta_decode_packed_trees(chunk.empty() ? packed : chunk,
            std::span(lanes).subspan(begin, end - begin),
            metal::as_array(impl_->weights.conv), metal::as_array(impl_->weights.dt_bias),
            metal::as_array(impl_->decay), metal::as_array(impl_->weights.norm),
            int(impl_->keys), int(impl_->values), float(impl_->eps), impl_->silu_gate,
            impl_->weights.tiled_heads, dtype, fuse
                ? std::span(pending).subspan(begin, end - begin) : std::span<metal::MlxGatedDeltaPending>{});
        outputs.push_back(metal::tensor(std::move(output.output)));
        if (output.next) {
            for (std::size_t i = begin; i < end; ++i)
                parts.push_back({output.next->history, output.next->recurrent, output.next->tape,
                    int(i - begin), offsets[i] - offsets[begin]});
        }
        for (auto& tape : output.tapes) tapes.push_back(std::move(tape));
        begin = end;
    }
    auto projected = outputs.size() == 1 ? outputs.front() : join(outputs, 1);
    if (project_result) projected = project_output(projected);
    if (packed_output) *packed_output = projected;
    std::vector<Tensor> result;
    result.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i)
        result.push_back(slice_rows(projected, offsets[i], offsets[i + 1] - offsets[i]));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (fuse) {
            auto& state = *rows[i].state;
            state.impl_->batch_tree.emplace(State::Impl::BatchTree{
                {rows[i].parents.begin(), rows[i].parents.end()}, parts[i]});
            state.impl_->carry.reset();
            state.impl_->path.clear();
            // A snapshot or a rejected tree must also see a single lane.
            const auto part = [](const mx::array& v, int index) {
                auto last = v.shape();
                mx::Shape first(last.size(), 0);
                first[0] = index;
                last[0] = index + 1;
                return metal::tensor(mx::slice(v, first, last));
            };
            state.conv = part(parts[i].history, parts[i].slot);
            state.recurrent = part(parts[i].recurrent, parts[i].slot);
            continue;
        }
        auto& tape = tapes[i];
        rows[i].state->impl_->tree.emplace(State::Impl::Tree{
            {rows[i].parents.begin(), rows[i].parents.end()}, view(packed[0], i, i + 1),
            view(packed[1], i, i + 1), std::move(tape.keys), std::move(tape.values),
            std::move(tape.decay), std::move(tape.beta)});
    }
    return result;
}

void Gdn::resolve_tree(State& state, int node) const {
    if (state.impl_->batch_tree) {
        const auto& tape = *state.impl_->batch_tree;
        auto path = tree_path(tape.parents, node);
        if (!path.empty()) {
            auto folded = metal::fold_packed_gated_delta_tree(
                {tape.packed.history, tape.packed.recurrent}, {tape.packed.tape, path, tape.packed.slot, tape.packed.first},
                int(impl_->keys), int(impl_->values), impl_->weights.tiled_heads);
            state.impl_->carry = folded.recurrent.primitive_ptr();
            state.impl_->path = std::move(path);
            state.impl_->slot = tape.packed.slot;
            state.impl_->first = tape.packed.first;
            state.conv = metal::tensor(std::move(folded.convolution));
            state.recurrent = metal::tensor(std::move(folded.recurrent));
        }
        state.impl_->batch_tree.reset();
        return;
    }
    if (!state.impl_->tree) {
        if (node == -1) return;
        throw std::logic_error("GDN has no verification tree");
    }
    const auto& tape = *state.impl_->tree;
    const auto path = tree_path(tape.parents, node);
    if (!path.empty()) {
        auto retained = mx::array(path.data(), {int(path.size())}, mx::int32);
        auto folded = metal::fold_gated_delta_tree(
            {metal::as_array(state.conv), metal::as_array(state.recurrent)}, tape.qk, tape.value,
            tape.keys, tape.values, tape.decay, tape.beta, retained, impl_->weights.tiled_heads);
        state.conv = metal::tensor(std::move(folded.convolution));
        state.recurrent = metal::tensor(std::move(folded.recurrent));
    }
    state.impl_->tree.reset();
}
} // namespace tyloi::ops
