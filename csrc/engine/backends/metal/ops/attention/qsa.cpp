#include "engine/ops/qsa.h"
#include "engine/ops/tree.h"
#include "engine/weights/memory.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "backends/metal/models/flash_next/qwen4_ops.h"
#include "engine/models/session/state.h"
#include "engine/state/sequence.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/native/device.h"
#include "engine/backends/metal/native/kernel.h"
#include "engine/backends/metal/ops/attention/attention.h"
#include "engine/backends/metal/ops/attention/kv.h"
#include "engine/backends/metal/ops/common/mlx_sparse_attention.h"

#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>
#include <unistd.h>

namespace tyloi::ops {
namespace mx = mlx::core;
namespace {
using metal::as_array;
using metal::tensor;

bool fused_tree_scores(const QsaConfig& c, int count) {
    return c.heads == 16 && c.index_heads == 4 && c.index_width == 128 && c.rotary == 64 && count <= 8 &&
           metal::metal_apple_gpu_core_count() >= 32;
}

mx::array tree_index_scores(const mx::array& query, const mx::array& pooled, const mx::array& prior,
                            const mx::array& current, const mx::array& norm, std::span<const int> paths, int suffix,
                            int position, float theta, float eps) {
    static const auto kernel = [] {
        mx::CompileOptions options;
        options.math_mode = mx::MathMode::Fast;
        return metal::custom_kernel("tylo_qsa_tree_index_scores",
                                    {"query", "pooled", "prior", "current", "norm", "paths", "params", "scalars"},
                                    {"scores"},
                                    R"METAL(
        const uint lane = thread_index_in_simdgroup;
        const uint key = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y;
        const uint full = uint(pooled_shape[1]), cols = full + 2;
        if (key >= cols) return;
        const uint d = lane * 4;
        float4 v;
        if (key < full) {
            const auto p = pooled + key * 128 + d;
            v = float4(p[0], p[1], p[2], p[3]);
        } else {
            // Only the last two pools depend on this branch. Fill them from
            // the incomplete committed block followed by this node's path.
            const uint block = key - full, suffix = uint(params[0]);
            const auto path = paths + row * 9;
            half4 sum(0);
            for (uint i = 0; i < 4; ++i) {
                const uint idx = block * 4 + i;
                const bool in_tree = idx >= suffix && idx - suffix < uint(path[0]);
                const auto p = in_tree ? current + uint(path[1 + idx - suffix]) * 128 + d
                    : prior + (idx < suffix ? idx : 0) * 128 + d;
                sum += half4(p[0], p[1], p[2], p[3]);
            }
            const float4 means = float4(sum * 0.25h);
            float squares = 0.f;
            for (uint j = 0; j < 4; ++j) squares += means[j] * means[j];
            const float inv = metal::precise::rsqrt(simd_sum(squares) / 128.f + scalars[1]);
            for (uint j = 0; j < 4; ++j)
                v[j] = float(half(means[j] * inv * norm[d + j]));
            // The 64 rotary channels pair columns 32 apart, eight lanes here.
            const int pos = params[1] + int(block * 4);
            for (uint j = 0; j < 4; ++j) {
                const float other = simd_shuffle_xor(v[j], 8);
                if (d < 64) {
                    const float angle = float(pos) * pow(scalars[0], -2.f * float((d + j) % 32) / 64.f);
                    const float x = v[j] * cos(angle), y = other * sin(angle);
                    v[j] = float(half(d < 32 ? x - y : x + y));
                }
            }
        }
        for (uint head = 0; head < 4; ++head) {
            const auto q = query + (row * 4 + head) * 128 + d;
            const float score = simd_sum(dot(v, float4(q[0], q[1], q[2], q[3])));
            if (!lane) scores[(row * 4 + head) * cols + key] = score;
        }
        )METAL",
                                    "", true, false, options);
    }();
    const int cols = pooled.shape(1) + 2, count = query.shape(1);
    return kernel({query, pooled, prior, current, norm, mx::array(paths.data(), {count, 9}, mx::int32),
                   mx::array({suffix, position}, mx::int32), mx::array({theta, eps}, mx::float32)},
                  {{1, count, 4, cols}}, {mx::float32}, {((cols + 3) / 4) * 128, count, 1}, {128, 1, 1},
                  {{"T", query.dtype()}}, std::nullopt, false, {})[0];
}

std::size_t add_bytes(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error("QSA cache size overflow");
    return a + b;
}
std::size_t multiply_bytes(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("QSA cache size overflow");
    return a * b;
}
std::size_t allocation_bound(std::size_t bytes) {
    if (!bytes)
        return 0;
    const auto page = std::size_t(getpagesize());
    if (bytes > SIZE_MAX - page + 1)
        throw std::overflow_error("QSA cache size overflow");
    const auto request = bytes > page ? (bytes + page - 1) / page * page : bytes;
    const auto doubled = request > SIZE_MAX / 2 ? SIZE_MAX : request * 2;
    const auto plus_pages = request > SIZE_MAX - 2 * page ? SIZE_MAX : request + 2 * page;
    const auto bound = std::min(doubled, plus_pages);
    if (bound > SIZE_MAX - page + 1)
        throw std::overflow_error("QSA cache size overflow");
    return (bound + page - 1) / page * page;
}
tensor::Tensor on_device(const tensor::Tensor& value, tensor::Device device) {
    return value.device() == device ? value : copy(value, device);
}
mx::array select_blocks(const mx::array& scores, int offset, int pool, int budget) {
    const int batch = scores.shape(0), tokens = scores.shape(1), count = scores.shape(2);
    const int selected = std::min(budget / pool, count);
    if (selected <= 0)
        throw std::invalid_argument("QSA sparse attention has no complete blocks");
    auto absolute = mx::arange(offset, offset + tokens, 1, mx::int32);
    auto ends = mx::arange(0, count, 1, mx::int32) * mx::array(pool) + mx::array(pool - 1);
    auto visible = mx::less_equal(mx::reshape(ends, {1, 1, count}), mx::reshape(absolute, {1, tokens, 1}));
    auto masked = mx::where(visible, scores, mx::array(-1e30f));
    auto canonical =
        mx::broadcast_to(mx::reshape(mx::arange(selected, mx::int32), {1, 1, selected}), {batch, tokens, selected});
    if (count <= selected)
        return canonical;
    auto ranked =
        mx::slice(mx::argpartition(masked, count - selected, -1), {0, 0, count - selected}, {batch, tokens, count});
    auto complete = mx::floor_divide(absolute + mx::array(1), mx::array(pool));
    auto early = mx::reshape(mx::less_equal(complete, mx::array(selected)), {1, tokens, 1});
    return mx::contiguous(mx::sort(mx::astype(mx::where(early, canonical, ranked), mx::int32), -1));
}
mx::array token_selection(const mx::array& blocks, int offset, int length, int pool, int budget) {
    const int b = blocks.shape(0), t = blocks.shape(1), k = blocks.shape(2);
    auto absolute = mx::reshape(mx::arange(offset, offset + t, 1, mx::int32), {1, t, 1, 1});
    auto positions =
        mx::expand_dims(blocks * mx::array(pool), -1) + mx::reshape(mx::arange(pool, mx::int32), {1, 1, 1, pool});
    auto valid = mx::less_equal(mx::expand_dims(blocks * mx::array(pool) + mx::array(pool - 1), -1), absolute);
    positions = mx::reshape(mx::where(valid, positions, mx::array(-1)), {b, t, k * pool});
    if (k * pool < budget)
        positions = mx::pad(positions, {{0, 0}, {0, 0}, {0, budget - k * pool}}, mx::array(-1), "constant");
    if (pool > 1) {
        auto count = mx::remainder(absolute + mx::array(1), mx::array(pool));
        auto offsets = mx::reshape(mx::arange(pool - 1, mx::int32), {1, 1, 1, pool - 1});
        auto tail = absolute + mx::array(1) - count + offsets;
        tail = mx::where(mx::less(offsets, count), tail, mx::array(-1));
        tail = mx::broadcast_to(mx::reshape(tail, {1, t, pool - 1}), {b, t, pool - 1});
        positions = mx::concatenate({positions, tail}, -1);
    }
    (void)length;
    return mx::astype(positions, mx::int32);
}
mx::array attention_mask(const mx::array* selected, int batch, int tokens, int length, int offset) {
    auto keys = mx::reshape(mx::arange(length, mx::int32), {1, 1, length});
    auto queries = mx::reshape(mx::arange(offset, offset + tokens, 1, mx::int32), {1, tokens, 1});
    auto allowed = mx::less_equal(keys, queries);
    if (selected) {
        auto safe = mx::where(mx::greater_equal(*selected, mx::array(0)), *selected, mx::array(length));
        auto indicator = mx::zeros({batch, tokens, length + 1}, mx::int32);
        auto updates = mx::ones(selected->shape(), mx::int32);
        indicator = mx::put_along_axis(indicator, safe, updates, -1);
        indicator = mx::slice(indicator, {0, 0, 0}, {batch, tokens, length});
        allowed = mx::logical_and(allowed, mx::greater(indicator, mx::array(0)));
    }
    return mx::expand_dims(mx::where(allowed, mx::array(0.f), mx::array(-std::numeric_limits<float>::infinity())), 1);
}
} // namespace

struct Qsa::Impl {
    QsaWeights weights;
    QsaConfig config;
    RopeTable rotary;
    int key_width, value_width;
    tensor::ScalarType cache_type;
    bool block_drafting = false;
    std::array<tensor::Tensor, 4> norm_weights;
    Impl(QsaWeights value, QsaConfig geometry)
        : weights(std::move(value)), config(std::move(geometry)),
          rotary(make_rope(config.maximum, config.rotary, config.rope_base, config.device, config.sections,
                           config.interleaved, false, config.yarn)),
          key_width(config.quantization.enabled()
                        ? tyloi::state::kv_packed_width(int(config.width), config.quantization.key_bits())
                        : int(config.width)),
          value_width(config.quantization.enabled()
                          ? tyloi::state::kv_packed_width(int(config.width), config.quantization.value_bits())
                          : int(config.width)),
          cache_type(config.quantization.enabled() ? tensor::ScalarType::uint32 : tensor::kFloat16) {
        if (!config.device.is_metal() || config.heads <= 0 || config.kv_heads <= 0 || config.heads % config.kv_heads ||
            config.width <= 0 || config.index_heads <= 0 || config.index_width <= 0 || config.pool <= 0 ||
            config.budget <= 0 || config.budget % config.pool || config.maximum <= 0 ||
            !tyloi::state::kv_bits_valid(config.quantization.bits) || !weights.valid_input_projections())
            throw std::invalid_argument("invalid Metal QSA configuration");
        if (const auto* preparation = metal::MlxKernelPreparation::current())
            block_drafting = preparation->block_drafting();
        std::array<tensor::Tensor, 4> source{weights.query_norm, weights.key_norm, weights.index_query_norm,
                                             weights.index_key_norm};
        for (std::size_t i = 0; i < source.size(); ++i) {
            auto value = mx::astype(as_array(source[i]), mx::float32) + mx::array(1.f);
            value.eval();
            norm_weights[i] = tensor(std::move(value));
            tyloi::weights::observe_weight(norm_weights[i]);
        }
    }
};
struct Qsa::State::Impl {
    tyloi::state::Sequence keys, values, index, pooled;
    struct Tree {
        std::vector<int> parents;
        tensor::Tensor keys, values, index;
    };
    std::optional<Tree> tree;
    explicit Impl(const Qsa::Impl& model)
        : keys(model.config.maximum, model.config.kv_heads * model.key_width, model.cache_type),
          values(model.config.maximum, model.config.kv_heads * model.value_width, model.cache_type),
          index(model.config.maximum, model.config.index_width),
          pooled(std::max<std::int64_t>(1, model.config.maximum / model.config.pool), model.config.index_width,
                 tensor::kFloat32) {}
};
struct Qsa::HostLoan::Impl {};
Qsa::HostLoan::HostLoan(std::span<State* const>, std::size_t base_bytes, std::int64_t, std::int64_t)
    : bytes_(base_bytes) {}
Qsa::HostLoan::~HostLoan() = default;

struct Qsa::LayerPrefill::Impl {};
Qsa::LayerPrefill::LayerPrefill(State&, std::int64_t) {}
Qsa::LayerPrefill::~LayerPrefill() = default;
void Qsa::HostLoan::prepare() {}
void Qsa::HostLoan::collect() {}
Qsa::Qsa(QsaWeights weights, QsaConfig config) : impl_(std::make_unique<Impl>(std::move(weights), std::move(config))) {
    if (auto* preparation = metal::MlxKernelPreparation::current())
        preparation->collect([&] {
            const auto hidden = int(impl_->weights.input_projection.front().size(-1));
            // The short shape buckets below never cross the sparse attention budget.
            // Collect both the split decode and prefill kernels without executing a prompt.
            const auto& c = impl_->config;
            if ((c.heads == 16 || c.heads == 24) && c.kv_heads == 2 && c.width == 256 && c.pool == 4 &&
                c.budget == 2048 && c.maximum > c.budget && !c.quantization.enabled()) {
                const int length = int(std::min<std::int64_t>(c.maximum, 4096));
                const auto cache = mx::zeros({1, int(c.kv_heads), length, int(c.width)}, mx::float16);
                if (impl_->block_drafting && c.index_width == 128 && !c.yarn.enabled() && metal::metal_supports_nax()) {
                    // Sparse tree verification has its own KV addressing kernel.
                    // Compile it during loading, before the first decode cycle.
                    auto query = mx::zeros({1, int(c.heads), 1, 256}, mx::float16);
                    auto leaf = mx::zeros({1, 2, 1, 256}, mx::float16);
                    const auto pools = mx::zeros({1, length / 4 + 2, 128}, mx::float32);
                    const std::array<int, 9> path{1, 0};
                    for (const auto type : {mx::bfloat16, mx::float16}) {
                        auto index = mx::zeros({1, 1, int(c.index_heads), 128}, type);
                        if (fused_tree_scores(c, 1)) {
                            auto raw = mx::zeros({1, 1, 128}, mx::float16);
                            preparation->add(tree_index_scores(index, pools, raw, raw, as_array(impl_->norm_weights[3]),
                                                               path, 0, length, float(c.rope_base), float(c.eps)));
                        }
                        auto scores = metal::mlx_sparse_indexer_head_scores(index, pools);
                        preparation->add(
                            metal::mlx_sparse_tree_attention(query, cache, cache, leaf, leaf, scores, path));
                    }
                }
                for (int rows : {1, 32}) {
                    const auto query = mx::zeros({1, int(c.heads), rows, int(c.width)}, mx::float16);
                    if (!metal::mlx_sparse_block_gqa_supported(query, cache, cache, int(c.pool)))
                        break;
                    const auto blocks = mx::zeros({1, rows, int(c.budget / c.pool)}, mx::int32);
                    preparation->add(
                        metal::mlx_sparse_block_gqa_attention(query, cache, cache, blocks, length - rows, int(c.pool)));
                }
            }
            for (const auto dtype : {mx::float16, mx::bfloat16}) {
                for (const auto tokens : preparation->row_buckets()) {
                    if (tokens > impl_->config.maximum)
                        continue;
                    State state(*this);
                    const auto input = tensor(mx::zeros({1, tokens, hidden}, dtype));
                    const auto positions = tensor(mx::arange(tokens, mx::int32));
                    preparation->add(as_array(forward(state, input, positions, positions, false)));
                }
                if (impl_->config.maximum >= 3) {
                    State state(*this);
                    const auto prefix = tensor(mx::zeros({1, 2, hidden}, dtype));
                    const auto positions = tensor(mx::arange(2, mx::int32));
                    (void)forward(state, prefix, positions, positions, true);
                    preparation->add(
                        as_array(forward(state, tensor(mx::zeros({1, 1, hidden}, dtype)),
                                         tensor(mx::arange(2, 3, mx::int32)), tensor(mx::arange(3, mx::int32)), true)));
                    for (const auto& value : storage(state))
                        preparation->add(as_array(value));
                }
                for (const int lanes : {1, 3, 4})
                    for (const int tokens : {2, 4, 8, 16}) {
                        if (tokens == 16 && lanes != 3)
                            continue;
                        if (2 + std::min(tokens, 8) > std::min(impl_->config.maximum, impl_->config.budget))
                            continue;
                        std::vector<std::unique_ptr<State>> states;
                        std::vector<TreeRow> rows;
                        std::vector<int> parents(tokens);
                        for (int i = 0; i < tokens; ++i)
                            parents[i] = i ? std::min(i - 1, 6) : -1;
                        for (int lane = 0; lane < lanes; ++lane) {
                            states.push_back(std::make_unique<State>(*this));
                            auto& state = *states.back();
                            const auto prefix = tensor(mx::zeros({1, 2, hidden}, dtype));
                            const auto positions = tensor(mx::arange(2, mx::int32));
                            (void)forward(state, prefix, positions, positions, true);
                            if (!supports_tree(state, std::min(tokens, 8)))
                                break;
                            rows.push_back({&state, tensor(mx::zeros({1, tokens, hidden}, dtype)), {}, parents, 0});
                        }
                        if (rows.size() != std::size_t(lanes))
                            continue;
                        for (const auto& output : forward_tree_batch(rows, true, lanes))
                            preparation->add(as_array(output));
                        for (auto& state : states) {
                            resolve_tree(*state, tokens - 1);
                            for (const auto& value : storage(*state))
                                preparation->add(as_array(value));
                        }
                    }
            }
        });
}
Qsa::~Qsa() = default;
Qsa::Qsa(Qsa&&) noexcept = default;
Qsa& Qsa::operator=(Qsa&&) noexcept = default;
Qsa::State::State(const Qsa& model) : impl_(std::make_unique<Impl>(*model.impl_)) {}
Qsa::State::~State() = default;
Qsa::State::State(State&&) noexcept = default;
Qsa::State& Qsa::State::operator=(State&&) noexcept = default;
state::KvQuantization Qsa::kv_quantization() const noexcept { return impl_->config.quantization; }
std::int64_t Qsa::position(const State& state) const { return state.impl_->keys.position(); }
bool Qsa::managed_memory(const State&) const { return false; }
std::int64_t Qsa::graph_capacity(const State&) const { return 0; }
std::vector<tensor::Tensor*> Qsa::graph_state(State&) const { return {}; }
void Qsa::activate_memory(State&) const {}

std::size_t Qsa::allocation_bytes(const State& state, std::int64_t batch, std::int64_t tokens, bool reset) const {
    auto measure = [&](const tyloi::state::Sequence& current, std::int64_t width, tensor::ScalarType dtype,
                       std::int64_t count) {
        tyloi::state::Sequence fresh(impl_->config.maximum, width, dtype);
        const auto& sequence = reset ? fresh : current;
        auto growth = sequence.growth_bytes(batch, count);
        if (growth)
            return multiply_bytes(allocation_bound(growth), sequence.position() ? 3 : 2);
        // Metal's functional slice update allocates a full replacement backing.
        return allocation_bound(sequence.storage().nbytes());
    };
    auto result = add_bytes(
        add_bytes(measure(state.impl_->keys, impl_->config.kv_heads * impl_->key_width, impl_->cache_type, tokens),
                  measure(state.impl_->values, impl_->config.kv_heads * impl_->value_width, impl_->cache_type, tokens)),
        measure(state.impl_->index, impl_->config.index_width, tensor::kFloat16, tokens));
    const auto end = (reset ? 0 : position(state)) + tokens;
    const auto pooled = end / impl_->config.pool - (reset ? 0 : state.impl_->pooled.position());
    if (end > impl_->config.budget && pooled > 0)
        result = add_bytes(result, measure(state.impl_->pooled, impl_->config.index_width, tensor::kFloat32, pooled));
    return result;
}
engine::PrefillWorkspaceBytes Qsa::prefill_workspace_bytes(const State&, std::int64_t) const { return {}; }
std::size_t Qsa::growth_bytes(const State& state, std::int64_t tokens) const {
    const auto& storage = state.impl_->keys.storage();
    return allocation_bytes(state, storage.defined() ? storage.size(0) : 1, tokens, false);
}
std::size_t Qsa::exit_growth(const State&, std::int64_t) const { return 0; }
std::size_t Qsa::graph_exit_growth_bytes(const State&) const { return 0; }
std::size_t Qsa::graph_growth_bytes(const State&, std::int64_t) const {
    throw std::logic_error("Metal QSA does not support graphs");
}
std::size_t Qsa::verification_workspace_bytes(const State&, std::int64_t) const { return 0; }
bool Qsa::supports_session(const State&) const { return true; }
void Qsa::validate_session(const State&, const Snapshot& snapshot, std::int64_t count, tensor::Device device) const {
    const auto check = [&](const tensor::Tensor& value, std::int64_t width, tensor::ScalarType type) {
        return value.defined() && !value.is_encoded() && value.device() == device && value.scalar_type() == type &&
               value.dim() == 3 && value.size(0) == 1 && value.size(1) == count && value.size(2) == width;
    };
    if (snapshot.ram || count <= 0 || count > impl_->config.maximum ||
        !check(snapshot.keys, impl_->config.kv_heads * impl_->key_width, impl_->cache_type) ||
        !check(snapshot.values, impl_->config.kv_heads * impl_->value_width, impl_->cache_type) ||
        !check(snapshot.index, impl_->config.index_width, tensor::kFloat16))
        throw std::invalid_argument("incompatible Metal QSA session state");
}
std::shared_ptr<void> Qsa::reserve_session(State&, const tyloi::state::qsa::Session&) const {
    throw std::logic_error("Metal QSA does not support RAM session state");
}
std::size_t Qsa::fresh_session_growth(const State& state, std::int64_t count) const {
    auto result = allocation_bytes(state, 1, count, true);
    const auto rows = std::size_t(count);
    const auto key = multiply_bytes(multiply_bytes(rows, std::size_t(impl_->config.kv_heads * impl_->key_width)),
                                    tensor::scalar_size(impl_->cache_type));
    const auto value = multiply_bytes(multiply_bytes(rows, std::size_t(impl_->config.kv_heads * impl_->value_width)),
                                      tensor::scalar_size(impl_->cache_type));
    const auto index = multiply_bytes(multiply_bytes(rows, std::size_t(impl_->config.index_width)),
                                      tensor::scalar_size(tensor::kFloat16));
    result = add_bytes(result, allocation_bound(key));
    result = add_bytes(result, allocation_bound(value));
    return add_bytes(result, allocation_bound(index));
}
void Qsa::stage_session(State& state, const Snapshot& saved, std::int64_t count, tensor::Device device) const {
    if (device != impl_->config.device)
        throw std::invalid_argument("QSA restore target differs from layer device");
    validate_session(state, saved, count, saved.keys.device());
    auto next = std::make_unique<State::Impl>(*impl_);
    next->keys.append(on_device(saved.keys, device));
    next->values.append(on_device(saved.values, device));
    next->index.append(on_device(saved.index, device));
    state.impl_ = std::move(next);
}
std::size_t Qsa::session_bytes(const State&, std::int64_t count) const {
    if (count <= 0)
        return 0;
    auto kv = multiply_bytes(std::size_t(impl_->config.kv_heads), std::size_t(impl_->key_width + impl_->value_width));
    kv = multiply_bytes(kv, tensor::scalar_size(impl_->cache_type));
    return multiply_bytes(std::size_t(count), add_bytes(kv, multiply_bytes(std::size_t(impl_->config.index_width), 2)));
}
void Qsa::capture_session(const State& state, Snapshot& snapshot, std::int64_t count, std::size_t& bytes,
                          bool host) const {
    if (count <= 0 || count > position(state))
        throw std::invalid_argument("invalid QSA session boundary");
    const auto save = [count, host](const tyloi::state::Sequence& value) {
        return capture_session_tensor(slice(value.storage(), 1, 0, count), host);
    };
    Snapshot result{save(state.impl_->keys), save(state.impl_->values), save(state.impl_->index)};
    bytes = add_bytes(bytes, add_bytes(add_bytes(result.keys.nbytes(), result.values.nbytes()), result.index.nbytes()));
    snapshot = std::move(result);
}
void Qsa::restore_session(State& state, const Snapshot& saved, std::int64_t count) const {
    stage_session(state, saved, count, impl_->config.device);
}
std::vector<tensor::Tensor> Qsa::resident_cache_tensors(const State& state) const {
    std::vector<tensor::Tensor> result{state.impl_->keys.storage(), state.impl_->values.storage(),
                                       state.impl_->index.storage()};
    if (state.impl_->pooled.storage())
        result.push_back(state.impl_->pooled.storage());
    return result;
}
std::vector<tensor::Tensor> Qsa::storage(const State& state) const {
    auto result = resident_cache_tensors(state);
    if (const auto& tree = state.impl_->tree) {
        result.push_back(tree->keys);
        result.push_back(tree->values);
        result.push_back(tree->index);
    }
    return result;
}
void Qsa::leave_graph(State&) const {}
void Qsa::reset(State& state, bool) const { state.impl_ = std::make_unique<State::Impl>(*impl_); }
void Qsa::truncate(State& state, std::int64_t keep) const {
    state.impl_->keys.truncate(keep);
    state.impl_->values.truncate(keep);
    state.impl_->index.truncate(keep);
    state.impl_->pooled.truncate(std::min(state.impl_->pooled.position(), keep / impl_->config.pool));
}
void Qsa::prepare_graph(State&, const tensor::Tensor&, std::int64_t, std::int64_t, int) const {
    throw std::logic_error("Metal QSA does not support graphs");
}
bool Qsa::advance_graph(State&, std::int64_t, std::int64_t) const {
    throw std::logic_error("Metal QSA does not support graphs");
}
std::vector<tensor::Tensor> Qsa::project_inputs(const tensor::Tensor& input) const {
    const auto& w = impl_->weights;
    auto result = project_group(input, w.input_projection);
    for (auto& value : result)
        value = cast(value, input.scalar_type());
    if (w.has_gate) {
        auto b = input.size(0), t = input.size(1), h = impl_->config.heads, d = impl_->config.width;
        std::array<tensor::Tensor, 2> pair{reshape(result[0], {b, t, h, d}), reshape(result.back(), {b, t, h, d})};
        result[0] = reshape(cat(pair, -1), {b, t, 2 * h * d});
        result.pop_back();
    }
    if (w.split_indexer())
        result.push_back(w.project_indexer(input));
    return result;
}
tensor::Tensor Qsa::project_output(const tensor::Tensor& input) const { return project(input, impl_->weights.output); }
tensor::Tensor Qsa::forward(State& state, const tensor::Tensor& hidden, const tensor::Tensor& positions,
                            const tensor::Tensor& full_positions, bool use_cache,
                            std::vector<tensor::Tensor>* selection_trace, std::vector<tensor::Tensor> projections,
                            bool project_result, bool history_only) const {
    if (state.impl_->tree)
        throw std::logic_error("resolve the QSA tree before forwarding");
    const auto& c = impl_->config;
    const auto& w = impl_->weights;
    if (!hidden.is_metal() || hidden.device() != c.device || hidden.dim() != 3 || hidden.size(0) <= 0 ||
        hidden.size(1) <= 0 || (history_only && !use_cache))
        throw std::invalid_argument("Metal QSA requires nonempty Metal [batch,tokens,width] input");
    const auto b = hidden.size(0), t = hidden.size(1), offset = use_cache ? position(state) : 0;
    if (offset > c.maximum || t > c.maximum - offset || full_positions.size(-1) != offset + t ||
        (use_cache && (state.impl_->values.position() != offset || state.impl_->index.position() != offset)))
        throw std::invalid_argument("QSA cache and position geometry mismatch");
    const auto normalize_positions = [&](const tensor::Tensor& value, std::int64_t tokens) {
        auto result = on_device(value, c.device);
        if (result.dim() == 3) {
            if ((result.size(0) != 3 && result.size(0) != 4) || (result.size(1) != 1 && result.size(1) != b) ||
                result.size(2) != tokens)
                throw std::invalid_argument("invalid QSA batched coordinate positions");
            if (result.size(0) == 4)
                result = slice(result, 0, 1, 4);
            if (c.sections.empty())
                result = reshape(slice(result, 0, 0, 1), {result.size(1), tokens});
            else if (result.size(1) == 1)
                result = reshape(result, {3, tokens});
        } else if (result.dim() == 2 && result.size(0) == 4 && !c.sections.empty())
            result = slice(result, 0, 1, 4);
        if (result.dim() == 2 && result.size(0) == 1)
            result = reshape(result, {tokens});
        return result;
    };
    auto pos = normalize_positions(positions, t);
    auto all_positions = normalize_positions(full_positions, offset + t);
    const bool grid = !c.sections.empty() && pos.dim() >= 2 && pos.size(0) == 3;
    auto normalized = [&](const tensor::Tensor& value, const tensor::Tensor& weight) {
        return rms_norm(value, weight, c.eps, 1.0, value.scalar_type());
    };
    auto rotate = [&](const tensor::Tensor& value, const tensor::Tensor& selected, bool multi_axis) {
        return rope(value, selected, impl_->rotary, false, multi_axis);
    };
    if (projections.empty()) {
        if (history_only) {
            projections.resize(4);
            for (int i = 1; i < 3; ++i)
                projections[i] = project(hidden, w.input_projection[i]);
        } else
            projections = project_inputs(hidden);
    }
    if (projections.size() != 4)
        throw std::invalid_argument("QSA requires four projected inputs");
    std::optional<metal::MlxQwen4QsaDecodePrologue> prologue;
    if (!history_only && b == 1 && t <= 8 && !grid && !c.yarn.enabled() && c.width <= 256 && c.index_width <= 256 &&
        c.rotary <= std::min(c.width, c.index_width) && pos.numel() == t &&
        as_array(projections[0]).dtype() == as_array(projections[1]).dtype() &&
        as_array(projections[0]).dtype() == as_array(projections[3]).dtype()) {
        prologue = metal::qwen4_qsa_decode_prologue(
            as_array(projections[0]), as_array(projections[1]), as_array(projections[3]),
            as_array(impl_->norm_weights[0]), as_array(impl_->norm_weights[1]), as_array(impl_->norm_weights[2]),
            mx::reshape(mx::astype(as_array(pos), mx::int32), {int(t)}), int(c.heads), int(c.kv_heads),
            int(c.index_heads), int(c.width), int(c.index_width), int(c.rotary), float(c.rope_base), float(c.eps));
    }
    auto key =
        prologue
            ? transpose(tensor(prologue->key), 1, 2)
            : transpose(
                  rotate(transpose(normalized(reshape(projections[1], {b, t, c.kv_heads, c.width}), w.key_norm), 1, 2),
                         pos, grid),
                  1, 2);
    auto value = reshape(projections[2], {b, t, c.kv_heads, c.width});
    const auto index_query_width = c.index_heads * c.index_width;
    auto raw = projections[3].defined() ? w.index_key(projections[3], index_query_width, c.index_width, c.eps)
                                        : w.project_index_key(hidden, index_query_width, c.index_width, c.eps);
    auto encode = [&](const tensor::Tensor& input, int bits, bool is_value) {
        return c.quantization.enabled() ? tensor(metal::mlx_kv_encode(as_array(input), bits, is_value))
                                        : cast(input, tensor::kFloat16);
    };
    auto encoded_key = encode(key, c.quantization.key_bits(), false);
    auto encoded_value = encode(value, c.quantization.value_bits(), true);
    tensor::Tensor keys = reshape(encoded_key, {b, t, c.kv_heads * impl_->key_width});
    tensor::Tensor values = reshape(encoded_value, {b, t, c.kv_heads * impl_->value_width});
    tensor::Tensor raw_index = raw;
    try {
        if (use_cache) {
            keys = state.impl_->keys.append(keys);
            values = state.impl_->values.append(values);
            raw_index = state.impl_->index.append(raw);
        }
        if (history_only)
            return {};
        auto query_pair = reshape(projections[0], {b, t, c.heads, 2 * c.width});
        auto gate = prologue ? tensor(prologue->output_gate) : slice(query_pair, -1, c.width, 2 * c.width);
        auto query =
            prologue ? tensor(prologue->query)
                     : rotate(transpose(normalized(slice(query_pair, -1, 0, c.width), w.query_norm), 1, 2), pos, grid);
        auto iq =
            prologue
                ? tensor(prologue->index_query)
                : transpose(
                      rotate(transpose(normalized(reshape(slice(projections[3], -1, 0, c.index_heads * c.index_width),
                                                          {b, t, c.index_heads, c.index_width}),
                                                  w.index_query_norm),
                                       1, 2),
                             pos, grid),
                      1, 2);
        const auto length = offset + t;
        auto packed_keys = transpose(reshape(keys, {b, length, c.kv_heads, impl_->key_width}), 1, 2);
        auto packed_values = transpose(reshape(values, {b, length, c.kv_heads, impl_->value_width}), 1, 2);
        std::optional<mx::array> blocks, selected;
        if (length > c.budget) {
            const auto pools = length / c.pool;
            const auto first = use_cache ? state.impl_->pooled.position() : 0;
            tensor::Tensor pooled;
            if (pools > first) {
                if (!c.yarn.enabled() && c.pool == 4 && c.index_width == 128 && c.rotary <= 128 &&
                    all_positions.dim() == 1) {
                    pooled = tensor(metal::qwen4_qsa_pool_index_keys(
                        as_array(raw_index), as_array(impl_->norm_weights[3]),
                        mx::astype(as_array(all_positions), mx::int32), int(first), int(pools), 0, int(c.rotary),
                        float(c.rope_base), float(c.eps)));
                } else {
                    auto input = reshape(slice(raw_index, 1, first * c.pool, pools * c.pool),
                                         {b, pools - first, c.pool, c.index_width});
                    pooled = tensor(
                        mx::astype(mx::mean(mx::astype(as_array(input), mx::float32), 2), as_array(raw_index).dtype()));
                    pooled = normalized(pooled, w.index_key_norm);
                    auto starts = tensor(mx::arange(int(first * c.pool), int(pools * c.pool), int(c.pool), mx::int32));
                    auto block_positions = index_select(all_positions, -1, starts);
                    const bool block_grid =
                        !c.sections.empty() && block_positions.dim() >= 2 && block_positions.size(0) == 3;
                    pooled = reshape(
                        rotate(reshape(pooled, {b, 1, pools - first, c.index_width}), block_positions, block_grid),
                        {b, pools - first, c.index_width});
                }
                if (use_cache)
                    pooled = state.impl_->pooled.append(pooled);
            } else
                pooled = state.impl_->pooled.view();
            tensor::Tensor scores;
            if (!selection_trace && c.budget / c.pool == 512 && pools <= 32768) {
                blocks = metal::qwen4_qsa_select_blocks(as_array(iq), as_array(pooled), int(offset), int(c.pool));
            } else {
                scores = tensor(metal::qwen4_qsa_block_scores(as_array(iq), as_array(pooled)));
                blocks = select_blocks(as_array(scores), int(offset), int(c.pool), int(c.budget));
            }
            if (selection_trace) {
                selected = token_selection(*blocks, int(offset), int(length), int(c.pool), int(c.budget));
                *selection_trace = {scores, tensor(*selected), iq, pooled};
            }
        }
        mx::array attended = [&] {
            if (c.quantization.enabled())
                return metal::mlx_kv_sparse_attention(as_array(query), as_array(packed_keys), as_array(packed_values),
                                                      blocks, c.quantization, int(length), int(offset), int(c.pool),
                                                      int(c.budget));
            if (!blocks)
                return metal::qwen4_dense_gqa_attention(as_array(query), as_array(packed_keys), as_array(packed_values),
                                                        int(offset));
            if (metal::mlx_sparse_block_gqa_supported(as_array(query), as_array(packed_keys), as_array(packed_values),
                                                      int(c.pool)))
                return metal::mlx_sparse_block_gqa_attention(
                    as_array(query), as_array(packed_keys), as_array(packed_values), *blocks, int(offset), int(c.pool));
            if (!selected)
                selected = token_selection(*blocks, int(offset), int(length), int(c.pool), int(c.budget));
            auto mask = mx::astype(attention_mask(&*selected, int(b), int(t), int(length), int(offset)),
                                   as_array(query).dtype());
            return mx::transpose(metal::scaled_dot_product_attention(as_array(query), as_array(packed_keys),
                                                                     as_array(packed_values), false, 0.f, mask),
                                 {0, 2, 1, 3});
        }();
        auto result = tensor(metal::qwen4_qsa_output_gate(
            mx::reshape(attended, {int(b), int(t), int(c.heads), int(c.width)}),
            mx::reshape(as_array(gate), {int(b), int(t), int(c.heads), int(c.width)}), as_array(hidden).dtype()));
        return project_result ? project_output(result) : result;
    } catch (...) {
        if (use_cache)
            truncate(state, offset);
        throw;
    }
}
bool Qsa::supports_tree(const State& state, std::int64_t maximum_path) const noexcept {
    const auto& c = impl_->config;
    const auto start = position(state);
    const bool sparse = start >= c.budget && c.budget == 2048 && c.pool == 4 && c.index_width == 128 && c.rotary > 0 &&
                        c.rotary % 2 == 0 && c.kv_heads == 2 && (c.heads == 16 || c.heads == 24) && c.width == 256 &&
                        maximum_path <= 8 && start / 4 + 2 <= 32768 && metal::metal_supports_nax();
    return maximum_path > 0 && start > 0 && maximum_path <= c.maximum - start &&
           (maximum_path <= c.budget - start || sparse) && !state.impl_->tree &&
           state.impl_->values.position() == start && state.impl_->index.position() == start &&
           !c.quantization.enabled() && !c.yarn.enabled() && c.width <= 256 && c.index_width <= 256 &&
           c.rotary <= std::min(c.width, c.index_width);
}

std::vector<tensor::Tensor> Qsa::forward_tree_batch(std::span<const TreeRow> rows, bool project_result, int tuned_width,
                                                    std::span<const tensor::Tensor> packed_projections,
                                                    tensor::Tensor* packed_output) const {
    if (rows.empty())
        return {};
    const auto& c = impl_->config;
    std::set<State*> owners;
    std::vector<std::vector<tensor::Tensor>> projected;
    std::vector<int> offsets{0}, positions;
    for (const auto& row : rows) {
        const auto depths = tree_depths(row.parents, 16, 8);
        if (!row.state || !owners.insert(row.state).second || !row.input.is_metal() || row.input.dim() != 3 ||
            row.input.size(0) != 1 || row.input.size(1) != std::int64_t(row.parents.size()) ||
            row.input.scalar_type() != rows.front().input.scalar_type() ||
            !supports_tree(*row.state, 1 + *std::max_element(depths.begin(), depths.end())))
            throw std::invalid_argument("invalid independent QSA tree row");
        const auto start = position(*row.state) + row.position_delta;
        if (start < 0 || start > INT32_MAX - 8)
            throw std::invalid_argument("QSA tree rotary position exceeds int32");
        for (auto depth : depths)
            positions.push_back(int(start) + depth);
        if (packed_projections.empty()) {
            projected.push_back(row.projections.empty() ? project_inputs(row.input) : row.projections);
            if (projected.back().size() != 4)
                throw std::invalid_argument("invalid QSA tree projections");
        }
        offsets.push_back(offsets.back() + int(row.parents.size()));
    }
    std::vector<mx::array> projections;
    if (!packed_projections.empty()) {
        if (packed_projections.size() != 4)
            throw std::invalid_argument("invalid packed QSA projections");
        for (const auto& value : packed_projections) {
            if (!value.is_metal() || value.dim() != 3 || value.size(0) != 1 || value.size(1) != offsets.back())
                throw std::invalid_argument("invalid packed QSA projection rows");
            projections.push_back(as_array(value));
        }
    } else
        for (std::size_t field = 0; field < 4; ++field) {
            std::vector<mx::array> parts;
            for (const auto& lane : projected)
                parts.push_back(as_array(lane[field]));
            projections.push_back(parts.size() == 1 ? parts.front() : mx::concatenate(parts, 1));
        }
    auto prologue = metal::qwen4_qsa_decode_prologue(
        projections[0], projections[1], projections[3], as_array(impl_->norm_weights[0]),
        as_array(impl_->norm_weights[1]), as_array(impl_->norm_weights[2]),
        mx::array(positions.data(), {int(positions.size())}, mx::int32), int(c.heads), int(c.kv_heads),
        int(c.index_heads), int(c.width), int(c.index_width), int(c.rotary), float(c.rope_base), float(c.eps),
        &projections[2]);
    const auto& values = *prologue.cache_value;
    const auto raw_index = impl_->weights.index_pre_key_norm
                               ? as_array(impl_->weights.index_key(tensor(projections[3]),
                                                                   c.index_heads * c.index_width, c.index_width, c.eps))
                               : *prologue.cache_index_key;
    const bool compact = c.heads == 16 && impl_->block_drafting;
    const bool tiled = compact && metal::qwen4_qsa_tiled_tree_supported(int(c.heads));
    const auto key_limit = tiled ? metal::kQsaTreeMaxKeys : metal::kQsaGroupedDecodeMaxKeys;
    // Tiny single-history trees cost less on the direct path.
    const bool grouped =
        ((compact && rows.size() >= 3) || (tiled && (rows.size() >= 2 || position(*rows.front().state) >= 128)) ||
         (c.heads == 24 && tuned_width == 4 && rows.size() >= 2)) &&
        rows.size() <= 4 && prologue.query.dtype() == mx::bfloat16 && c.kv_heads == 2 && c.width == 256 &&
        std::ranges::all_of(rows, [&](const auto& row) {
            // A trimmed lane can contain just the anchor. The tiled kernel
            // masks its unused rows, so other lanes can still share a launch.
            return row.parents.size() >= (tiled ? 1u : 3u) && row.parents.size() <= 8 && position(*row.state) > 0 &&
                   position(*row.state) < c.budget &&
                   position(*row.state) + std::int64_t(row.parents.size()) <= key_limit;
        });
    std::vector<metal::MlxQsaTreeAttentionLane> lanes;
    std::vector<State::Impl::Tree> tapes;
    std::vector<mx::array> outputs;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        const int first = offsets[i], last = offsets[i + 1], count = last - first;
        const int history = int(position(*row.state));
        const auto part = [&](const mx::array& value) {
            return mx::slice(value, {0, 0, first, 0}, {1, value.shape(1), last, value.shape(3)});
        };
        auto keys = mx::astype(part(prologue.key), mx::float16);
        auto current_values = part(values);
        auto history_keys = mx::transpose(
            mx::reshape(as_array(row.state->impl_->keys.view()), {1, history, int(c.kv_heads), int(c.width)}),
            {0, 2, 1, 3});
        auto history_values = mx::transpose(
            mx::reshape(as_array(row.state->impl_->values.view()), {1, history, int(c.kv_heads), int(c.width)}),
            {0, 2, 1, 3});
        tapes.push_back(
            {{row.parents.begin(), row.parents.end()},
             tensor(mx::reshape(mx::transpose(keys, {0, 2, 1, 3}), {1, count, int(c.kv_heads * c.width)})),
             tensor(mx::reshape(mx::transpose(current_values, {0, 2, 1, 3}), {1, count, int(c.kv_heads * c.width)})),
             tensor(mx::slice(raw_index, {0, first, 0}, {1, last, int(c.index_width)}))});
        if (history >= c.budget) {
            // Only committed complete pools can be shared. The remainder of
            // the last block and up to eight ancestors form two more pools.
            auto& state = *row.state->impl_;
            const int full = history / 4, base = 4 * full, suffix = history - base;
            const auto norm = as_array(impl_->norm_weights[3]);
            const auto pool = [&](const mx::array& raw, int begin, int end, int start) {
                auto pos = mx::arange(start, start + end * 4, mx::int32);
                return metal::qwen4_qsa_pool_index_keys(raw, norm, pos, begin, end, 0, int(c.rotary),
                                                        float(c.rope_base), float(c.eps));
            };
            if (state.pooled.position() < full) {
                const int begin = int(state.pooled.position());
                auto raw = as_array(slice(state.index.view(), 1, begin * 4, base));
                state.pooled.append(tensor(pool(raw, 0, full - begin, begin * 4 + int(row.position_delta))));
            }
            auto iq = mx::slice(prologue.index_query, {0, first, 0, 0}, {1, last, int(c.index_heads), 128});
            std::vector<int> paths(count * 9);
            for (int node = 0; node < count; ++node) {
                const auto path = tree_path(row.parents, node);
                paths[node * 9] = int(path.size());
                std::copy(path.begin(), path.end(), paths.begin() + node * 9 + 1);
            }
            auto raw = mx::astype(as_array(tapes.back().index), mx::float16);
            auto scores = [&] {
                const auto pooled = as_array(state.pooled.view());
                const auto prior = suffix ? as_array(slice(state.index.view(), 1, base, history)) : raw;
                const auto start = base + int(row.position_delta);
                if (fused_tree_scores(c, count))
                    return tree_index_scores(iq, pooled, prior, raw, norm, paths, suffix, start, float(c.rope_base),
                                             float(c.eps));

                std::vector<int> gather(count * 8);
                for (int node = 0; node < count; ++node) {
                    const auto* path = paths.data() + node * 9;
                    for (int j = 0; j < 8; ++j)
                        gather[node * 8 + j] =
                            j < suffix ? j : (j - suffix < path[0] ? suffix + path[1 + j - suffix] : 0);
                }
                auto prefix = metal::mlx_sparse_indexer_head_scores(iq, pooled);
                auto joined = suffix ? mx::concatenate({prior, raw}, 1) : raw;
                auto tail = mx::take(mx::reshape(joined, {suffix + count, 128}),
                                     mx::array(gather.data(), {count, 8}, mx::int32), 0);
                auto extra = pool(tail, 0, 2, start);
                auto extra_scores =
                    metal::mlx_sparse_indexer_head_scores(mx::reshape(iq, {count, 1, int(c.index_heads), 128}), extra);
                return mx::concatenate({prefix, mx::reshape(extra_scores, {1, count, int(c.index_heads), 2})}, 3);
            }();
            outputs.push_back(metal::mlx_sparse_tree_attention(part(prologue.query), history_keys, history_values, keys,
                                                               current_values, scores, paths));
            continue;
        }
        if (grouped) {
            lanes.push_back({history_keys, history_values, keys, current_values, row.parents});
            continue;
        }
        const int columns = history + count;
        std::vector<std::uint8_t> visible(std::size_t(count) * columns);
        for (int node = 0; node < count; ++node) {
            auto begin = visible.begin() + std::size_t(node) * columns;
            std::fill_n(begin, history, std::uint8_t{1});
            for (int parent = node; parent >= 0; parent = row.parents[parent])
                begin[history + parent] = 1;
        }
        auto mask = mx::array(visible.data(), {1, 1, count, columns}, mx::bool_);
        auto query = part(prologue.query);
        auto joined = query.dtype() == mx::bfloat16 && c.kv_heads == 2 && c.width == 256
                          ? metal::qwen4_qsa_join_half_history(history_keys, history_values, keys, current_values)
                          : std::pair{mx::concatenate({history_keys, keys}, 2),
                                      mx::concatenate({history_values, current_values}, 2)};
        outputs.push_back(mx::transpose(metal::scaled_dot_product_attention(query, joined.first, joined.second, false,
                                                                            1.f / std::sqrt(float(c.width)), mask),
                                        {0, 2, 1, 3}));
    }
    auto attended = grouped ? metal::qwen4_qsa_batched_tree_attention(prologue.query, lanes)
                            : (outputs.size() == 1 ? outputs.front() : mx::concatenate(outputs, 1));
    auto output = tensor(metal::qwen4_qsa_output_gate(attended, mx::reshape(prologue.output_gate, attended.shape()),
                                                      as_array(rows.front().input).dtype()));
    if (project_result)
        output = project_output(output);
    if (packed_output)
        *packed_output = output;
    std::vector<tensor::Tensor> result;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        result.push_back(slice(output, 1, offsets[i], offsets[i + 1]));
        rows[i].state->impl_->tree.emplace(std::move(tapes[i]));
    }
    return result;
}

void Qsa::resolve_tree(State& state, int node) const {
    if (!state.impl_->tree) {
        if (node == -1)
            return;
        throw std::logic_error("QSA has no verification tree");
    }
    const auto& tape = *state.impl_->tree;
    const auto path = tree_path(tape.parents, node);
    if (!path.empty()) {
        const auto indices = tensor(mx::array(path.data(), {int(path.size())}, mx::int32));
        auto keys = state.impl_->keys, values = state.impl_->values, index = state.impl_->index;
        keys.append(index_select(tape.keys, 1, indices));
        values.append(index_select(tape.values, 1, indices));
        index.append(index_select(tape.index, 1, indices));
        state.impl_->keys = std::move(keys);
        state.impl_->values = std::move(values);
        state.impl_->index = std::move(index);
    }
    state.impl_->tree.reset();
}

tensor::Tensor Qsa::forward_graph(State&, const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                                  std::vector<tensor::Tensor>, bool, bool, bool, const tensor::Tensor&) const {
    throw std::logic_error("Metal QSA does not support graphs");
}
tensor::Tensor Qsa::forward_independent_graph(const tensor::Tensor&, std::span<const GraphRow>) const {
    throw std::logic_error("Metal QSA does not support graphs");
}

struct Qsa::Graph::Impl {};
Qsa::Graph::Graph(std::vector<Request>, bool) : impl_(std::make_unique<Impl>()) {}
Qsa::Graph::~Graph() = default;
Qsa::Graph::Graph(Graph&&) noexcept = default;
Qsa::Graph& Qsa::Graph::operator=(Graph&&) noexcept = default;
bool Qsa::Graph::eligible(bool) const { return false; }
bool Qsa::Graph::reusable() const { return false; }
bool Qsa::Graph::warmup_supported() const { return false; }
void Qsa::Graph::admit(std::int64_t, std::int64_t, bool) {
    throw std::logic_error("Metal QSA does not support graphs");
}
std::optional<GraphRequest> Qsa::Graph::preferred_staging_reservation(bool& accepted) const {
    accepted = false;
    return {};
}
void Qsa::Graph::select_reserved_staging(bool) {}
bool Qsa::Graph::staging_rebind_required() const { return false; }
int Qsa::Graph::pending_kind() const { return 0; }
bool Qsa::Graph::history_requires_completion() const { return false; }
std::pair<int, std::vector<const tensor::DenseTensor*>> Qsa::Graph::pending(std::int64_t, std::int64_t) const {
    return {};
}
std::vector<std::pair<tensor::Device, std::size_t>>
Qsa::Graph::growth(std::vector<std::pair<tensor::Device, std::size_t>>*) const {
    throw std::logic_error("Metal QSA does not support graphs");
}
void Qsa::Graph::add_indexer_capture_growth(std::vector<std::pair<tensor::Device, std::size_t>>&,
                                            std::vector<std::pair<tensor::Device, std::size_t>>&, bool) const {
    throw std::logic_error("Metal QSA does not support graphs");
}
void Qsa::Graph::materialize() { throw std::logic_error("Metal QSA does not support graphs"); }
bool Qsa::Graph::clear_required() const { return false; }
void Qsa::Graph::layout() { throw std::logic_error("Metal QSA does not support graphs"); }
const std::vector<Qsa::Graph::Row>& Qsa::Graph::rows() const {
    throw std::logic_error("Metal QSA does not support graphs");
}
std::vector<const tensor::DenseTensor*> Qsa::Graph::storage() const { return {}; }
void Qsa::Graph::prepare(std::size_t, std::size_t, const tensor::Tensor&) const {
    throw std::logic_error("Metal QSA does not support graphs");
}
void Qsa::Graph::prepare(std::size_t, const tensor::Tensor&) const {
    throw std::logic_error("Metal QSA does not support graphs");
}
} // namespace tyloi::ops
