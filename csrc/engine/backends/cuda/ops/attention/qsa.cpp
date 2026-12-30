#include "engine/ops/qsa.h"
#include "engine/backends/cuda/kernels/attention/selected.h"

#include "engine/ops/ops.h"
#include "engine/backends/cuda/ops/attention/attention.h"
#include "engine/backends/cuda/ops/attention/sequence.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq_fa.h"
#include "engine/backends/cuda/kernels/attention/qsa/resident_append.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/qsa_indexer.h"
#include "engine/state/kv/layout.h"
#include "engine/state/kv/qsa/session.h"
#include "engine/models/session/state.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/norm/rms.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/ops/attention/kv/hot_cache.h"
#include "engine/backends/cuda/ops/attention/kv/storage.h"
#include "engine/generation/prefill/budget.h"
#include "engine/state/kv/offload.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <iostream>
#include <optional>

namespace tyloi::ops::detail {
using namespace ::tyloi::cuda;

class QsaCore {
    struct Projection;

  public:
    struct State {
        explicit State(const QsaCore& model)
            : keys(model.c_.maximum, model.c_.kv_heads * model.key_width(), model.cache_dtype()),
              values(model.c_.maximum, model.c_.kv_heads * model.value_width(), model.cache_dtype()),
              index(model.c_.maximum, model.index_record_width(), ::tyloi::kInt16) {
            const auto& c = model.c_;
            auto& executor = tyloi::cuda::Executor::current();
            auto manager = executor.kv_memory();
            const auto bits = manager ? manager->policy().qsa_ram_bits : qsa_tq_cache_bits();
            if (bits) {
                if (!(c.pool == 4 && !c.quantization.enabled()))
                    throw std::runtime_error("adaptive QSA requires four-token blocks and its own KV codec");
                if (manager) {
                    const auto capacity = c.maximum / c.pool + (c.maximum % c.pool != 0);
                    const auto bytes =
                        make_contiguous_view(nullptr, std::array<std::int64_t, 2>{capacity, c.index_width + 2}, kInt16,
                                             c.device)
                            .nbytes();
                    const bool host_indexer = *bits && qsa_cpu_indexer_requested();
                    index_reservation = manager->register_compact_index(c.device, host_indexer ? 0 : bytes);
                }
                ResidentAllocationScope resident;
                adaptive = std::make_shared<QsaTqCache>(
                    c.maximum, int(c.heads), int(c.kv_heads), int(c.width), int(c.index_heads), int(c.index_width),
                    int(c.budget), model.w_->query_norm.options().device(c.device), manager && manager->ssd_enabled(),
                    bits, manager ? manager->policy().qsa_directory : std::string{},
                    manager ? manager->policy().qsa_fixed_precision : qsa_fixed_cache_precision(bits));
                if (manager && manager->policy().preallocate_context)
                    adaptive->preallocate_context();
                if (index_reservation)
                    index_reservation->cache = adaptive;
                return;
            }
            if (manager)
                memory = manager->add(model.c_.maximum, model.c_.kv_heads, model.key_width(), model.value_width(),
                                      model.index_record_width(), model.c_.pool,
                                      model.w_->query_norm.options().dtype(model.cache_dtype()),
                                      model.c_.maximum <= model.c_.budget ? model.c_.maximum
                                                                          : model.c_.budget + model.c_.pool - 1);
            else
                offload = executor.kv_offload();
            if (offload) {
                offloaded_kv = std::make_unique<state::KvOffloadSequence>(
                    offload, model.c_.kv_heads * (model.key_width() + model.value_width()), model.c_.pool,
                    model.cache_dtype());
                offloaded_index = std::make_unique<state::KvOffloadSequence>(offload, model.index_record_width(),
                                                                             model.c_.pool, ::tyloi::kInt16);
                offloaded_pooled = std::make_unique<state::KvOffloadSequence>(offload, model.index_record_width(), 16,
                                                                              ::tyloi::kInt16);
            }
        }
        State(const State&) = delete;
        State& operator=(const State&) = delete;
        State(State&&) = default;
        State& operator=(State&&) = default;
        SequenceCache keys, values, index;
        std::shared_ptr<QsaTqCache> adaptive;
        std::shared_ptr<state::KvOffloadStore> offload;
        std::unique_ptr<state::KvOffloadSequence> offloaded_kv, offloaded_index, offloaded_pooled;
        ::tyloi::Tensor graph_keys, graph_values, graph_pooled, graph_index;
        std::shared_ptr<KvMemoryAllocation> memory;
        std::shared_ptr<CompactQsaAllocation> index_reservation;
        bool graph_prepared = false;
    };
    QsaCore(std::shared_ptr<const QsaWeights> weights, QsaConfig config, std::shared_ptr<RotaryEmbedding> rotary,
            bool fused_projection = true, bool grouped_projection = true)
        : w_(std::move(weights)), c_(config), rotary_(std::move(rotary)), fused_projection_(fused_projection),
          grouped_projection_(grouped_projection) {
        const auto valid_dim = [](int64_t n) { return n > 0 && n <= std::numeric_limits<int>::max(); };
        if (!(valid_dim(c_.heads) && valid_dim(c_.kv_heads) && c_.heads % c_.kv_heads == 0 && valid_dim(c_.width) &&
              valid_dim(c_.index_heads) && valid_dim(c_.index_width) && c_.pool > 0 && valid_dim(c_.budget) &&
              c_.budget % c_.pool == 0 && rotary_ && w_->valid_input_projections()))
            throw std::runtime_error("invalid Qwen4 QSA configuration");
    }
    state::KvQuantization kv_quantization() const noexcept { return quantization_; }
    int64_t position(const State& request) const {
        if (request.adaptive)
            return request.adaptive->position();
        return request.offload && request.offloaded_kv ? request.offloaded_kv->position() : request.keys.position();
    }
    bool managed_memory(const State& request) const { return request.memory && request.memory->ready; }
    int64_t graph_capacity(const State& request) const { return managed_memory(request) ? c_.maximum : 0; }
    std::vector<::tyloi::Tensor*> graph_state(State& request) const {
        return {&request.graph_keys, &request.graph_values, &request.graph_pooled, &request.graph_index};
    }
    void activate_memory(State& request) {
        if (!managed_memory(request))
            return;
        if (!request.index.storage().defined())
            request.index.replace_storage(request.memory->index);
        request.graph_index = request.index.storage();
        request.graph_pooled = request.memory->pooled;
        if (request.memory->offload) {
            request.offload = request.memory->offload;
            if (!request.offloaded_kv)
                request.offloaded_kv = std::make_unique<state::KvOffloadSequence>(
                    request.offload, c_.kv_heads * (key_width() + value_width()), c_.pool, cache_dtype());
        } else {
            request.graph_keys = request.memory->keys;
            request.graph_values = request.memory->values;
        }
    }
    std::vector<DenseTensor> project_inputs(const DenseTensor& x) const {
        const bool grouped =
            tyloi::cuda::Executor::current().compute().attention_grouped.value_or(grouped_projection_) &&
            ::tyloi::ops::grouped(w_->input_projection);
        if (!grouped)
            return {project_query(x), w_->projection.project(x, w_->input_projection[1]).dense(),
                    w_->projection.project(x, w_->input_projection[2]).dense(), w_->project_indexer(x).dense()};
        const auto values = w_->projection.group(x, w_->input_projection, 1);
        if (values.size() != w_->input_projection.size())
            throw std::runtime_error("QSA input projection count mismatch");
        std::vector<DenseTensor> projected;
        projected.reserve(values.size());
        for (const auto& value : values)
            projected.push_back(value.dense());
        if (w_->has_gate) {
            const auto b = x.size(0), t = x.size(1);
            projected[0] = ::tyloi::cuda::cat({projected[0].reshape({b, t, c_.heads, c_.width}),
                                               projected.back().reshape({b, t, c_.heads, c_.width})},
                                              -1)
                               .reshape({b, t, 2 * c_.heads * c_.width});
            projected.pop_back();
        }
        if (w_->split_indexer())
            projected.push_back(w_->project_indexer(x).dense());
        return projected;
    }
    DenseTensor project_output(const DenseTensor& x) const { return w_->projection.project(x, w_->output).dense(); }
    DenseTensor project_query(const DenseTensor& x) const {
        auto query = w_->projection.project(x, w_->input_projection[0]).dense();
        if (!w_->has_gate)
            return query;
        const auto b = x.size(0), t = x.size(1);
        auto gate = w_->projection.project(x, w_->input_projection.back()).dense();
        return ::tyloi::cuda::cat({query.reshape({b, t, c_.heads, c_.width}), gate.reshape({b, t, c_.heads, c_.width})},
                                  -1)
            .reshape({b, t, 2 * c_.heads * c_.width});
    }
    std::size_t growth_bytes(const State& request, int64_t tokens) const {
        if (managed_memory(request))
            return request.memory->growth_bytes(position(request) + tokens);
        if (request.offload)
            return 0;
        const auto required = position(request) + tokens;
        if (!(tokens > 0 && required <= c_.maximum))
            throw std::runtime_error("QSA growth exceeds max_context");
        if (request.adaptive)
            return 0;
        std::size_t bytes = 0;
        for (const auto* cache : {&request.keys, &request.values, &request.index}) {
            const auto& storage = cache->storage();
            const int64_t current = request.graph_keys.defined() && cache != &request.index
                                        ? request.graph_keys.size(2)
                                        : (storage.defined() ? storage.size(1) : 0);
            if (required <= current)
                continue;
            int64_t capacity = current ? current : std::min<int64_t>(16, c_.maximum);
            while (capacity < required)
                capacity = std::min(c_.maximum, capacity > c_.maximum / 2 ? c_.maximum : capacity * 2);
            const auto width = cache == &request.index
                                   ? index_record_width()
                                   : c_.kv_heads * (cache == &request.keys ? key_width() : value_width());
            bytes += std::size_t(capacity) * width * (cache != &request.index && quantization_.enabled() ? 4 : 2);
        }
        return bytes;
    }
    /** Estimate the backing required for an append or a fresh reset. */
    std::size_t allocation_bytes(const State& request, int64_t batch, int64_t tokens, bool reset) const {
        const auto start = reset ? int64_t(0) : position(request);
        if (!(batch > 0 && tokens > 0 && start >= 0 && start <= c_.maximum && tokens <= c_.maximum - start))
            throw std::runtime_error("invalid QSA allocation window");
        if (request.adaptive) {
            if (!(batch == 1))
                throw std::runtime_error("adaptive QSA needs one cache per sequence");
            return 0;
        }
        const auto add = [](std::size_t a, std::size_t b) {
            if (a > std::numeric_limits<std::size_t>::max() - b)
                throw std::overflow_error("QSA allocation size overflow");
            return a + b;
        };
        const auto multiply = [](std::size_t a, std::size_t b) {
            if (b && a > std::numeric_limits<std::size_t>::max() / b)
                throw std::overflow_error("QSA allocation size overflow");
            return a * b;
        };
        if (managed_memory(request))
            return request.memory->growth_bytes(start + tokens);
        if (request.offload)
            return 0;
        if (!reset && !request.graph_keys.defined()) {
            return add(add(request.keys.growth(batch, tokens), request.values.growth(batch, tokens)),
                       request.index.growth(batch, tokens));
        }
        if (!reset)
            return growth_bytes(request, tokens);
        auto capacity = std::min<int64_t>(16, c_.maximum);
        while (capacity < tokens)
            capacity = std::min(c_.maximum, capacity > c_.maximum / 2 ? c_.maximum : capacity * 2);
        const auto rows = multiply(std::size_t(batch), std::size_t(capacity));
        const auto key = multiply(std::size_t(c_.kv_heads), std::size_t(key_width()));
        const auto value = multiply(std::size_t(c_.kv_heads), std::size_t(value_width()));
        const auto scalar = quantization_.enabled() ? std::size_t(4) : std::size_t(2);
        const auto key_bytes = multiply(multiply(rows, key), scalar);
        const auto value_bytes = multiply(multiply(rows, value), scalar);
        const auto index_bytes = multiply(multiply(rows, std::size_t(index_record_width())), 2);
        return add(add(key_bytes, value_bytes), index_bytes);
    }
    /** Estimate temporary backing needed when leaving an unmanaged graph. */
    std::size_t exit_growth(const State& request, int64_t tokens) const {
        const auto start = position(request);
        if (!(tokens > 0 && start >= 0 && start <= c_.maximum && tokens <= c_.maximum - start))
            throw std::runtime_error("invalid QSA allocation window");
        if (!request.graph_keys.defined() || managed_memory(request))
            return 0;
        const auto add = [](std::size_t a, std::size_t b) {
            if (a > std::numeric_limits<std::size_t>::max() - b)
                throw std::overflow_error("QSA allocation size overflow");
            return a + b;
        };
        const auto multiply = [](std::size_t a, std::size_t b) {
            if (b && a > std::numeric_limits<std::size_t>::max() / b)
                throw std::overflow_error("QSA allocation size overflow");
            return a * b;
        };
        const auto widths = add(std::size_t(key_width()), std::size_t(value_width()));
        const auto kv = multiply(multiply(std::size_t(c_.kv_heads), widths),
                                 quantization_.enabled() ? std::size_t(4) : std::size_t(2));
        const auto index = multiply(std::size_t(index_record_width()), request.index.storage().element_size());
        return multiply(multiply(std::size_t(start + tokens), add(kv, index)), 2);
    }
    std::size_t graph_exit_growth_bytes(const State& request) const {
        if (!request.graph_keys.defined() || managed_memory(request))
            return 0;
        const auto multiply = [](std::size_t a, std::size_t b) {
            if (b && a > std::numeric_limits<std::size_t>::max() / b)
                throw std::overflow_error("QSA graph exit size overflow");
            return a * b;
        };
        const auto key = multiply(std::size_t(key_width()), request.graph_keys.element_size());
        const auto value = multiply(std::size_t(value_width()), request.graph_values.element_size());
        if (key > std::numeric_limits<std::size_t>::max() - value)
            throw std::overflow_error("QSA graph exit size overflow");
        return multiply(multiply(multiply(std::size_t(request.graph_keys.size(0)), std::size_t(position(request))),
                                 std::size_t(c_.kv_heads)),
                        key + value);
    }
    std::size_t graph_growth_bytes(const State& request, int64_t capacity) const {
        if (request.adaptive)
            return 0;
        if (managed_memory(request))
            return request.memory->growth_bytes(capacity);
        if (request.graph_keys.defined())
            return 0;
        auto bytes =
            std::size_t(capacity) * c_.kv_heads * (key_width() + value_width()) * (quantization_.enabled() ? 4 : 2);
        if (!request.index.storage().defined() || request.index.storage().size(1) != capacity)
            bytes += std::size_t(capacity) * index_record_width() * 2;
        bytes += std::size_t((capacity + c_.pool - 1) / c_.pool) * index_record_width() * 2;
        return bytes;
    }
    bool supports_session(const State& request) const {
        return request.adaptive ? request.adaptive->supports_session()
                                : !request.offload && !(request.memory && request.memory->offload);
    }
    /** Validate a QSA snapshot against this layer's cache geometry and device. */
    void validate_session(const State& request, const ::tyloi::ops::Qsa::Snapshot& state, int64_t count,
                          tyloi::Device device) const {
        if (request.adaptive) {
            if (!(state.ram && !state.keys.defined() && !state.values.defined() && !state.index.defined() &&
                  device == c_.device))
                throw std::runtime_error("incompatible Qwen4 QSA RAM session state");
            request.adaptive->validate_session(*state.ram, count);
            return;
        }
        if (!(!state.ram))
            throw std::runtime_error("incompatible Qwen4 QSA session state");
        const auto check = [&](const tyloi::Tensor& tensor, int64_t width, tyloi::ScalarType type) {
            return tensor.defined() && tensor.representation<DenseTensor>() && tensor.device() == device &&
                   tensor.scalar_type() == type && tensor.dim() == 3 && tensor.size(0) == 1 &&
                   tensor.size(1) == count && tensor.size(2) == width;
        };
        if (!(supports_session(request) && count > 0 && count <= c_.maximum &&
              check(state.keys, c_.kv_heads * key_width(), cache_dtype()) &&
              check(state.values, c_.kv_heads * value_width(), cache_dtype()) &&
              (check(state.index, index_record_width(), ::tyloi::kInt16) ||
               check(state.index, c_.index_width, ::tyloi::kFloat16))))
            throw std::runtime_error("incompatible Qwen4 QSA session state");
    }
    /** Estimate fresh unmanaged sequence backing; managed allocation has its own admission. */
    std::size_t fresh_session_growth(const State& current, int64_t count) const {
        if (current.adaptive)
            return current.adaptive->fresh_session_growth(count);
        if (current.memory && !current.offload) {
            if (!managed_memory(current))
                throw std::runtime_error("Qwen4 managed session storage is not ready");
            return 0;
        }
        SequenceCache keys(c_.maximum, c_.kv_heads * key_width(), cache_dtype());
        SequenceCache values(c_.maximum, c_.kv_heads * value_width(), cache_dtype());
        SequenceCache index(c_.maximum, index_record_width(), ::tyloi::kInt16);
        const auto a = keys.growth(1, count), b = values.growth(1, count), c = index.growth(1, count);
        if (a > std::numeric_limits<std::size_t>::max() - b || a + b > std::numeric_limits<std::size_t>::max() - c)
            throw std::overflow_error("Qwen4 session allocation planning overflow");
        return a + b + c;
    }
    /** Stage a snapshot into independently owned sequence or managed KV storage. */
    void stage_session(State& request, const ::tyloi::ops::Qsa::Snapshot& saved, int64_t count, tyloi::Device device) {
        if (request.adaptive) {
            if (!(device == c_.device))
                throw std::runtime_error("QSA restore target differs from layer device");
            restore_session(request, saved, count);
            return;
        }
        if (managed_memory(request)) {
            restore_session(request, saved, count);
            return;
        }
        const auto stage = [&](SequenceCache& cache, const ::tyloi::Tensor& source) {
            int64_t capacity = std::min<int64_t>(16, c_.maximum);
            while (capacity < count)
                capacity = std::min(c_.maximum, capacity > c_.maximum / 2 ? c_.maximum : capacity * 2);
            auto shape = source.dense().sizes().vec();
            shape[1] = capacity;
            cache.replace_storage(tyloi::ops::empty(shape, source.options().device(device)));
            auto view = tyloi::ops::slice(cache.storage(), 1, 0, count);
            tyloi::ops::copy_into(view, source);
            cache.advance_fixed(count);
        };
        stage(request.keys, saved.keys);
        stage(request.values, saved.values);
        stage(request.index, Tensor{qsa_indexer::encode(saved.index.dense().to(device))});
    }
    std::size_t session_bytes(const State& request, int64_t count) const {
        if (count <= 0)
            return 0;
        if (request.adaptive)
            return request.adaptive->session_bytes(count);
        return std::size_t(count) * (c_.kv_heads * (key_width() + value_width()) * (quantization_.enabled() ? 4 : 2) +
                                     index_record_width() * request.index.storage().element_size());
    }
    void capture_session(const State& request, ::tyloi::ops::Qsa::Snapshot& state, int64_t count, std::size_t& bytes,
                         bool host) const {
        if (!(supports_session(request) && count > 0 && count <= position(request)))
            throw std::runtime_error("invalid Qwen4 QSA session boundary");
        if (request.adaptive) {
            state.keys = {};
            state.values = {};
            state.index = {};
            state.ram = request.adaptive->capture_session(count);
            const auto captured = state.ram->resident_bytes();
            if (bytes > std::numeric_limits<std::size_t>::max() - captured)
                throw std::overflow_error("QSA session size overflow");
            bytes += captured;
            return;
        }
        state.ram.reset();
        const auto save = [&](const DenseTensor& tensor) {
            auto saved = capture_session_tensor(tensor, host);
            bytes += session_tensor_bytes(saved);
            return saved;
        };
        const auto token_major = [&](const DenseTensor& tensor, int64_t width) {
            auto saved = save(tensor);
            return saved.dense().permute({0, 2, 1, 3}).reshape({1, count, c_.kv_heads * width});
        };
        if (managed_memory(request) && request.memory->hot.exclusive()) {
            auto pair = request.memory->hot.gather(count, host);
            state.keys = pair.first.permute({0, 2, 1, 3}).reshape({1, count, c_.kv_heads * key_width()});
            state.values = pair.second.permute({0, 2, 1, 3}).reshape({1, count, c_.kv_heads * value_width()});
            bytes += session_tensor_bytes(state.keys) + session_tensor_bytes(state.values);
        } else if (request.graph_keys.defined()) {
            state.keys = token_major(request.graph_keys.dense().narrow(2, 0, count), key_width());
            state.values = token_major(request.graph_values.dense().narrow(2, 0, count), value_width());
        } else {
            state.keys = save(request.keys.storage().dense().narrow(1, 0, count));
            state.values = save(request.values.storage().dense().narrow(1, 0, count));
        }
        state.index = save(request.index.storage().dense().narrow(1, 0, count));
    }
    void restore_session(State& request, const ::tyloi::ops::Qsa::Snapshot& state, int64_t count) {
        if (request.adaptive) {
            validate_session(request, state, count, c_.device);
            ResidentAllocationScope resident;
            const bool borrow = std::any_of(state.ram->kv->blocks.begin(), state.ram->kv->blocks.end(),
                                            [](const auto& block) { return block.backing && block.backing->source; });
            request.adaptive->restore_session(*state.ram, borrow);
            return;
        }
        validate_session(request, state, count, state.keys.device());
        const auto* keys = state.keys.representation<DenseTensor>();
        const auto* values = state.values.representation<DenseTensor>();
        auto index = qsa_indexer::encode(state.index.dense().to(c_.device));
        reset(request);
        activate_memory(request);
        if (managed_memory(request)) {
            request.memory->ensure(count);
            auto k = keys->to(request.graph_keys.device())
                         .reshape({1, count, c_.kv_heads, key_width()})
                         .permute({0, 2, 1, 3});
            auto v = values->to(request.graph_values.device())
                         .reshape({1, count, c_.kv_heads, value_width()})
                         .permute({0, 2, 1, 3});
            auto positions = ::tyloi::cuda::arange(count, request.graph_keys.dense().options().dtype(::tyloi::kInt64));
            if (request.memory->hot.exclusive())
                request.memory->hot.append(k, v, positions);
            else {
                (request.graph_keys.defined() ? request.graph_keys.dense() : DenseTensor{})
                    .narrow(2, 0, count)
                    .copy_(k);
                (request.graph_values.defined() ? request.graph_values.dense() : DenseTensor{})
                    .narrow(2, 0, count)
                    .copy_(v);
                request.memory->hot.publish(
                    (request.graph_keys.defined() ? request.graph_keys.dense() : DenseTensor{}),
                    (request.graph_values.defined() ? request.graph_values.dense() : DenseTensor{}), positions);
            }
            request.keys.advance_fixed(count);
            request.values.advance_fixed(count);
            request.index.append(index);
            request.graph_prepared = false;
        } else {
            request.keys.append(*keys);
            request.values.append(*values);
            request.index.append(index);
        }
    }
    /** Return owning handles for the request's unmanaged resident cache. */
    std::vector<::tyloi::Tensor> resident_cache_tensors(const State& request) const {
        if (request.adaptive) {
            std::vector<::tyloi::Tensor> result;
            for (auto& value : request.adaptive->resident_tensors())
                if (value.defined())
                    result.emplace_back(std::move(value));
            return result;
        }
        if (managed_memory(request))
            return {}; // Count physical GPU/RAM tiers through KvMemoryManager.
        return {request.keys.storage(), request.values.storage(), request.index.storage(),
                request.graph_keys,     request.graph_values,     request.graph_pooled};
    }
    void leave_graph(State& request) {
        if (managed_memory(request)) {
            request.graph_prepared = false;
            return;
        }
        if (!request.graph_keys.defined())
            return;
        const auto n = position(request);
        request.keys.replace_storage((request.graph_keys.defined() ? request.graph_keys.dense() : DenseTensor{})
                                         .narrow(2, 0, n)
                                         .permute({0, 2, 1, 3})
                                         .contiguous()
                                         .reshape({1, n, c_.kv_heads * key_width()}));
        request.values.replace_storage((request.graph_values.defined() ? request.graph_values.dense() : DenseTensor{})
                                           .narrow(2, 0, n)
                                           .permute({0, 2, 1, 3})
                                           .contiguous()
                                           .reshape({1, n, c_.kv_heads * value_width()}));
        request.graph_keys = {};
        request.graph_values = {};
        request.graph_pooled = {};
        request.graph_index = {};
    }
    void reset(State& request, bool retain_graph_storage = false) {
        if (request.adaptive) {
            request.adaptive->reset(retain_graph_storage);
            return;
        }
        if (request.offload) {
            if (request.offloaded_kv)
                request.offloaded_kv->reset();
            if (request.offloaded_index)
                request.offloaded_index->reset();
            if (request.offloaded_pooled)
                request.offloaded_pooled->reset();
        }
        request.keys.reset();
        request.values.reset();
        request.index.reset();
        request.graph_prepared = false;
        if (managed_memory(request)) {
            request.memory->hot.reset();
            activate_memory(request);
            return;
        }
        request.graph_keys = {};
        request.graph_values = {};
        request.graph_pooled = {};
        request.graph_index = {};
    }
    void prepare_graph(State& request, const DenseTensor& full_positions, int64_t capacity, int64_t pending_tokens,
                       int host_mode, const cuda::QsaTqCache* prepared_positions = nullptr) {
        if (request.adaptive) {
            if (!(pending_tokens > 0 && request.adaptive->pending_supported()))
                throw std::runtime_error("adaptive QSA requires an admitted pending graph");
            request.adaptive->prepare_decode_tokens_shared(pending_tokens, true, host_mode, full_positions,
                                                           prepared_positions);
            return;
        }
        activate_memory(request);
        if (!(!request.offload || managed_memory(request)))
            throw std::runtime_error("streamed QSA graphs require a resident indexer");
        if (managed_memory(request)) {
            if (request.graph_prepared)
                return;
            const auto n = position(request), pools = n / c_.pool;
            request.memory->ensure(n);
            if (pools) {
                auto raw = request.index.storage().dense().narrow(1, 0, pools * c_.pool);
                auto starts = ::tyloi::cuda::arange(pools, full_positions.options().dtype(::tyloi::kInt64)) * c_.pool;
                request.graph_pooled.dense()
                    .narrow(1, 0, pools)
                    .copy_(pool_index_records(raw, full_positions.index_select(-1, starts)));
            }
            request.graph_prepared = true;
            return;
        }
        if (request.graph_keys.defined())
            return;
        if (!(position(request) > 0 && request.keys.storage().size(0) == 1))
            throw std::runtime_error("QSA graph requires a prefilled single sequence");
        const auto n = position(request);
        if (!(capacity >= n && capacity <= c_.maximum))
            throw std::runtime_error("invalid QSA graph capacity");
        auto graph_keys =
            ::tyloi::cuda::zeros({1, c_.kv_heads, capacity, key_width()}, request.keys.storage().options());
        auto graph_values =
            ::tyloi::cuda::zeros({1, c_.kv_heads, capacity, value_width()}, request.values.storage().options());
        graph_keys.narrow(2, 0, n).copy_(request.keys.storage()
                                             .dense()
                                             .narrow(1, 0, n)
                                             .reshape({1, n, c_.kv_heads, key_width()})
                                             .permute({0, 2, 1, 3}));
        graph_values.narrow(2, 0, n).copy_(request.values.storage()
                                               .dense()
                                               .narrow(1, 0, n)
                                               .reshape({1, n, c_.kv_heads, value_width()})
                                               .permute({0, 2, 1, 3}));
        request.index.prepare_fixed(capacity);
        request.graph_index = request.index.storage();
        auto graph_pooled = ::tyloi::cuda::zeros({1, (capacity + c_.pool - 1) / c_.pool, index_record_width()},
                                                 request.index.storage().options());
        const auto pools = n / c_.pool;
        if (pools) {
            auto raw = request.index.storage().dense().narrow(1, 0, pools * c_.pool);
            auto starts = ::tyloi::cuda::arange(pools, full_positions.options().dtype(::tyloi::kInt64)) * c_.pool;
            graph_pooled.narrow(1, 0, pools).copy_(pool_index_records(raw, full_positions.index_select(-1, starts)));
        }
        // Commit only after all allocation/copy submissions succeed. Replay
        // reads graph KV; retaining the old layout duplicates the full prefix
        // at every growth boundary. leave_graph recreates it when needed.
        request.graph_keys = std::move(graph_keys);
        request.graph_values = std::move(graph_values);
        request.graph_pooled = std::move(graph_pooled);
        request.keys.release_storage();
        request.values.release_storage();
    }
    DenseTensor forward_graph(State& request, const DenseTensor& hidden, const DenseTensor& positions,
                              const DenseTensor& cache_positions, std::vector<DenseTensor> projections,
                              bool project_output, bool history_only, bool query_tail,
                              const Projection* prepared = nullptr, const DenseTensor& pool_positions = {},
                              const QsaTqCache::SelectionReady& ready = {}, DenseTensor output_row = {}) {
        if (!(!prepared || (!history_only && !query_tail && hidden.size(0) == 1)))
            throw std::runtime_error("QSA prepared graph projection requires a complete independent row");
        const auto tail_prefix = query_tail ? hidden.size(1) - 1 : 0;
        if (query_tail && history_only)
            throw std::invalid_argument("QSA tail query cannot be history-only");
        if (tail_prefix > 0 && projections.empty())
            projections = project_inputs(hidden);
        const auto projection_rows = [&](std::int64_t begin, std::int64_t count) {
            std::vector<DenseTensor> rows;
            rows.reserve(projections.size());
            for (const auto& value : projections)
                rows.push_back(value.narrow(1, begin, count));
            return rows;
        };
        if (tail_prefix > 0 && !request.adaptive) {
            const auto pool_rows = [&](std::int64_t begin, std::int64_t count) {
                return pool_positions.defined() ? pool_positions.narrow(-1, begin, count) : DenseTensor{};
            };
            forward_graph(request, hidden.narrow(1, 0, tail_prefix), positions.narrow(-1, 0, tail_prefix).contiguous(),
                          cache_positions.narrow(0, 0, tail_prefix), projection_rows(0, tail_prefix), false, true,
                          false, nullptr, pool_rows(0, tail_prefix));
            return forward_graph(request, hidden.narrow(1, tail_prefix, 1),
                                 positions.narrow(-1, tail_prefix, 1).contiguous(),
                                 cache_positions.narrow(0, tail_prefix, 1), projection_rows(tail_prefix, 1),
                                 project_output, false, false, nullptr, pool_rows(tail_prefix, 1));
        }
        if (request.adaptive) {
            if (!(hidden.size(0) == 1 && request.adaptive->pending_graph_enabled()))
                throw std::runtime_error("adaptive QSA requires a complete pending graph window");
            const auto tokens = hidden.size(1);
            Projection p;
            if (prepared)
                p = *prepared;
            else if (history_only)
                p = project_history(hidden, positions, std::move(projections));
            else if (query_tail && tokens > 1) {
                const auto prefix = tokens - 1;
                auto history =
                    project_history(hidden.narrow(1, 0, prefix), positions.narrow(-1, 0, prefix).contiguous(),
                                    projection_rows(0, prefix));
                p = project(hidden.narrow(1, prefix, 1), positions.narrow(-1, prefix, 1).contiguous(), true, {}, {}, {},
                            projection_rows(prefix, 1));
                p.key = ::tyloi::cuda::cat({history.key, p.key}, 1);
                p.value = ::tyloi::cuda::cat({history.value, p.value}, 1);
                p.raw = ::tyloi::cuda::cat({history.raw, p.raw}, 1);
            } else
                p = project(hidden, positions, true, {}, {}, {}, std::move(projections));
            const auto rows = query_tail ? 1 : tokens;
            const auto* q8_weight = w_->output.representation<GgmlQuantizedTensor>();
            if (!w_->prepared_q8_output || !project_output || history_only || c_.width % 32 || !q8_weight ||
                !q8_weight->packed.is_cuda() || q8_weight->packed.device() != hidden.device() ||
                q8_weight->neuron_len != c_.heads * c_.width || gguf::original_input(*q8_weight) ||
                cuda::Executor::current().mmq().mode != KlMmqMode::Default ||
                (hidden.scalar_type() != ::tyloi::kFloat16 && hidden.scalar_type() != ::tyloi::kFloat32))
                q8_weight = nullptr;
            const auto* fused_q8 = tyloi::cuda::env_lookup("TYLOINFER_QSA_OUTPUT_Q8");
            if (fused_q8 && fused_q8[0] == '0')
                q8_weight = nullptr;
            auto packed = q8_weight ? ::tyloi::cuda::empty({rows, int64_t(gguf::q8_row_bytes(c_.heads * c_.width))},
                                                           hidden.options().dtype(::tyloi::kUInt8))
                                    : DenseTensor{};
            auto output = std::move(output_row);
            if (!history_only && !output.defined())
                output = ::tyloi::cuda::empty({1, rows, c_.heads * c_.width},
                                              hidden.options().dtype(hidden.scalar_type() == ::tyloi::kFloat16
                                                                         ? ::tyloi::kFloat16
                                                                         : ::tyloi::kFloat32));
            output = request.adaptive->forward_pending_graph(
                p.query, p.key, p.value, p.iq, p.raw, cache_positions, p.gate, std::move(output),
                [this](const DenseTensor& raw, const DenseTensor& starts) { return pool_index(raw, starts); },
                positions,
                [this](const DenseTensor& raw, const DenseTensor& absolute, const DenseTensor& physical,
                       const DenseTensor& first) {
                    return rotary_->pool_normalized(raw, w_->index_key_norm.dense(), absolute, c_.pool, c_.eps,
                                                    physical, first, true);
                },
                packed, ready);
            if (history_only)
                return {};
            if (q8_weight)
                return gguf::project_q8(*q8_weight, packed, rows, hidden.scalar_type(), false)
                    .reshape({1, rows, q8_weight->out});
            output = output.to(hidden.scalar_type());
            return project_output ? this->project_output(output) : output;
        }
        const auto mark = [](const char* phase) {
            if (auto* window = DecodeWindow::recording())
                window->mark_current(phase);
        };
        const bool streamed = bool(request.offload);
        if (!((request.graph_keys.defined() || (streamed && managed_memory(request))) && hidden.size(0) == 1 &&
              cache_positions.dim() == 1))
            throw std::runtime_error("QSA graph cache is not prepared");
        auto graph_keys = (request.graph_keys.defined() ? request.graph_keys.dense() : DenseTensor{});
        auto graph_values = (request.graph_values.defined() ? request.graph_values.dense() : DenseTensor{});
        auto graph_pooled = (request.graph_pooled.defined() ? request.graph_pooled.dense() : DenseTensor{});
        const auto t = hidden.size(1), pools = request.graph_pooled.size(1);
        const bool dense_capacity = (streamed ? c_.maximum : request.graph_keys.size(2)) <= c_.budget;
        const bool exclusive = managed_memory(request) && request.memory->hot.exclusive();
        auto p = prepared ? *prepared
                 : history_only
                     ? project_history(hidden, positions, std::move(projections))
                     : project(hidden, positions, !dense_capacity, cache_positions,
                               quantization_.enabled() || exclusive || streamed ? DenseTensor{} : graph_keys,
                               quantization_.enabled() || exclusive || streamed ? DenseTensor{} : graph_values,
                               std::move(projections));
        mark("qsa_input_end");
        const auto finish = [&](DenseTensor output) {
            mark("qsa_attention_end");
            output = output.reshape({1, t, c_.heads * c_.width});
            return project_output ? this->project_output(output) : output;
        };
        const auto index_rows = p.index_written ? DenseTensor{} : qsa_indexer::encode(p.raw);
        bool hot_prepared = false;
        const auto* prepare_option = tyloi::cuda::env_lookup("TYLOINFER_KV_PREPARE_FUSED");
        const bool begin_prepare = !prepare_option || prepare_option[0] != '0';
        if (exclusive) {
            const auto keys = (quantization_.enabled() ? encode_key(p.key) : p.key).permute({0, 2, 1, 3});
            const auto values = (quantization_.enabled() ? encode_value(p.value) : p.value).permute({0, 2, 1, 3});
            hot_prepared = request.memory->hot.append_decode(keys, values, cache_positions, index_rows,
                                                             request.index.storage().dense(), begin_prepare);
            if (!hot_prepared)
                request.memory->hot.append(keys.to(cache_dtype()), values.to(cache_dtype()), cache_positions);
        } else if (!p.cache_written && !streamed) {
            graph_keys.index_copy_(2, cache_positions, encode_key(p.key).permute({0, 2, 1, 3}));
            graph_values.index_copy_(2, cache_positions, encode_value(p.value).permute({0, 2, 1, 3}));
        }
        if (managed_memory(request) && !exclusive && !streamed)
            request.memory->hot.publish(graph_keys, graph_values, cache_positions);
        if (!hot_prepared && !p.index_written)
            request.index.append_fixed(index_rows, cache_positions);
        mark("qsa_cache_end");
        if (history_only && streamed) {
            auto* window = DecodeWindow::recording();
            if (!window)
                throw std::runtime_error("streamed QSA history requires a decode window");
            struct HistoryStage {
                DenseTensor raw;
            };
            const auto stage = window->workspace<HistoryStage>(&request, [&] {
                ResidentAllocationScope resident;
                auto value = std::make_shared<HistoryStage>();
                value->raw = ::tyloi::cuda::empty({t, c_.kv_heads * (key_width() + value_width())},
                                                  hidden.options().dtype(cache_dtype()));
                return value;
            });
            stage->raw.copy_(::tyloi::cuda::cat({encode_key(p.key).reshape({t, c_.kv_heads * key_width()}),
                                                 encode_value(p.value).reshape({t, c_.kv_heads * value_width()})},
                                                1));
            window->host_barrier([this, &request, stage] { request.offloaded_kv->append(stage->raw); });
        }
        if (dense_capacity) {
            if (history_only)
                return {};
            if (streamed) {
                auto ids = ::tyloi::cuda::arange(c_.maximum, cache_positions.options())
                               .reshape({1, 1, c_.maximum})
                               .expand({1, t, c_.maximum});
                ids = ::tyloi::cuda::where(ids <= cache_positions.reshape({1, t, 1}), ids,
                                           ::tyloi::cuda::full_like(ids, -1))
                          .to(::tyloi::kInt32)
                          .contiguous();
                return finish(streamed_graph_attention(request, p, ids, hidden.scalar_type()));
            }
            const auto columns = std::min(request.graph_keys.size(2), c_.budget + c_.pool - 1);
            const auto hot = prepare_hot(request, {}, cache_positions, columns, hot_prepared && begin_prepare);
            if (quantization_.enabled()) {
                auto attended = cuda_kv_attention(p.query, graph_keys, graph_values, quantization_, {}, cache_positions,
                                                  0, {}, 0, {}, {}, 0, hot);
                return finish(
                    (attended * ::tyloi::cuda::sigmoid(p.gate.to(::tyloi::kFloat32))).to(hidden.scalar_type()));
            }
            if (fused_projection_ && rotary_->fused() &&
                (hidden.scalar_type() == ::tyloi::kFloat16 || hidden.scalar_type() == ::tyloi::kFloat32)) {
                auto gated =
                    mfq_qwen4_exp::causal_gqa_attention_gate(p.query, graph_keys, graph_values, cache_positions, p.gate,
                                                             columns, hidden.scalar_type() == ::tyloi::kFloat16, hot);
                return finish(std::move(gated));
            }
            auto absolute = cache_positions.reshape({1, t, 1});
            auto indices = ::tyloi::cuda::arange(columns, cache_positions.options())
                               .reshape({1, 1, columns})
                               .expand({1, t, columns});
            indices = ::tyloi::cuda::where(indices <= absolute, indices, ::tyloi::cuda::full_like(indices, -1))
                          .to(::tyloi::kInt32)
                          .contiguous();
            auto attended = mfq_qwen4_exp::sparse_gqa_attention(p.query, graph_keys, graph_values, indices, hot);
            auto gated = attended.to(::tyloi::kFloat32) * ::tyloi::cuda::sigmoid(p.gate.to(::tyloi::kFloat32));
            return finish(gated.to(hidden.scalar_type()));
        }
        DenseTensor block, pooled;
        // The existing pooling kernels derive the block start from a token's offset.
        const auto index_positions =
            pool_positions.defined() ? pool_positions + cache_positions.remainder(c_.pool) : positions;
        const auto* pool_fusion = tyloi::cuda::env_lookup("TYLOINFER_QSA_POOL_FUSED");
        const auto* pool_write = tyloi::cuda::env_lookup("TYLOINFER_QSA_POOL_WRITE_FUSED");
        const bool pool_written =
            (!pool_fusion || pool_fusion[0] != '0') && (!pool_write || pool_write[0] != '0') &&
            request.index.storage().size(1) >= c_.maximum &&
            rotary_->pool_normalized_into(request.index.storage().dense(), w_->index_key_norm.dense(), index_positions,
                                          cache_positions, graph_pooled, c_.pool, c_.maximum, c_.eps);
        if (!pool_written) {
            block = (cache_positions / c_.pool).to(::tyloi::kInt64);
            auto rows = (block.unsqueeze(-1) * c_.pool + ::tyloi::cuda::arange(c_.pool, block.options()))
                            .clamp(0, c_.maximum - 1);
            auto raw = request.index.storage().dense().index_select(1, rows.reshape({-1}));
            pooled = pool_index_records(raw, block * c_.pool + index_positions - cache_positions);
            graph_pooled.index_copy_(1, block, pooled);
        }
        mark("qsa_pool_end");
        if (history_only)
            return {};
        auto ranked = qsa_indexer::scores(p.iq, graph_pooled, cache_positions, c_.pool);
        mark("qsa_scores_end");
        auto absolute = cache_positions.reshape({1, t, 1});
        const auto count = std::min(c_.budget / c_.pool, pools), columns = c_.budget + c_.pool - 1;
        DenseTensor selected;
        const auto fused_selection = ::tyloi::cuda::options::qsa_select_fused();
        if (!fused_selection || *fused_selection) {
            selected = mfq_qwen4_exp::live_topk_selected_tokens(ranked, cache_positions, c_.pool, count, c_.budget);
            mark("qsa_topk_end");
        } else {
            auto indices = mfq_qwen4_exp::live_topk_blocks(ranked, cache_positions, c_.pool, count);
            mark("qsa_topk_end");
            // Live top-k pads inactive slots with an out-of-range block ID.
            // Check positions directly rather than gathering a visibility table
            // with those sentinels when the unfused selector is requested.
            auto valid = ((indices >= 0) & (indices * c_.pool + c_.pool - 1 <= absolute))
                             .unsqueeze(-1)
                             .expand({1, t, count, c_.pool});
            auto expanded = indices.unsqueeze(-1) * c_.pool + ::tyloi::cuda::arange(c_.pool, indices.options());
            expanded = ::tyloi::cuda::where(valid, expanded, ::tyloi::cuda::full_like(expanded, -1));
            selected = ::tyloi::cuda::full({1, t, columns}, -1, cache_positions.options());
            selected.narrow(-1, 0, count * c_.pool).copy_(expanded.reshape({1, t, count * c_.pool}));
            if (c_.pool > 1) {
                auto tail_count = (absolute + 1).remainder(c_.pool);
                auto offsets =
                    ::tyloi::cuda::arange(c_.pool - 1, cache_positions.options()).reshape({1, 1, c_.pool - 1});
                auto tail = absolute + 1 - tail_count + offsets;
                selected.narrow(-1, c_.budget, c_.pool - 1)
                    .copy_(::tyloi::cuda::where(offsets < tail_count, tail, ::tyloi::cuda::full_like(tail, -1)));
            }
            // Dense-budget queries select their complete causal prefix. The same
            // native selected-attention kernel serves both paths inside one graph.
            auto dense = ::tyloi::cuda::arange(columns, cache_positions.options())
                             .reshape({1, 1, columns})
                             .expand({1, t, columns});
            dense = ::tyloi::cuda::where(dense <= absolute, dense, ::tyloi::cuda::full_like(dense, -1));
            selected =
                ::tyloi::cuda::where(absolute + 1 <= c_.budget, dense, selected).to(::tyloi::kInt32).contiguous();
        }
        mark("qsa_select_end");
        if (streamed)
            return finish(streamed_graph_attention(request, p, selected, hidden.scalar_type()));
        DenseTensor gated;
        const auto hot = prepare_hot(request, selected, cache_positions, 0, hot_prepared && begin_prepare);
        mark("qsa_hot_end");
        if (quantization_.enabled()) {
            auto attended = cuda_kv_attention(p.query, graph_keys, graph_values, quantization_, selected,
                                              cache_positions, 0, {}, 0, {}, {}, 0, hot);
            gated = (attended * ::tyloi::cuda::sigmoid(p.gate.to(::tyloi::kFloat32))).to(hidden.scalar_type());
        } else if (fused_projection_ && rotary_->fused() &&
                   (hidden.scalar_type() == ::tyloi::kFloat16 || hidden.scalar_type() == ::tyloi::kFloat32)) {
            const auto sparse_gate = ::tyloi::cuda::options::qsa_sparse_gate_fused();
            if (!sparse_gate || *sparse_gate)
                gated = mfq_qwen4_exp::sparse_gqa_attention_gate(p.query, graph_keys, graph_values, selected, p.gate,
                                                                 hidden.scalar_type() == ::tyloi::kFloat16, hot);
            else
                gated = mfq_qwen4_exp::attention_gate(
                    mfq_qwen4_exp::sparse_gqa_attention(p.query, graph_keys, graph_values, selected, hot), p.gate,
                    hidden.scalar_type() == ::tyloi::kFloat16);
        } else {
            auto attended = mfq_qwen4_exp::sparse_gqa_attention(p.query, graph_keys, graph_values, selected, hot);
            gated = (attended.to(::tyloi::kFloat32) * ::tyloi::cuda::sigmoid(p.gate.to(::tyloi::kFloat32)))
                        .to(hidden.scalar_type());
        }
        return finish(std::move(gated));
    }
    struct GraphRow {
        State* state;
        DenseTensor positions, cache_positions;
    };
    bool append_graph_rows(const Projection& p, std::span<const GraphRow> rows, const BatchTokenLayout& layout) const {
        using Packet = tyloinfer::qsa::ResidentAppend;
        const auto* option = env_lookup("TYLOINFER_KV_APPEND_FUSED");
        if (rows.size() < 2 || rows.size() > Packet::capacity || quantization_.enabled() ||
            (option && option[0] == '0'))
            return false;
        const auto valid = [](const DenseTensor& x) {
            return x.defined() && x.stride(-1) == 1 &&
                   (x.scalar_type() == ::tyloi::kFloat16 || x.scalar_type() == ::tyloi::kFloat32);
        };
        if (!valid(p.key) || !valid(p.value) || !valid(p.raw) || p.raw.dim() != 3 || p.key.dim() != 4 ||
            p.value.sizes() != p.key.sizes())
            return false;
        Packet packet{};
        packet.heads = int(p.key.size(2));
        packet.width = int(p.key.size(3));
        packet.index_width = int(p.raw.size(2));
        packet.kt = p.key.stride(1);
        packet.kh = p.key.stride(2);
        packet.vt = p.value.stride(1);
        packet.vh = p.value.stride(2);
        packet.index_pitch = p.raw.stride(1);
        packet.half_keys = p.key.scalar_type() == ::tyloi::kFloat16;
        packet.half_values = p.value.scalar_type() == ::tyloi::kFloat16;
        packet.half_index = p.raw.scalar_type() == ::tyloi::kFloat16;
        int tokens = 0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& state = *rows[i].state;
            const auto& positions = rows[i].cache_positions;
            if (state.adaptive || state.offload || (managed_memory(state) && state.memory->hot.exclusive()) ||
                !state.graph_keys || !state.graph_values || !state.index.storage() || !positions.is_contiguous() ||
                layout.width(i) > 65535)
                return false;
            auto keys = state.graph_keys.dense(), values = state.graph_values.dense(),
                 index = state.index.storage().dense();
            const auto compatible = [&](const DenseTensor& cache) {
                return cache.device() == p.key.device() && cache.scalar_type() == ::tyloi::kFloat16 &&
                       cache.dim() == 4 && cache.size(0) == 1 && cache.size(1) == packet.heads &&
                       cache.size(3) == packet.width && cache.stride(3) == 1 && cache.stride(2) == packet.width;
            };
            if (!compatible(keys) || !compatible(values) || keys.size(2) != values.size(2) || keys.size(2) > INT_MAX ||
                index.device() != p.key.device() || index.scalar_type() != ::tyloi::kInt16 || index.dim() != 3 ||
                index.size(0) != 1 || index.size(2) != packet.index_width + 2 || !index.is_contiguous() ||
                index.size(1) > INT_MAX)
                return false;
            packet.lanes[i] = {layout.row(p.key, i).data_ptr(),
                               layout.row(p.value, i).data_ptr(),
                               layout.row(p.raw, i).data_ptr(),
                               positions.data_ptr<int64_t>(),
                               static_cast<uint16_t*>(keys.data_ptr()),
                               static_cast<uint16_t*>(values.data_ptr()),
                               index.data_ptr<int16_t>(),
                               keys.stride(1),
                               values.stride(1),
                               int(layout.width(i)),
                               int(keys.size(2)),
                               int(index.size(1))};
            tokens = std::max(tokens, int(layout.width(i)));
        }
        TYLOINFER_CUDA_CHECK(
            cudaError_t(tyloinfer::qsa::append_resident(packet, int(rows.size()), tokens, mfq_current_cuda_stream())));
        if (const auto* trace = env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
            static thread_local int previous = 0;
            if (previous != int(rows.size())) {
                previous = int(rows.size());
                std::fprintf(stderr, "native_qsa_resident_append actual_match=1 lanes=%d tokens=%d\n", previous,
                             tokens);
            }
        }
        return true;
    }
    DenseTensor forward_independent_graph(const DenseTensor& hidden, std::span<const GraphRow> rows) {
        if (hidden.dim() != 3 || rows.empty())
            throw std::runtime_error("QSA independent graph batch mismatch");
        std::vector<DenseTensor> positions;
        std::vector<std::int64_t> widths;
        positions.reserve(rows.size());
        widths.reserve(rows.size());
        for (const auto& row : rows) {
            if (!(row.state && row.positions.defined() && row.positions.dim() == 1 && row.positions.size(0) > 0 &&
                  row.positions.device() == hidden.device() &&
                  (row.positions.scalar_type() == ::tyloi::kInt32 || row.positions.scalar_type() == ::tyloi::kInt64) &&
                  row.cache_positions.defined() && row.cache_positions.dim() == 1 &&
                  row.cache_positions.size(0) == row.positions.size(0) &&
                  row.cache_positions.device() == hidden.device() &&
                  row.cache_positions.scalar_type() == ::tyloi::kInt64))
                throw std::runtime_error("QSA independent graph row geometry mismatch");
            if (!positions.empty()) {
                if (!(row.positions.scalar_type() == positions.front().scalar_type()))
                    throw std::runtime_error("QSA independent graph position types differ");
            }
            positions.push_back(row.positions);
            widths.push_back(row.positions.size(0));
        }
        const ::tyloi::cuda::BatchTokenLayout layout(std::move(widths));
        if (hidden.size(0) != layout.batch() || hidden.size(1) != layout.width())
            throw std::runtime_error("QSA independent graph input geometry mismatch");
        auto axes = ::tyloi::cuda::cat(positions, 0).reshape({1, layout.batch(), layout.width()});
        auto all = project(hidden, axes);
        const bool appended = append_graph_rows(all, rows, layout);
        if (auto* window = DecodeWindow::recording())
            window->mark_current("qsa_projection_end");
        const auto slice = [&](const DenseTensor& value, std::size_t index, std::int64_t axis = 1) {
            return value.defined() ? layout.row(value, index, axis) : DenseTensor{};
        };
        std::vector<DenseTensor> outputs(rows.size());
        // Pending attention accepts a destination. Let each lane write
        // its final slice, including ragged verification windows.
        DenseTensor joined;
        if (rows.size() > 1 &&
            (hidden.scalar_type() == ::tyloi::kFloat32 || hidden.scalar_type() == ::tyloi::kFloat16) &&
            std::ranges::all_of(rows, [](const GraphRow& row) { return bool(row.state->adaptive); }))
            joined = ::tyloi::cuda::empty({layout.batch(), layout.width(), c_.heads * c_.width}, hidden.options());
        const auto attend = [&](std::size_t i, const QsaTqCache::SelectionReady& ready = {}) {
            Projection projected{slice(all.gate, i), slice(all.query, i, 2), slice(all.key, i), slice(all.value, i),
                                 slice(all.iq, i),   slice(all.raw, i),      appended,          appended};
            return forward_graph(*rows[i].state, layout.row(hidden, i), rows[i].positions, rows[i].cache_positions, {},
                                 false, false, false, &projected, {}, ready, slice(joined, i));
        };
        std::optional<SideBranch::Scope> fork;
        auto& executor = ::tyloi::cuda::Executor::current();
        auto* window = DecodeWindow::recording();
        const bool parallel =
            window && rows.size() > 1 && window->allows_managed_branches(executor.options().projection.parallel);
        const bool independent = parallel && std::ranges::all_of(rows, [&](const GraphRow& row) {
                                     const auto& state = *row.state;
                                     return state.adaptive
                                                ? state.adaptive->graph_branch_safe(window->allows_mapped_qsa_indexer())
                                                : !state.offload && !(state.memory && state.memory->offload);
                                 });
        const bool pipeline = parallel && !independent && std::ranges::all_of(rows, [](const GraphRow& row) {
                                  return row.state->adaptive && row.state->adaptive->graph_selection_pipeline_safe();
                              });
        if (pipeline || independent) {
            auto& branch = executor.branches().side(hidden.get_device());
            const auto parent = current_stream(hidden.get_device());
            if (parent.stream() != branch.stream().stream()) {
                auto pool = branch.pool();
                window->prepare_branch_stream(branch.stream(), pool);
                branch.retain_pool(pool);
                fork.emplace(branch, parent);
                fork->submit([&](const StreamHandle& stream) -> DenseTensor {
                    const auto address = reinterpret_cast<std::uintptr_t>(stream.stream());
                    for (const auto* tensor : std::array<const DenseTensor*, 8>{
                             &hidden, &all.gate, &all.query, &all.key, &all.value, &all.iq, &all.raw, &joined})
                        if (tensor->defined())
                            tensor->record_stream(address, stream.lifetime());
                    // Overlap selection only when the two streams cannot
                    // use disjoint KV staging windows.
                    std::vector<DenseTensor> retained;
                    if (pipeline)
                        retained.reserve(5 * rows.size());
                    for (std::size_t i = pipeline ? 0 : 1; i < rows.size(); i += pipeline ? 1 : 2) {
                        rows[i].positions.record_stream(address, stream.lifetime());
                        rows[i].cache_positions.record_stream(address, stream.lifetime());
                        if (!pipeline) {
                            outputs[i] = attend(i);
                            continue;
                        }
                        std::optional<StreamGuard> consumer;
                        outputs[i] = attend(i, [&](std::initializer_list<const DenseTensor*> tensors) {
                            fork->publish();
                            consumer.emplace(parent);
                            for (const auto* tensor : tensors) {
                                tensor->record_stream(reinterpret_cast<std::uintptr_t>(parent.stream()),
                                                      parent.lifetime());
                                retained.push_back(*tensor);
                            }
                        });
                    }
                    return {};
                });
            }
        }
        if (!fork || !pipeline)
            for (std::size_t i = 0; i < rows.size(); i += fork ? 2 : 1)
                outputs[i] = attend(i);
        if (fork)
            for (std::size_t i = pipeline ? 0 : 1; i < outputs.size(); i += pipeline ? 1 : 2)
                fork->join(outputs[i]);
        if (fork && env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
            static thread_local bool reported = false;
            cudaStreamCaptureStatus status{};
            if (!reported &&
                cudaStreamIsCapturing(current_stream(hidden.get_device()).stream(), &status) == cudaSuccess &&
                status == cudaStreamCaptureStatusActive) {
                std::fprintf(stderr, "native_qsa_request_branches captured=1 requests=%zu selection_pipeline=%d\n",
                             rows.size(), int(pipeline));
                reported = true;
            }
        }
        if (joined.defined())
            return joined;
        return outputs.size() == 1 ? outputs.front() : ::tyloi::cuda::cat(outputs, layout.axis());
    }
    bool advance_graph(State& request, int64_t tokens, int64_t attention_rows) {
        if (request.adaptive)
            return request.adaptive->advance_graph(tokens, attention_rows);
        if (!request.offload) {
            request.keys.advance_fixed(tokens);
            request.values.advance_fixed(tokens);
        }
        request.index.advance_fixed(tokens);
        return false;
    }
    void truncate(State& request, int64_t keep) {
        if (request.adaptive) {
            MfqCudaGuard guard(c_.device);
            request.adaptive->truncate(keep);
            return;
        }
        if (request.offload) {
            if (!(keep >= 0 && keep <= position(request)))
                throw std::runtime_error("invalid offloaded QSA truncation");
            request.offloaded_kv->truncate(keep);
            if (managed_memory(request))
                request.index.truncate(keep);
            else {
                request.offloaded_index->truncate(keep);
                request.offloaded_pooled->truncate(keep / c_.pool);
            }
            return;
        }
        if (!(keep >= 0 && keep <= request.keys.position() && keep <= request.values.position() &&
              keep <= request.index.position()))
            throw std::runtime_error("invalid Qwen4 QSA cache truncation");
        request.keys.truncate(keep);
        request.values.truncate(keep);
        request.index.truncate(keep);
    }
    DenseTensor forward(State& request, const DenseTensor& hidden, const DenseTensor& current_positions,
                        const DenseTensor& full_positions, bool use_cache,
                        std::vector<DenseTensor>* selection_trace = nullptr, std::vector<DenseTensor> projections = {},
                        bool project_output = true, bool history_only = false) {
        if (!(hidden.is_cuda() && hidden.dim() == 3 && hidden.size(0) > 0 && hidden.size(1) > 0))
            throw std::runtime_error("Qwen4 QSA requires nonempty [B,T,H] input");
        if (!(!history_only || use_cache))
            throw std::runtime_error("QSA history priming requires a cache");
        if (request.adaptive && use_cache) {
            if (!(!selection_trace))
                throw std::runtime_error("adaptive QSA does not expose a selection trace");
            return forward_adaptive(*request.adaptive, hidden, current_positions, full_positions, projections,
                                    project_output, history_only);
        }
        activate_memory(request);
        auto graph_keys = (request.graph_keys.defined() ? request.graph_keys.dense() : DenseTensor{});
        auto graph_values = (request.graph_values.defined() ? request.graph_values.dense() : DenseTensor{});
        if (use_cache && hidden.size(1) > 8 && !selection_trace && !history_only) {
            // Index scores grow with both query rows and the accumulated
            // context. Bound that workspace independently of the FFN tile.
            // Keep per-head products, reduction and top-k scratch below the
            // same budget even at the final chunk of a long prompt.
            const auto offset = position(request), length = offset + hidden.size(1);
            const auto pools = std::max<int64_t>(1, length / c_.pool);
            const auto row_bytes = std::size_t(hidden.size(0)) * pools * (c_.index_heads + 4) * sizeof(float);
            const auto rows = std::max<int64_t>(32, int64_t((128ULL << 20) / row_bytes) / 32 * 32);
            if (hidden.size(1) > rows) {
                std::vector<DenseTensor> outputs;
                for (int64_t begin = 0; begin < hidden.size(1); begin += rows) {
                    const auto count = std::min(rows, hidden.size(1) - begin);
                    std::vector<DenseTensor> projected;
                    for (const auto& value : projections)
                        projected.push_back(value.narrow(1, begin, count));
                    outputs.push_back(forward(request, hidden.narrow(1, begin, count),
                                              current_positions.narrow(-1, begin, count),
                                              full_positions.narrow(-1, 0, offset + begin + count), true, nullptr,
                                              std::move(projected), project_output));
                }
                return ::tyloi::cuda::cat(outputs, 1);
            }
        }
        if (request.offload && use_cache) {
            if (managed_memory(request))
                request.memory->ensure(position(request) + hidden.size(1));
            return forward_offloaded(request, hidden, current_positions, full_positions, selection_trace,
                                     std::move(projections), project_output, history_only);
        }
        const auto b = hidden.size(0), t = hidden.size(1), offset = use_cache ? position(request) : 0;
        const auto prefill_option = ::tyloi::cuda::options::qsa_prefill_fused();
        // Scalar decode and verification use the same grouped projections and
        // normalization/RoPE preparation as captured execution. Keeping short
        // eager calls on separate norms introduces extra FP16 rounding steps.
        const bool prepared_inputs = !projections.empty() || (!prefill_option || *prefill_option != 0);
        if (!(t <= c_.maximum - offset && full_positions.size(-1) == offset + t &&
              (!use_cache || (offset == request.values.position() && offset == request.index.position()))))
            throw std::runtime_error("Qwen4 QSA cache/position geometry mismatch");
        auto project_inputs = [&] {
            if (prepared_inputs)
                return project(hidden, current_positions, !history_only && offset + t > c_.budget, {}, {}, {},
                               std::move(projections));
            auto pair = this->project_query(hidden).reshape({b, t, c_.heads, 2 * c_.width});
            auto gate = pair.narrow(-1, c_.width, c_.width);
            auto query = ::tyloi::cuda::attention_ops::rms_norm(
                             pair.narrow(-1, 0, c_.width), w_->query_norm.dense().to(::tyloi::kFloat32) + 1, c_.eps)
                             .permute({0, 2, 1, 3});
            auto key = ::tyloi::cuda::attention_ops::rms_norm(::tyloi::ops::project(hidden, w_->input_projection[1])
                                                                  .dense()
                                                                  .reshape({b, t, c_.kv_heads, c_.width}),
                                                              w_->key_norm.dense().to(::tyloi::kFloat32) + 1, c_.eps)
                           .permute({0, 2, 1, 3});
            auto value =
                ::tyloi::ops::project(hidden, w_->input_projection[2]).dense().reshape({b, t, c_.kv_heads, c_.width});
            query = rotary_->forward(query, current_positions);
            key = rotary_->forward(key, current_positions).permute({0, 2, 1, 3});
            auto iqk = w_->project_indexer(hidden).dense();
            auto iq =
                ::tyloi::cuda::attention_ops::rms_norm(
                    iqk.narrow(-1, 0, c_.index_heads * c_.index_width).reshape({b, t, c_.index_heads, c_.index_width}),
                    w_->index_query_norm.dense().to(::tyloi::kFloat32) + 1, c_.eps)
                    .permute({0, 2, 1, 3});
            iq = rotary_->forward(iq, current_positions).permute({0, 2, 1, 3});
            auto raw = w_->index_key(iqk, c_.index_heads * c_.index_width, c_.index_width, c_.eps).dense();
            return Projection{gate, query, key, value, iq, raw};
        };
        auto append_inputs = [&](Projection& p) {
            if (managed_memory(request)) {
                if (!(b == 1))
                    throw std::runtime_error("preallocated QSA expects one sequence per cache");
                request.memory->ensure(offset + t);
                if (request.memory->hot.exclusive())
                    request.memory->hot.append(
                        encode_key(p.key).permute({0, 2, 1, 3}), encode_value(p.value).permute({0, 2, 1, 3}),
                        ::tyloi::cuda::arange(offset, offset + t, hidden.options().dtype(::tyloi::kInt64)));
                else {
                    graph_keys.narrow(2, offset, t).copy_(encode_key(p.key).permute({0, 2, 1, 3}));
                    graph_values.narrow(2, offset, t).copy_(encode_value(p.value).permute({0, 2, 1, 3}));
                }
                if (request.memory->hot.defined()) {
                    if (!request.memory->hot.exclusive())
                        request.memory->hot.publish(
                            graph_keys, graph_values,
                            ::tyloi::cuda::arange(offset, offset + t, hidden.options().dtype(::tyloi::kInt64)));
                    p.key = graph_keys.permute({0, 2, 1, 3});
                    p.value = graph_values.permute({0, 2, 1, 3});
                } else {
                    p.key = graph_keys.narrow(2, 0, offset + t).permute({0, 2, 1, 3});
                    p.value = graph_values.narrow(2, 0, offset + t).permute({0, 2, 1, 3});
                }
                request.keys.advance_fixed(t);
                request.values.advance_fixed(t);
                request.graph_prepared = false;
            } else {
                p.key = request.keys.append(encode_key(p.key).reshape({b, t, -1}))
                            .reshape({b, offset + t, c_.kv_heads, key_width()});
                p.value = request.values.append(encode_value(p.value).reshape({b, t, -1}))
                              .reshape({b, offset + t, c_.kv_heads, value_width()});
            }
            p.raw = request.index.append(qsa_indexer::encode(p.raw));
        };
        if (history_only) {
            auto p = project_history(hidden, current_positions);
            try {
                append_inputs(p);
            } catch (...) {
                truncate(request, offset);
                throw;
            }
            return {};
        }
        const bool short_gate =
            prepared_inputs && fused_projection_ && rotary_->fused() && t <= 8 && !quantization_.enabled() &&
            (hidden.scalar_type() == ::tyloi::kFloat16 || hidden.scalar_type() == ::tyloi::kFloat32);
        const auto attend_projected = [&](const Projection& p, const DenseTensor& selected) {
            auto key = p.key.permute({0, 2, 1, 3}), value = p.value.permute({0, 2, 1, 3});
            if (!short_gate)
                return attend(request, p.query, key, value, selected, offset);
            const auto positions = ::tyloi::cuda::arange(offset, offset + t, hidden.options().dtype(::tyloi::kInt64));
            const auto hot = prepare_hot(request, selected, positions, offset + t);
            // Match the decode graph's fused gate and FP32 attention
            // accumulation for short eager/correction calls as well.
            if (selected.defined())
                return mfq_qwen4_exp::sparse_gqa_attention_gate(p.query, key, value, selected, p.gate,
                                                                hidden.scalar_type() == ::tyloi::kFloat16, hot);
            return mfq_qwen4_exp::causal_gqa_attention_gate(p.query, key, value, positions, p.gate, offset + t,
                                                            hidden.scalar_type() == ::tyloi::kFloat16, hot);
        };
        const auto dense = [&](const Projection& p) { return attend_projected(p, {}); };
        const auto pool = [&](const Projection& p) {
            const auto& raw = p.raw;
            const auto pools = (offset + t) / c_.pool;
            auto starts = ::tyloi::cuda::arange(pools, raw.options().dtype(::tyloi::kInt64)) * c_.pool;
            return pool_index_records(raw.narrow(1, 0, pools * c_.pool), full_positions.index_select(-1, starts));
        };
        const auto score = [](const Projection& p, const DenseTensor& pooled) {
            return qsa_indexer::scores(p.iq, pooled);
        };
        const auto select = [&](const DenseTensor& scores, const Projection& p, const DenseTensor& pooled) {
            auto ids = tyloi::cuda::ops::select_pooled_blocks(scores, offset, offset + t, c_.pool, c_.budget, true);
            if (selection_trace)
                *selection_trace = {scores, ids, p.iq, qsa_indexer::decode(pooled)};
            return ids;
        };
        const auto sparse = [&](const Projection& p, DenseTensor ids) { return attend_projected(p, ids); };
        const auto output = [&](DenseTensor attended, const Projection& p) {
            auto gated = short_gate ? std::move(attended)
                                    : mfq_selected_attention::gated(attended, p.gate,
                                                                    hidden.scalar_type() == ::tyloi::kFloat16, true);
            auto result = gated.reshape({b, t, c_.heads * c_.width}).to(hidden.scalar_type());
            return project_output ? this->project_output(result) : result;
        };
        auto qkv = project_inputs();
        try {
            if (use_cache)
                append_inputs(qkv);
            auto attended = [&] {
                if (offset + t <= c_.budget)
                    return dense(qkv);
                auto pooled = pool(qkv);
                if (t >= 32 && !selection_trace && !(managed_memory(request) && request.memory->hot.defined()) &&
                    ::tyloi::cuda::options::qsa_select_fused().value_or(true)) {
                    auto result = resident_prefill(qkv, pooled, offset);
                    if (result.defined())
                        return result;
                }
                auto scores = score(qkv, pooled);
                auto selected = select(scores, qkv, pooled);
                return sparse(qkv, std::move(selected));
            }();
            return output(std::move(attended), qkv);
        } catch (...) {
            if (use_cache)
                truncate(request, offset);
            throw;
        }
    }

  private:
    DenseTensor resident_prefill(const Projection& p, const DenseTensor& pooled, int64_t offset) const {
        namespace fa = tyloinfer::qsa;
        const auto& query = p.query;
        auto keys = p.key.permute({0, 2, 1, 3}), values = p.value.permute({0, 2, 1, 3});
        const auto rows = keys.size(2), t = query.size(2), heads = query.size(1), kv_heads = keys.size(1);
        constexpr auto imax = std::numeric_limits<int>::max();
        if (c_.pool != 4 || c_.width != 256 || query.size(0) != 1 || t < 32 || query.stride(3) != 1 ||
            rows != offset + t || rows % 4 || rows > imax / 512 || t > imax / heads || t > imax / rows ||
            (query.scalar_type() != ::tyloi::kFloat16 && query.scalar_type() != ::tyloi::kFloat32) ||
            keys.scalar_type() != ::tyloi::kFloat16 || values.scalar_type() != ::tyloi::kFloat16 || c_.budget <= 0 ||
            c_.budget % 4 || c_.budget > imax - 8)
            return {};
        const auto* setting = env_lookup("TYLOINFER_QSA_PREFILL_FA");
        if (setting && setting[0] == '0')
            return {};
        const auto stream = mfq_current_cuda_stream();
        const auto context = default_context(mfq_current_cuda_device());
        const auto pools = rows / 4, top = c_.budget / 4;
        const auto workspace = mfq_qwen4_exp::live_topk_selected_blocks_workspace(t, pools, top);
        if (!workspace.known)
            return {};
        const auto count = int(top + 1);
        const auto bytes = fa::tq_prefill_attention_scratch(int(t), int(heads), int(rows));
        const auto block_bytes = std::size_t(t) * count * sizeof(fa::SelectedBlock);
        std::vector<std::size_t> allocations{block_bytes, std::size_t(t) * sizeof(int64_t),
                                             std::size_t(t * pools) * sizeof(float),
                                             std::size_t(query.numel()) * sizeof(float), bytes};
        for (auto extra : workspace.allocations)
            if (extra)
                allocations.push_back(extra);
        if (!keys.is_contiguous())
            allocations.push_back(keys.nbytes());
        if (!values.is_contiguous())
            allocations.push_back(values.nbytes());
        if (!context->workspace_allocations_fit(allocations, context->available_memory(), stream))
            return {};

        const auto fp32 = query.options().dtype(::tyloi::kFloat32);
        auto positions = ::tyloi::cuda::arange(offset, offset + t, query.options().dtype(::tyloi::kInt64));
        // Mask future pools during scoring and pass selected microblocks
        // directly to attention, including each query's partial causal tail.
        auto ranked = qsa_indexer::scores(p.iq, pooled, positions, c_.pool);
        auto blocks = mfq_qwen4_exp::live_topk_selected_blocks(ranked, positions, c_.pool, top, c_.budget);
        auto rotated = ::tyloi::cuda::empty({query.numel()}, fp32);
        auto scratch = ::tyloi::cuda::empty({int64_t(bytes / sizeof(float))}, fp32);
        auto k = keys.contiguous(), v = values.contiguous();
        fa::TqPrefillAttention a;
        a.keys = static_cast<const uint16_t*>(k.data_ptr());
        a.values = static_cast<const uint16_t*>(v.data_ptr());
        a.query = query.data_ptr();
        a.query_half = query.scalar_type() == ::tyloi::kFloat16;
        a.query_token_stride = query.stride(2);
        a.query_head_stride = query.stride(1);
        a.selected = blocks.data_ptr<fa::SelectedBlock>();
        a.positions = positions.data_ptr<int64_t>();
        a.rotated = rotated.data_ptr<float>();
        a.output = a.temporary = scratch.data_ptr<float>();
        a.temporary_bytes = scratch.nbytes();
        a.stream = stream;
        a.resident_kv = true;
        a.queries = int(t);
        a.heads = int(heads);
        a.kv_heads = int(kv_heads);
        a.width = int(c_.width);
        a.kv_rows = int(rows);
        a.count = count;
        const auto status = fa::tq_sparse_attention_prefill(a);
        if (status == int(cudaErrorNotSupported))
            return {};
        TYLOINFER_CUDA_CHECK(cudaError_t(status));
        return scratch.narrow(0, 0, query.numel()).reshape({1, t, heads, c_.width});
    }
    HotKvView prepare_hot(State& request, const DenseTensor& selected, const DenseTensor& positions = {},
                          int64_t columns = 0, bool epoch_ready = false) const {
        if (!managed_memory(request) || !request.memory->hot.defined())
            return {};
        auto graph_keys = (request.graph_keys.defined() ? request.graph_keys.dense() : DenseTensor{});
        auto graph_values = (request.graph_values.defined() ? request.graph_values.dense() : DenseTensor{});
        request.memory->hot.prepare(graph_keys, graph_values, selected, positions, columns, true, epoch_ready);
        return request.memory->hot.view();
    }
    DenseTensor attend(State& request, const DenseTensor& query, DenseTensor keys, DenseTensor values,
                       const DenseTensor& selected, int64_t offset) const {
        if (managed_memory(request) && request.memory->hot.defined()) {
            const auto positions =
                ::tyloi::cuda::arange(offset, offset + query.size(2), query.options().dtype(::tyloi::kInt64));
            const auto hot = offset + query.size(2) <= request.memory->hot.keys.size(2)
                                 ? request.memory->hot.view()
                                 : prepare_hot(request, selected, positions, offset + query.size(2));
            if (quantization_.enabled())
                return cuda_kv_attention(query, keys, values, quantization_, selected, positions, offset, {}, 0, {}, {},
                                         0, hot);
            if (selected.defined())
                return mfq_qwen4_exp::sparse_gqa_attention(query, keys, values, selected, hot);
            return mfq_qwen4_exp::dense_gqa_attention(query, keys, values, offset, hot);
        }
        if (keys.scalar_type() == ::tyloi::kInt32) {
            // Large query tiles amortize one decode per KV row and use the
            // existing matrix attention kernels. Persistent caches stay packed;
            // floating workspace is bounded and lives only for this layer.
            const auto floating_bytes = std::size_t(keys.size(0)) * keys.size(1) * keys.size(2) * c_.width * 4;
            if (query.size(2) <= 8 || floating_bytes > (128ULL << 20))
                return cuda_kv_attention(query, keys, values, quantization_, selected, {}, offset);
            keys = cuda_kv_decode(keys, int(c_.width), quantization_.key_bits(), false);
            values = cuda_kv_decode(values, int(c_.width), quantization_.value_bits(), true);
        }
        if (selected.defined())
            return mfq_qwen4_exp::sparse_gqa_attention(query, keys, values, selected);
        return mfq_qwen4_exp::dense_gqa_attention(query, keys, values, offset);
    }
    int64_t index_record_width() const { return tyloi::state::qsa_index_record_width(c_.index_width); }
    int64_t key_width() const {
        return quantization_.enabled() ? cuda_kv_packed_width(int(c_.width), quantization_.key_bits()) : c_.width;
    }
    int64_t value_width() const {
        return quantization_.enabled() ? cuda_kv_packed_width(int(c_.width), quantization_.value_bits()) : c_.width;
    }
    ::tyloi::ScalarType cache_dtype() const { return quantization_.enabled() ? ::tyloi::kInt32 : ::tyloi::kFloat16; }
    DenseTensor encode_key(const DenseTensor& x) const {
        return quantization_.enabled() ? cuda_kv_encode(x, quantization_.key_bits(), false) : x.to(::tyloi::kFloat16);
    }
    DenseTensor encode_value(const DenseTensor& x) const {
        return quantization_.enabled() ? cuda_kv_encode(x, quantization_.value_bits(), true) : x.to(::tyloi::kFloat16);
    }
    struct Projection {
        DenseTensor gate, query, key, value, iq, raw;
        bool cache_written = false, index_written = false;
    };
    DenseTensor pool_index(const DenseTensor& raw, const DenseTensor& starts) {
        if (auto fused = rotary_->pool_normalized(raw, w_->index_key_norm.dense(), starts, c_.pool, c_.eps);
            fused.defined())
            return fused;
        auto pooled = raw.reshape({1, raw.size(1) / c_.pool, c_.pool, c_.index_width}).mean(2);
        pooled = project_norm(pooled, w_->index_key_norm.dense());
        return rotary_->forward(pooled.unsqueeze(1), starts).squeeze(1);
    }
    DenseTensor pool_index_records(const DenseTensor& raw, const DenseTensor& starts) {
        const auto input = qsa_indexer::encode(raw);
        if (auto pooled = rotary_->pool_normalized(input, w_->index_key_norm.dense(), starts, c_.pool, c_.eps);
            pooled.defined())
            return pooled;
        auto decoded = qsa_indexer::decode(input);
        auto pooled = decoded.reshape({decoded.size(0), decoded.size(1) / c_.pool, c_.pool, c_.index_width}).mean(2);
        pooled = project_norm(pooled, w_->index_key_norm.dense());
        return qsa_indexer::encode(rotary_->forward(pooled.unsqueeze(1), starts).squeeze(1));
    }
    QsaTqCache::PrefillInputs prefill_inputs(const DenseTensor& hidden, const DenseTensor& positions,
                                             const DenseTensor& full_positions,
                                             const std::vector<DenseTensor>& projections, bool history_only,
                                             ::tyloi::ScalarType output_type) const {
        QsaTqCache::PrefillInputs result;
        result.history_only = history_only;
        result.pool_position_axes = std::size_t(full_positions.numel() / full_positions.size(-1));
        const auto dtype_bytes = [](::tyloi::ScalarType type) {
            return type == ::tyloi::kFloat16 ? sizeof(std::uint16_t) : sizeof(float);
        };
        const bool provided = !history_only && projections.size() == 4;
        const auto query_scalar = dtype_bytes(provided ? projections[0].scalar_type() : hidden.scalar_type());
        const auto key_scalar = dtype_bytes(provided ? projections[1].scalar_type() : hidden.scalar_type());
        const auto value_scalar = dtype_bytes(provided ? projections[2].scalar_type() : hidden.scalar_type());
        const auto q = std::size_t(c_.heads * c_.width), kv = std::size_t(c_.kv_heads * c_.width);
        const auto iq = std::size_t(c_.index_heads * c_.index_width), iw = std::size_t(c_.index_width);
        const auto index_scalar = provided              ? dtype_bytes(projections[3].scalar_type())
                                  : w_->split_indexer() ? sizeof(float)
                                                        : dtype_bytes(hidden.scalar_type());
        const auto index_projection = history_only && w_->split_indexer() ? iw : iq + iw;
        const auto output_scalar = dtype_bytes(output_type);
        if (!history_only)
            result.fixed.push_back(std::size_t(hidden.size(1)) * q * output_scalar);
        // Caller-owned projections/hidden/positions already occupy allocator
        // memory. Describe only tensors that will be materialized after sizing.
        if (projections.empty() || history_only) {
            // Grouped projections can share one output allocation. Requiring
            // that whole extent also covers independent projection outputs.
            result.per_row.push_back((history_only ? 0 : 2 * q * query_scalar) + kv * (key_scalar + value_scalar) +
                                     index_projection * index_scalar);
            if (w_->has_gate && !history_only) {
                result.preparation_per_row.push_back(q * query_scalar);
                result.preparation_per_row.push_back(q * query_scalar);
            }
            if (w_->split_indexer()) {
                if (hidden.scalar_type() != ::tyloi::kFloat32)
                    result.preparation_per_row.push_back(std::size_t(hidden.size(-1)) * sizeof(float));
                if (!history_only)
                    result.preparation_per_row.push_back((iq + iw) * sizeof(float));
            }
        }
        // Rotary materializes strided positions before its normalized outputs.
        if (!positions.is_contiguous() || positions.numel() > hidden.size(1))
            result.per_row.push_back(std::size_t(positions.numel() / hidden.size(1)) * sizeof(std::int64_t));
        // Normalization and rotary preserve the FP16/FP32 input dtype.
        // Their outputs coexist with the retained projection owners.
        if (!history_only)
            result.per_row.push_back(q * query_scalar);
        result.per_row.push_back(kv * key_scalar);
        if (!history_only)
            result.per_row.push_back(iq * index_scalar);
        result.per_row.push_back(iw * index_scalar);
        if (rotary_->fused()) {
            // Grouped normalized rotary may materialize one float2 angle table
            // per input role; sharing can reduce this, never increase it.
            const auto roles = history_only ? 1 : 3;
            result.preparation_per_row.push_back(std::size_t(c_.rotary) * sizeof(float) * roles);
        }
        if (!(fused_projection_ && rotary_->fused())) {
            // RMS input/normalized value and rotary products are transient.
            // Charge the largest role once, because Q/K/IQ transform in order.
            const auto role = std::max({history_only ? std::size_t(0) : q, kv, history_only ? std::size_t(0) : iq});
            for (int i = 0; i < 4; ++i)
                result.preparation_per_row.push_back(role * sizeof(float));
            if (!rotary_->fused()) {
                const auto pairs = std::size_t(c_.rotary / 2);
                const auto axes = positions.dim() == 1 ? 1 : std::size_t(positions.size(0));
                // Frequency/axis construction is independent of query rows;
                // angles, sin/cos, axis selection and position casts are not.
                result.preparation_fixed.push_back(pairs * (20 * sizeof(std::int64_t)));
                result.preparation_per_row.push_back(pairs * 7 * sizeof(float));
                result.preparation_per_row.push_back(axes * 3 * sizeof(float));
            }
        }
        // pool_index first tries normalized pooled rotary. Its capability
        // matches the actual FP32 append-index tensor and index width.
        const bool fused_pool = rotary_->fused() && c_.index_width >= c_.rotary && c_.index_width <= 256;
        if (!fused_pool) {
            result.pool_per_block.push_back(iw * sizeof(float)); // mean
            result.pool_per_block.push_back(iw * sizeof(float)); // normalized input
            if (rotary_->fused()) {
                result.pool_per_block.push_back(result.pool_position_axes * sizeof(std::int32_t));
            } else {
                const auto pairs = std::size_t(c_.rotary / 2);
                for (int i = 0; i < 4; ++i)
                    result.pool_per_block.push_back(iw * sizeof(float));
                result.pool_per_block.push_back(pairs * 7 * sizeof(float));
                result.pool_per_block.push_back(result.pool_position_axes * 3 * sizeof(float));
                result.pool_fixed.push_back(pairs * (20 * sizeof(std::int64_t)));
            }
        }
        return result;
    }

    DenseTensor forward_adaptive(QsaTqCache& cache, const DenseTensor& hidden, const DenseTensor& positions,
                                 const DenseTensor& full_positions, const std::vector<DenseTensor>& projections,
                                 bool project_output, bool history_only) {
        const auto start = cache.position(), tokens = hidden.size(1);
        if (!(hidden.size(0) == 1 && tokens <= c_.maximum - start && positions.size(-1) == tokens &&
              full_positions.size(-1) == start + tokens))
            throw std::runtime_error("adaptive QSA cache/position geometry mismatch");
        std::optional<QsaTqCache::PrefillScope> workspace;
        if (tokens > 8)
            workspace.emplace(cache, start + tokens);
        const auto type = hidden.scalar_type() == ::tyloi::kFloat16 ? ::tyloi::kFloat16 : ::tyloi::kFloat32;
        auto inputs = prefill_inputs(hidden, positions, full_positions, projections, history_only, type);
        cache.prepare_prefill_inputs(tokens, inputs);
        const auto rows = cache.prefill_rows(tokens, inputs);
        auto output = history_only
                          ? DenseTensor{}
                          : ::tyloi::cuda::empty({1, tokens, c_.heads * c_.width}, hidden.options().dtype(type));
        inputs.fixed.clear();
        const auto pool = [this](const DenseTensor& raw, const DenseTensor& starts) { return pool_index(raw, starts); };
        try {
            for (int64_t begin = 0; begin < tokens; begin += rows) {
                const auto count = std::min(rows, tokens - begin);
                cache.prepare_prefill_inputs(count, inputs);
                auto h = hidden.narrow(1, begin, count), pos = positions.narrow(-1, begin, count);
                std::vector<DenseTensor> projected;
                for (const auto& value : projections)
                    projected.push_back(value.narrow(1, begin, count));
                auto p =
                    history_only ? project_history(h, pos) : project(h, pos, true, {}, {}, {}, std::move(projected));
                auto buffer = history_only ? DenseTensor{} : output.narrow(1, begin, count);
                cache.forward(p.query, p.key, p.value, p.iq, p.raw, pos, pool, history_only, p.gate, std::move(buffer),
                              true, full_positions.narrow(-1, 0, start + begin + count));
            }
            workspace.reset();
            if (history_only)
                return {};
            output = output.to(hidden.scalar_type());
            return project_output ? this->project_output(output) : output;
        } catch (...) {
            cache.truncate(start);
            throw;
        }
    }
    DenseTensor streamed_graph_attention(State& request, const Projection& p, const DenseTensor& selected,
                                         ::tyloi::ScalarType output_type) {
        auto* window = DecodeWindow::recording();
        if (!(window && selected.size(1) <= 8))
            throw std::runtime_error("streamed QSA requires a decode window of at most eight rows");
        const auto tokens = selected.size(1), columns = selected.size(2);
        const auto key_row = c_.kv_heads * key_width(), value_row = c_.kv_heads * value_width();
        const auto raw = ::tyloi::cuda::cat(
            {encode_key(p.key).reshape({tokens, key_row}), encode_value(p.value).reshape({tokens, value_row})}, 1);
        // Reuse the same bounded gather workspace across successive layers and draft widths.
        const auto stage = ::tyloi::cuda::ops::stage_selected_kv(*request.offloaded_kv, raw, selected, 8 * columns,
                                                                 c_.kv_heads, key_width());
        const auto rows = stage.rows.size(0);
        const auto& gathered = stage.rows;
        auto flat = gathered.reshape({-1});
        auto keys = flat.narrow(0, 0, rows * key_row).reshape({1, c_.kv_heads, rows, key_width()});
        auto values = flat.narrow(0, rows * key_row, rows * value_row).reshape({1, c_.kv_heads, rows, value_width()});
        if (!quantization_.enabled() && fused_projection_ && rotary_->fused() &&
            (output_type == ::tyloi::kFloat16 || output_type == ::tyloi::kFloat32))
            return mfq_qwen4_exp::sparse_gqa_attention_gate(p.query, keys, values, stage.indices, p.gate,
                                                            output_type == ::tyloi::kFloat16);
        auto attended = attend(request, p.query, keys, values, stage.indices, rows);
        return mfq_selected_attention::gated(attended, p.gate, output_type == ::tyloi::kFloat16, true).to(output_type);
    }
    DenseTensor forward_offloaded(State& request, const DenseTensor& hidden, const DenseTensor& positions,
                                  const DenseTensor& full_positions, std::vector<DenseTensor>* trace,
                                  std::vector<DenseTensor> projections = {}, bool project_output = true,
                                  bool history_only = false) {
        const auto offset = position(request), tokens = hidden.size(1), length = offset + tokens;
        auto graph_pooled = (request.graph_pooled.defined() ? request.graph_pooled.dense() : DenseTensor{});
        const auto pool_position = [&] {
            return managed_memory(request) ? request.index.position() / c_.pool : request.offloaded_pooled->position();
        };
        const auto pool_range = [&](int64_t start, int64_t count, ::tyloi::Tensor& owner) -> DenseTensor {
            if (managed_memory(request))
                return graph_pooled.narrow(1, start, count).reshape({count, index_record_width()});
            owner = request.offloaded_pooled->range(start, count);
            return owner.dense();
        };
        if (!(hidden.size(0) == 1 && length <= c_.maximum && full_positions.size(-1) == length))
            throw std::runtime_error("streamed QSA requires one sequence within its configured context");
        const auto key_row = c_.kv_heads * key_width(), value_row = c_.kv_heads * value_width();
        const auto max_keys = std::min(length, c_.budget + c_.pool - 1);
        const auto row_bytes = std::size_t(key_row + value_row) * (quantization_.enabled() ? 4 : 2);
        if (std::size_t(max_keys) * row_bytes > request.offload->config().buffer_bytes / 4)
            throw std::invalid_argument(
                "QSA I/O buffer cannot hold one selected context; increase the resident KV budget");
        auto p = history_only ? project_history(hidden, positions)
                              : project(hidden, positions, length > c_.budget, {}, {}, {}, std::move(projections));
        try {
            request.offloaded_kv->append(::tyloi::cuda::cat(
                {encode_key(p.key).reshape({tokens, key_row}), encode_value(p.value).reshape({tokens, value_row})}, 1));
            const auto first_pool = pool_position();
            auto index_rows = qsa_indexer::encode(p.raw);
            if (managed_memory(request))
                request.index.append(index_rows);
            else
                request.offloaded_index->append(index_rows.reshape({tokens, index_record_width()}));
            const auto new_pools = length / c_.pool - first_pool;
            if (new_pools) {
                ::tyloi::Tensor raw_owner;
                DenseTensor raw;
                if (managed_memory(request))
                    raw = request.index.storage()
                              .dense()
                              .narrow(1, first_pool * c_.pool, new_pools * c_.pool)
                              .reshape({new_pools * c_.pool, index_record_width()});
                else {
                    raw_owner = request.offloaded_index->range(first_pool * c_.pool, new_pools * c_.pool);
                    raw = raw_owner.dense();
                }
                auto starts =
                    (::tyloi::cuda::arange(new_pools, positions.options().dtype(::tyloi::kInt64)) + first_pool) *
                    c_.pool;
                auto pooled = pool_index_records(raw.reshape({1, new_pools * c_.pool, index_record_width()}),
                                                 full_positions.index_select(-1, starts));
                if (managed_memory(request))
                    graph_pooled.narrow(1, first_pool, new_pools).copy_(pooled);
                else
                    request.offloaded_pooled->append(pooled.reshape({new_pools, index_record_width()}));
            }
            if (history_only)
                return {};
            // When one layer fits in staging, reuse that layer across the
            // entire prefill tile instead of gathering the same rows per token.
            // Other layers remain under the GPU/RAM/SSD eviction policy.
            if (tokens > 8 && std::size_t(length) * row_bytes <= request.offload->config().buffer_bytes / 2 &&
                std::size_t(length / c_.pool) * index_record_width() * 2 <=
                    request.offload->config().buffer_bytes / 4) {
                auto packed_owner = request.offloaded_kv->range(0, length);
                const auto& packed = packed_owner.dense();
                auto key =
                    packed.narrow(1, 0, key_row).reshape({1, length, c_.kv_heads, key_width()}).permute({0, 2, 1, 3});
                auto value = packed.narrow(1, key_row, value_row)
                                 .reshape({1, length, c_.kv_heads, value_width()})
                                 .permute({0, 2, 1, 3});
                DenseTensor ids;
                if (length > c_.budget) {
                    ::tyloi::Tensor pooled_owner;
                    auto pooled = pool_range(0, length / c_.pool, pooled_owner)
                                      .reshape({1, length / c_.pool, index_record_width()});
                    auto scores = qsa_indexer::scores(p.iq, pooled);
                    ids = tyloi::cuda::ops::select_pooled_blocks(scores, offset, length, c_.pool, c_.budget, true);
                    if (trace)
                        *trace = {scores, ids, p.iq, qsa_indexer::decode(pooled)};
                }
                auto attended = attend(request, p.query, key, value, ids, offset);
                auto gated =
                    mfq_selected_attention::gated(attended, p.gate, hidden.scalar_type() == ::tyloi::kFloat16, true);
                auto result = gated.reshape({1, tokens, c_.heads * c_.width}).to(hidden.scalar_type());
                return project_output ? this->project_output(result) : result;
            }
            const auto queries = std::max<int64_t>(1, std::min<int64_t>(32, request.offload->config().buffer_bytes / 4 /
                                                                                (std::size_t(max_keys) * row_bytes)));
            std::vector<DenseTensor> outputs;
            for (int64_t begin = 0; begin < tokens; begin += queries) {
                const auto count = std::min(queries, tokens - begin);
                auto cache_positions = ::tyloi::cuda::arange(offset + begin, offset + begin + count,
                                                             positions.options().dtype(::tyloi::kInt64));
                DenseTensor selected;
                if (length <= c_.budget) {
                    auto ids = ::tyloi::cuda::arange(max_keys, cache_positions.options())
                                   .reshape({1, 1, max_keys})
                                   .expand({1, count, max_keys});
                    selected = ::tyloi::cuda::where(ids <= cache_positions.reshape({1, count, 1}), ids,
                                                    ::tyloi::cuda::full_like(ids, -1))
                                   .to(::tyloi::kInt32)
                                   .contiguous();
                } else {
                    const auto pools = pool_position(), keep = std::min(c_.budget / c_.pool, pools);
                    DenseTensor best_scores, best_ids;
                    std::vector<DenseTensor> traced_scores, traced_pools;
                    const auto pool_chunk =
                        std::max<int64_t>(16, std::min<int64_t>(1024, request.offload->config().buffer_bytes / 8 /
                                                                          (index_record_width() * 2 + count * 4)));
                    for (int64_t start = 0; start < pools; start += pool_chunk) {
                        const auto n = std::min(pool_chunk, pools - start);
                        ::tyloi::Tensor pooled_owner;
                        auto pooled = pool_range(start, n, pooled_owner).reshape({1, n, index_record_width()});
                        auto scores = qsa_indexer::scores(p.iq.narrow(1, begin, count), pooled);
                        auto ids = ::tyloi::cuda::arange(start, start + n, cache_positions.options());
                        auto visible =
                            (ids * c_.pool + c_.pool - 1).reshape({1, 1, n}) <= cache_positions.reshape({1, count, 1});
                        auto ranked =
                            ::tyloi::cuda::where(visible, scores.to(::tyloi::kFloat32),
                                                 ::tyloi::cuda::full_like(scores, -1e30).to(::tyloi::kFloat32));
                        auto top = ::tyloi::cuda::topk(ranked, std::min(keep, n), -1, true, false);
                        auto values = std::get<0>(top), indices = std::get<1>(top) + start;
                        if (best_scores.defined()) {
                            values = ::tyloi::cuda::cat({best_scores, values}, -1);
                            indices = ::tyloi::cuda::cat({best_ids, indices}, -1);
                            top = ::tyloi::cuda::topk(values, std::min(keep, values.size(-1)), -1, true, false);
                            best_scores = std::get<0>(top);
                            best_ids = indices.gather(-1, std::get<1>(top));
                        } else {
                            best_scores = values;
                            best_ids = indices;
                        }
                        if (trace) {
                            traced_scores.push_back(scores);
                            traced_pools.push_back(qsa_indexer::decode(pooled));
                        }
                    }
                    selected = mfq_qwen4_exp::qsa_selected_tokens(best_ids, cache_positions, c_.pool, c_.budget);
                    if (trace && begin == 0)
                        *trace = {::tyloi::cuda::cat(traced_scores, -1), selected, p.iq.narrow(1, begin, count),
                                  ::tyloi::cuda::cat(traced_pools, 1)};
                }
                auto cpu_ids = selected.to(::tyloi::kCPU).contiguous();
                auto* mapping = static_cast<int32_t*>(cpu_ids.data_ptr());
                std::unordered_map<int32_t, int32_t> compact;
                std::vector<int64_t> requested;
                for (int64_t index = 0; index < cpu_ids.numel(); ++index) {
                    if (mapping[index] < 0)
                        continue;
                    auto [found, added] = compact.emplace(mapping[index], static_cast<int32_t>(requested.size()));
                    if (added)
                        requested.push_back(mapping[index]);
                    mapping[index] = found->second;
                }
                auto packed_owner = request.offloaded_kv->gather(requested);
                const auto& packed = packed_owner.dense();
                const auto n = static_cast<int64_t>(requested.size());
                auto key = packed.narrow(1, 0, key_row)
                               .reshape({1, n, c_.kv_heads, key_width()})
                               .permute({0, 2, 1, 3})
                               .contiguous();
                auto value = packed.narrow(1, key_row, value_row)
                                 .reshape({1, n, c_.kv_heads, value_width()})
                                 .permute({0, 2, 1, 3})
                                 .contiguous();
                // IDs now address a compact union; selection already contains the causal mask.
                outputs.push_back(
                    attend(request, p.query.narrow(2, begin, count), key, value, cpu_ids.to(selected.device()), n));
            }
            auto attended = ::tyloi::cuda::cat(outputs, 1);
            auto gated =
                mfq_selected_attention::gated(attended, p.gate, hidden.scalar_type() == ::tyloi::kFloat16, true);
            auto result = gated.reshape({1, tokens, c_.heads * c_.width}).to(hidden.scalar_type());
            return project_output ? this->project_output(result) : result;
        } catch (...) {
            truncate(request, offset);
            throw;
        }
    }
    DenseTensor project_norm(const DenseTensor& value, const DenseTensor& weight) {
        if (value.scalar_type() == ::tyloi::kFloat16 || value.scalar_type() == ::tyloi::kFloat32)
            return grouped_rms_norm_cuda(value.contiguous(), weight.to(::tyloi::kFloat32).contiguous(), value.size(-1),
                                         c_.eps, 1.0);
        return ::tyloi::cuda::attention_ops::rms_norm(value, weight.to(::tyloi::kFloat32) + 1, c_.eps);
    }
    Projection project_history(const DenseTensor& hidden, const DenseTensor& positions,
                               std::vector<DenseTensor> projections = {}) {
        const auto b = hidden.size(0), t = hidden.size(1);
        if (!projections.empty() && projections.size() != 4)
            throw std::runtime_error("QSA history projection count mismatch");
        auto source =
            (projections.empty() ? ::tyloi::ops::project(hidden, w_->input_projection[1]).dense() : projections[1])
                .reshape({b, t, c_.kv_heads, c_.width});
        DenseTensor key;
        if (fused_projection_ && rotary_->fused() &&
            (source.scalar_type() == ::tyloi::kFloat16 || source.scalar_type() == ::tyloi::kFloat32))
            key =
                rotary_->forward_normalized_grouped({source}, {w_->key_norm.dense()}, positions, c_.eps, 1)[0].permute(
                    {0, 2, 1, 3});
        else
            key = rotary_->forward(project_norm(source, w_->key_norm.dense()).permute({0, 2, 1, 3}), positions)
                      .permute({0, 2, 1, 3});
        auto value =
            (projections.empty() ? ::tyloi::ops::project(hidden, w_->input_projection[2]).dense() : projections[2])
                .reshape({b, t, c_.kv_heads, c_.width});
        auto raw = projections.empty()
                       ? w_->project_index_key(hidden, c_.index_heads * c_.index_width, c_.index_width, c_.eps).dense()
                       : w_->index_key(projections[3], c_.index_heads * c_.index_width, c_.index_width, c_.eps).dense();
        return {{}, {}, std::move(key), std::move(value), {}, std::move(raw)};
    }
    Projection project(const DenseTensor& hidden, const DenseTensor& positions, bool index_query_needed = true,
                       const DenseTensor& cache_positions = {}, const DenseTensor& key_cache = {},
                       const DenseTensor& value_cache = {}, std::vector<DenseTensor> projections = {}) {
        const auto b = hidden.size(0), t = hidden.size(1);
        if (projections.empty())
            projections = project_inputs(hidden);
        if (projections.size() != 4)
            throw std::runtime_error("QSA input projection count mismatch");
        auto pair = projections[0].reshape({b, t, c_.heads, 2 * c_.width});
        auto gate = pair.narrow(-1, c_.width, c_.width);
        auto key_source = projections[1].reshape({b, t, c_.kv_heads, c_.width});
        auto value = projections[2].reshape({b, t, c_.kv_heads, c_.width});
        const auto supported = [](const DenseTensor& x) {
            return x.scalar_type() == ::tyloi::kFloat16 || x.scalar_type() == ::tyloi::kFloat32;
        };
        const bool fused =
            fused_projection_ && rotary_->fused() && supported(pair) && supported(key_source) && supported(value);
        const bool cache_written = fused && key_cache.defined();
        auto iqk = projections[3];
        DenseTensor query, key, iq;
        if (fused) {
            std::vector<DenseTensor> inputs{pair.narrow(-1, 0, c_.width), key_source};
            std::vector<DenseTensor> weights{w_->query_norm.dense(), w_->key_norm.dense()};
            if (index_query_needed) {
                auto source =
                    iqk.narrow(-1, 0, c_.index_heads * c_.index_width).reshape({b, t, c_.index_heads, c_.index_width});
                if (supported(source)) {
                    inputs.push_back(source);
                    weights.push_back(w_->index_query_norm.dense());
                }
            }
            auto normalized = rotary_->forward_normalized_grouped(
                inputs, weights, positions, c_.eps, 1, cache_written ? key_cache : DenseTensor{},
                cache_written ? cache_positions : DenseTensor{}, cache_written ? value : DenseTensor{},
                cache_written ? value_cache : DenseTensor{});
            query = normalized[0];
            key = normalized[1];
            if (key.defined())
                key = key.permute({0, 2, 1, 3});
            if (normalized.size() == 3)
                iq = normalized[2].permute({0, 2, 1, 3});
        } else {
            query = project_norm(pair.narrow(-1, 0, c_.width), w_->query_norm.dense()).permute({0, 2, 1, 3});
            key = project_norm(key_source, w_->key_norm.dense()).permute({0, 2, 1, 3});
            query = rotary_->forward(query, positions);
            key = rotary_->forward(key, positions).permute({0, 2, 1, 3});
        }
        if (index_query_needed && !iq.defined()) {
            auto source =
                iqk.narrow(-1, 0, c_.index_heads * c_.index_width).reshape({b, t, c_.index_heads, c_.index_width});
            if (fused && supported(source))
                iq = rotary_->forward_normalized(source, w_->index_query_norm.dense(), positions, c_.eps)
                         .permute({0, 2, 1, 3});
            else {
                iq = project_norm(source, w_->index_query_norm.dense()).permute({0, 2, 1, 3});
                iq = rotary_->forward(iq, positions).permute({0, 2, 1, 3});
            }
        }
        auto raw = w_->index_key(iqk, c_.index_heads * c_.index_width, c_.index_width, c_.eps).dense();
        return {gate, query, key, value, iq, std::move(raw), cache_written};
    }
    std::shared_ptr<const QsaWeights> w_;
    QsaConfig c_;
    tyloi::state::KvQuantization quantization_ = c_.quantization;
    std::shared_ptr<RotaryEmbedding> rotary_;
    const bool fused_projection_;
    const bool grouped_projection_;
};
} // namespace tyloi::ops::detail

namespace tyloi::ops {
namespace {
Tensor hold(DenseTensor value) { return Tensor(std::move(value)); }
std::vector<DenseTensor> views(const std::vector<Tensor>& values) {
    std::vector<DenseTensor> result;
    result.reserve(values.size());
    for (const auto& value : values) {
        if (value.defined() && !value.representation<DenseTensor>())
            throw std::invalid_argument("QSA activation must be dense");
        result.push_back(value.representation<DenseTensor>() ? value.dense() : DenseTensor{});
    }
    return result;
}
void publish(std::vector<Tensor>& owners, const std::vector<DenseTensor>& values) {
    std::vector<Tensor> result;
    result.reserve(values.size());
    for (const auto& value : values)
        result.push_back(hold(value));
    owners = std::move(result);
}
} // namespace

struct Qsa::Impl {
    Device device;
    detail::QsaCore core;
    Impl(QsaWeights weights, QsaConfig config)
        : device(config.device),
          core(std::make_shared<const QsaWeights>(std::move(weights)), config,
               std::make_shared<cuda::RotaryEmbedding>(config.rotary, config.maximum, config.rope_base, config.sections,
                                                       config.interleaved,
                                                       cuda::options::rotary_fusion().value_or(true), config.yarn),
               true, true) {}
};
struct Qsa::State::Impl {
    detail::QsaCore::State cache;
    // Retain failed trace bridge allocations until the request has drained and resets.
    std::vector<DenseTensor> failed_trace;
    DenseTensor failed_output;
    explicit Impl(const detail::QsaCore& model) : cache(model) {}
};

struct Qsa::LayerPrefill::Impl {
    cuda::QsaTqCache::PrefillScope scope;
    Impl(cuda::QsaTqCache& cache, std::int64_t end) : scope(cache, end) {}
};
Qsa::LayerPrefill::LayerPrefill(State& state, std::int64_t end) {
    if (auto* cache = state.impl_->cache.adaptive.get())
        impl_ = std::make_unique<Impl>(*cache, end);
}
Qsa::LayerPrefill::~LayerPrefill() = default;

struct Qsa::HostLoan::Impl {
    std::vector<cuda::QsaTqCache*> caches;
    std::vector<cuda::QsaRamCache*> pools;
    std::vector<std::shared_ptr<void>> holds;
};

Qsa::HostLoan::HostLoan(std::span<State* const> layers, std::size_t base_bytes, std::int64_t end, std::int64_t rows)
    : bytes_(base_bytes) {
    std::size_t extra = 0;
    for (auto* layer : layers) {
        auto* cache = layer->impl_->cache.adaptive.get();
        if (!cache)
            continue;
        if (!impl_)
            impl_ = std::make_unique<Impl>();
        impl_->caches.push_back(cache);
        auto* ram = cache->ram();
        if (!ram)
            continue;
        extra = std::max(extra, cache->prefill_host_bytes(end, rows));
        const auto pool = ram->workspace_pool();
        if (std::none_of(impl_->pools.begin(), impl_->pools.end(),
                         [pool](const auto* other) { return other->workspace_pool() == pool; }))
            impl_->pools.push_back(ram);
    }
    bytes_ = engine::prefill_budget_add(base_bytes, extra);
    if (impl_)
        for (auto* pool : impl_->pools)
            impl_->holds.push_back(pool->hold_workspace(bytes_));
}

Qsa::HostLoan::~HostLoan() = default;

void Qsa::HostLoan::prepare() {
    if (!impl_ || impl_->pools.empty())
        return;
    for (auto* cache : impl_->caches)
        cache->wait();
    cuda::QsaRamCache::prepare_workspace(impl_->pools, bytes_);
}

void Qsa::HostLoan::collect() {
    if (!impl_)
        return;
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    for (auto* cache : impl_->caches)
        cache->collect();
}

Qsa::Qsa(QsaWeights weights, QsaConfig config) : impl_(std::make_unique<Impl>(std::move(weights), std::move(config))) {}
Qsa::~Qsa() = default;
Qsa::Qsa(Qsa&&) noexcept = default;
Qsa& Qsa::operator=(Qsa&&) noexcept = default;
Qsa::State::State(const Qsa& model) {
    std::optional<MfqCudaGuard> guard;
    if (model.impl_->device.is_cuda())
        guard.emplace(model.impl_->device);
    impl_ = std::make_unique<Impl>(model.impl_->core);
}
Qsa::State::~State() = default;
Qsa::State::State(State&&) noexcept = default;
Qsa::State& Qsa::State::operator=(State&&) noexcept = default;

state::KvQuantization Qsa::kv_quantization() const noexcept { return impl_->core.kv_quantization(); }
std::int64_t Qsa::position(const State& state) const { return impl_->core.position(state.impl_->cache); }
bool Qsa::managed_memory(const State& state) const { return impl_->core.managed_memory(state.impl_->cache); }
std::int64_t Qsa::graph_capacity(const State& state) const { return impl_->core.graph_capacity(state.impl_->cache); }
std::vector<Tensor*> Qsa::graph_state(State& state) const { return impl_->core.graph_state(state.impl_->cache); }
std::array<Tensor*, 4> Qsa::graph_state_view(State& state) const {
    auto& cache = state.impl_->cache;
    return {&cache.graph_keys, &cache.graph_values, &cache.graph_pooled, &cache.graph_index};
}
void Qsa::activate_memory(State& state) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    impl_->core.activate_memory(state.impl_->cache);
}
std::size_t Qsa::growth_bytes(const State& state, std::int64_t tokens) const {
    return impl_->core.growth_bytes(state.impl_->cache, tokens);
}
std::size_t Qsa::allocation_bytes(const State& state, std::int64_t batch, std::int64_t tokens, bool reset) const {
    return impl_->core.allocation_bytes(state.impl_->cache, batch, tokens, reset);
}
engine::PrefillWorkspaceBytes Qsa::prefill_workspace_bytes(const State& state, std::int64_t tokens) const {
    const auto& cache = state.impl_->cache.adaptive;
    return cache ? cache->prefill_workspace_bytes(tokens) : engine::PrefillWorkspaceBytes{};
}
std::size_t Qsa::exit_growth(const State& state, std::int64_t tokens) const {
    return impl_->core.exit_growth(state.impl_->cache, tokens);
}
std::size_t Qsa::graph_exit_growth_bytes(const State& state) const {
    return impl_->core.graph_exit_growth_bytes(state.impl_->cache);
}
std::size_t Qsa::graph_growth_bytes(const State& state, std::int64_t capacity) const {
    return impl_->core.graph_growth_bytes(state.impl_->cache, capacity);
}

std::size_t Qsa::verification_workspace_bytes(const State& state, std::int64_t maximum_width) const {
    const auto* cache = state.impl_->cache.adaptive.get();
    if (!cache)
        return 0;
    std::size_t bytes = 0;
    for (std::int64_t width = 2; width <= maximum_width && cache->pending_graph_kind(width); ++width)
        for (const auto& [device, growth] : cache->graph_growth(width))
            if (device == impl_->device)
                bytes = engine::prefill_budget_add(bytes, growth);
    return bytes;
}
bool Qsa::supports_session(const State& state) const { return impl_->core.supports_session(state.impl_->cache); }
void Qsa::validate_session(const State& state, const Snapshot& snapshot, std::int64_t count, Device device) const {
    impl_->core.validate_session(state.impl_->cache, snapshot, count, device);
}
std::shared_ptr<void> Qsa::reserve_session(State& state, const tyloi::state::qsa::Session& snapshot) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    if (!state.impl_->cache.adaptive)
        throw std::runtime_error("incompatible Qwen4 QSA RAM session state");
    return state.impl_->cache.adaptive->reserve_session_restore(snapshot);
}
std::size_t Qsa::fresh_session_growth(const State& state, std::int64_t count) const {
    return impl_->core.fresh_session_growth(state.impl_->cache, count);
}
void Qsa::stage_session(State& state, const Snapshot& snapshot, std::int64_t count, Device device) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    impl_->core.stage_session(state.impl_->cache, snapshot, count, device);
}
std::size_t Qsa::session_bytes(const State& state, std::int64_t count) const {
    return impl_->core.session_bytes(state.impl_->cache, count);
}
void Qsa::capture_session(const State& state, Snapshot& snapshot, std::int64_t count, std::size_t& bytes,
                          bool host) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    impl_->core.capture_session(state.impl_->cache, snapshot, count, bytes, host);
}
void Qsa::restore_session(State& state, const Snapshot& snapshot, std::int64_t count) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    impl_->core.restore_session(state.impl_->cache, snapshot, count);
}
std::vector<Tensor> Qsa::resident_cache_tensors(const State& state) const {
    return impl_->core.resident_cache_tensors(state.impl_->cache);
}
std::vector<Tensor> Qsa::storage(const State& state) const {
    std::vector<Tensor> result;
    const auto add = [&](const Tensor& value) {
        if (value.defined())
            result.push_back(hold(value.dense()));
    };
    const auto& cache = state.impl_->cache;
    if (cache.adaptive)
        result = impl_->core.resident_cache_tensors(cache);
    add(cache.keys.storage());
    add(cache.values.storage());
    add(cache.index.storage());
    add(cache.graph_keys);
    add(cache.graph_values);
    add(cache.graph_pooled);
    add(cache.graph_index);
    if (cache.memory)
        for (const auto& value : cache.memory->storage())
            add(value);
    for (const auto& value : state.impl_->failed_trace)
        if (value.defined())
            result.push_back(hold(value));
    if (state.impl_->failed_output.defined())
        result.push_back(hold(state.impl_->failed_output));
    return result;
}
void Qsa::leave_graph(State& state) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    impl_->core.leave_graph(state.impl_->cache);
}
void Qsa::reset(State& state, bool retain_graph_storage) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    impl_->core.reset(state.impl_->cache, retain_graph_storage);
    state.impl_->failed_trace.clear();
    state.impl_->failed_output = {};
}
void Qsa::prepare_graph(State& state, const Tensor& positions, std::int64_t capacity, std::int64_t pending_tokens,
                        int host_mode) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    if (positions.defined() && !positions.representation<DenseTensor>())
        throw std::invalid_argument("QSA positions must be dense");
    impl_->core.prepare_graph(state.impl_->cache,
                              positions.representation<DenseTensor>() ? positions.dense() : DenseTensor{}, capacity,
                              pending_tokens, host_mode);
}
bool Qsa::advance_graph(State& state, std::int64_t tokens, std::int64_t attention_rows) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    return impl_->core.advance_graph(state.impl_->cache, tokens, attention_rows);
}
void Qsa::truncate(State& state, std::int64_t keep) const { impl_->core.truncate(state.impl_->cache, keep); }
std::vector<Tensor> Qsa::project_inputs(const Tensor& input) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    std::vector<Tensor> result;
    result.reserve(4);
    for (int i = 0; i < 4; ++i)
        result.emplace_back(DenseTensor{});
    auto values = impl_->core.project_inputs(input.dense());
    if (values.size() != result.size())
        throw std::logic_error("QSA projection count changed");
    for (std::size_t i = 0; i < values.size(); ++i)
        result[i].dense() = std::move(values[i]);
    return result;
}
Tensor Qsa::project_output(const Tensor& input) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    Tensor result{DenseTensor{}};
    result.dense() = impl_->core.project_output(input.dense());
    return result;
}
Tensor Qsa::forward(State& state, const Tensor& hidden, const Tensor& positions, const Tensor& full_positions,
                    bool cache, std::vector<Tensor>* selection_trace, std::vector<Tensor> projections,
                    bool project_output, bool history_only) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    auto trace = selection_trace ? views(*selection_trace) : std::vector<DenseTensor>{};
    DenseTensor result;
    try {
        result =
            impl_->core.forward(state.impl_->cache, hidden.dense(), positions.dense(), full_positions.dense(), cache,
                                selection_trace ? &trace : nullptr, views(projections), project_output, history_only);
        if (selection_trace)
            publish(*selection_trace, trace);
        return hold(result);
    } catch (...) {
        state.impl_->failed_trace = std::move(trace);
        state.impl_->failed_output = std::move(result);
        throw;
    }
}
Tensor Qsa::forward_graph(State& state, const Tensor& hidden, const Tensor& positions, const Tensor& cache_positions,
                          std::vector<Tensor> projections, bool project_output, bool history_only, bool query_tail,
                          const Tensor& pool_positions) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    Tensor result{DenseTensor{}};
    result.dense() = impl_->core.forward_graph(
        state.impl_->cache, hidden.dense(), positions.dense(), cache_positions.dense(), views(projections),
        project_output, history_only, query_tail, nullptr, pool_positions ? pool_positions.dense() : DenseTensor{});
    return result;
}
Tensor Qsa::forward_independent_graph(const Tensor& hidden, std::span<const GraphRow> rows) const {
    std::optional<MfqCudaGuard> guard;
    if (impl_->device.is_cuda())
        guard.emplace(impl_->device);
    std::vector<detail::QsaCore::GraphRow> values;
    values.reserve(rows.size());
    for (const auto& row : rows) {
        if (!row.state)
            throw std::runtime_error("QSA independent graph row has no state");
        values.push_back({&row.state->impl_->cache, row.positions.dense(), row.cache_positions.dense()});
    }
    return hold(impl_->core.forward_independent_graph(hidden.dense(), values));
}
struct Qsa::Graph::Impl {
    struct Staging {
        int queries = 0;
        std::vector<std::pair<Device, std::size_t>> growth;
        std::vector<std::pair<Device, std::size_t>> pinned_growth;
        std::vector<std::shared_ptr<void>> reused;
    };
    std::vector<Request> requests;
    std::vector<Row> rows;
    bool independent, admitted = false, materialized = false, clear = false, hidden = false, laid_out = false,
                      adaptive = false;
    std::int64_t tokens = 0, required = 0;
    Staging staging, preferred_staging;
    std::shared_ptr<cuda::KvMemoryManager> manager;
    std::vector<std::pair<Device, std::size_t>> unmanaged_growth;
    std::vector<std::pair<Device, std::size_t>> unmanaged_pinned_growth;
    std::vector<std::pair<Device, std::vector<cuda::QsaRamCache*>>> ram_staging;
    std::vector<cuda::QsaRamCache*> publications;
    Impl(std::vector<Request> values, bool batch)
        : requests(std::move(values)), rows(requests.size()), independent(batch) {}
    std::int64_t width(std::size_t row) const { return independent ? requests[row].width : tokens; }
    std::vector<std::pair<Device, std::size_t>>
    growth(const Staging& arena, std::vector<std::pair<Device, std::size_t>>* pinned_growth) const;
};
Qsa::Graph::Graph(std::vector<Request> requests, bool independent)
    : impl_(std::make_unique<Impl>(std::move(requests), independent)) {}
Qsa::Graph::~Graph() = default;
Qsa::Graph::Graph(Graph&&) noexcept = default;
Qsa::Graph& Qsa::Graph::operator=(Graph&&) noexcept = default;
bool Qsa::Graph::eligible(bool allow_pending) const {
    auto& executor = cuda::Executor::current();
    const auto manager = executor.kv_memory();
    const auto bits = manager ? manager->policy().qsa_ram_bits : cuda::qsa_tq_cache_bits();
    bool pending = impl_->requests.empty() && bits.has_value(), ordinary = false;
    for (const auto& request : impl_->requests) {
        if (impl_->independent && request.width <= 0)
            return false;
        bool needs_host_task = false;
        int pending_layout = 0;
        for (const auto& layer : request.layers) {
            if (const auto& cache = layer.second->impl_->cache.adaptive) {
                const auto kind = cache->pending_graph_kind(impl_->independent ? request.width : 1);
                if (!kind)
                    return false;
                pending = true;
                if (impl_->independent && pending_layout && pending_layout != (kind & 3))
                    return false;
                pending_layout = kind & 3;
                needs_host_task |= (kind & 8) != 0;
            } else
                ordinary = true;
        }
        if (needs_host_task && std::any_of(request.layers.begin(), request.layers.end(), [](const auto& layer) {
                const auto& cache = layer.second->impl_->cache.adaptive;
                return cache && !cache->graph_task_supported();
            }))
            return false;
    }
    if (pending)
        return allow_pending && !ordinary && mfq_cuda_graph_capture_supported();
    const auto offload = executor.kv_offload();
    if (offload) {
        const auto* option = cuda::env_lookup("TYLOINFER_KV_STREAM_GRAPHS");
        if (impl_->independent || !manager || !manager->offload() || (option && option[0] == '0'))
            return false;
    }
    return !impl_->independent || mfq_cuda_graph_capture_supported();
}
bool Qsa::Graph::reusable() const {
    if (impl_->requests.size() != 1 || impl_->requests.front().layers.empty())
        return false;
    const auto& layers = impl_->requests.front().layers;
    return std::all_of(layers.begin(), layers.end(), [](const auto& layer) {
        const auto& cache = layer.second->impl_->cache.adaptive;
        if (cache)
            return cache->pending_supported();
        return layer.first->graph_capacity(*layer.second) > 0;
    });
}
bool Qsa::Graph::warmup_supported() const {
    if (!eligible())
        return false;
    for (const auto& request : impl_->requests)
        for (const auto& layer : request.layers)
            if (!layer.first->graph_capacity(*layer.second))
                return false;
    return true;
}
void Qsa::Graph::admit(std::int64_t tokens, std::int64_t previous_capacity, bool hidden) {
    auto& plan = *impl_;
    if (plan.admitted)
        throw std::logic_error("QSA graph plan was already admitted");
    cuda::QsaTqCache::GraphScratchPlan scratch;
    int preferred_queries = 0;
    const auto admit_pending = [&](const Request& request, Row& row, std::int64_t width) {
        row.capacity = request.maximum;
        const auto preferred = std::min({request.staging_width, request.maximum - request.position,
                                         std::int64_t(cuda::QsaRamCache::maximum_decode_queries())});
        for (const auto& layer : request.layers) {
            const auto& cache = layer.second->impl_->cache.adaptive;
            if (!(cache && cache->position() == request.position))
                throw std::runtime_error("incompatible adaptive QSA graph state");
            const auto kind = cache->pending_graph_kind(width);
            if (!kind || (row.pending_kind && (row.pending_kind & 3) != (kind & 3)))
                throw std::runtime_error("invalid adaptive QSA graph append");
            row.pending_kind |= kind;
            std::size_t pinned = 0;
            for (const auto& growth : cache->graph_growth(width, &scratch, &pinned, request.attention_rows)) {
                plan.unmanaged_growth.push_back(growth);
                if (plan.independent) {
                    if (growth.second > std::numeric_limits<std::size_t>::max() - row.growth)
                        throw std::overflow_error("QSA graph row growth overflow");
                    row.growth += growth.second;
                }
            }
            cuda::add_graph_pinned_growth(&plan.unmanaged_pinned_growth, layer.first->impl_->device, pinned);
            if (auto* staging = cache->ram()) {
                const auto device = layer.first->impl_->device;
                auto& ram = plan.ram_staging;
                auto entry =
                    std::find_if(ram.begin(), ram.end(), [&](const auto& item) { return item.first == device; });
                if (entry == ram.end())
                    ram.emplace_back(device, std::vector<cuda::QsaRamCache*>{staging});
                else
                    entry->second.push_back(staging);
                plan.staging.queries = std::max(plan.staging.queries, static_cast<int>(width));
                preferred_queries = std::max(preferred_queries, static_cast<int>(preferred));
            }
        }
    };
    if (plan.independent) {
        if (tokens != 1)
            throw std::invalid_argument("independent QSA graph uses request widths");
        for (const auto& request : plan.requests)
            for (const auto& layer : request.layers)
                if (layer.second->impl_->cache.adaptive)
                    plan.adaptive = true;
        for (std::size_t i = 0; i < plan.requests.size(); ++i) {
            const auto& request = plan.requests[i];
            if (request.position < 0 || request.maximum <= 0 || request.position > request.maximum ||
                request.width <= 0 || request.width > request.maximum - request.position)
                throw std::runtime_error("QSA batch graph exceeds max_context");
            plan.required = std::max(plan.required, request.position + request.width);
            if (plan.adaptive) {
                if (request.layers.empty())
                    throw std::runtime_error("adaptive QSA graph requires attention layers");
                admit_pending(request, plan.rows[i], request.width);
            }
        }
        if (!plan.adaptive)
            plan.manager = cuda::Executor::current().kv_memory();
    } else {
        if (plan.requests.size() != 1)
            throw std::invalid_argument("single QSA graph requires one request");
        const auto& request = plan.requests.front();
        if (!(tokens > 0 && request.position >= 0 && request.maximum > 0 && request.position <= request.maximum &&
              tokens <= request.maximum - request.position))
            throw std::runtime_error("Qwen4 graph exceeds context capacity");
        plan.required = request.position + tokens;
        auto capacity = previous_capacity;
        if (!request.layers.empty()) {
            const auto& first = request.layers.front();
            if (first.second->impl_->cache.adaptive) {
                plan.adaptive = true;
                admit_pending(request, plan.rows.front(), tokens);
                capacity = plan.rows.front().capacity;
            } else if (first.first->graph_capacity(*first.second)) {
                plan.manager = cuda::Executor::current().kv_memory();
                capacity = first.first->graph_capacity(*first.second);
            }
        }
        plan.rows.front().capacity = capacity;
        plan.clear = plan.required > capacity;
    }
    std::vector<cuda::QsaRamCache*> host_tasks;
    for (std::size_t row = 0; row < plan.requests.size(); ++row)
        if (plan.rows[row].pending_kind & 8) {
            for (const auto& layer : plan.requests[row].layers)
                if (auto* cache = layer.second->impl_->cache.adaptive->ram())
                    host_tasks.push_back(cache);
        }
    const auto plan_staging = [&](Impl::Staging& arena) {
        for (const auto& [device, caches] : plan.ram_staging) {
            std::size_t pinned = 0;
            const auto [gpu, host] =
                cuda::QsaRamCache::graph_growth(caches, host_tasks, arena.queries, &arena.reused, &pinned);
            if (gpu)
                arena.growth.emplace_back(device, gpu);
            if (host)
                arena.growth.emplace_back(Device(kCPU), host);
            cuda::add_graph_pinned_growth(&arena.pinned_growth, device, pinned);
        }
    };
    plan_staging(plan.staging);
    if (host_tasks.empty() && preferred_queries > plan.staging.queries &&
        std::ranges::any_of(plan.ram_staging, [&](const auto& device) {
            return std::ranges::any_of(
                device.second, [&](const auto* cache) { return cache->can_reserve_decode_stage(preferred_queries); });
        })) {
        plan.preferred_staging.queries = preferred_queries;
        plan_staging(plan.preferred_staging);
    }
    plan.tokens = tokens;
    plan.hidden = hidden;
    plan.admitted = true;
    plan.laid_out = plan.independent ? plan.adaptive : !plan.clear;
}
std::size_t Qsa::Graph::layer_count(std::size_t row) const noexcept {
    return row < impl_->requests.size() ? impl_->requests[row].layers.size() : 0;
}
bool Qsa::Graph::matches_layer(std::size_t row, std::size_t layer, const Qsa* op, const State* state) const noexcept {
    if (row >= impl_->requests.size() || layer >= impl_->requests[row].layers.size())
        return false;
    const auto& binding = impl_->requests[row].layers[layer];
    return binding.first == op && binding.second == state;
}
bool Qsa::Graph::refresh(std::span<const std::int64_t> positions) {
    auto& plan = *impl_;
    if (!plan.admitted || !plan.materialized || positions.size() != plan.requests.size())
        return false;
    // Adaptive layers validate their current kind and backing below. Avoid a
    // second traversal of the same cache capabilities on every replay.
    if (plan.adaptive) {
        if (!mfq_cuda_graph_capture_supported())
            return false;
    } else if (!eligible(true))
        return false;
    if (plan.manager && plan.manager != cuda::Executor::current().kv_memory())
        return false;
    std::int64_t required = 0;
    std::vector<cuda::QsaRamCache*> host_tasks;
    std::size_t ram_count = 0;
    for (std::size_t row = 0; row < positions.size(); ++row) {
        const auto& request = plan.requests[row];
        const auto position = positions[row], width = plan.width(row);
        if (position < 0 || position > request.maximum || width <= 0 || width > request.maximum - position ||
            position + width > plan.rows[row].capacity)
            return false;
        required = std::max(required, position + width);
        int kind = 0;
        for (const auto& layer : request.layers) {
            const auto& cache = layer.second->impl_->cache.adaptive;
            if (!cache) {
                if (plan.adaptive)
                    return false;
                continue;
            }
            if (cache->position() != position)
                return false;
            const auto current_kind = cache->pending_graph_kind(width);
            if (!current_kind || (kind && (kind & 3) != (current_kind & 3)))
                return false;
            kind |= current_kind;
            std::size_t pinned = 0;
            if (!cache->graph_growth(width, nullptr, &pinned, request.attention_rows).empty() || pinned)
                return false;
            if (auto* ram = cache->ram()) {
                const auto binding = std::ranges::find(plan.ram_staging, layer.first->impl_->device,
                                                       &std::pair<Device, std::vector<cuda::QsaRamCache*>>::first);
                if (binding == plan.ram_staging.end() ||
                    std::ranges::find(binding->second, ram) == binding->second.end())
                    return false;
                ++ram_count;
                if (ram->decode_stage_capacity() < plan.staging.queries)
                    return false;
                if (current_kind & 8)
                    host_tasks.push_back(ram);
            }
        }
        if (kind != plan.rows[row].pending_kind)
            return false;
        if ((kind & 8) && std::ranges::any_of(request.layers, [](const auto& layer) {
                const auto& cache = layer.second->impl_->cache.adaptive;
                return !cache || !cache->graph_task_supported();
            }))
            return false;
    }
    if (plan.manager && !plan.manager->growth(required).empty())
        return false;
    std::size_t expected_ram = 0;
    for (const auto& entry : plan.ram_staging)
        expected_ram += entry.second.size();
    if (ram_count != expected_ram)
        return false;
    for (const auto& [device, caches] : plan.ram_staging) {
        std::size_t pinned = 0;
        const auto [gpu, host] =
            cuda::QsaRamCache::graph_growth(caches, host_tasks, plan.staging.queries, nullptr, &pinned);
        if (gpu || host || pinned)
            return false;
    }
    for (std::size_t row = 0; row < positions.size(); ++row) {
        plan.requests[row].position = positions[row];
        plan.rows[row].growth = 0;
    }
    plan.required = required;
    plan.unmanaged_growth.clear();
    plan.unmanaged_pinned_growth.clear();
    plan.staging.growth.clear();
    plan.staging.pinned_growth.clear();
    plan.materialized = false;
    return true;
}
int Qsa::Graph::pending_kind() const {
    if (!impl_->admitted)
        throw std::logic_error("QSA graph is not admitted");
    return impl_->rows.size() == 1 ? impl_->rows.front().pending_kind : 0;
}
bool Qsa::Graph::history_requires_completion() const {
    if (!impl_->materialized)
        throw std::logic_error("QSA graph is not materialized");
    for (const auto& request : impl_->requests)
        for (const auto& layer : request.layers) {
            const auto& cache = layer.second->impl_->cache.adaptive;
            if (cache && cache->graph_history_requires_completion())
                return true;
        }
    return false;
}
std::vector<std::pair<Device, std::size_t>>
Qsa::Graph::Impl::growth(const Staging& arena, std::vector<std::pair<Device, std::size_t>>* pinned_growth) const {
    auto result = manager ? manager->growth(required) : std::vector<std::pair<Device, std::size_t>>{};
    const auto add = [&](const auto& allocations) {
        for (const auto& [device, bytes] : allocations) {
            auto entry = std::ranges::find(result, device, &std::pair<Device, std::size_t>::first);
            if (entry == result.end())
                result.emplace_back(device, bytes);
            else {
                if (bytes > std::numeric_limits<std::size_t>::max() - entry->second)
                    throw std::overflow_error("QSA graph growth overflow");
                entry->second += bytes;
            }
        }
    };
    add(unmanaged_growth);
    add(arena.growth);
    if (pinned_growth) {
        *pinned_growth = unmanaged_pinned_growth;
        for (const auto& [device, bytes] : arena.pinned_growth)
            cuda::add_graph_pinned_growth(pinned_growth, device, bytes);
    }
    return result;
}
std::vector<std::pair<Device, std::size_t>>
Qsa::Graph::growth(std::vector<std::pair<Device, std::size_t>>* pinned_growth) const {
    if (!impl_->admitted)
        throw std::logic_error("QSA graph plan is not admitted");
    return impl_->growth(impl_->staging, pinned_growth);
}
void Qsa::Graph::add_indexer_capture_growth(std::vector<std::pair<Device, std::size_t>>& growth,
                                            std::vector<std::pair<Device, std::size_t>>& pinned_growth,
                                            bool allow_mapped) const {
    const auto& plan = *impl_;
    if (!plan.admitted)
        throw std::logic_error("QSA graph plan is not admitted");
    for (std::size_t row = 0; row < plan.requests.size(); ++row) {
        const auto& request = plan.requests[row];
        const auto queries = request.attention_rows < 0 ? plan.width(row) : request.attention_rows;
        for (const auto& layer : request.layers)
            if (const auto& cache = layer.second->impl_->cache.adaptive) {
                const auto bytes = cache->indexer_capture_pinned_bytes(queries, allow_mapped && !plan.independent);
                cuda::add_graph_growth(growth, Device(kCPU), bytes);
                cuda::add_graph_pinned_growth(&pinned_growth, layer.first->impl_->device, bytes);
            }
    }
}
std::optional<GraphRequest> Qsa::Graph::preferred_staging_reservation(bool& accepted) const {
    const auto& plan = *impl_;
    if (!plan.admitted || plan.materialized)
        throw std::logic_error("QSA graph staging must be reserved after planning and before materialization");
    const auto& preferred = plan.preferred_staging;
    accepted = preferred.queries && preferred.growth.empty();
    if (preferred.queries && !accepted) {
        std::vector<std::pair<Device, std::size_t>> pinned;
        auto growth = plan.growth(preferred, &pinned);
        return GraphRequest{GraphPhase::admit, &accepted, std::move(growth), false, std::move(pinned)};
    }
    return {};
}
void Qsa::Graph::select_reserved_staging(bool accepted) {
    auto& plan = *impl_;
    auto& preferred = plan.preferred_staging;
    if (!preferred.queries)
        return;
    if (accepted) {
        if (cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"))
            std::fprintf(stderr, "native_qsa_ram_stage_reserve queries=%d required_queries=%d\n", preferred.queries,
                         plan.staging.queries);
        plan.staging = std::move(preferred);
    } else {
        for (const auto& [_, caches] : plan.ram_staging)
            for (auto* cache : caches)
                cache->decline_decode_stage_reservation(preferred.queries);
    }
    preferred = {};
}
bool Qsa::Graph::staging_rebind_required() const {
    const auto& plan = *impl_;
    return std::ranges::any_of(plan.ram_staging, [&](const auto& device) {
        return std::ranges::any_of(device.second, [&](const auto* cache) {
            const auto capacity = cache->decode_stage_capacity();
            return capacity > 0 && capacity < plan.staging.queries;
        });
    });
}
void Qsa::Graph::materialize() {
    auto& plan = *impl_;
    if (!plan.admitted)
        throw std::logic_error("QSA graph plan is not admitted");
    if (plan.materialized)
        throw std::logic_error("QSA graph plan was already materialized");
    if (plan.manager)
        plan.manager->ensure(plan.required);
    // SSD task rows must keep working selection mappings when staging grows.
    for (std::size_t row = 0; row < plan.requests.size(); ++row) {
        if (!(plan.rows[row].pending_kind & 8))
            continue;
        for (const auto& layer : plan.requests[row].layers)
            if (auto* cache = layer.second->impl_->cache.adaptive->ram())
                cache->prepare_decode_stage(plan.staging.queries, true);
    }
    for (const auto& [_, caches] : plan.ram_staging)
        for (auto* cache : caches)
            cache->prepare_decode_stage(plan.staging.queries);
    plan.staging.reused.clear();
    plan.materialized = true;
}
bool Qsa::Graph::advance() const {
    auto& plan = *impl_;
    if (!plan.admitted)
        throw std::logic_error("QSA graph plan is not admitted");
    auto& caches = plan.publications;
    caches.clear();
    for (const auto& request : plan.requests)
        for (const auto& layer : request.layers) {
            const auto& cache = layer.second->impl_->cache.adaptive;
            if (cache && cache->graph_publication_pending())
                caches.push_back(cache->ram());
        }
    bool pending = false;
    const auto advance = [&] {
        std::optional<Device> current_device;
        std::optional<MfqCudaGuard> guard;
        for (std::size_t row = 0; row < plan.requests.size(); ++row) {
            for (const auto& layer : plan.requests[row].layers) {
                const auto device = layer.first->impl_->device;
                if (current_device != device) {
                    guard.reset();
                    if (device.is_cuda())
                        guard.emplace(device);
                    current_device = device;
                }
                pending |= layer.first->impl_->core.advance_graph(layer.second->impl_->cache, plan.width(row),
                                                                  plan.requests[row].attention_rows);
            }
        }
    };
    if (caches.empty())
        advance();
    else
        cuda::QsaRamCache::publish_together(caches, advance);
    return pending;
}
bool Qsa::Graph::clear_required() const {
    if (!impl_->admitted)
        throw std::logic_error("QSA graph plan is not admitted");
    return impl_->clear;
}
void Qsa::Graph::layout() {
    auto& plan = *impl_;
    if (!plan.admitted)
        throw std::logic_error("QSA graph plan is not admitted");
    if (plan.independent && plan.adaptive) {
        plan.laid_out = true;
        return;
    }
    if (!plan.independent) {
        const auto& request = plan.requests.front();
        const auto required = request.position + plan.tokens;
        const auto planned = std::max(required, request.reserve);
        if (!(planned <= request.maximum))
            throw std::runtime_error("Qwen4 graph reserve exceeds context capacity");
        auto capacity = std::min<std::int64_t>(
            request.maximum, std::max<std::int64_t>(plan.hidden ? 2048 : 256, plan.rows.front().capacity));
        while (capacity < planned)
            capacity = std::min(request.maximum, capacity > request.maximum / 2 ? request.maximum : capacity * 2);
        plan.rows.front().capacity = capacity;
        plan.laid_out = true;
        if (const auto* trace = cuda::env_lookup("TYLOINFER_RUNTIME_TRACE_CUDA_GRAPH"); trace && trace[0] == '1')
            std::cerr << "runtime_qwen4_graph_capacity position=" << request.position << " required=" << required
                      << " planned=" << planned << " capacity=" << capacity << '\n';
        return;
    }
    const auto batch = static_cast<std::int64_t>(plan.requests.size());
    plan.unmanaged_growth.clear();
    for (std::size_t i = 0; i < plan.requests.size(); ++i) {
        const auto& request = plan.requests[i];
        const auto required = request.position + request.width;
        if (required > request.maximum)
            throw std::runtime_error("QSA batch graph exceeds max_context");
        auto capacity = std::min<std::int64_t>(batch > 8 ? cuda::options::continuous_batch_kv_initial_capacity() : 256,
                                               request.maximum);
        if (batch > 16 && capacity < required) {
            const auto chunks = 1 + (required - 1) / 128;
            capacity = chunks > request.maximum / 128 ? request.maximum : chunks * 128;
        } else
            while (capacity < required)
                capacity = std::min(request.maximum, capacity > request.maximum / 2 ? request.maximum : capacity * 2);
        for (const auto& layer : request.layers)
            if (layer.first->graph_capacity(*layer.second))
                capacity = layer.first->graph_capacity(*layer.second);
        auto& row = plan.rows[i];
        row.capacity = capacity;
        row.growth = 0;
        for (const auto& layer : request.layers) {
            // Managed mappings are planned once through the manager, which can
            // also own allocations outside this batch.
            if (layer.first->managed_memory(*layer.second))
                continue;
            const auto bytes = layer.first->graph_growth_bytes(*layer.second, capacity);
            if (bytes > std::numeric_limits<std::size_t>::max() - row.growth)
                throw std::overflow_error("QSA graph row growth overflow");
            row.growth += bytes;
            if (!bytes)
                continue;
            const auto device = layer.first->impl_->device;
            auto entry = std::find_if(plan.unmanaged_growth.begin(), plan.unmanaged_growth.end(),
                                      [&](const auto& item) { return item.first == device; });
            if (entry == plan.unmanaged_growth.end())
                plan.unmanaged_growth.emplace_back(device, bytes);
            else {
                if (bytes > std::numeric_limits<std::size_t>::max() - entry->second)
                    throw std::overflow_error("QSA graph growth overflow");
                entry->second += bytes;
            }
        }
    }
    plan.laid_out = true;
}
const std::vector<Qsa::Graph::Row>& Qsa::Graph::rows() const {
    if (!impl_->admitted)
        throw std::logic_error("QSA graph plan is not admitted");
    return impl_->rows;
}
std::vector<const DenseTensor*> Qsa::Graph::storage() const { return storage(0); }
std::vector<const DenseTensor*> Qsa::Graph::storage(std::size_t reserve) const {
    std::vector<const DenseTensor*> result;
    result.reserve(reserve);
    for (std::size_t i = 0; i < impl_->requests.size(); ++i) {
        if (!impl_->rows[i].pending_kind)
            continue;
        for (const auto& layer : impl_->requests[i].layers)
            layer.second->impl_->cache.adaptive->append_graph_tensors(impl_->width(i), result);
    }
    return result;
}
void Qsa::Graph::activate_ram_cache(std::size_t replay_growth) const {
    if (!impl_->adaptive)
        return;
    const auto manager = cuda::Executor::current().kv_memory();
    if (!manager)
        return;
    std::vector<cuda::QsaRamCache*> caches;
    std::unordered_map<int, std::size_t> directory_reserve;
    for (std::size_t i = 0; i < impl_->requests.size(); ++i) {
        // Verification can be a session's first graph. The staging owner
        // records whether this window supports the shared cache at capture.
        if (!(impl_->rows[i].pending_kind & 3) || (impl_->rows[i].pending_kind & 12))
            continue;
        for (const auto& layer : impl_->requests[i].layers) {
            auto* ram = layer.second->impl_->cache.adaptive->ram();
            if (ram && std::find(caches.begin(), caches.end(), ram) == caches.end()) {
                caches.push_back(ram);
                const auto [device, bytes] = ram->graph_cache_metadata();
                auto& total = directory_reserve[device];
                if (bytes > std::numeric_limits<std::size_t>::max() - total)
                    throw std::overflow_error("QSA directory budget overflow");
                total += bytes;
            }
        }
    }
    for (auto* ram : caches)
        ram->activate_graph_cache(manager, replay_growth, directory_reserve.at(ram->graph_cache_metadata().first));
}

std::pair<int, std::vector<const DenseTensor*>> Qsa::Graph::pending(std::int64_t tokens, std::int64_t offset) const {
    if (impl_->independent || impl_->requests.size() != 1)
        return {};
    int kind = 0;
    std::vector<const DenseTensor*> result;
    for (const auto& layer : impl_->requests.front().layers) {
        const auto& cache = layer.second->impl_->cache.adaptive;
        if (!cache)
            return {};
        const auto value = cache->device_graph_kind(tokens, offset);
        if (value < 1 || value > 3 || (kind && kind != value))
            return {};
        kind = value;
        cache->append_graph_tensors(tokens, result);
    }
    return {kind, std::move(result)};
}
void Qsa::Graph::prepare(std::size_t request_index, std::size_t qsa_index, const Tensor& positions) const {
    if (!impl_->admitted || !impl_->laid_out || !impl_->materialized)
        throw std::logic_error("QSA graph layout is not materialized");
    const auto& request = impl_->requests.at(request_index);
    const auto& layer = request.layers.at(qsa_index);
    const auto& row = impl_->rows.at(request_index);
    layer.first->prepare_graph(*layer.second, positions, row.capacity,
                               row.pending_kind ? impl_->width(request_index) : 0, row.pending_kind & 8);
}
void Qsa::Graph::prepare(std::size_t request_index, const Tensor& positions) const {
    if (!impl_->admitted || !impl_->laid_out || !impl_->materialized)
        throw std::logic_error("QSA graph layout is not materialized");
    if (positions.defined() && !positions.representation<DenseTensor>())
        throw std::invalid_argument("QSA positions must be dense");
    const auto history = positions.defined() ? positions.dense() : DenseTensor{};
    const auto& request = impl_->requests.at(request_index);
    const auto& row = impl_->rows.at(request_index);
    // Graph storage survives prefill and prefix restores. Rebuild pooled keys
    // on the first replay after either operation, even for a prewarmed window.
    if (!row.pending_kind && std::ranges::all_of(request.layers, [](const auto& layer) {
            const auto& cache = layer.second->impl_->cache;
            return layer.first->impl_->core.managed_memory(cache) ? cache.graph_prepared : cache.graph_keys.defined();
        }))
        return;
    const cuda::QsaTqCache* prepared_positions = nullptr;
    // Tail snapshots have independent owners across layers. Submit them as
    // one copy packet before any graph can consume the prepared state.
    cuda::RecurrentCopyBatch tail_copies(request.layers.size() > 1);
    std::optional<Device> prepared_device;
    std::optional<MfqCudaGuard> guard;
    try {
        for (const auto& layer : request.layers) {
            const auto device = layer.first->impl_->device;
            if (prepared_device != device) {
                guard.reset();
                if (device.is_cuda())
                    guard.emplace(device);
                prepared_device = device;
                prepared_positions = nullptr;
            }
            auto& cache = layer.second->impl_->cache;
            layer.first->impl_->core.prepare_graph(cache, history, row.capacity,
                                                   row.pending_kind ? impl_->width(request_index) : 0,
                                                   row.pending_kind & 8, prepared_positions);
            if (cache.adaptive) {
                prepared_positions = cache.adaptive.get();
                prepared_device = device;
            }
        }
    } catch (...) {
        // Prepared layers may restore their saved tails during recovery.
        tail_copies.flush();
        throw;
    }
    tail_copies.flush();
}

bool Qsa::supports_tree(const State&, std::int64_t) const noexcept { return false; }
std::vector<Tensor> Qsa::forward_tree_batch(std::span<const TreeRow>, bool, int, std::span<const Tensor>,
                                            Tensor*) const {
    throw std::logic_error("CUDA QSA tree verification is unavailable");
}
void Qsa::resolve_tree(State&, int) const { throw std::logic_error("CUDA QSA tree verification is unavailable"); }
} // namespace tyloi::ops
