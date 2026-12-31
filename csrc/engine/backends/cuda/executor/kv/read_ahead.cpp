#include "read_ahead.h"

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/tensor/pinned_copy.h"
#include "engine/error.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda {
namespace {

std::size_t aligned(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - 15)
        throw std::overflow_error("KV staging alignment overflow");
    return (bytes + 15) & ~std::size_t{15};
}

} // namespace

struct KvReadAhead::Impl {
    std::span<const Planes> layers;
    DecodeWindow* window;
    std::shared_ptr<SideBranch> branch;
    StreamHandle compute;
    std::array<tensor::DenseTensor, 2> slots;
    std::size_t next_slot = 0, pending_layer = 0;
    std::optional<SideBranch::Scope> copy;
    Planes pending;
};

KvReadAhead::KvReadAhead(tensor::Device device, std::span<const Planes> layers) {
    auto* window = DecodeWindow::recording();
    if (!window || layers.empty())
        return;
    std::size_t slot_bytes = 0;
    for (const auto& layer : layers) {
        std::size_t used = 0;
        for (const auto& plane : layer) {
            if (!plane.is_cpu() || !plane.is_pinned() || !plane.is_contiguous())
                throw std::invalid_argument("KV read-ahead requires contiguous pinned backing");
            used = aligned(used);
            constexpr auto capacity_limit = std::size_t(std::numeric_limits<std::int64_t>::max());
            if (used > capacity_limit || plane.nbytes() > capacity_limit - used)
                throw std::overflow_error("KV staging exceeds tensor limits");
            used += plane.nbytes();
        }
        slot_bytes = std::max(slot_bytes, used);
    }
    if (!slot_bytes)
        return;

    auto state = std::make_unique<Impl>();
    state->layers = layers;
    state->window = window;
    state->compute = current_stream(device.index);
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kUInt8);
    try {
        for (auto& slot : state->slots)
            slot = cuda::empty({std::int64_t(slot_bytes)}, options);
    } catch (const engine::ResourceExhausted&) {
        return;
    }
    static const char identity = 0;
    state->branch = window->workspace<SideBranch>(&identity, [&] {
        const DeviceGuard guard(device.index);
        return std::make_shared<SideBranch>(device.index);
    });
    auto pool = state->branch->pool();
    window->prepare_branch_stream(state->branch->stream(), pool);
    state->branch->retain_pool(pool);
    impl_ = std::move(state);
    submit_next(0);
}

KvReadAhead::~KvReadAhead() = default;

void KvReadAhead::submit_next(std::size_t first) {
    auto& state = *impl_;
    while (first < state.layers.size() && state.layers[first].empty())
        ++first;
    state.pending_layer = first;
    if (first == state.layers.size())
        return;
    const auto& sources = state.layers[first];
    const auto& slot = state.slots[state.next_slot];
    std::size_t offset = 0;
    state.pending.reserve(sources.size());
    for (const auto& input : sources) {
        offset = aligned(offset);
        state.pending.emplace_back(
            slot.storage(), tensor::make_contiguous_view(nullptr, input.sizes(), input.scalar_type(), slot.device()),
            offset);
        offset += input.nbytes();
    }
    state.copy.emplace(*state.branch, state.compute);
    state.copy->submit([&](const StreamHandle&) -> tensor::DenseTensor {
        copy_pinned_batch(state.pending, sources);
        return {};
    });
}

KvReadAhead::Planes KvReadAhead::take(std::size_t layer) {
    if (!impl_ || layer < impl_->pending_layer)
        return {};
    auto& state = *impl_;
    if (layer != state.pending_layer || !state.copy)
        throw std::logic_error("KV read-ahead consumed out of order");
    state.window->mark(int(layer), "kv_copy_wait_begin");
    state.copy->join(state.slots[state.next_slot]);
    state.window->mark(int(layer), "kv_copy_wait_end");
    state.copy.reset();
    state.next_slot ^= 1;
    auto ready = std::exchange(state.pending, {});
    submit_next(layer + 1);
    return ready;
}

} // namespace tyloi::cuda
