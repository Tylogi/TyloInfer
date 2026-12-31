#include "qsa_ram_runtime_cases.h"
#include "engine/state/kv/qsa/session.h"
#include "qsa_capture_fixture.h"
#include "qsa_ram_runtime_budget.h"
#include "tests/qsa_reader_fixture.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/state/kv/offload.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/state/kv/qsa/ram_policy.h"
#include "engine/budget.h"
#include "engine/state/session/sessions.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace qsa_ram_runtime {

void graph_source_transaction() {
    namespace tq = tyloinfer::qsa;
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kUInt8),
               host = options.device(tyloi::tensor::kCPU).pinned_memory(true);
    auto payload = ::tyloi::cuda::zeros({128}, options),
         original = ::tyloi::cuda::zeros({int64_t(2 * sizeof(tq::RamBlockView))}, host);
    auto* records = original.data_ptr<tq::RamBlockView>();
    for (int id = 0; id < 2; ++id)
        records[id] = {
            {payload.data_ptr<std::uint8_t>() + id * 32, payload.data_ptr<std::uint8_t>() + id * 32 + 16, 4, 4},
            16,
            16,
            std::uint64_t(id + 5)};
    auto sources = original.to(options), images = ::tyloi::cuda::empty_like(original),
         ids = ::tyloi::cuda::empty({2}, host.dtype(tyloi::tensor::kInt32));
    auto flags = ::tyloi::cuda::zeros({16}, host.dtype(tyloi::tensor::kInt32)),
         saved = ::tyloi::cuda::zeros({1}, options.dtype(tyloi::tensor::kInt32)),
         backup = ::tyloi::cuda::empty_like(sources);
    auto selected_host = ::tyloi::cuda::empty({int64_t(2 * sizeof(tq::SelectedBlock))}, host);
    selected_host.data_ptr<tq::SelectedBlock>()[0] = {0, 15};
    selected_host.data_ptr<tq::SelectedBlock>()[1] = {1, 7};
    auto selected = selected_host.to(options);
    ids.data_ptr<std::int32_t>()[0] = 0;
    ids.data_ptr<std::int32_t>()[1] = 1;
    const auto map = [](const auto& tensor) {
        void* result = nullptr;
        TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&result, tensor.data_ptr(), 0));
        return result;
    };
    auto* mapped_ids = static_cast<std::int32_t*>(map(ids));
    auto* mapped_images = static_cast<tq::RamBlockView*>(map(images));
    auto* mapped_flags = static_cast<std::uint32_t*>(map(flags));
    auto* control = flags.data_ptr<std::uint32_t>();
    const auto stream = mfq_current_cuda_stream();
    const auto publish = [&] {
        TYLOINFER_CUDA_CHECK(cudaError_t(
            tq::tq_publish_ram_graph(sources.data_ptr<tq::RamBlockView>(), 2, mapped_ids, mapped_images, mapped_flags,
                                     backup.data_ptr<tq::RamBlockView>(), saved.data_ptr<std::uint32_t>(), 2, stream)));
    };
    const auto restore = [&] {
        TYLOINFER_CUDA_CHECK(cudaError_t(tq::tq_restore_ram_graph(sources.data_ptr<tq::RamBlockView>(), mapped_ids,
                                                                  backup.data_ptr<tq::RamBlockView>(),
                                                                  saved.data_ptr<std::uint32_t>(), 2, stream)));
        auto current = sources.to(tyloi::tensor::kCPU).contiguous();
        if (std::memcmp(current.data_ptr(), original.data_ptr(), original.nbytes()))
            throw std::runtime_error("SSD graph did not restore its exact source descriptors");
    };
    images.copy_(original);
    for (int id = 0; id < 2; ++id)
        images.data_ptr<tq::RamBlockView>()[id].image.key = payload.data_ptr<std::uint8_t>() + 64 + id * 16;
    control[tq::RamGraphReady] = 1;
    control[tq::RamGraphImages] = 2;
    publish();
    auto current = sources.to(tyloi::tensor::kCPU).contiguous();
    if (std::memcmp(current.data_ptr(), images.data_ptr(), images.nbytes()))
        throw std::runtime_error("SSD graph did not publish its immutable images");
    // Cancellation after publication cannot erase the device-owned rollback count.
    control[tq::RamGraphReady] = 2;
    restore();
    for (int invalid : {0, 1, 2}) {
        images.copy_(original);
        control[tq::RamGraphError] = 0;
        control[tq::RamGraphReady] = invalid == 2 ? 2 : 1;
        control[tq::RamGraphImages] = invalid == 1 ? 3 : 2;
        if (!invalid)
            ++images.data_ptr<tq::RamBlockView>()[1].generation;
        selected.copy_(selected_host.to(options));
        publish();
        TYLOINFER_CUDA_CHECK(cudaError_t(tq::tq_cancel_ram_graph_selection(selected.data_ptr<tq::SelectedBlock>(), 2,
                                                                           saved.data_ptr<std::uint32_t>(), stream)));
        restore();
        auto masks = selected.to(tyloi::tensor::kCPU).contiguous();
        for (int at = 0; at < 2; ++at)
            if (masks.data_ptr<tq::SelectedBlock>()[at].token_mask)
                throw std::runtime_error("SSD graph cancellation retained an active selection");
        if (invalid != 2 && !control[tq::RamGraphError])
            throw std::runtime_error("SSD graph accepted an invalid source generation or count");
    }
    std::cout
        << "SSD Graph publication, exact rollback after cancellation, generation/count rejection and safe masks PASS\n";
}
// Reserving a second layer halves the first layer's share without changing its live graph.
static auto reserve_layer(const tyloi::tensor::TensorOptions& options) {
    auto layer = std::make_unique<tyloi::cuda::QsaTqCache>(64, 6, 2, 63, 1, 4, 64, options, false, 16);
    layer->preallocate_context();
    return layer;
}

void ram_pressure_retained_graph() {
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    tyloi::memory::KvOptions policy;
    policy.placement = "ram";
    policy.budget_policy = true;
    policy.ram_limit_set = true;
    policy.ram_limit = 18 << 20;
    executor.init_kv(policy, true);
    constexpr int prompt = 8192, heads = 6, kh = 2, width = 63, iw = 4, n = 4;
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32),
               h = f.dtype(tyloi::tensor::kFloat16);
    tyloi::cuda::QsaTqCache cache(prompt + 64, heads, kh, width, 1, iw, 64, f, false, 16, {}, false);
    const auto pool = [](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
    const auto prefill = [&] {
        auto values = ::tyloi::cuda::full({1, prompt, kh, width}, .03125, f);
        auto q = ::tyloi::cuda::zeros({1, heads, prompt, width}, h), iq = ::tyloi::cuda::zeros({1, prompt, 1, iw}, f),
             raw = ::tyloi::cuda::zeros({1, prompt, iw}, f);
        auto position = ::tyloi::cuda::arange(0, prompt, f.dtype(tyloi::tensor::kInt64)).reshape({1, prompt});
        auto gate = ::tyloi::cuda::zeros({1, prompt, heads, width}, h);
        cache.forward(q, values, values, iq, raw, position, pool, false, gate);
        cache.wait();
    };
    prefill();
    auto q = ::tyloi::cuda::zeros({1, heads, n, width}, h), kv = ::tyloi::cuda::full({1, n, kh, width}, .03125, f);
    auto iq = ::tyloi::cuda::zeros({1, n, 1, iw}, f), raw = ::tyloi::cuda::zeros({1, n, iw}, f);
    auto position = ::tyloi::cuda::zeros({1, n}, f.dtype(tyloi::tensor::kInt64)),
         gate = ::tyloi::cuda::zeros({1, n, heads, width}, h), out = ::tyloi::cuda::empty({n, heads, width}, h);
    tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
    std::unique_ptr<tyloi::cuda::QsaTqCache> pressure;
    for (int iteration = 0; iteration < 4; ++iteration) {
        if (iteration == 3) {
            pressure.reset();
            cache.reset();
            cache.release_idle();
            prefill();
        }
        const auto start = cache.position();
        position.copy_(::tyloi::cuda::arange(start, start + n, position.options()).reshape({1, n}));
        if (iteration == 1) {
            pressure = reserve_layer(f);
            cache.wait();
            const auto usage = cache.stats();
            const auto state = cache.capture_session(start);
            std::array<std::size_t, 4> tiers{};
            for (const auto& block : state->kv->blocks)
                ++tiers[unsigned(block.tier)];
            if (!tiers[0] || !tiers[1] || !tiers[2] || tiers[3] || usage.resident_bytes > 9 << 20)
                throw std::runtime_error("RAM-only pressure did not retain three encoded tiers without SSD");
        }
        cache.prepare_decode_tokens(n, true);
        if (!window.valid())
            qsa_test::capture(window,
                              [&] { cache.forward_pending_graph(q, kv, kv, iq, raw, position, gate, out, pool); });
        window.run();
        cache.advance_graph(n);
        const auto actual = out.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32).contiguous();
        for (int64_t i = 0; i < actual.numel(); ++i)
            if (std::abs(actual.data_ptr<float>()[i] - .015625f) > .001f)
                throw std::runtime_error("Retained RAM Graph lost its dynamic compact layout after quantization");
    }
    std::cout
        << "RAM-only16/8/4 pressure, no SSD, retained M4 Graph across slot shrink and idle metadata release PASS\n";
}

void restore_reservation_and_idle_release() {
    namespace tq = tyloinfer::qsa;
    constexpr int count = 1024;
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kUInt8);
    const auto make_state = [](int rows) {
        tq::RamKvSnapshot result;
        const auto bytes =
            ((2 * rows + (rows + 1) / 2 + (3 * rows + 7) / 8 + 3) & ~std::size_t(3)) + std::size_t(rows) * 128;
        for (int id = 0; id < count; ++id) {
            auto data = std::make_shared<std::vector<std::uint8_t>>(2 * bytes, std::uint8_t(id));
            auto image = std::make_shared<tyloi::encoding::qsa::RamKvImage>();
            image->owner = data;
            image->key = data->data();
            image->value = data->data() + bytes;
            image->key_bytes = image->value_bytes = bytes;
            image->key_bits = image->value_bits = 4;
            result.blocks.push_back(
                {image, {}, {2 * bytes, 2 * bytes, 2 * bytes}, std::uint64_t(id + 1), {}, tq::RamKvTier::Tq4});
        }
        return result;
    };
    auto first_state = make_state(32), second_state = make_state(64);
    const auto bytes = [](const auto& state) { return state.blocks.size() * state.blocks.front().image->bytes(); };
    const auto total = bytes(first_state) + bytes(second_state);
    auto first_live = ::tyloi::cuda::zeros({count, int64_t(sizeof(tq::TqBlockView))}, options),
         second_live = ::tyloi::cuda::zeros_like(first_live);
    const auto unexpected_codec = [](const auto&, const auto&) -> std::vector<tyloi::encoding::qsa::MicroblockImage> {
        throw std::runtime_error("Unpressured restore unexpectedly invoked the codec");
    };
    tyloi::cuda::QsaRamCache first(count, 32, 16, 4, options, first_live, false, "", unexpected_codec);
    tyloi::cuda::QsaRamCache second(count, 64, 16, 4, options, second_live, false, "", unexpected_codec);
    auto idle_live = ::tyloi::cuda::zeros_like(first_live);
    tyloi::cuda::QsaRamCache unused(count, 32, 16, 4, options, idle_live, false, "", unexpected_codec);
    // Enough for the two active layers. Dividing by an unused third cache
    // would incorrectly quantize/spill the larger layer during restore.
    const auto device = mfq_current_cuda_device();
    BoundBudget bound;
    auto& reservations = bound.sessions.reservations;
    {
        auto a = first.reserve_restore(first_state), b = second.reserve_restore(second_state);
        first.restore(first_state, false);
        if (reservations.empty() || reservations.front() < tq::ram_kv_reclaim_bytes(0, 0, total))
            throw std::runtime_error("Prefix restore reserved only the first layer instead of all incoming geometry");
        second.restore(second_state, false);
        if (first.memory().payload != bytes(first_state) || second.memory().payload != bytes(second_state))
            throw std::runtime_error("Unpressured multi-layer restore dropped incoming KV");
    }
    first.truncate(0);
    second.truncate(0);
    // Production model construction and request execution use different host
    // threads. Cleanup must follow the cache owner, not thread-local lookup.
    const auto model_stream = mfq_get_current_cuda_stream();
    std::exception_ptr error;
    std::thread cleanup([&] {
        try {
            MfqCudaGuard guard(device);
            MfqCudaStreamGuard stream_guard(model_stream);
            first.release_idle();
            second.release_idle();
        } catch (...) {
            error = std::current_exception();
        }
    });
    cleanup.join();
    if (error)
        std::rethrow_exception(error);
    if (first.memory().payload || second.memory().payload || first.memory().allocated > total / 2 + (1 << 20))
        throw std::runtime_error("Idle reset retained completed KV image readers");
    const auto check_released = [&] {
        int sentinel = 0;
        bound.budget.share_ram(&sentinel, 1);
        if (reservations.empty() || reservations.back() != 1)
            throw std::runtime_error("Reset retained an expert RAM reservation");
        bound.budget.share_ram(&sentinel, 0);
    };
    check_released();
    try {
        auto pending = first.reserve_restore(first_state);
        throw std::runtime_error("Expected interrupted restore");
    } catch (const std::runtime_error&) {
    }
    check_released();
    std::cout << "All-layer prefix reservation with different geometry, unused cache excluded, interrupted restore and "
                 "cross-thread idle KV release PASS\n";
}

void fragmented_ram_capacity(const std::string& directory, bool foreground) {
    namespace tq = tyloinfer::qsa;
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    tyloi::memory::KvOptions policy;
    policy.placement = "ram";
    policy.budget_policy = true;
    policy.ram_limit_set = true;
    policy.ram_limit = 27 << 20;
    executor.init_kv(policy, true);
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_get_stream_from_pool();
    const MfqCudaStreamGuard guard(stream);
    constexpr int rows = 32, blocks = 2048, count = 16;
    const std::size_t part =
        ((2 * rows + (rows + 1) / 2 + (3 * rows + 7) / 8 + 3) & ~std::size_t(3)) + std::size_t(rows) * 128;
    tq::RamKvSnapshot state;
    state.blocks.resize(blocks);
    for (int id = 0; id < blocks; ++id) {
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->key_bytes = backing->value_bytes = part;
        backing->key_bits = backing->value_bits = 4;
        backing->tier = tq::RamKvTier::Tq4;
        tyloi::test::reader(*backing).read_range = [id, part](auto, auto) {
            return std::vector<std::uint8_t>(part * 2, std::uint8_t(id));
        };
        auto& block = state.blocks[id];
        block.backing = backing;
        block.bytes.fill(part * 2);
        block.access = id + 1;
        block.tier = tq::RamKvTier::Tq4;
    }
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kUInt8);
    auto live = ::tyloi::cuda::zeros({blocks, int64_t(sizeof(tq::TqBlockView))}, options);
    const auto fixture = [](const auto& input, const auto&) { return input; };
    tyloi::cuda::QsaRamCache cache(blocks, rows, count, 4, options, live, true, directory, fixture);
    cache.restore(state, true);
    cache.wait();
    const auto before = cache.memory();
    std::vector<const std::uint8_t*> old_keys(blocks);
    std::vector<std::uint64_t> generations(blocks);
    {
        const auto snapshot = cache.snapshot(blocks);
        for (int id = 0; id < blocks; ++id) {
            if (!snapshot->blocks[id].image)
                throw std::runtime_error("Fragmentation fixture could not admit all images before pressure");
            old_keys[id] = snapshot->blocks[id].image->key;
            generations[id] = snapshot->blocks[id].generation;
        }
    }
    std::vector<double> hits(blocks);
    for (int id = 0; id < blocks; id += 2)
        hits[id] = 1;
    // Pressure can arrive between observations. Force wait() to perform the first
    // eviction itself, without depending on a background worker winning the race.
    if (foreground)
        cache.observe(hits, 10000);
    auto pressure = reserve_layer(options.dtype(tyloi::tensor::kFloat32));
    if (!foreground)
        cache.observe(hits, 10000);
    cache.wait();
    const auto after = cache.memory();
    if (after.allocated >= before.allocated * 9 / 10 || after.payload < blocks / 2 * part * 2)
        throw std::runtime_error(
            "Fragmented pinned RAM did not release physical slabs while retaining hot KV: before=" +
            std::to_string(before.allocated) + " after=" + std::to_string(after.allocated) +
            " payload=" + std::to_string(after.payload));
    std::size_t moved = 0;
    {
        const auto snapshot = cache.snapshot(blocks);
        for (int id = 0; id < blocks; id += 2) {
            const auto& block = snapshot->blocks[id];
            if (!block.image || block.generation != generations[id] || block.image->key[0] != std::uint8_t(id))
                throw std::runtime_error("RAM compaction changed a hot image or its generation");
            moved += block.image->key != old_keys[id];
        }
    }
    if (!moved)
        throw std::runtime_error("Pinned fragmentation regression did not exercise relocation");
    cache.prepare();
    std::vector<tq::SelectedBlock> selection(count);
    for (int i = 0; i < count; ++i)
        selection[i] = {i * 2, 15};
    auto selected = ::tyloi::cuda::empty({count, int64_t(sizeof(tq::SelectedBlock))}, options);
    TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(selected.data_ptr(), selection.data(),
                                         selection.size() * sizeof(tq::SelectedBlock), cudaMemcpyHostToDevice,
                                         mfq_current_cuda_stream()));
    auto staged = cache.stage(selected, 1, count, live, {}, blocks * 4, 0, true);
    std::vector<tq::TqBlockView> views(count);
    TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(views.data(), staged.data_ptr(), views.size() * sizeof(tq::TqBlockView),
                                         cudaMemcpyDeviceToHost, mfq_current_cuda_stream()));
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    for (int i = 0; i < count; ++i) {
        std::vector<std::uint8_t> bytes(part);
        TYLOINFER_CUDA_CHECK(cudaMemcpy(bytes.data(), views[i].key, bytes.size(), cudaMemcpyDeviceToHost));
        if (!std::all_of(bytes.begin(), bytes.end(), [&](auto b) { return b == std::uint8_t(i * 2); }))
            throw std::runtime_error("GPU source descriptors retained a relocated RAM address");
    }
    cache.truncate(0);
    cache.release_idle();
    std::cout << "Fragmented pinned KV: physical slab release, hot LRU/version preservation and GPU address "
                 "publication PASS\n";
}
void ssd_kv_preserves_expert_ram(const std::string& directory) {
    namespace tq = tyloinfer::qsa;
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    constexpr std::size_t shared_ram_cap = 4 << 20;
    constexpr int rows = 32, blocks = 2048;
    const auto part =
        ((2 * rows + (rows + 1) / 2 + (3 * rows + 7) / 8 + 3) & ~std::size_t(3)) + std::size_t(rows) * 128;
    tq::RamKvSnapshot state;
    state.blocks.resize(blocks);
    for (int id = 0; id < blocks; ++id) {
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->key_bytes = backing->value_bytes = part;
        backing->key_bits = backing->value_bits = 4;
        backing->tier = tq::RamKvTier::Tq4;
        tyloi::test::reader(*backing).read_range = [id, part](std::size_t, std::size_t) {
            return std::vector<std::uint8_t>(2 * part, std::uint8_t(id));
        };
        auto& block = state.blocks[id];
        block.backing = std::move(backing);
        block.bytes = {2 * part, 2 * part, 2 * part};
        block.access = id + 1;
        // The prefix is already an SSD-backed checkpoint. Make that placement
        // explicit instead of relying on host-pressure heuristics to evict a
        // 16 MiB fixture on machines with different free RAM.
        block.tier = tq::RamKvTier::Ssd;
    }
    BoundBudget bound;
    auto& reservations = bound.sessions.reservations;
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kUInt8);
    auto live = ::tyloi::cuda::zeros({blocks + 128, int64_t(sizeof(tq::TqBlockView))}, options);
    // append() accepts canonical inputs through its encoder. These fixture
    // bytes are already TQ4; real encoding is covered by the numeric tests.
    const auto encoded_fixture = [](const auto& images, const auto& precision) {
        for (const auto& image : images)
            if (image.key_bits != 4 || image.value_bits != 4)
                throw std::runtime_error("TQ4 placement unexpectedly changed encoding");
        for (const auto& p : precision)
            if (p.key_bits != 4 || p.value_bits != 4)
                throw std::runtime_error("TQ4 placement requested another precision");
        return images;
    };
    tyloi::cuda::QsaRamCache cache(blocks + 128, rows, 16, 4, options, live, true, directory, encoded_fixture);
    cache.restore(state, true);
    cache.wait();
    const auto usage = cache.memory();
    if (!usage.tokens[3] || usage.payload > shared_ram_cap || usage.disk)
        throw std::runtime_error("SSD prefix did not preserve cold backing within spare RAM");
    const auto image = cache.reconstruction_image(7);
    if (image.key != std::vector<std::uint8_t>(part, 7) || image.value != image.key)
        throw std::runtime_error("Cold KV placement changed its original bytes");
    tyloi::encoding::qsa::MicroblockImage appended;
    appended.key.resize(part, 19);
    appended.value = appended.key;
    appended.key_bits = appended.value_bits = 4;
    cache.append(std::vector<tyloi::encoding::qsa::MicroblockImage>(128, appended), (blocks + 128) * 4, false);
    cache.wait();
    if (!reservations.empty())
        throw std::runtime_error("SSD-backed KV restore/growth displaced RAM experts");
    // Sharing a worker with a RAM-only layer must reserve only that layer's
    // target, even while the SSD-backed layer has a much larger context.
    auto ram_state = state;
    ram_state.blocks.resize(64);
    auto ram_live = ::tyloi::cuda::zeros({64, int64_t(sizeof(tq::TqBlockView))}, options);
    {
        tyloi::cuda::QsaRamCache ram(64, rows, 16, 4, options, ram_live, false, "", encoded_fixture);
        ram.restore(ram_state, false);
        ram.wait();
        // Existing shared pinned pages can cover this small RAM-only target
        // without requesting another expert reservation.
        if (ram.memory().payload != 64 * 2 * part ||
            std::any_of(reservations.begin(), reservations.end(), [](auto n) { return n > 4 << 20; }))
            throw std::runtime_error("Mixed RAM/SSD layers reserved expert RAM for spillable KV");
        ram.truncate(0);
        ram.release_idle();
    }
    cache.truncate(0);
    cache.release_idle();
    std::cout << "SSD KV restore/growth retains RAM experts, exact cold read and mixed RAM-only reservation PASS\n";
}

} // namespace qsa_ram_runtime
