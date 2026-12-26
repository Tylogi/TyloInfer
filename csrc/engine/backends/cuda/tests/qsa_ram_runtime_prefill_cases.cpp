#include "qsa_ram_runtime_cases.h"
#include "qsa_capture_fixture.h"
#include "qsa_ram_runtime_budget.h"
#include "tests/qsa_reader_fixture.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/executor/qsa/prefill_archive.h"
#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/state/kv/offload.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/state/kv/qsa/ram_policy.h"
#include "engine/tensor/encoding/qsa/tq_cpu.h"
#include "engine/memory/budget.h"
#include "engine/memory/operation_timing.h"
#include "engine/state/session/sessions.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace qsa_ram_runtime {

void prefill_pinning() {
    namespace tq = tyloinfer::qsa;
    const auto model_stream = mfq_get_stream_from_pool();
    const MfqCudaStreamGuard stream_guard(model_stream);
    BoundBudget bound;
    const auto device = mfq_current_cuda_device();
    const auto stream = mfq_current_cuda_stream();
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8);
    {
        constexpr std::int64_t bytes = 513;
        auto source = tyloi::cuda::empty({bytes}, options);
        tyloi::cuda::QsaPrefillArchive archive;
        std::mutex mutex;
        std::unique_lock lock(mutex);
        std::vector<std::size_t> reservations;
        const auto admit = [&](std::size_t pending) {
            if (lock.owns_lock())
                throw std::runtime_error("QSA archive admitted growth under its lock");
            reservations.push_back(pending);
            bound.budget.reserve_host_pinning(tyloi::Device(tyloi::kCUDA, device), pending);
        };
        const auto copy = [&](const auto& destination, int value) {
            TYLOINFER_CUDA_CHECK(cudaMemsetAsync(source.data_ptr(), value, bytes, stream));
            TYLOINFER_CUDA_CHECK(
                cudaMemcpyAsync(destination.data_ptr(), source.data_ptr(), bytes, cudaMemcpyDeviceToHost, stream));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        };
#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
        const auto before = tyloi::cuda::tensor_host_bytes.load();
#endif
        auto reader = archive.acquire(bytes, options, lock, admit);
        copy(reader, 0x35);
        lock.unlock();
        lock.lock();
        auto writer = archive.acquire(bytes, options, lock, admit);
        copy(writer, 0x94);
        lock.unlock();
        const auto filled = [](const auto& tensor, std::uint8_t value) {
            const auto* data = tensor.template data_ptr<std::uint8_t>();
            return std::all_of(data, data + tensor.nbytes(), [&](auto byte) { return byte == value; });
        };
        if (reader.data_ptr() == writer.data_ptr() || !filled(reader, 0x35) || !filled(writer, 0x94))
            throw std::runtime_error("QSA prefill archive overwrote a retained CPU reader");
#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
        if (tyloi::cuda::tensor_host_bytes.load() != before + 2 * bytes)
            throw std::runtime_error("QSA prefill archive did not account for both live images");
#endif
        const auto reused_address = writer.data_ptr();
        reader = {};
        writer = {};
        lock.lock();
        auto reused = archive.acquire(bytes / 2, options, lock, admit);
        if (reused.data_ptr() != reused_address || !filled(reused, 0x94) ||
            reservations != std::vector<std::size_t>{bytes, bytes})
            throw std::runtime_error("QSA prefill archive readmitted existing capacity");
#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
        if (tyloi::cuda::tensor_host_bytes.load() != before + bytes)
            throw std::runtime_error("QSA prefill archive retained retired storage");
#endif
    }
    {
        constexpr int capacity = 16, rows = 4;
        constexpr std::size_t plane = ((3 * rows + 3) & ~std::size_t(3)) + rows * 256;
        constexpr auto stride = 2 * ((plane + 15) & ~std::size_t(15));
        constexpr auto slab_bytes = ((1ULL << 20) / stride) * stride;
        auto live = tyloi::cuda::zeros({capacity, static_cast<std::int64_t>(sizeof(tq::TqBlockView))}, options);
        tyloi::cuda::QsaRamCache cache(capacity, rows, 4, 8, options, live, false, {}, {}, false);
        tq::MicroblockImage image;
        image.key.assign(plane, 0x35);
        image.value.assign(plane, 0x94);
        image.key_bits = image.value_bits = tq::affine8_tag;
        const auto before = cache.memory().allocated;
        cache.append({image, image}, 0);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        cache.wait();
        const auto after = cache.memory().allocated;
        constexpr auto publication_bytes = 2 * (sizeof(std::int32_t) + sizeof(tq::RamBlockView));
        if (after - before != slab_bytes + publication_bytes)
            throw std::runtime_error("QSA prefill did not allocate one physical affine slab and descriptor packet");
        cache.append({image, image}, 8);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        cache.wait();
        if (cache.memory().allocated != after || cache.stats().blocks != 4)
            throw std::runtime_error("QSA prefill did not reuse the slab and publication capacity");
        constexpr auto record_capacity = ((1ULL << 20) / sizeof(tq::RamKvReadInto)) * sizeof(tq::TqBlockView);
        const auto stage = cache.stage_prefill(4);
        constexpr auto ring_bytes = 2 * ((8ULL << 20) + record_capacity);
        if (!stage || cache.memory().allocated != after + ring_bytes)
            throw std::runtime_error("QSA prefill ring physical allocation was not accounted once");
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        cache.wait();
        if (!cache.stage_prefill(4) || cache.memory().allocated != after + ring_bytes)
            throw std::runtime_error("QSA prefill ring failed to reuse its pinned packets");
    }
    {
        namespace timing = tyloi::engine::memory_timing;
        constexpr int blocks = 2, rows = 4, capacity = 16;
        constexpr std::size_t fp16 = rows * 512, affine = ((3 * rows + 3) & ~3) + rows * 256;
        const auto live = tyloi::cuda::zeros({capacity, static_cast<std::int64_t>(sizeof(tq::TqBlockView))}, options);
        tyloi::cuda::QsaRamCache cache(capacity, rows, 4, 8, options, live, false, {}, {}, false);
        tq::RamKvSnapshot checkpoint;
        unsigned reads = 0;
        tq::MicroblockImage source;
        source.key.assign(fp16, 0);
        source.value = source.key;
        source.key_bits = source.value_bits = 0;
        source.key[1] = 0x3c;
        source.value[3] = 0xbc;
        const auto expected = tq::CpuTqBlockFitter(source, rows, 1).image({8, 8});
        for (int id = 0; id < blocks; ++id) {
            auto backing = std::make_shared<tq::RamKvBacking>();
            backing->key_bytes = backing->value_bytes = fp16;
            backing->key_bits = backing->value_bits = 0;
            backing->tier = tq::RamKvTier::Fp16;
            qsa_test::reader(*backing).read_range = [&](std::size_t, std::size_t bytes) {
                if (bytes != 2 * fp16)
                    throw std::runtime_error("QSA restore read an unexpected extent");
                ++reads;
                auto data = source.key;
                data.insert(data.end(), source.value.begin(), source.value.end());
                return data;
            };
            checkpoint.blocks.push_back({{}, backing, {2 * fp16, 2 * affine, 2 * affine}, 0, 0, tq::RamKvTier::Ssd});
        }
        const auto admissions = [] {
            return timing::counters[static_cast<std::size_t>(timing::Operation::pin_admission)].calls.load();
        };
        const auto before = admissions();
        cache.restore(checkpoint, true);
        auto retained = cache.snapshot(blocks);
        if (admissions() != before + 2 || reads != blocks)
            throw std::runtime_error("QSA restore must admit one new source slab and one new affine destination slab");
        cache.restore(checkpoint, true);
        const auto reused = cache.snapshot(blocks);
        if (admissions() != before + 2 || reads != 2 * blocks)
            throw std::runtime_error("QSA restore readmitted free slots in existing slabs");
        for (int id = 0; id < blocks; ++id) {
            const auto& old = retained->blocks[id].image;
            const auto& next = reused->blocks[id].image;
            const auto correct = [&](const auto& actual) {
                return actual && actual->key_bits == tq::affine8_tag && actual->value_bits == tq::affine8_tag &&
                       actual->key_bytes == expected.key.size() && actual->value_bytes == expected.value.size() &&
                       std::equal(expected.key.begin(), expected.key.end(), actual->key) &&
                       std::equal(expected.value.begin(), expected.value.end(), actual->value);
            };
            if (!correct(old) || !correct(next) || old->key == next->key)
                throw std::runtime_error("QSA restore changed its affine reference or reused a live reader's slot");
        }
    }
    {
        namespace timing = tyloi::engine::memory_timing;
        constexpr int rows = 8, blocks = tq::RamPressureConfig{}.quantize_tokens / 4;
        constexpr std::size_t affine = ((3 * rows + 3) & ~3) + rows * 256;
        constexpr std::size_t uniform_tq4 = ((2 * rows + (rows + 1) / 2 + 3) & ~3) + rows * 128;
        const auto live = tyloi::cuda::zeros({2 * blocks, static_cast<std::int64_t>(sizeof(tq::TqBlockView))}, options);
        tq::MicroblockImage input;
        input.key.assign(affine, 0x35);
        input.value.assign(affine, 0x94);
        tq::MicroblockImage expected;
        expected.key.assign(uniform_tq4, 0xab);
        expected.value.assign(uniform_tq4, 0xcc);
        expected.key_bits = expected.value_bits = 4;
        expected.key_state_bits = expected.value_state_bits = 14;
        const auto admissions = [] {
            return timing::counters[static_cast<std::size_t>(timing::Operation::pin_admission)].calls.load();
        };
        const auto before = admissions();
        std::size_t encoded = 0;
        tyloi::cuda::QsaRamCache cache(
            2 * blocks, rows, 4, 4, options, live, false, {}, [&](const auto& images, const auto& precision) {
                if (admissions() != before + 2 || images.size() != blocks || precision.size() != blocks ||
                    images.front().key != input.key || images.back().value != input.value)
                    throw std::runtime_error(
                        "QSA background codec did not receive admitted destination slots and intact sources");
                encoded += images.size();
                return std::vector<tq::MicroblockImage>(images.size(), expected);
            });
        cache.append(std::vector<tq::MicroblockImage>(blocks, input), 0, true);
        if (admissions() != before + 1)
            throw std::runtime_error("QSA codec worker grew pinned memory without the foreground");
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        cache.wait();
        if (cache.stats().blocks_per_tier[5]) {
            // The first worker may still have seen the append's GPU reader.
            cache.observe({}, 4 * blocks);
            cache.wait();
        }
        const auto stats = cache.stats();
        if (admissions() != before + 2 || encoded != blocks || stats.blocks_per_tier[0] != blocks ||
            stats.blocks_per_tier[5] || stats.resident_bytes != blocks * 2 * uniform_tq4)
            throw std::runtime_error("QSA codec did not retry a complete batch with actual encoded lengths");
        const auto output = cache.reconstruction_image(blocks - 1);
        if (output.key != expected.key || output.value != expected.value || output.key_bits != 4 ||
            output.value_state_bits != 14)
            throw std::runtime_error("QSA prepared codec slots changed the output bytes or precision");
    }
    {
        namespace timing = tyloi::engine::memory_timing;
        constexpr int rows = 12, batch = tq::RamPressureConfig{}.quantize_tokens / 4, blocks = 2 * batch;
        constexpr std::size_t affine = ((3 * rows + 3) & ~3) + rows * 256;
        constexpr std::size_t resident = 2 * affine * blocks;
        constexpr std::size_t lower = resident - 2 * batch * (affine - rows * 128);
        constexpr char name[] = "TYLOINFER_QSA_RAM_BUDGET_BYTES";
        struct RestoreCap {
            const char* name;
            std::string saved;
            ~RestoreCap() { setting(name, saved); }
        };
        const auto* saved = tyloi::cuda::env_lookup(name);
        const RestoreCap restore{name, saved ? saved : ""};
        setting(name, "0");
        // Workers and their pinned pools are keyed by the actual CUDA stream.
        // Use a new stream so a previous fixture cannot supply TQ4 slots.
        const auto isolated = std::make_shared<tyloi::cuda::Stream>(device);
        const tyloi::cuda::StreamGuard isolated_scope({device, isolated->get(), isolated});
        const auto live = tyloi::cuda::zeros({blocks, static_cast<std::int64_t>(sizeof(tq::TqBlockView))}, options);
        tq::MicroblockImage input;
        input.key.assign(affine, 0x35);
        input.value.assign(affine, 0x94);
        tyloi::cuda::QsaRamCache cache(blocks, rows, 4, 8, options, live, false, {},
                                       [](const auto&, const auto&) -> std::vector<tq::MicroblockImage> {
                                           throw std::runtime_error(
                                               "QSA codec used a maintenance budget that had already changed");
                                       });
        cache.append(std::vector<tq::MicroblockImage>(blocks, input), 0);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(isolated->get()));
        cache.wait();
        const auto& calls = timing::counters[static_cast<std::size_t>(timing::Operation::pin_admission)].calls;
        const auto before = calls.load();
        // The worker begins from the low budget queued by observe. The request
        // thread must recheck the current budget before allocating its slots.
        setting(name, std::to_string(lower));
        cache.observe({}, 4 * blocks);
        setting(name, "0");
        cache.wait();
        const auto stats = cache.stats();
        const auto output = cache.reconstruction_image(blocks - 1);
        if (calls.load() != before || stats.resident_bytes != resident || stats.demotions || output.key != input.key ||
            output.value != input.value || output.key_bits != tq::affine8_tag)
            throw std::runtime_error("QSA stale maintenance demand changed pinned slots or source KV");
    }
    std::cout << "QSA prefill archive, slab, ring, maintenance and prefix restore pinning and reader lifetime PASS\n";
}

void reclaimer_lifetime() {
    auto& executor = tyloi::cuda::Executor::current();
    auto worker = executor.fork();
    if (worker->budget_link().lock() != executor.budget_link().lock())
        throw std::runtime_error("QSA fork lost the execution budget binding");
    {
        BoundBudget bound;
        const std::array<std::pair<tyloi::Device, std::size_t>, 2> growth{
            {{tyloi::Device(tyloi::kCPU), 32}, {tyloi::Device(tyloi::kCPU), 64}}};
        bound.budget.reserve_graph(growth);
        if (bound.sessions.reservations != std::vector<std::size_t>{96})
            throw std::runtime_error("same-device graph growth was admitted separately");
        tyloi::cuda::Executor independent({}, mfq_current_cuda_device());
        if (worker->budget_link().lock()->value != &bound.budget || independent.budget_link().lock()->value)
            throw std::runtime_error("QSA RAM budget ownership differs across executors");
    }
    if (worker->budget_link().lock()->value)
        throw std::runtime_error("QSA fork retained a retired execution budget");
    std::cout << "QSA RAM budget follows executor forks and unbinds when its owner retires PASS\n";
}
void combined_ram_caps(const std::string& directory) {
    namespace tq = tyloinfer::qsa;
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", std::to_string(4 << 20));
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", std::to_string(1 << 20));
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
    auto live = ::tyloi::cuda::zeros({4096, int64_t(sizeof(tq::TqBlockView))}, options);
    tyloi::cuda::QsaRamCache cache(4096, 2, 1, 4, options, live, true, directory,
                                   [](const auto& images, const auto&) { return images; });
    tq::MicroblockImage image;
    image.key.resize(264);
    image.value = image.key;
    image.key_bits = image.value_bits = 4;
    const auto run = [&] {
        cache.append(std::vector<tq::MicroblockImage>(4096, image), 16384, false);
        cache.wait();
        auto memory = cache.memory();
        cache.truncate(0);
        return memory;
    };
    const auto limited = run();
    if (limited.payload > (1 << 20) || !limited.tokens[3])
        throw std::runtime_error("Per-layer RAM cap bypassed the smaller shared RAM cap");
    // Clearing the standalone override restores automatic capacity.
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", "");
    const auto automatic = run();
    if (automatic.tokens[3] || automatic.payload != 4096 * 528)
        throw std::runtime_error("Cleared shared RAM override retained a zero-byte cap");
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    std::cout << "Combined shared/per-layer RAM caps and cleared override PASS\n";
}
void failed_ssd_copy(const std::string& directory) {
    namespace tq = tyloinfer::qsa;
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    for (std::size_t cache_bytes : {std::size_t(0), std::size_t(8) << 20}) {
        setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", std::to_string(cache_bytes));
        const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
        auto live = ::tyloi::cuda::zeros({16, int64_t(sizeof(tq::TqBlockView))}, options);
        tyloi::cuda::QsaRamCache cache(16, 64, 2, 16, options, live, true, directory,
                                       [](const auto&, const auto&) -> std::vector<tq::MicroblockImage> {
                                           throw std::runtime_error("Unexpected codec in SSD failure check");
                                       });
        auto bytes = std::make_shared<std::vector<std::uint8_t>>(65536);
        auto resident = std::make_shared<tq::RamKvImage>();
        resident->owner = bytes;
        resident->key = bytes->data();
        resident->value = bytes->data() + 32768;
        resident->key_bytes = resident->value_bytes = 32768;
        bool fail = true;
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->key_bytes = backing->value_bytes = 8400;
        backing->key_bits = backing->value_bits = 4;
        qsa_test::reader(*backing).read_range = [&](std::size_t, std::size_t) {
            if (fail)
                throw std::runtime_error("Expected SSD read failure");
            return std::vector<std::uint8_t>(16800);
        };
        tq::RamKvSnapshot state;
        state.blocks.resize(2);
        for (auto& block : state.blocks)
            block.bytes = {65536, 33200, 16800};
        state.blocks[0].image = resident;
        state.blocks[1].tier = tq::RamKvTier::Ssd;
        state.blocks[1].backing = backing;
        cache.restore(state, true);
        auto host = ::tyloi::cuda::empty({int64_t(2 * sizeof(tq::SelectedBlock))}, options.device(::tyloi::kCPU));
        host.data_ptr<tq::SelectedBlock>()[0] = {0, 15};
        host.data_ptr<tq::SelectedBlock>()[1] = {1, 15};
        auto selected = host.to(options);
        bool rejected = false;
        try {
            cache.stage(selected, 1, 2, live, {}, 8, 0);
        } catch (const std::runtime_error& error) {
            rejected = std::string(error.what()) == "Expected SSD read failure";
        }
        if (!rejected || cudaStreamQuery(mfq_current_cuda_stream()) != cudaSuccess)
            throw std::runtime_error("SSD failure left early RAM readers in flight");
        fail = false;
        cache.stage(selected, 1, 2, live, {}, 8, 0);
        // Capture with a working reader, then force a real miss to fail during
        // replay. All mapped GPU waiters must be released before propagating it.
        cache.restore(state, true);
        cache.prepare();
        cache.prepare_graph_task(8);
        {
            tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
            qsa_test::capture(graph, [&] { cache.stage_graph_task(selected, 1, 2, live, {}, 0); });
            if (graph.segments() != 1)
                throw std::runtime_error("SSD task inserted a host graph boundary");
            cache.restore(state, true);
            cache.prepare();
            cache.prepare_graph_task(8);
            fail = true;
            rejected = false;
            try {
                graph.run();
            } catch (const std::runtime_error& error) {
                rejected = std::string(error.what()) == "Expected SSD read failure";
            }
            if (!rejected || cudaStreamQuery(mfq_current_cuda_stream()) != cudaSuccess)
                throw std::runtime_error("SSD graph failure did not cancel and join its GPU readers");
        }
        fail = false;
        selected.copy_(host.to(options));
        cache.prepare();
        cache.prepare_graph_task(8);
        {
            tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
            qsa_test::capture(graph, [&] { cache.stage_graph_task(selected, 1, 2, live, {}, 0); });
            graph.run();
        }
        cache.truncate(0);
        cache.wait();
        if (cache.stats().blocks)
            throw std::runtime_error("SSD retry retained truncated RAM blocks");
    }
    std::cout << "Early RAM copy with failing SSD: source lifetime, completed stream, retry and reset PASS\n";
}
void prefill_layer_bytes(const std::string& directory) {
    namespace tq = tyloinfer::qsa;
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", std::to_string(2 * 65536));
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
    constexpr int blocks = 768;
    auto live_cpu = ::tyloi::cuda::zeros({blocks + 1, int64_t(sizeof(tq::TqBlockView))}, options.device(::tyloi::kCPU));
    live_cpu.data_ptr<tq::TqBlockView>()[blocks].key_bits = 77;
    auto live = live_cpu.to(options);
    tyloi::cuda::QsaRamCache cache(blocks + 1, 64, 16, 16, options, live, true, directory,
                                   [](const auto&, const auto&) -> std::vector<tq::MicroblockImage> {
                                       throw std::runtime_error("Unexpected prefill-layer codec");
                                   });
    tq::RamKvSnapshot state;
    state.blocks.resize(blocks);
    std::size_t reads = 0, expected_bytes = 0;
    const auto key_size = [](unsigned id) { return id < 2 || id % 3 == 0 ? 32768u : id % 3 == 1 ? 16600u : 8380u; };
    const auto bits = [](unsigned id) {
        return id < 2 || id % 3 == 0 ? 0u : id % 3 == 1 ? unsigned(tq::affine8_tag) : 4u;
    };
    for (unsigned id = 0; id < blocks; ++id) {
        auto& block = state.blocks[id];
        block.bytes = {65536, 33200, 16760};
        block.access = 1;
        const auto size = key_size(id);
        expected_bytes += (((size + 15) & ~std::size_t(15)) + size + 15) & ~std::size_t(15);
        if (id < 2) {
            auto owner = std::make_shared<std::vector<std::uint8_t>>(2 * size, std::uint8_t(id));
            auto image = std::make_shared<tq::RamKvImage>();
            image->owner = owner;
            image->key = owner->data();
            image->value = owner->data() + size;
            image->key_bytes = image->value_bytes = size;
            block.image = image;
        } else {
            auto backing = std::make_shared<tq::RamKvBacking>();
            backing->key_bytes = backing->value_bytes = size;
            backing->key_bits = backing->value_bits = std::uint8_t(bits(id));
            backing->key_state_bits = backing->value_state_bits = bits(id) == 4 ? 14 : 0;
            backing->tier = bits(id) == 0                 ? tq::RamKvTier::Fp16
                            : bits(id) == tq::affine8_tag ? tq::RamKvTier::Affine8
                                                          : tq::RamKvTier::Tq4;
            qsa_test::reader(*backing).read_range_into = [&, id](std::size_t, std::uint8_t* p, std::size_t n) {
                ++reads;
                std::fill(p, p + n, std::uint8_t(id));
            };
            block.tier = tq::RamKvTier::Ssd;
            block.backing = backing;
        }
    }
    cache.restore(state, true);
    auto stage = cache.stage_prefill(blocks);
    if (!stage || stage->payload.nbytes() != expected_bytes || reads != blocks - 2)
        throw std::runtime_error("Original prefill-layer staging lost bytes or reread a block");
    if (!stage->payload.is_cuda() || !stage->views.is_cuda())
        throw std::runtime_error("QSA prefill payload and descriptors must stay in VRAM after CPU transfer allocation");
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    cache.wait();
#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
    const auto host_before = tyloi::cuda::tensor_host_bytes.load();
    tyloi::cuda::tensor_host_peak_bytes.store(host_before);
#endif
    auto repeated = cache.stage_prefill(blocks);
    if (!repeated || reads != 2 * (blocks - 2))
        throw std::runtime_error("Repeated prefill staging lost a source");
#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
    if (tyloi::cuda::tensor_host_peak_bytes.load() > host_before + (32ULL << 10))
        throw std::runtime_error("Repeated prefill staging must reuse pinned transfer packets");
#endif
    {
        const std::array<tq::SelectedBlock, 8> queries{
            {{1, 3}, {27, 5}, {-1, 15}, {50, 0}, {27, 1}, {126, 8}, {blocks - 1, 15}, {blocks, 1}}};
        auto host_selected = ::tyloi::cuda::empty({int64_t(sizeof(queries))}, options.device(::tyloi::kCPU));
        std::memcpy(host_selected.data_ptr(), queries.data(), sizeof(queries));
        auto selected = host_selected.to(options);
        constexpr int words = (blocks + 31) / 32;
        auto bitmaps = ::tyloi::cuda::zeros({2, words}, options.dtype(::tyloi::kInt32));
        TYLOINFER_CUDA_CHECK(
            cudaError_t(tq::tq_mark_prefill_blocks(selected.data_ptr<tq::SelectedBlock>(), 2, 4, 1, blocks,
                                                   bitmaps.data_ptr<std::uint32_t>(), mfq_current_cuda_stream())));
        auto bitmap = ::tyloi::cuda::empty_like(bitmaps);
        TYLOINFER_CUDA_CHECK(cudaError_t(tq::tq_reduce_prefill_blocks(
            bitmaps.data_ptr<std::uint32_t>(), words, 2, bitmap.data_ptr<std::uint32_t>(), mfq_current_cuda_stream())));
        auto host_bitmap = bitmap.to(::tyloi::kCPU);
        const auto* bits_host = host_bitmap.data_ptr<std::uint32_t>();
        std::vector<std::int32_t> ids;
        for (int i = 0; i < blocks; ++i)
            if (bits_host[i / 32] & (1u << (i % 32)))
                ids.push_back(i);
        if (ids != std::vector<std::int32_t>{1, 27, 126, blocks - 1})
            throw std::runtime_error("Prefill union included masked IDs or missed selected blocks");
        if (std::accumulate(bits_host + words, bits_host + 2 * words, 0u) != 5)
            throw std::runtime_error("Prefill union lost the number of original recall reads");
        const auto previous_reads = reads;
        auto sparse = cache.stage_prefill(blocks, 0, nullptr, 0, ids);
        if (!sparse || sparse->blocks != ids.size() || reads != previous_reads + ids.size() - 1)
            throw std::runtime_error("Prefill union read unselected or duplicate images");
        auto payload = sparse->payload.to(::tyloi::kCPU);
        auto views = sparse->views.to(::tyloi::kCPU);
        const auto base = reinterpret_cast<std::uintptr_t>(sparse->payload.data_ptr());
        const auto* descriptors = views.data_ptr<tq::TqBlockView>();
        for (auto id : ids) {
            const auto size = key_size(id);
            const auto flag = tq::tq_precision_flags(bits(id), bits(id) == 4 ? 14 : 0);
            if (descriptors[id].key_bits != flag || descriptors[id].value_bits != flag)
                throw std::runtime_error("Prefill union changed original precision");
            for (const auto* image : {descriptors[id].key, descriptors[id].value}) {
                const auto offset = reinterpret_cast<std::uintptr_t>(image) - base;
                if (offset > payload.nbytes() || size > payload.nbytes() - offset)
                    throw std::runtime_error("Prefill union descriptor exceeds its payload");
                const auto* data = payload.data_ptr<std::uint8_t>() + offset;
                if (!std::all_of(data, data + size, [&](std::uint8_t byte) { return byte == std::uint8_t(id); }))
                    throw std::runtime_error("Prefill union changed encoded bytes");
            }
        }
        if (descriptors[blocks].key_bits != 77)
            throw std::runtime_error("Prefill union lost the live tail");
    }
    constexpr int first_blocks = blocks / 2;
    {
        const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
        cache.wait();
        context->reclaim_idle_memory();
        const auto free = context->available_memory();
        constexpr std::size_t staging = 24ULL << 20;
        const auto next_append = free - std::min(free, staging);
        const auto before = reads;
        auto bounded = cache.stage_prefill(first_blocks, blocks, nullptr, next_append);
        const auto descriptors = bounded ? bounded->views.size(0) : 0;
        if (descriptors <= first_blocks + 1 || descriptors >= blocks + 1)
            throw std::runtime_error("Prefill staging failed to reserve partial capacity: descriptors=" +
                                     std::to_string(descriptors) + " available=" + std::to_string(free));
        auto increment = cache.stage_prefill(first_blocks + 1, blocks, &*bounded);
        if (!increment || increment->payload.data_ptr() != bounded->payload.data_ptr() ||
            reads != before + first_blocks - 1)
            throw std::runtime_error("Prefill staging did not extend a bounded stage in place");
    }
    const auto before_append_reads = reads;
    auto partial = cache.stage_prefill(first_blocks, blocks);
    if (!partial || partial->blocks != first_blocks || reads != before_append_reads + first_blocks - 2)
        throw std::runtime_error("Prefill staging did not read exactly its initial block range");
    const auto prefix_bytes = partial->payload.narrow(0, 0, int64_t(partial->used_bytes)).to(::tyloi::kCPU);
    auto extended = cache.stage_prefill(blocks, blocks, &*partial);
    if (!extended || extended->blocks != blocks || extended->used_bytes != expected_bytes ||
        extended->payload.data_ptr() != partial->payload.data_ptr() ||
        extended->views.data_ptr() != partial->views.data_ptr() || reads != before_append_reads + blocks - 2)
        throw std::runtime_error("Prefill staging did not extend its buffers using only new blocks");
    const auto extended_prefix = extended->payload.narrow(0, 0, int64_t(partial->used_bytes)).to(::tyloi::kCPU);
    if (std::memcmp(prefix_bytes.data_ptr(), extended_prefix.data_ptr(), prefix_bytes.nbytes()))
        throw std::runtime_error("Prefill staging extension changed the original byte range");
    const auto extended_tail = extended->views.narrow(0, blocks, 1).to(::tyloi::kCPU);
    if (extended_tail.data_ptr<tq::TqBlockView>()->key_bits != 77)
        throw std::runtime_error("Prefill staging extension did not refresh the pending tail");
    {
        tyloi::cuda::QsaRamCache foreign(blocks + 1, 64, 16, 16, options, live, false, {}, {});
        if (foreign.stage_prefill(blocks, blocks, &*extended))
            throw std::runtime_error("Prefill staging accepted a different cache's buffers");
    }
    cache.truncate(0); // The submitted staging must outlive all original owners.
    if (cache.stage_prefill(blocks, blocks, &*extended))
        throw std::runtime_error("Prefill staging retained a truncated prefix");
    auto payload = stage->payload.to(::tyloi::kCPU), views = stage->views.to(::tyloi::kCPU);
    auto repeated_payload = repeated->payload.to(::tyloi::kCPU), repeated_views = repeated->views.to(::tyloi::kCPU);
    if (repeated_payload.nbytes() != payload.nbytes())
        throw std::runtime_error("Reused prefill packets changed the layer extent");
    const auto base = reinterpret_cast<std::uintptr_t>(stage->payload.data_ptr());
    const auto repeated_base = reinterpret_cast<std::uintptr_t>(repeated->payload.data_ptr());
    for (unsigned id = 0; id < blocks; ++id) {
        const auto& v = views.data_ptr<tq::TqBlockView>()[id];
        const auto size = key_size(id);
        const auto flag = tq::tq_precision_flags(bits(id), bits(id) == 4 ? 14 : 0);
        if (v.key_bits != flag || v.value_bits != flag || reinterpret_cast<std::uintptr_t>(v.key) % 16 ||
            reinterpret_cast<std::uintptr_t>(v.value) % 16)
            throw std::runtime_error("Prefill staging changed precision flags or alignment");
        const auto& again = repeated_views.data_ptr<tq::TqBlockView>()[id];
        for (int kind = 0; kind < 2; ++kind) {
            const auto pointer = kind ? v.value : v.key;
            const auto offset = reinterpret_cast<std::uintptr_t>(pointer) - base;
            if (offset > payload.nbytes() || size > payload.nbytes() - offset)
                throw std::runtime_error("Prefill staging pointer exceeds its payload");
            const auto* p = payload.data_ptr<std::uint8_t>() + offset;
            for (unsigned i = 0; i < size; ++i)
                if (p[i] != std::uint8_t(id))
                    throw std::runtime_error("Prefill staging changed original bytes");
            const auto repeated_offset =
                reinterpret_cast<std::uintptr_t>(kind ? again.value : again.key) - repeated_base;
            if (repeated_offset > repeated_payload.nbytes() || size > repeated_payload.nbytes() - repeated_offset ||
                std::memcmp(p, repeated_payload.data_ptr<std::uint8_t>() + repeated_offset, size))
                throw std::runtime_error("Reused prefill packets changed an earlier layer's bytes");
        }
    }
    if (views.data_ptr<tq::TqBlockView>()[blocks].key_bits != 77)
        throw std::runtime_error("Prefill staging overwrote the pending tail");
    cache.wait();
    std::cout << "Prefill layer staging: mixed precision, selected union, append-only reuse and pending tail PASS\n";
}
void prefill_pressure_recheck(const std::string& directory) {
    namespace tq = tyloinfer::qsa;
    constexpr std::size_t key_bytes = 8376, image_bytes = 2 * key_bytes;
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", std::to_string(4 * image_bytes));
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
    auto live = ::tyloi::cuda::zeros({4, int64_t(sizeof(tq::TqBlockView))}, options);
    tyloi::cuda::QsaRamCache cache(4, 64, 4, 4, options, live, true, directory,
                                   [](const auto& images, const auto&) { return images; });
    std::vector<tq::MicroblockImage> images(4);
    for (unsigned id = 0; id < images.size(); ++id) {
        auto& image = images[id];
        image.key.assign(key_bytes, std::uint8_t(id + 3));
        image.value = image.key;
        image.key_bits = image.value_bits = 4;
        image.key_state_bits = image.value_state_bits = 14;
    }
    cache.append(std::move(images), 1);
    cache.wait();
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", std::to_string(image_bytes));
    auto stage = cache.stage_prefill(4);
    if (!stage || cache.stats().resident_bytes > image_bytes || cache.stats().canonical_read_bytes < 3 * image_bytes)
        throw std::runtime_error("Prefill did not apply the current RAM budget before retaining its snapshot");
    auto views = stage->views.to(::tyloi::kCPU);
    for (unsigned id = 0; id < 4; ++id) {
        const auto& view = views.data_ptr<tq::TqBlockView>()[id];
        for (const auto* pointer : {view.key, view.value}) {
            std::vector<std::uint8_t> actual(key_bytes);
            TYLOINFER_CUDA_CHECK(cudaMemcpy(actual.data(), pointer, actual.size(), cudaMemcpyDefault));
            for (auto byte : actual)
                if (byte != std::uint8_t(id + 3))
                    throw std::runtime_error("Pressure-aware prefill changed a spilled KV image");
        }
    }
    cache.truncate(0);
    cache.wait();
    std::cout << "Prefill rechecks reduced RAM budget, spills cold KV and retains exact original bytes PASS\n";
}
} // namespace qsa_ram_runtime
