#include "qsa_ram_runtime_cases.h"
#include "qsa_capture_fixture.h"
#include "tests/qsa_reader_fixture.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/state/kv/qsa/ram_policy.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace qsa_ram_runtime {

void shared_cache_late_session() {
    namespace tq = tyloinfer::qsa;
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    executor.init_kv({}, true);
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kUInt8);
    auto host = ::tyloi::cuda::empty({2, int64_t(sizeof(tq::SelectedBlock))}, options.device(tyloi::tensor::kCPU));
    for (int i = 0; i < 2; ++i)
        host.data_ptr<tq::SelectedBlock>()[i] = {0, 15};
    const auto selected = host.to(options);
    constexpr int capacity = 16, rows = 4;
    const auto live = ::tyloi::cuda::zeros({capacity, int64_t(sizeof(tq::TqBlockView))}, options);
    const auto stage = [&](tyloi::cuda::QsaRamCache& cache, int queries = 1) {
        const auto view = cache.stage(selected.narrow(0, 0, queries), queries, 1, live, {}, 4, 0, false, queries == 1)
                              .to(tyloi::tensor::kCPU);
        const auto* values = view.data_ptr<tq::TqBlockView>();
        if (queries == 2 && (values[0].key != values[1].key || values[0].value != values[1].value))
            throw std::runtime_error("Duplicate verification reads did not share one KV image");
        return values[0];
    };
    const auto bind = [&](tyloi::cuda::QsaRamCache& cache, std::uint8_t value, int queries) {
        std::vector<tyloi::encoding::qsa::MicroblockImage> images(1);
        images[0].key.assign(rows * 512, value);
        images[0].value.assign(rows * 512, value + 1);
        images[0].key_bits = images[0].value_bits = 0;
        cache.append(std::move(images), 1);
        cache.wait();
        cache.prepare();
        const auto transient = stage(cache, queries);
        cache.prepare_decode_stage(queries);
        if (queries == 1) {
            if (stage(cache).key != transient.key)
                throw std::runtime_error("Preparing a graph created a cache before admission");
            cache.activate_graph_cache(executor.kv_memory(), 0, cache.graph_cache_metadata().second);
        }
        const auto cached = stage(cache, queries);
        if (!cached.key || cached.key == transient.key || cached.key != stage(cache).key)
            throw std::runtime_error("A later QSA session did not reuse the shared stage cache");
        return cached.key;
    };
    tyloi::cuda::QsaRamCache first(capacity, rows, 1, 16, options, live, false, {}, {}, false);
    const auto* a = bind(first, 11, 1);
    tyloi::cuda::QsaRamCache second(capacity, rows, 1, 16, options, live, false, {}, {}, false);
    const auto* b = bind(second, 29, 2);
    std::uint8_t values[2]{};
    const auto stream = mfq_current_cuda_stream();
    TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(values, a, 1, cudaMemcpyDeviceToHost, stream));
    TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(values + 1, b, 1, cudaMemcpyDeviceToHost, stream));
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (a == b || stage(first).key != a || values[0] != 11 || values[1] != 29)
        throw std::runtime_error("Shared QSA owners aliased the same block");
    std::cout << "Shared QSA cache accepts later sessions with independent block identities PASS\n";
}
void prefill_recall_arena() {
    namespace tq = tyloinfer::qsa;
    constexpr int query_rows = 8, count = 4, capacity = 16, blocks = 6, block_rows = 4;
    constexpr std::size_t plane_bytes = block_rows * 256 * sizeof(std::uint16_t);
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kUInt8);
    const auto live = ::tyloi::cuda::zeros({capacity, int64_t(sizeof(tq::TqBlockView))}, options);
    tyloi::cuda::QsaRamCache cache(capacity, block_rows, count, 16, options, live, false, {}, {}, false);
    std::vector<tyloi::encoding::qsa::MicroblockImage> images(blocks);
    for (int id = 0; id < blocks; ++id) {
        images[id].key.assign(plane_bytes, std::uint8_t(id + 1));
        images[id].value.assign(plane_bytes, std::uint8_t(id + 17));
        images[id].key_bits = images[id].value_bits = 0;
    }
    cache.append(std::move(images), 1);
    cache.wait();
    const std::array single{&cache};
    std::size_t one_pinned = 0;
    const auto one_row = tyloi::cuda::QsaRamCache::graph_growth(single, {}, 1, nullptr, &one_pinned);
    const auto per_query_gpu = std::size_t(count) * (2 * plane_bytes + sizeof(tq::TqBlockView) + sizeof(std::int32_t));
    const auto overlap = tyloi::cuda::QsaRamCache::graph_growth(single, {}, 4);
    if (overlap.first != one_row.first + 3 * per_query_gpu + capacity * sizeof(std::int32_t))
        throw std::runtime_error("Parallel QSA staging must reserve a second block owner table");
    if (one_row.first != per_query_gpu + std::size_t(capacity + 1) * sizeof(std::int32_t))
        throw std::runtime_error("Narrow QSA decode admission reserved more than one row");
    const auto per_query_pinned = std::size_t(count) * (sizeof(std::int32_t) + sizeof(tq::SelectedBlock));
    if (one_pinned != sizeof(std::int32_t) + per_query_pinned ||
        one_row.second != one_pinned + count * sizeof(tq::SelectedBlock))
        throw std::runtime_error("QSA RAM stage counted pageable selections as pinned");
    std::size_t ssd_pinned = 0;
    const auto ssd = tyloi::cuda::QsaRamCache::graph_growth(single, single, 1, nullptr, &ssd_pinned);
    const auto ssd_bytes = std::size_t(count) * (2 * plane_bytes + sizeof(std::int32_t) + sizeof(tq::RamBlockView));
    if (ssd_pinned != one_pinned + ssd_bytes || ssd.second != one_row.second + ssd_bytes)
        throw std::runtime_error("QSA SSD graph omitted part of the locked selection packet");
    {
        auto other_live = ::tyloi::cuda::zeros({capacity + 1, live.size(1)}, options);
        tyloi::cuda::QsaRamCache other(capacity + 1, block_rows, count, 16, options, other_live, false, {}, {}, false);
        const std::array mixed{&cache, &other};
        std::size_t mixed_pinned = 0;
        tyloi::cuda::QsaRamCache::graph_growth(mixed, single, 1, nullptr, &mixed_pinned);
        if (mixed_pinned != 2 * one_pinned + ssd_bytes)
            throw std::runtime_error("QSA RAM-only arena was charged for a separate SSD stage");
    }
    cache.prepare();
    const auto decode_views = cache.prepared_views().data_ptr();
    if (cache.prepared_views().nbytes() != std::size_t(count) * sizeof(tq::TqBlockView))
        throw std::runtime_error("Narrow QSA decode allocated more than one row");

    auto selection = ::tyloi::cuda::empty({query_rows, int64_t(count * sizeof(tq::SelectedBlock))},
                                          options.device(tyloi::tensor::kCPU));
    auto* expected = selection.data_ptr<tq::SelectedBlock>();
    for (int row = 0; row < query_rows; ++row) {
        const int id = row % blocks;
        expected[row * count + 0] = {id, 15};
        expected[row * count + 1] = {(id + 1) % blocks, 3};
        expected[row * count + 2] = {id, 8};
        expected[row * count + 3] = {-1, 0};
    }
    const auto selected = selection.to(options);
    for (const int rows : {query_rows, 1}) {
        cache.prepare_prefill_stage(rows);
        std::array<std::uint8_t, plane_bytes> bytes{};
        for (int begin = 0; begin < query_rows; begin += rows) {
            const auto staged = cache.stage(selected.narrow(0, begin, rows), rows, count, live, {},
                                            std::int64_t{blocks} * block_rows, 0, false, false, true);
            if (staged.nbytes() != std::size_t(rows) * count * sizeof(tq::TqBlockView) ||
                staged.data_ptr() == decode_views)
                throw std::runtime_error("Prefill recall arena does not match its admitted row count");
            const auto host = staged.to(tyloi::tensor::kCPU);
            for (int at = 0; at < rows * count; ++at) {
                const auto id = expected[begin * count + at].id;
                const auto& view = host.data_ptr<tq::TqBlockView>()[at];
                if (id < 0) {
                    if (view.key || view.value)
                        throw std::runtime_error("Prefill recall populated a masked selection");
                    continue;
                }
                if (!view.key || !view.value || view.key_bits != 0 || view.value_bits != 0)
                    throw std::runtime_error("Prefill recall changed an FP16 descriptor");
                for (const bool value : {false, true}) {
                    TYLOINFER_CUDA_CHECK(
                        cudaMemcpy(bytes.data(), value ? view.value : view.key, bytes.size(), cudaMemcpyDeviceToHost));
                    const auto byte = std::uint8_t(id + (value ? 17 : 1));
                    if (!std::all_of(bytes.begin(), bytes.end(), [&](auto item) { return item == byte; }))
                        throw std::runtime_error("Prefill recall changed the selected block payload");
                }
            }
        }
        cache.release_prefill_stage();
        if (cache.prepared_views().data_ptr() != decode_views)
            throw std::runtime_error("Prefill recall replaced the prepared decode arena");
    }
    {
        constexpr int wide_queries = 3;
        auto peer_live = ::tyloi::cuda::zeros_like(live);
        tyloi::cuda::QsaRamCache peer(capacity, block_rows, count, 16, options, peer_live, false, {}, {}, false);
        const std::array both{&cache, &peer};
        std::size_t wider_pinned = 0;
        const auto wider = tyloi::cuda::QsaRamCache::graph_growth(both, {}, wide_queries, nullptr, &wider_pinned);
        if (wider.first != one_row.first + (wide_queries - 1) * per_query_gpu ||
            wider_pinned != one_pinned + (wide_queries - 1) * per_query_pinned)
            throw std::runtime_error("A wider shared QSA arena was not budgeted exactly once");
        std::weak_ptr<void> narrow_owner = cache.prepared_stage_owner();
        {
            tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
            tyloi::tensor::DenseTensor output;
            qsa_test::capture(graph, [&] {
                output =
                    cache.stage(selected.narrow(0, 0, 1), 1, count, live, {}, std::int64_t{blocks} * block_rows, 0);
            });
            cache.prepare_decode_stage(wide_queries);
            peer.prepare_decode_stage(wide_queries);
            if (cache.prepared_views().data_ptr() == decode_views ||
                cache.prepared_views().data_ptr() != peer.prepared_views().data_ptr() ||
                cache.prepared_views().nbytes() != std::size_t(wide_queries * count) * sizeof(tq::TqBlockView) ||
                narrow_owner.expired())
                throw std::runtime_error("Expanded QSA staging did not share new storage and retain the old graph");
            cache.prepare();
            if (cache.prepared_views().data_ptr() != peer.prepared_views().data_ptr() ||
                tyloi::cuda::QsaRamCache::graph_growth(both, {}, 1).first)
                throw std::runtime_error("Narrow QSA staging shrank the expanded arena");
            graph.run();
            const auto recalled = output.to(tyloi::tensor::kCPU);
            const auto& item = recalled.data_ptr<tq::TqBlockView>()[0];
            std::uint8_t key = 0, value = 0;
            TYLOINFER_CUDA_CHECK(cudaMemcpy(&key, item.key, 1, cudaMemcpyDeviceToHost));
            TYLOINFER_CUDA_CHECK(cudaMemcpy(&value, item.value, 1, cudaMemcpyDeviceToHost));
            if (output.data_ptr() != decode_views || key != 1 || value != 17)
                throw std::runtime_error("Previously recorded QSA recall changed after growing the shared arena");
        }
        if (!narrow_owner.expired())
            throw std::runtime_error("Old QSA recall arena outlived its last graph");
    }
    {
        constexpr int planned_queries = 4;
        auto publisher = std::make_unique<tyloi::cuda::QsaRamCache>(capacity, block_rows, count, 16, options,
                                                                    tyloi::cuda::zeros_like(live), false, std::string{},
                                                                    tyloi::cuda::QsaRamCache::Encode{}, false);
        publisher->prepare_decode_stage(planned_queries);
        const auto address = publisher->prepared_views().data_ptr();
        std::weak_ptr<void> published = publisher->prepared_stage_owner();
        std::vector<std::shared_ptr<void>> planned;
        std::size_t pinned = 1;
        if (tyloi::cuda::QsaRamCache::graph_growth(single, {}, planned_queries, &planned, &pinned) !=
                std::pair<std::size_t, std::size_t>{} ||
            pinned || planned.size() != 1)
            throw std::runtime_error("QSA staging admission failed to retain a shared compatible arena");
        publisher.reset();
        if (published.expired())
            throw std::runtime_error("QSA staging lost its allocation between admission and materialization");
        cache.prepare_decode_stage(planned_queries);
        planned.clear();
        if (cache.prepared_views().data_ptr() != address || published.expired())
            throw std::runtime_error("QSA materialization replaced its admitted shared arena");
    }
    std::cout << "Prefill and decode recall sizing, shared QSA expansion and old graph replay PASS\n";
}
void packed_spill_cache(const std::string& directory) {
    namespace tq = tyloinfer::qsa;
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kUInt8);
    constexpr int capacity = 128, count = 16;
    constexpr std::size_t cache_budget = tq::ram_cache_ways * 65552;
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    tyloi::memory::KvOptions policy;
    policy.placement = "auto_ssd";
    policy.ram_limit_set = true;
    policy.ram_limit = (1 << 20) + 8192;
    executor.init_kv(policy, true);
    auto live = ::tyloi::cuda::zeros({capacity, int64_t(sizeof(tq::TqBlockView))}, options);
    tyloi::cuda::QsaRamCache cache(capacity, 64, count, 16, options, live, true, directory,
                                   [](const auto&, const auto&) -> std::vector<tyloi::encoding::qsa::MicroblockImage> {
                                       throw std::runtime_error("Unexpected spill-cache codec");
                                   },
                                   true, {.private_vram_cache_bytes_per_layer = cache_budget});
    std::size_t reads = 0;
    tq::RamKvSnapshot state;
    state.blocks.resize(capacity);
    for (unsigned id = 0; id < capacity; ++id) {
        auto& block = state.blocks[id];
        block.bytes = {65536, 33200, 16760};
        block.access = 1;
        if (id < 2) {
            auto bytes = std::make_shared<std::vector<std::uint8_t>>(65536, std::uint8_t(id + 5));
            auto image = std::make_shared<tyloi::encoding::qsa::RamKvImage>();
            image->owner = bytes;
            image->key = bytes->data();
            image->value = bytes->data() + 32768;
            image->key_bytes = image->value_bytes = 32768;
            block.image = image;
        } else {
            auto backing = std::make_shared<tq::RamKvBacking>();
            backing->key_bytes = backing->value_bytes = 8380;
            backing->key_bits = backing->value_bits = 4;
            tyloi::test::reader(*backing).read_range = [&, id](std::size_t, std::size_t) {
                ++reads;
                return std::vector<std::uint8_t>(16760, std::uint8_t(id + 5));
            };
            block.tier = tq::RamKvTier::Ssd;
            block.backing = backing;
        }
    }
    // Derive compact sets from the same rounded allocation as the runtime,
    // including complete-set truncation at both base-slot sizes.
    constexpr std::size_t full_stride = 65552, compact_stride = 16784;
    constexpr auto allocated = (cache_budget / full_stride / tq::ram_cache_ways) * tq::ram_cache_ways * full_stride;
    constexpr unsigned sets = allocated / compact_stride / tq::ram_cache_ways;
    static_assert(sets > 0);
    std::vector<int> ids{0, 1};
    std::vector<unsigned> used(sets);
    for (unsigned id = 0; id < 2; ++id)
        used[tq::ram_cache_set(id, sets)] += 4;
    for (unsigned id = 2; id < capacity && ids.size() < count; ++id) {
        const auto set = tq::ram_cache_set(id, sets);
        if (used[set] < tq::ram_cache_ways) {
            ++used[set];
            ids.push_back(int(id));
        }
    }
    if (ids.size() != count)
        throw std::runtime_error("Spill-cache test could not populate its sets");
    auto host = ::tyloi::cuda::empty({int64_t(count * sizeof(tq::SelectedBlock))}, options.device(tyloi::tensor::kCPU));
    const auto selections = [&] {
        for (int at = 0; at < count; ++at)
            host.data_ptr<tq::SelectedBlock>()[at] = {ids[at], ids[at] < 0 ? 0u : 15u};
        return host.to(options);
    };
    auto selected = selections();
    const auto verify = [&](const auto& views, unsigned seed) {
        auto records = views.to(tyloi::tensor::kCPU).contiguous();
        for (int at = 0; at < count; ++at)
            if (ids[at] >= 0) {
                const auto& view = records.template data_ptr<tq::TqBlockView>()[at];
                std::vector<std::uint8_t> bytes(ids[at] < 2 ? 32768 : 8380);
                for (const auto* source : {view.key, view.value}) {
                    if (cudaMemcpy(bytes.data(), source, bytes.size(), cudaMemcpyDefault) != cudaSuccess)
                        throw std::runtime_error("Packed spill-cache payload download failed");
                    for (auto value : bytes)
                        if (value != std::uint8_t(ids[at] + seed))
                            throw std::runtime_error("Packed spill-cache payload changed");
                }
            }
    };
    cache.restore(state, true);
    cache.prepare();
    for (int repeat = 0; repeat < 2; ++repeat)
        verify(cache.stage(selected, 1, count, live, {}, 8, 0), 5);
    if (reads != count - 2)
        throw std::runtime_error("Compact spill cache reread selected SSD images: reads=" + std::to_string(reads));
    cache.truncate(0);
    std::vector<tyloi::encoding::qsa::MicroblockImage> fresh(2);
    for (unsigned id = 0; id < 2; ++id) {
        fresh[id].key.assign(32768, std::uint8_t(id + 11));
        fresh[id].value = fresh[id].key;
        fresh[id].key_bits = fresh[id].value_bits = 0;
    }
    cache.append(std::move(fresh), 1);
    cache.prepare();
    const auto cold_ids = ids;
    ids.assign(count, -1);
    ids[0] = 1;
    ids[1] = 0;
    selected.copy_(selections());
    // Capture while the cache has full-size slots, then retain the collector
    // across compact SSD-slot transitions. Its descriptor must remain live.
    tyloi::cuda::DecodeWindow collector(mfq_current_cuda_stream());
    bool collected = false;
    auto collector_fallback = ::tyloi::cuda::zeros({1}, options.dtype(tyloi::tensor::kUInt8));
    qsa_test::capture(collector, [&] {
        collected = cache.collect_graph_selection(selected, 1, count);
        if (!collected)
            collector_fallback.zero_();
    });
    {
        tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
        tyloi::tensor::DenseTensor views;
        qsa_test::capture(graph, [&] { views = cache.stage(selected, 1, count, live, {}, 8, 0); });
        graph.run();
        verify(views, 11);
        std::swap(ids[0], ids[1]);
        selected.copy_(selections());
        graph.run();
        verify(views, 11);
    }
    ids = cold_ids;
    selected.copy_(selections());
    cache.restore(state, true);
    cache.prepare();
    for (int repeat = 0; repeat < 2; ++repeat) {
        collector.run();
        verify(cache.stage(selected, 1, count, live, {}, 8, 0, collected), 5);
    }
    if (reads != 2 * (count - 2))
        throw std::runtime_error("Reset spill cache retained stale versions or missed packed hits");
    collector.run(); // The hot selection currently needs no SSD reads.
    auto changed = state;
    for (unsigned id = 0; id < capacity; ++id) {
        auto& block = changed.blocks[id];
        if (block.image) {
            auto bytes = std::make_shared<std::vector<std::uint8_t>>(65536, std::uint8_t(id + 23));
            auto image = std::make_shared<tyloi::encoding::qsa::RamKvImage>();
            image->owner = bytes;
            image->key = bytes->data();
            image->value = bytes->data() + 32768;
            image->key_bytes = image->value_bytes = 32768;
            block.image = std::move(image);
        } else {
            auto backing = std::make_shared<tq::RamKvBacking>(*block.backing);
            tyloi::test::reader(*backing).read_range = [&, id](std::size_t, std::size_t) {
                ++reads;
                return std::vector<std::uint8_t>(16760, std::uint8_t(id + 23));
            };
            block.backing = std::move(backing);
        }
    }
    // Replace the sources after the collector joins, without preparing a new
    // snapshot. The revision check must reject its old empty miss list.
    cache.restore(changed, true);
    verify(cache.stage(selected, 1, count, live, {}, 8, 0, collected), 23);
    if (reads != 3 * (count - 2))
        throw std::runtime_error("Stale captured miss set escaped publication revision validation");
    std::cout << "Same-budget packed SSD cache, live-layout Graph collector, stale-publication retry and exact "
                 "SSD-read counts PASS\n";
}
} // namespace qsa_ram_runtime
