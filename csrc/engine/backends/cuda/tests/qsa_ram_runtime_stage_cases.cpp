#include "qsa_ram_runtime_cases.h"
#include "qsa_capture_fixture.h"
#include "qsa_ram_runtime_budget.h"
#include "tests/qsa_reader_fixture.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/state/kv/qsa/session.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/state/kv/qsa/ram_policy.h"
#include "engine/tensor/encoding/qsa/tq_cpu.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace qsa_ram_runtime {

void shared_stage_admission_lifetime(const std::string& directory) {
    namespace tq = tyloinfer::qsa;
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", "");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    constexpr int rows = 19, blocks = 4;
    const auto part =
        ((2 * rows + (rows + 1) / 2 + (3 * rows + 7) / 8 + 3) & ~std::size_t(3)) + std::size_t(rows) * 128;
    const auto stride = 2 * ((part + 15) & ~std::size_t(15));
    const auto slab_slots = static_cast<int>((1u << 20) / stride);
    const auto device = mfq_current_cuda_device();
    const auto stream = std::make_shared<tyloi::cuda::Stream>(device);
    const tyloi::cuda::StreamGuard isolated({device, stream->get(), stream});
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
    auto first_live = ::tyloi::cuda::zeros({blocks, int64_t(sizeof(tq::TqBlockView))}, options),
         second_live = ::tyloi::cuda::zeros_like(first_live);
    const auto codec = [](const auto&, const auto&) -> std::vector<tq::MicroblockImage> {
        throw std::runtime_error("Unexpected codec in shared-stage lifetime test");
    };
    tyloi::cuda::QsaRamCache first(blocks, rows, blocks, 16, options, first_live, true, directory + "/first", codec);
    tyloi::cuda::QsaRamCache second(blocks, rows, blocks, 16, options, second_live, true, directory + "/second", codec);
    const auto temporary_live = ::tyloi::cuda::zeros({slab_slots, int64_t(sizeof(tq::TqBlockView))}, options);
    tyloi::cuda::QsaRamCache temporary(slab_slots, rows, blocks, 4, options, temporary_live, false, {},
                                       [](const auto& images, const auto&) { return images; });
    tq::MicroblockImage slot_image;
    slot_image.key.assign(part, 0x19);
    slot_image.value = slot_image.key;
    slot_image.key_bits = slot_image.value_bits = 4;
    std::shared_ptr<tq::RamKvSnapshot> held_slots;
    auto batch_calls = std::make_shared<std::size_t>(0);
    const auto state = [&](std::uint8_t byte) {
        tq::RamKvSnapshot result;
        auto source = std::make_shared<tq::RamKvReadSource>();
        source->bytes = blocks * 2 * part;
        source->read_range = [=](std::size_t, std::size_t n) { return std::vector<std::uint8_t>(n, byte); };
        source->read_range_into = [=](std::size_t, std::uint8_t* output, std::size_t n) {
            if (n != 2 * part)
                throw std::runtime_error("Changed shared-stage extent");
            std::memset(output, byte, n);
        };
        source->read_ranges_into = [=](const std::vector<tyloi::ReadSpan>& spans) {
            ++*batch_calls;
            for (const auto& span : spans) {
                if (span.size != 2 * part)
                    throw std::runtime_error("Changed shared-stage batch extent");
                std::memset(span.destination, byte, span.size);
            }
        };
        for (int id = 0; id < blocks; ++id) {
            auto backing = std::make_shared<tq::RamKvBacking>();
            backing->key_bytes = backing->value_bytes = part;
            backing->key_bits = backing->value_bits = 4;
            backing->tier = tq::RamKvTier::Tq4;
            backing->source = source;
            backing->offset = id * 2 * part;
            const auto affine = ((3 * rows + 3) & ~3) + std::size_t(rows) * 256;
            result.blocks.push_back({{},
                                     backing,
                                     {2 * std::size_t(rows) * 512, 2 * affine, 2 * part},
                                     0,
                                     std::uint64_t(id),
                                     tq::RamKvTier::Ssd});
        }
        return result;
    };
    first.restore(state(43), true);
    second.restore(state(117), true);
    auto host = ::tyloi::cuda::zeros({blocks, int64_t(sizeof(tq::SelectedBlock))}, options.device(::tyloi::kCPU));
    for (int id = 0; id < blocks; ++id)
        host.data_ptr<tq::SelectedBlock>()[id] = {id, 15};
    auto selected = host.to(options);
    first.prepare();
    second.prepare();
    first.prepare_graph_task(100);
    second.prepare_graph_task(100);
    tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
    qsa_test::capture(graph, [&] {
        // Both layer tasks must serve through the shared transient stage before
        // any pre-existing resident slot becomes free for their finish calls.
        graph.enroll({&held_slots, [] {}, [] {}, [&] { held_slots.reset(); }, {}, {}, {}, {}});
        first.stage_graph_task(selected, 1, blocks, first_live, {}, 0);
        second.stage_graph_task(selected, 1, blocks, second_live, {}, 0);
    });
    if (graph.segments() != 1)
        throw std::runtime_error("Shared-stage test added a graph boundary");
    first.prepare_graph_task(100, 3);
    second.prepare_graph_task(100, 3);
    for (int replay = 0; replay < 3; ++replay) {
        first.restore(state(43), true);
        second.restore(state(117), true);
        first.prepare_graph_task(100);
        second.prepare_graph_task(100);
        if (replay) {
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream->get()));
            first.drain();
            second.drain();
            temporary.append(std::vector<tq::MicroblockImage>(slab_slots, slot_image), 0);
            held_slots = temporary.snapshot(slab_slots);
            temporary.truncate(0);
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream->get()));
            temporary.drain();
        }
        const auto before = *batch_calls;
        const auto pinned = tyloi::cuda::tensor_host_bytes.load();
        graph.run();
        if (*batch_calls <= before)
            throw std::runtime_error("Retained SSD Graph skipped random source batch dispatch");
        if (held_slots || tyloi::cuda::tensor_host_bytes.load() != pinned)
            throw std::runtime_error("Shared-stage Graph allocated pinned memory or retained its temporary reader");
        for (auto pair : {std::pair{&first, std::uint8_t(43)}, std::pair{&second, std::uint8_t(117)}}) {
            auto snapshot = pair.first->snapshot(blocks);
            for (const auto& block : snapshot->blocks) {
                const bool should_promote = replay != 0;
                if (bool(block.image) != should_promote || (!should_promote && !block.backing))
                    throw std::runtime_error("Shared-stage promotion did not follow existing pinned slot availability");
                const auto image = block.read();
                if (image.key != std::vector<std::uint8_t>(part, pair.second) || image.value != image.key)
                    throw std::runtime_error("Later layer overwrote deferred RAM KV admission");
            }
        }
    }
    if (!*batch_calls)
        throw std::runtime_error("SSD Graph did not dispatch random source batches");
    std::cout << "Two QSA layers sharing mapped staging: batch dispatch, SSD fallback, delayed slot reuse and retained "
                 "Graph replay PASS\n";
}

void mixed_prefix_graph(const std::string& directory, std::optional<int> fixed, std::optional<bool> host_metadata,
                        bool cpu_indexer, bool scalar_indexer) {
    namespace tq = tyloinfer::qsa;
    setting("TYLOINFER_QSA_RAM_KV_BITS", "16");
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", "");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    setting("TYLOINFER_QSA_HOST_METADATA", host_metadata ? (*host_metadata ? "1" : "0") : "");
    setting("TYLOINFER_QSA_CPU_INDEXER", "");
    constexpr int prompt = 128, heads = 6, kh = 2, width = 63;
    const int iw = cpu_indexer && !scalar_indexer ? 16 : 7;
    const int index_heads = cpu_indexer && !scalar_indexer ? 4 : 1;
    const int budget = cpu_indexer ? 64 : 256;
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    const auto pool = [](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
    int mapped = 0, unified = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, mfq_current_cuda_device()));
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, mfq_current_cuda_device()));
    if (cpu_indexer && (!mapped || !unified))
        throw std::runtime_error("CPU Indexer test requires mapped host memory");
    const auto verify_metadata = [&](const tyloi::cuda::QsaTqCache& cache, bool ssd) {
        const bool host = mapped && unified && host_metadata.value_or(false);
        constexpr auto bytes = 64 * (sizeof(tq::TqBlockView) + sizeof(tq::RamBlockView));
        const auto usage = cache.ram_memory();
        if (!usage || usage->metadata_ram != (host ? bytes : 0) || usage->metadata_device != (host ? 0 : bytes) ||
            usage->allocated < usage->metadata_ram)
            throw std::runtime_error("QSA descriptor budget used the wrong physical tier");
        std::size_t tables = 0;
        std::vector<const tyloi::DenseTensor*> tensors;
        cache.append_graph_tensors(1, tensors);
        for (const auto* tensor : tensors)
            if (tensor->is_cuda() && tensor->is_pinned()) {
                cudaPointerAttributes attributes{};
                TYLOINFER_CUDA_CHECK(cudaPointerGetAttributes(&attributes, tensor->data_ptr()));
                if (attributes.type != cudaMemoryTypeHost || !tensor->storage()->device.is_cpu())
                    throw std::runtime_error("Mapped QSA Graph descriptor lost its host backing");
                ++tables;
            }
        if (tables != (host ? 2 : 0))
            throw std::runtime_error("QSA Graph did not retain both descriptor tables");
    };
    tyloi::cuda::QsaTqCache source(256, heads, kh, width, index_heads, iw, budget, f, false, fixed, {},
                                   fixed.has_value());
    std::vector<float> values(prompt * kh * width), queries(prompt * heads * width), raw(prompt * iw);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = .13f * std::sin(i * .031f) + .02f * std::cos(i * .007f);
    for (std::size_t i = 0; i < queries.size(); ++i)
        queries[i] = .09f * std::cos(i * .013f);
    for (std::size_t i = 0; i < raw.size(); ++i)
        raw[i] = .07f * std::sin(i * .043f);
    auto kv = ::tyloi::cuda::tensor(values, f).reshape({1, prompt, kh, width});
    auto iq = ::tyloi::cuda::zeros({1, prompt, index_heads, iw}, f),
         position = ::tyloi::cuda::arange(prompt, f.dtype(::tyloi::kInt64)).reshape({1, prompt});
    source.forward(::tyloi::cuda::tensor(queries, f).reshape({1, prompt, heads, width}).permute({0, 2, 1, 3}), kv, kv,
                   iq, ::tyloi::cuda::tensor(raw, f).reshape({1, prompt, iw}), position, pool, false,
                   ::tyloi::cuda::zeros({1, prompt, heads, width}, h));
    source.wait();
    auto state = source.capture_session(prompt);
    source.reset();
    source.release_idle();
    auto ram_state = *state;
    ram_state.kv = std::make_shared<tq::RamKvSnapshot>(*state->kv);
    auto ssd_state = ram_state;
    ssd_state.kv = std::make_shared<tq::RamKvSnapshot>(*state->kv);
    std::array<unsigned, 3> reads{};
    for (std::size_t id = 0; id < state->kv->blocks.size(); ++id) {
        const unsigned tier = fixed ? (*fixed == 8 ? 1 : 2) : id % 3;
        const auto input = state->kv->blocks[id].read();
        auto encoded = input;
        if (!fixed && tier)
            encoded = tq::CpuTqBlockFitter(input, int(input.key.size() / 512), 1)
                          .image(tier == 1 ? tq::Precision{8, 8} : tq::Precision{4, 4});
        auto bytes = std::make_shared<std::vector<std::uint8_t>>(encoded.key);
        bytes->insert(bytes->end(), encoded.value.begin(), encoded.value.end());
        auto image = std::make_shared<tq::RamKvImage>();
        image->owner = bytes;
        image->key = bytes->data();
        image->value = bytes->data() + encoded.key.size();
        image->key_bytes = encoded.key.size();
        image->value_bytes = encoded.value.size();
        image->key_bits = encoded.key_bits;
        image->value_bits = encoded.value_bits;
        image->key_state_bits = encoded.key_state_bits;
        image->value_state_bits = encoded.value_state_bits;
        auto& memory = ram_state.kv->blocks[id];
        memory.image = image;
        memory.backing.reset();
        memory.tier = tq::RamKvTier(tier);
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->key_bytes = image->key_bytes;
        backing->value_bytes = image->value_bytes;
        backing->key_bits = image->key_bits;
        backing->value_bits = image->value_bits;
        backing->key_state_bits = image->key_state_bits;
        backing->value_state_bits = image->value_state_bits;
        backing->tier = tq::RamKvTier(tier);
        qsa_test::reader(*backing).read_range = [bytes, tier, &reads](std::size_t, std::size_t) {
            ++reads[tier];
            return *bytes;
        };
        if (id % 2)
            qsa_test::reader(*backing).read_range_into = [bytes, tier, &reads](std::size_t, std::uint8_t* output,
                                                                               std::size_t count) {
                if (count != bytes->size())
                    throw std::runtime_error("Direct mixed prefix size changed");
                ++reads[tier];
                std::memcpy(output, bytes->data(), count);
            };
        auto& disk = ssd_state.kv->blocks[id];
        disk.image.reset();
        disk.backing = std::move(backing);
        disk.tier = tq::RamKvTier::Ssd;
    }
    for (std::size_t cache_bytes : {std::size_t(0), std::size_t(1) << 20}) {
        setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", std::to_string(cache_bytes));
        setting("TYLOINFER_QSA_TQ_DIRECTORY", directory + "/" + std::to_string(cache_bytes));
        setting("TYLOINFER_QSA_CPU_INDEXER", cpu_indexer ? "1" : "");
        tyloi::cuda::QsaTqCache actual(256, heads, kh, width, index_heads, iw, budget, f, true, fixed, {},
                                       fixed.has_value());
        setting("TYLOINFER_QSA_CPU_INDEXER", "");
        tyloi::cuda::QsaTqCache reference(256, heads, kh, width, index_heads, iw, budget, f, false, fixed, {},
                                          fixed.has_value());
        const auto index_bytes = std::size_t(64) * (iw + 2) * sizeof(std::int16_t);
        if (actual.host_indexer_bytes() != (cpu_indexer ? index_bytes : 0) || reference.host_indexer_bytes())
            throw std::runtime_error("QSA CPU Indexer opt-in used the wrong physical tier");
        verify_metadata(actual, true);
        verify_metadata(reference, false);
        for (int n = 1; n <= 8; ++n) {
            actual.reset();
            actual.restore_session(ssd_state, true);
            reference.reset();
            reference.restore_session(ram_state, false);
            auto keys = ::tyloi::cuda::full({1, n, kh, width}, .042, h),
                 q = ::tyloi::cuda::full({1, heads, n, width}, .061, h);
            auto raw_next = ::tyloi::cuda::full({1, n, iw}, .033, f),
                 index_query = ::tyloi::cuda::full({1, n, index_heads, iw}, -.023, f);
            auto next = ::tyloi::cuda::arange(prompt, prompt + n, f.dtype(::tyloi::kInt64)).reshape({1, n});
            auto gate = ::tyloi::cuda::full({1, n, heads, width}, .31, h),
                 out = ::tyloi::cuda::empty({n, heads, width}, h);
            const auto expected = reference.forward(q, keys, keys, index_query, raw_next, next, pool, false, gate)
                                      .to(::tyloi::kCPU, ::tyloi::kFloat32)
                                      .contiguous();
            const auto per_query = std::size_t(index_heads * iw) * sizeof(float) + sizeof(std::int64_t) +
                                   std::size_t((budget + 6) / 4) * sizeof(tq::SelectedBlock);
            const auto mapped_indexer = cpu_indexer && !scalar_indexer;
            const auto indexer_pin = cpu_indexer ? n * per_query + (mapped_indexer ? 2 * sizeof(std::uint32_t) : 0) : 0;
            if (actual.indexer_capture_pinned_bytes(n, mapped_indexer) != indexer_pin ||
                actual.indexer_capture_pinned_bytes(0, mapped_indexer) ||
                reference.indexer_capture_pinned_bytes(n, mapped_indexer))
                throw std::runtime_error("QSA CPU Indexer capture pinning disagrees with the planned mode");
            if (!actual.graph_task_supported())
                throw std::runtime_error("Original-precision prefix disabled SSD Graph reads");
            actual.prepare_decode_tokens(n, true, 8);
            tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
            if (cpu_indexer && !scalar_indexer)
                window.allow_mapped_qsa_indexer();
            qsa_test::capture(window, [&] {
                actual.forward_pending_graph(q, keys, keys, index_query, raw_next, next, gate, out, pool);
            });
            const auto expected_segments = cpu_indexer && scalar_indexer ? 2 : 1;
            if (window.segments() != expected_segments)
                throw std::runtime_error("Mixed prefix used an unexpected CUDA Graph boundary");
            window.run();
            actual.advance_graph(n);
            const auto result = out.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
            double error = 0, energy = 0, maximum = 0;
            for (int64_t i = 0; i < result.numel(); ++i) {
                const double a = result.data_ptr<float>()[i], b = expected.data_ptr<float>()[i], d = a - b;
                error += d * d;
                energy += b * b;
                maximum = std::max(maximum, std::abs(d));
            }
            if (maximum > 2e-4 || !std::isfinite(error))
                throw std::runtime_error("Mixed prefix Graph/RAM mismatch M=" + std::to_string(n) +
                                         " cache=" + std::to_string(cache_bytes) + " max=" + std::to_string(maximum) +
                                         " NMSE=" + std::to_string(error / std::max(energy, 1e-30)));
            actual.wait();
            reference.wait();
            if (n == 1) {
                std::vector<const tyloi::DenseTensor*> retained;
                actual.append_graph_tensors(1, retained);
                std::vector<const void*> addresses;
                for (const auto* tensor : retained)
                    addresses.push_back(tensor->data_ptr());
                constexpr int appended = 7;
                auto more_keys = ::tyloi::cuda::full({1, appended, kh, width}, .042, h);
                auto more_query = ::tyloi::cuda::full({1, heads, appended, width}, .061, h);
                auto more_raw = ::tyloi::cuda::full({1, appended, iw}, .033, f);
                auto more_index = ::tyloi::cuda::full({1, appended, index_heads, iw}, -.023, f);
                auto more_positions = ::tyloi::cuda::arange(prompt + 1, prompt + 1 + appended, f.dtype(::tyloi::kInt64))
                                          .reshape({1, appended});
                auto more_gate = ::tyloi::cuda::full({1, appended, heads, width}, .31, h);
                actual.forward(more_query, more_keys, more_keys, more_index, more_raw, more_positions, pool, false,
                               more_gate);
                reference.forward(more_query, more_keys, more_keys, more_index, more_raw, more_positions, pool, false,
                                  more_gate);
                actual.prepare_decode_tokens(1, true, 8);
                retained.clear();
                actual.append_graph_tensors(1, retained);
                if (retained.size() != addresses.size())
                    throw std::runtime_error("Append changed decode Graph storage count");
                for (std::size_t at = 0; at < retained.size(); ++at)
                    if (retained[at]->data_ptr() != addresses[at])
                        throw std::runtime_error("Append replaced retained decode Graph storage");
                next.fill_(prompt + 1 + appended);
                const auto resumed_expected =
                    reference.forward(q, keys, keys, index_query, raw_next, next, pool, false, gate)
                        .to(::tyloi::kCPU, ::tyloi::kFloat32)
                        .contiguous();
                window.run();
                actual.advance_graph(1);
                const auto resumed = out.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
                for (int64_t at = 0; at < resumed.numel(); ++at)
                    if (!std::isfinite(resumed.data_ptr<float>()[at]) ||
                        std::abs(resumed.data_ptr<float>()[at] - resumed_expected.data_ptr<float>()[at]) > 2e-4)
                        throw std::runtime_error("Retained decode Graph changed attention after append");
                actual.wait();
                reference.wait();
            }
            if (fixed && n >= 4) {
                const auto completed = actual.ram()->snapshot((prompt + n) / 4);
                const auto expected_tier = *fixed == 8 ? tq::RamKvTier::Affine8 : tq::RamKvTier::Tq4;
                if (completed->blocks.back().tier != expected_tier)
                    throw std::runtime_error("Fixed-precision Graph appended a block in another tier");
            }
        }
    }
    if (fixed) {
        const auto canonical = *fixed == 8 ? 1 : 2;
        if (!reads[canonical])
            throw std::runtime_error("Fixed-precision Graph did not fetch its cold KV");
        std::cout << "Fixed " << *fixed
                  << "-bit KV SSD Graph/RAM parity and cold fetch M=1..8 PASS CPU Indexer=" << cpu_indexer << '\n';
        return;
    }
    for (auto n : reads)
        if (!n)
            throw std::runtime_error("Mixed prefix test did not recall every encoding");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    std::cout << "Original FP16/Affine8/TQ4 prefix M1..8, single SSD Graph submission, exact RAM reference and VRAM "
                 "LRU on/off PASS\n";
}

void graph_capability_is_read_only(const std::string& directory) {
    setting("TYLOINFER_QSA_RAM_KV_BITS", "16");
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    setting("TYLOINFER_QSA_TQ_DIRECTORY", directory);
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    tyloi::cuda::QsaTqCache cache(64, 2, 1, 64, 1, 8, 8, f, true);
    auto q = ::tyloi::cuda::zeros({1, 2, 8, 64}, f), kv = ::tyloi::cuda::full({1, 8, 1, 64}, .03125, f);
    auto iq = ::tyloi::cuda::zeros({1, 8, 1, 8}, f), raw = ::tyloi::cuda::zeros({1, 8, 8}, f),
         gate = ::tyloi::cuda::zeros({1, 8, 2, 64}, f);
    auto positions = ::tyloi::cuda::arange(8, f.dtype(::tyloi::kInt64)).reshape({1, 8});
    const auto pool = [](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
    cache.forward(q, kv, kv, iq, raw, positions, pool, false, gate);
    cache.wait();
    cache.prepare_decode_tokens(1, true, 8);
    const auto before = cache.stats();
    struct RestoreBudget {
        ~RestoreBudget() { setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0"); }
    } restore;
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "1");
    ::tyloi::DenseTensor result;
    tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
    qsa_test::capture(window, [&] {
        if (!cache.graph_task_supported())
            throw std::runtime_error("Graph capability changed with the RAM budget");
        result = ::tyloi::cuda::ones({1}, f) + 1;
    });
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    window.run();
    const auto after = cache.stats();
    if (before.resident_bytes != after.resident_bytes || before.demotions != after.demotions ||
        before.promotions != after.promotions || before.canonical_read_bytes != after.canonical_read_bytes ||
        cache.position() != 8 || result.cpu().data_ptr<float>()[0] != 2)
        throw std::runtime_error("Graph capability query changed cached KV");
    std::cout << "Graph capability query under changing RAM budget and CUDA capture performs no fitting, reclamation "
                 "or KV mutation PASS\n";
}

} // namespace qsa_ram_runtime
