#include "batch_plan_reuse_test.h"
#include "tests/qsa_reader_fixture.h"
#include "engine/backends/cpu/ops/attention/qsa_indexer.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/executor/qsa/prefill_archive.h"
#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/state/kv/offload.h"
#include "engine/state/kv/qsa/session.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/state/kv/qsa/ram_policy.h"
#include "engine/tensor/encoding/qsa/tq_cpu.h"
#include "engine/memory/host.h"
#include "engine/memory/budget.h"
#include "engine/memory/operation_timing.h"
#include "engine/models/session/snapshot.h"
#include "engine/state/session/sessions.h"
#include "engine/weights/memory.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "rotary_yarn_check.h"
#include "qsa_publication_batch_test.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

template <class Forward> void capture(tyloi::cuda::DecodeWindow& window, Forward&& forward) {
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            forward();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (!warm)
            break;
        recording->pause();
        recording->resume();
    }
    recording->complete();
}

void setting(const char* name, const std::string& value) {
    // Empty means clear the override on every platform. A present empty RAM
    // limit is an explicit zero-byte cap in KvMemoryManager, not a reset.
    if (value.empty())
        tyloi::cuda::env_clear(name);
    else
        tyloi::cuda::env_set(name, value.c_str());
}
void run(int bits, int heads, int width, std::size_t cache_bytes, int initial_count = 11, bool resident = false,
         bool async_history = false, bool fixed_precision = false) {
    setting("TYLOINFER_QSA_RAM_KV_BITS", std::to_string(bits));
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", std::to_string(cache_bytes));
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    constexpr int kh = 2, iw = 13, length = 192;
    tyloi::cuda::QsaTqCache cache(192, heads, kh, width, 3, iw, 192, f, false,
                                  resident ? std::optional<int>(0) : std::nullopt, {}, resident || fixed_precision);
    if (resident)
        cache.set_budget(1);
    std::vector<float> source(length * kh * width);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = .04f * std::sin(float(i) * .13f) + .01f * std::cos(float(i) * .007f);
    auto values = ::tyloi::cuda::tensor(source, f).reshape({1, length, kh, width});
    const auto pool = [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, f); };
    const auto verify = [&](const auto& output, int start, int count) {
        const auto actual = output.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
        double error = 0, energy = 0;
        for (int row = 0; row < count; ++row)
            for (int head = 0; head < heads; ++head)
                for (int d = 0; d < width; ++d) {
                    double mean = 0, power = 0;
                    for (int t = 0; t <= start + row; ++t) {
                        const auto x = source[(t * kh + head / (heads / kh)) * width + d];
                        mean += x;
                        power += x * x;
                    }
                    mean *= .5 / (start + row + 1);
                    power *= .25 / (start + row + 1);
                    const double difference =
                        actual.template data_ptr<float>()[(row * heads + head) * width + d] - mean;
                    if (!std::isfinite(difference))
                        throw std::runtime_error("Nonfinite RAM attention output");
                    error += difference * difference;
                    energy += power;
                }
        const auto tolerance = bits == 16 ? 2e-6 : bits == 8 ? 2e-4 : .02;
        if (error > tolerance * std::max(energy, 1e-30))
            throw std::runtime_error("RAM attention failed independent causal reference: bits=" + std::to_string(bits) +
                                     " NMSE=" + std::to_string(error / energy));
        if (cache.position() != start + count)
            throw std::runtime_error("RAM append position mismatch");
    };
    const auto append = [&](int start, int count) {
        auto query = ::tyloi::cuda::zeros({1, heads, count, width}, h), raw = ::tyloi::cuda::zeros({1, count, iw}, f),
             iq = ::tyloi::cuda::zeros({1, count, 3, iw}, f);
        auto gate = ::tyloi::cuda::zeros({1, count, heads, width}, h),
             destination = ::tyloi::cuda::empty({count, heads, width}, h);
        auto positions = ::tyloi::cuda::arange(start, start + count, f.dtype(::tyloi::kInt64)).reshape({1, count});
        auto v = values.narrow(1, start, count);
        verify(cache.forward(query, v, v, iq, raw, positions, pool, false, gate, destination), start, count);
    };
    // The second large chunk must reuse its complete layer staging, including
    // a partial microblock and different query tiles, before Graph decode.
    int token = 0;
    for (int count : {initial_count, 67, 1, 2, 3, 4, 5, 6, 7, 8}) {
        append(token, count);
        token += count;
    }
    tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
    auto query = ::tyloi::cuda::zeros({1, heads, 1, width}, h), raw = ::tyloi::cuda::zeros({1, 1, iw}, f),
         iq = ::tyloi::cuda::zeros({1, 1, 3, iw}, f);
    auto gate = ::tyloi::cuda::zeros({1, 1, heads, width}, h), destination = ::tyloi::cuda::empty({1, heads, width}, h);
    auto v = ::tyloi::cuda::empty({1, 1, kh, width}, f),
         positions = ::tyloi::cuda::empty({1, 1}, f.dtype(::tyloi::kInt64));
    int enqueued = 0;
    for (int i = 0; i < 9; ++i, ++token) {
        v.copy_(values.narrow(1, token, 1));
        positions.copy_(::tyloi::cuda::tensor(std::vector<int64_t>{token}, f.dtype(::tyloi::kInt64)).reshape({1, 1}));
        cache.prepare_decode(true);
        const auto kind = cache.device_graph_kind(1);
        if (kind != 1)
            throw std::runtime_error("All-RAM decode did not reuse its single-token graph");
        if (!graph.valid())
            capture(graph,
                    [&] { cache.forward_pending_graph(query, v, v, iq, raw, positions, gate, destination, pool); });
        if (cache.graph_history_requires_completion() != (token % 4 == 3))
            throw std::runtime_error("History completion guard missed a block publication boundary");
        if (async_history && !cache.graph_history_requires_completion() && graph.enqueue_if_device_only())
            ++enqueued;
        else
            graph.run();
        cache.advance_graph(1, async_history ? 0 : -1);
        verify(destination, token, 1);
    }
    if (async_history && resident && !enqueued)
        throw std::runtime_error("Resident history graph never enqueued asynchronously");
    if (bits == 8) {
        cache.wait();
        cache.reset(true);
        for (auto& value : source)
            value = -.7f * value + .013f;
        values.copy_(::tyloi::cuda::tensor(source, f).reshape({1, length, kh, width}));
        append(0, 3);
        for (token = 3; token < 12; ++token) {
            v.copy_(values.narrow(1, token, 1));
            positions.fill_(token);
            cache.prepare_decode(true);
            graph.run();
            cache.advance_graph(1);
            verify(destination, token, 1);
        }
    }
    cache.wait();
    const auto before = cache.stats();
    const auto memory = cache.ram_memory();
    if (resident) {
        if (memory || cache.ram() || before.demotions || before.blocks_per_tier.back() != before.blocks)
            throw std::runtime_error("Resident INT8 cache changed placement or precision");
    } else if (!memory || memory->payload != before.resident_bytes || memory->allocated < memory->payload ||
               memory->disk)
        throw std::runtime_error("QSA RAM telemetry lost payload, physical pages or placement");
    if (before.blocks != std::size_t(token / 4) || !before.resident_bytes)
        throw std::runtime_error("RAM cache accounting lost completed blocks");
    if (resident) {
        auto snapshot = cache.capture_session(token);
        cache.reset();
        cache.restore_session(*snapshot, false);
        append(token, 2);
    }
    cache.truncate(5);
    append(5, 7);
    cache.reset();
    append(0, 3);
    append(3, 5);
    cache.wait();
    if (resident && bits == 8) {
        cache.prepare_decode(true);
        cache.reset(true);
        const auto bytes = [&] {
            std::size_t result = 0;
            for (const auto& tensor : cache.resident_tensors())
                if (tensor.defined())
                    result += tensor.nbytes();
            return result;
        };
        const auto retained = bytes();
        cache.reset();
        if (bytes() >= retained)
            throw std::runtime_error("Empty explicit reset retained the graph encoding buffer");
    }
    std::cout << "QSA RAM runtime causal M1..8, FP16 gate, immutable archive, Graph phases and rollback PASS bits="
              << bits << " heads=" << heads << " width=" << width << " cache=" << cache_bytes << "\n";
}
void batch_pool_positions() {
    namespace qsa = tyloinfer::qsa;
    const auto f = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat32);
    const auto integer = f.dtype(tyloi::kInt64);
    auto input = tyloi::cuda::zeros({8, 2}, f), tail = tyloi::cuda::zeros({4, 2}, f);
    auto staged = tyloi::cuda::empty({3, 12, 2}, f);
    for (int n = 1; n <= 8; ++n)
        for (int phase = 0; phase < 4; ++phase)
            for (int axes : {1, 3})
                for (bool previous : {false, true}) {
                    const int count = (n + 6) / 4, axis_stride = 2 * n + 3;
                    std::vector<int64_t> absolute(axes * axis_stride, -1);
                    for (int a = 0; a < axes; ++a)
                        for (int i = 0; i < n; ++i)
                            absolute[a * axis_stride + 2 * i] = 100 * a + 7 * i + phase;
                    const std::vector<int64_t> prior{71, 83, 97, previous ? 1 : 0};
                    auto values = tyloi::cuda::tensor(absolute, integer), history = tyloi::cuda::tensor(prior, integer);
                    auto position = tyloi::cuda::tensor(std::vector<int64_t>{phase}, integer);
                    auto starts = tyloi::cuda::empty({axes, count}, integer);
                    qsa::PendingTail old{tail.data_ptr<float>(), tail.data_ptr<float>(), tail.data_ptr<float>(),
                                         nullptr, nullptr};
                    const qsa::PendingPoolPositions pool{values.data_ptr<int64_t>(),
                                                         history.data_ptr<int64_t>(),
                                                         starts.data_ptr<int64_t>(),
                                                         axis_stride,
                                                         2,
                                                         axes};
                    const auto status =
                        qsa::tq_stage_graph_batch(input.data_ptr(), input.data_ptr(), input.data_ptr(), false, false,
                                                  false, old, position.data_ptr<int64_t>(), staged.data_ptr<float>(),
                                                  staged.data_ptr<float>() + 24, staged.data_ptr<float>() + 48, n,
                                                  4 * count, 1, 1, 1, 2, 1, 2, 1, 2, mfq_current_cuda_stream(), pool);
                    if (status)
                        throw std::runtime_error(cudaGetErrorString(cudaError_t(status)));
                    const auto actual = starts.cpu();
                    for (int a = 0; a < axes; ++a)
                        for (int b = 0; b < count; ++b) {
                            const auto offset = std::clamp(4 * b - phase, 0, n - 1);
                            const auto expected = b          ? absolute[a * axis_stride + 2 * offset]
                                                  : previous ? prior[a]
                                                             : absolute[a * axis_stride] - phase;
                            if (actual.data_ptr<int64_t>()[a * count + b] != expected)
                                throw std::runtime_error(
                                    "Fused QSA block positions changed absolute axes or pending history");
                        }
                }
    std::cout << "QSA fused batch positions M1..8, all phases, strided axes and history PASS\n";
}
void snapshot_roundtrip(int bits, bool resident = false) {
    setting("TYLOINFER_QSA_RAM_KV_BITS", std::to_string(bits));
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", std::to_string(1 << 20));
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    constexpr int heads = 6, kh = 2, width = 63, iw = 7, length = 160;
    tyloi::cuda::QsaTqCache cache(length, heads, kh, width, 1, iw, 32, f, false,
                                  resident ? std::optional<int>(0) : std::nullopt, {}, resident);
    std::vector<float> kv(length * kh * width), raw_values(length * iw), queries(length * heads * width),
        iq_values(length * iw);
    for (std::size_t i = 0; i < kv.size(); ++i)
        kv[i] = .13f * std::sin(float(i) * .017f);
    for (std::size_t i = 0; i < raw_values.size(); ++i) {
        raw_values[i] = std::sin(float(i) * .071f);
        iq_values[i] = std::cos(float(i) * .029f);
    }
    for (std::size_t i = 0; i < queries.size(); ++i)
        queries[i] = .2f * std::cos(float(i) * .011f);
    const auto values = ::tyloi::cuda::tensor(kv, f).reshape({1, length, kh, width}),
               raw = ::tyloi::cuda::tensor(raw_values, f).reshape({1, length, iw});
    const auto query = ::tyloi::cuda::tensor(queries, f).reshape({1, length, heads, width}).permute({0, 2, 1, 3});
    const auto iq = ::tyloi::cuda::tensor(iq_values, f).reshape({1, length, 1, iw});
    const auto pool = [](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
    const auto append = [&](int begin, int count) {
        auto positions = ::tyloi::cuda::arange(begin, begin + count, f.dtype(::tyloi::kInt64)).reshape({1, count});
        auto gate = ::tyloi::cuda::zeros({1, count, heads, width}, f);
        return cache
            .forward(query.narrow(2, begin, count), values.narrow(1, begin, count), values.narrow(1, begin, count),
                     iq.narrow(1, begin, count), raw.narrow(1, begin, count), positions, pool, false, gate)
            .to(::tyloi::kCPU)
            .contiguous();
    };
    const auto same = [](const auto& a, const auto& b) {
        if (a.sizes() != b.sizes() || std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()))
            throw std::runtime_error("Packed RAM session changed index selection or attention output");
    };
    // Score tiling must keep the first canonical GPU image alive across all
    // queries, including nonconstant index selection and a partial last block.
    setting("TYLOINFER_QSA_PREFILL_SCORE_BYTES", std::to_string(64ULL << 20));
    const auto expected_initial = append(0, 129);
    cache.reset();
    setting("TYLOINFER_QSA_PREFILL_SCORE_BYTES", "512");
    const auto actual_initial = append(0, 129);
    for (std::int64_t i = 0; i < expected_initial.numel(); ++i)
        if (std::abs(expected_initial.data_ptr<float>()[i] - actual_initial.data_ptr<float>()[i]) > 2e-5f)
            throw std::runtime_error("Score tiling changed fresh canonical attention");
    setting("TYLOINFER_QSA_PREFILL_SCORE_BYTES", std::to_string(64ULL << 20));
    auto snapshot = cache.capture_session(129);
    const auto expected = append(129, 17);
    cache.reset();
    cache.release_idle();
    cache.restore_session(*snapshot, false);
    same(expected, append(129, 17));
    auto older = cache.capture_session(125);
    cache.truncate(125);
    const auto expected_older = append(125, 4);
    cache.reset();
    cache.release_idle();
    cache.restore_session(*older, false);
    same(expected_older, append(125, 4));
    if (snapshot->kv->blocks.size() != 32 || snapshot->index.size() != 32 || snapshot->tail_keys.size(1) != 1)
        throw std::runtime_error("Packed RAM session omitted its partial tail");
#ifdef TYLOINFER_NATIVE_CUDA_RUNTIME
    cache.reset();
    std::map<const tyloi::state::qsa::IndexArchive*, std::shared_ptr<tyloi::state::qsa::IndexArchive>> archives;
    for (const auto& image : snapshot->index)
        archives.emplace(image.get(), image);
    for (const auto& image : older->index)
        archives.emplace(image.get(), image);
    std::size_t expected_release = 0;
    for (const auto& [identity, image] : archives)
        if (image->resident)
            expected_release += image->resident->capacity();
    const auto host_before = tyloi::cuda::tensor_host_bytes.load();
    auto released = std::make_shared<tyloinfer::qsa::RamKvReadSource>();
    released->read_range = [](std::size_t, std::size_t) { return std::vector<std::uint8_t>{}; };
    for (const auto& [identity, image] : archives)
        image->bind(released, 0, 0);
    if (!expected_release || host_before - tyloi::cuda::tensor_host_bytes.load() != expected_release)
        throw std::runtime_error("Indexer archive RAM was uncharged or retained after prefix binding");
#endif
    std::cout << "QSA RAM packed snapshot, exact nonzero INT16 index and partial/older-tail continuation PASS bits="
              << bits << "\n";
}
void pressure(const std::string& directory) {
    setting("TYLOINFER_QSA_RAM_KV_BITS", "16");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", std::to_string(1 << 20));
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", std::to_string(7 << 20));
    setting("TYLOINFER_QSA_TQ_DIRECTORY", directory);
    constexpr int prompt = 8192, heads = 6, kh = 2, width = 63, iw = 4;
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    tyloi::cuda::QsaTqCache cache(prompt + 128, heads, kh, width, 1, iw, 64, f, true);
    const auto pool = [&](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
    float recall_center = .125f;
    const auto append = [&](int start, int count, bool move_query) {
        auto values = ::tyloi::cuda::full({1, count, kh, width}, .03125, f),
             query = ::tyloi::cuda::zeros({1, heads, count, width}, h);
        std::vector<float> raw_values(count * iw), iq_values(count * iw);
        for (int i = 0; i < count; ++i) {
            const float x = float((start + i) / 4) / float(prompt / 4);
            raw_values[i * iw] = x;
            raw_values[i * iw + 1] = x * x;
            if (move_query) {
                iq_values[i * iw] = 2 * recall_center;
                iq_values[i * iw + 1] = -1.f;
            }
        }
        auto raw = ::tyloi::cuda::tensor(raw_values, f).reshape({1, count, iw}),
             iq = ::tyloi::cuda::tensor(iq_values, f).reshape({1, count, 1, iw});
        auto positions = ::tyloi::cuda::arange(start, start + count, f.dtype(::tyloi::kInt64)).reshape({1, count});
        auto gate = ::tyloi::cuda::zeros({1, count, heads, width}, h),
             destination = ::tyloi::cuda::empty({count, heads, width}, h);
        auto result = cache.forward(query, values, values, iq, raw, positions, pool, false, gate, destination)
                          .to(::tyloi::kCPU, ::tyloi::kFloat32)
                          .contiguous();
        for (int64_t i = 0; i < result.numel(); ++i)
            if (std::abs(result.data_ptr<float>()[i] - .015625f) > .001f)
                throw std::runtime_error("RAM/SSD selected attention lost constant-value reconstruction");
    };
    append(0, prompt, false);
    append(prompt, 1, false);
    cache.wait();
    const auto cold = cache.stats();
    std::size_t in_ram = 0;
    for (auto n : cold.blocks_per_tier)
        in_ram += n;
    if (!cold.demotions || in_ram >= cold.blocks || cold.resident_bytes > 7 << 20)
        throw std::runtime_error("Runtime RAM pressure did not quantize and evict to session SSD: demotions=" +
                                 std::to_string(cold.demotions) + " in_ram=" + std::to_string(in_ram) + " blocks=" +
                                 std::to_string(cold.blocks) + " bytes=" + std::to_string(cold.resident_bytes));
    if (cold.resident_bytes > (7 << 20) - (7 << 20) / 64)
        throw std::runtime_error("SSD pressure left no batch margin for fresh KV and hot recalls");
    {
        // Preserve the mixed checkpoint but discard any still-valid GPU
        // staging copies so this recall exercises the SSD-to-RAM path.
        const auto state = cache.capture_session(prompt + 1);
        cache.restore_session(*state, true);
    }
    std::vector<bool> on_ssd;
    {
        const auto state = cache.capture_session(prompt + 1);
        for (const auto& block : state->kv->blocks)
            on_ssd.push_back(!block.image && bool(block.backing));
    } // Do not retain resident readers during promotion.
    // The dot product is 2*center*x - x*x. Aim its peak at the actual cold
    // band, even when maintenance completed at a different prefill boundary.
    std::size_t first = 0, longest = 0, current = 0;
    for (std::size_t id = 0; id < on_ssd.size(); ++id) {
        current = on_ssd[id] ? current + 1 : 0;
        if (current > longest) {
            longest = current;
            first = id + 1 - current;
        }
    }
    if (!longest)
        throw std::runtime_error("Runtime RAM pressure left no SSD block to target");
    recall_center = float(first + longest / 2) / float(prompt / 4);
    const auto before_recall = cache.stats();
    append(prompt + 1, 1, true);
    cache.wait();
    const auto hot = cache.stats();
    if (hot.canonical_read_bytes <= before_recall.canonical_read_bytes)
        throw std::runtime_error("Runtime cold-selection query did not read its SSD candidates");
    const auto promoted = [&] {
        const auto state = cache.capture_session(prompt + 2);
        for (std::size_t id = 0; id < on_ssd.size(); ++id)
            if (on_ssd[id] && state->kv->blocks[id].image)
                return true;
        return false;
    };
    if (hot.promotions <= before_recall.promotions || !promoted())
        throw std::runtime_error("Runtime cold SSD selection did not promote hot KV into RAM");
    append(prompt + 2, 1, true);
    cache.wait();
    for (int host_mode : {4, 8}) {
        // Restore the same mixed-precision images for the eager reference.
        // Exercise changing selections and token data, retained graphs,
        // partial/complete blocks and rollback while SSD images remain live.
        tyloi::cuda::QsaTqCache reference(prompt + 128, heads, kh, width, 1, iw, 64, f, true);
        struct Inputs {
            ::tyloi::DenseTensor q, k, v, iq, raw, pos, gate, out;
        };
        std::map<int, Inputs> inputs;
        std::map<std::pair<int, int>, std::unique_ptr<tyloi::cuda::DecodeWindow>> windows;
        for (int n = 1; n <= 8; ++n) {
            auto& x = inputs[n];
            x.q = ::tyloi::cuda::zeros({1, heads, n, width}, h);
            x.k = ::tyloi::cuda::zeros({1, n, kh, width}, h);
            x.v = ::tyloi::cuda::zeros_like(x.k);
            x.iq = ::tyloi::cuda::zeros({1, n, 1, iw}, f);
            x.raw = ::tyloi::cuda::zeros({1, n, iw}, f);
            x.pos = ::tyloi::cuda::zeros({1, n}, f.dtype(::tyloi::kInt64));
            x.gate = ::tyloi::cuda::full({1, n, heads, width}, .31, h);
            x.out = ::tyloi::cuda::empty({n, heads, width}, h);
        }
        int iteration = 0;
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 1, 1, 1, 4}) {
            if (iteration == 6)
                cache.truncate(cache.position() - 3);
            const int64_t start = cache.position();
            auto& x = inputs[n];
            auto state = cache.capture_session(start);
            reference.reset();
            reference.restore_session(*state, true);
            std::vector<float> k(n * kh * width), v(k.size()), q(n * heads * width), r(n * iw), iq(n * iw);
            for (std::size_t i = 0; i < k.size(); ++i) {
                k[i] = .08f * std::sin(float(i) * .13f + iteration);
                v[i] = .1f * std::cos(float(i) * .07f + iteration);
            }
            for (std::size_t i = 0; i < q.size(); ++i)
                q[i] = .2f * std::sin(float(i) * .03f + iteration);
            for (int i = 0; i < n; ++i) {
                r[i * iw] = float(start + i) / prompt;
                r[i * iw + 1] = r[i * iw] * r[i * iw];
                iq[i * iw] = iteration % 2 ? .25f : -.25f;
                iq[i * iw + 1] = iteration % 2 ? -1.f : 1.f;
            }
            x.k.copy_(::tyloi::cuda::tensor(k, f).reshape(x.k.sizes()));
            x.v.copy_(::tyloi::cuda::tensor(v, f).reshape(x.v.sizes()));
            x.q.copy_(::tyloi::cuda::tensor(q, f).reshape(x.q.sizes()));
            x.raw.copy_(::tyloi::cuda::tensor(r, f).reshape(x.raw.sizes()));
            x.iq.copy_(::tyloi::cuda::tensor(iq, f).reshape(x.iq.sizes()));
            x.pos.copy_(::tyloi::cuda::arange(start, start + n, x.pos.options()).reshape({1, n}));
            auto expected = reference.forward(x.q, x.k, x.v, x.iq, x.raw, x.pos, pool, false, x.gate)
                                .to(::tyloi::kCPU, ::tyloi::kFloat32)
                                .contiguous();
            const int kind = cache.device_graph_kind(n);
            if (!kind)
                throw std::runtime_error("SSD disabled its prepared device work");
            if (host_mode == 8 && !cache.graph_task_supported())
                throw std::runtime_error("SSD graph task was unavailable for codec-free backing");
            cache.prepare_decode_tokens(n, true, host_mode);
            auto& window = windows[{n, kind & 3}];
            if (!window)
                window = std::make_unique<tyloi::cuda::DecodeWindow>(mfq_current_cuda_stream());
            if (!window->valid())
                capture(*window,
                        [&] { cache.forward_pending_graph(x.q, x.k, x.v, x.iq, x.raw, x.pos, x.gate, x.out, pool); });
            if (window->segments() != (host_mode == 8 ? 1 : 2))
                throw std::runtime_error("SSD QSA graph submission count changed");
            window->run();
            cache.advance_graph(n);
            auto actual = x.out.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
            double error = 0, energy = 0, maximum = 0;
            for (int64_t i = 0; i < actual.numel(); ++i) {
                const double a = actual.data_ptr<float>()[i], b = expected.data_ptr<float>()[i], d = a - b;
                error += d * d;
                energy += b * b;
                maximum = std::max(maximum, std::abs(d));
            }
            if (!std::isfinite(error) || maximum > .002 || error > 5e-4 * std::max(energy, 1e-30))
                throw std::runtime_error("SSD graph/eager mismatch M=" + std::to_string(n) +
                                         " max=" + std::to_string(maximum));
            if (cache.position() != start + n)
                throw std::runtime_error("SSD graph replay changed its logical epoch");
            ++iteration;
        }
        cache.wait();
        reference.wait();
        std::cout << "QSA RAM/SSD M1..8 host_mode=" << host_mode
                  << " nonconstant Graph/eager parity, retained graphs and rollback PASS\n";
    }
    cache.reset();
    append(0, 3, false);
    cache.wait();
    if (cache.stats().blocks || cache.position() != 3)
        throw std::runtime_error("RAM/SSD reset retained an old logical block");
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    std::cout << "QSA RAM runtime 8192-token pressure16->8->4, session SSD, changed indexer query, hot promotion and "
                 "reset PASS\n";
}
struct RecordingSessions final : tyloi::state::Sessions {
    std::vector<std::size_t> reservations;
    bool persistent_prefix_enabled() const noexcept override { return false; }
    tyloi::state::SessionRestore restore_matching(tyloi::models::State&, const RestoreSnapshot&, tyloi::models::Mtp*,
                                                  const std::string&, const std::vector<std::int64_t>&, std::size_t,
                                                  const std::string&, const std::function<void()>&,
                                                  std::span<const tyloi::MediaSpan>) override {
        return {};
    }
    void store(const std::string&, TextSessionState) override {}
    tyloi::engine::SessionResult control(const tyloi::engine::SessionCommand&) override { return {}; }
    std::vector<std::pair<std::string, double>> metrics() const override { return {}; }
    std::map<int, std::size_t> device_hot_bytes() const override { return {}; }
    std::uint64_t trim_hot(std::uint64_t) override { return 0; }
    void reserve_ram(std::uint64_t bytes) override { reservations.push_back(bytes); }
};

struct BoundBudget {
    tyloi::cuda::Executor& executor = tyloi::cuda::Executor::current();
    RecordingSessions sessions;
    tyloi::weights::Memory memory;
    tyloi::weights::Cache weights;
    tyloi::engine::Budget budget{executor, memory, weights, sessions,
                                 tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device())};

    BoundBudget() { executor.bind_budget(&budget); }
    ~BoundBudget() { executor.bind_budget(nullptr); }
};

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
            capture(graph, [&] { cache.stage_graph_task(selected, 1, 2, live, {}, 0); });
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
            capture(graph, [&] { cache.stage_graph_task(selected, 1, 2, live, {}, 0); });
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
void shared_cache_late_session() {
    namespace tq = tyloinfer::qsa;
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "");
    setting("TYLOINFER_QSA_RAM_SHARED_VRAM_CACHE_BYTES", std::to_string(1 << 20));
    setting("TYLOINFER_QSA_FIXED_CACHE", "1");
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    executor.init_kv({}, true);
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
    auto host = ::tyloi::cuda::empty({2, int64_t(sizeof(tq::SelectedBlock))}, options.device(::tyloi::kCPU));
    for (int i = 0; i < 2; ++i)
        host.data_ptr<tq::SelectedBlock>()[i] = {0, 15};
    const auto selected = host.to(options);
    constexpr int capacity = 16, rows = 4;
    const auto live = ::tyloi::cuda::zeros({capacity, int64_t(sizeof(tq::TqBlockView))}, options);
    const auto stage = [&](tyloi::cuda::QsaRamCache& cache, int queries = 1) {
        const auto view = cache.stage(selected.narrow(0, 0, queries), queries, 1, live, {}, 4, 0, false, queries == 1)
                              .to(::tyloi::kCPU);
        const auto* values = view.data_ptr<tq::TqBlockView>();
        if (queries == 2 && (values[0].key != values[1].key || values[0].value != values[1].value))
            throw std::runtime_error("Duplicate verification reads did not share one KV image");
        return values[0];
    };
    const auto bind = [&](tyloi::cuda::QsaRamCache& cache, std::uint8_t value, int queries) {
        std::vector<tq::MicroblockImage> images(1);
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
    setting("TYLOINFER_QSA_RAM_SHARED_VRAM_CACHE_BYTES", "");
    setting("TYLOINFER_QSA_FIXED_CACHE", "");
    std::cout << "Shared QSA cache accepts later sessions with independent block identities PASS\n";
}
void prefill_recall_arena() {
    namespace tq = tyloinfer::qsa;
    constexpr int query_rows = 8, count = 4, capacity = 16, blocks = 6, block_rows = 4;
    constexpr std::size_t plane_bytes = block_rows * 256 * sizeof(std::uint16_t);
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
    const auto live = ::tyloi::cuda::zeros({capacity, int64_t(sizeof(tq::TqBlockView))}, options);
    tyloi::cuda::QsaRamCache cache(capacity, block_rows, count, 16, options, live, false, {}, {}, false);
    std::vector<tq::MicroblockImage> images(blocks);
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

    auto selection =
        ::tyloi::cuda::empty({query_rows, int64_t(count * sizeof(tq::SelectedBlock))}, options.device(::tyloi::kCPU));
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
            const auto staged =
                cache.stage(selected.narrow(0, begin, rows), rows, count, live, {}, blocks * 4, 0, false, false, true);
            if (staged.nbytes() != std::size_t(rows) * count * sizeof(tq::TqBlockView) ||
                staged.data_ptr() == decode_views)
                throw std::runtime_error("Prefill recall arena does not match its admitted row count");
            const auto host = staged.to(::tyloi::kCPU);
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
            tyloi::DenseTensor output;
            capture(graph, [&] { output = cache.stage(selected.narrow(0, 0, 1), 1, count, live, {}, blocks * 4, 0); });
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
            const auto recalled = output.to(tyloi::kCPU);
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
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", std::to_string(2 * 65536));
    constexpr std::size_t cache_budget = tq::ram_cache_ways * 65552;
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", std::to_string(cache_budget));
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
    constexpr int capacity = 128, count = 16;
    auto live = ::tyloi::cuda::zeros({capacity, int64_t(sizeof(tq::TqBlockView))}, options);
    tyloi::cuda::QsaRamCache cache(capacity, 64, count, 16, options, live, true, directory,
                                   [](const auto&, const auto&) -> std::vector<tq::MicroblockImage> {
                                       throw std::runtime_error("Unexpected spill-cache codec");
                                   });
    std::size_t reads = 0;
    tq::RamKvSnapshot state;
    state.blocks.resize(capacity);
    for (unsigned id = 0; id < capacity; ++id) {
        auto& block = state.blocks[id];
        block.bytes = {65536, 33200, 16760};
        block.access = 1;
        if (id < 2) {
            auto bytes = std::make_shared<std::vector<std::uint8_t>>(65536, std::uint8_t(id + 5));
            auto image = std::make_shared<tq::RamKvImage>();
            image->owner = bytes;
            image->key = bytes->data();
            image->value = bytes->data() + 32768;
            image->key_bytes = image->value_bytes = 32768;
            block.image = image;
        } else {
            auto backing = std::make_shared<tq::RamKvBacking>();
            backing->key_bytes = backing->value_bytes = 8380;
            backing->key_bits = backing->value_bits = 4;
            qsa_test::reader(*backing).read_range = [&, id](std::size_t, std::size_t) {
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
    auto host = ::tyloi::cuda::empty({int64_t(count * sizeof(tq::SelectedBlock))}, options.device(::tyloi::kCPU));
    const auto selections = [&] {
        for (int at = 0; at < count; ++at)
            host.data_ptr<tq::SelectedBlock>()[at] = {ids[at], ids[at] < 0 ? 0u : 15u};
        return host.to(options);
    };
    auto selected = selections();
    const auto verify = [&](const auto& views, unsigned seed) {
        auto records = views.to(::tyloi::kCPU).contiguous();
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
    std::vector<tq::MicroblockImage> fresh(2);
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
    auto collector_fallback = ::tyloi::cuda::zeros({1}, options.dtype(::tyloi::kUInt8));
    capture(collector, [&] {
        collected = cache.collect_graph_selection(selected, 1, count);
        if (!collected)
            collector_fallback.zero_();
    });
    {
        tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
        ::tyloi::DenseTensor views;
        capture(graph, [&] { views = cache.stage(selected, 1, count, live, {}, 8, 0); });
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
            auto image = std::make_shared<tq::RamKvImage>();
            image->owner = bytes;
            image->key = bytes->data();
            image->value = bytes->data() + 32768;
            image->key_bytes = image->value_bytes = 32768;
            block.image = std::move(image);
        } else {
            auto backing = std::make_shared<tq::RamKvBacking>(*block.backing);
            qsa_test::reader(*backing).read_range = [&, id](std::size_t, std::size_t) {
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
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    std::cout << "Same-budget packed SSD cache, live-layout Graph collector, stale-publication retry and exact "
                 "SSD-read counts PASS\n";
}
void graph_source_transaction() {
    namespace tq = tyloinfer::qsa;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8),
               host = options.device(::tyloi::kCPU).pinned_memory(true);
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
         ids = ::tyloi::cuda::empty({2}, host.dtype(::tyloi::kInt32));
    auto flags = ::tyloi::cuda::zeros({16}, host.dtype(::tyloi::kInt32)),
         saved = ::tyloi::cuda::zeros({1}, options.dtype(::tyloi::kInt32)), backup = ::tyloi::cuda::empty_like(sources);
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
        auto current = sources.to(::tyloi::kCPU).contiguous();
        if (std::memcmp(current.data_ptr(), original.data_ptr(), original.nbytes()))
            throw std::runtime_error("SSD graph did not restore its exact source descriptors");
    };
    images.copy_(original);
    for (int id = 0; id < 2; ++id)
        images.data_ptr<tq::RamBlockView>()[id].image.key = payload.data_ptr<std::uint8_t>() + 64 + id * 16;
    control[tq::RamGraphReady] = 1;
    control[tq::RamGraphImages] = 2;
    publish();
    auto current = sources.to(::tyloi::kCPU).contiguous();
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
        auto masks = selected.to(::tyloi::kCPU).contiguous();
        for (int at = 0; at < 2; ++at)
            if (masks.data_ptr<tq::SelectedBlock>()[at].token_mask)
                throw std::runtime_error("SSD graph cancellation retained an active selection");
        if (invalid != 2 && !control[tq::RamGraphError])
            throw std::runtime_error("SSD graph accepted an invalid source generation or count");
    }
    std::cout
        << "SSD Graph publication, exact rollback after cancellation, generation/count rejection and safe masks PASS\n";
}
void ram_pressure_retained_graph() {
    setting("TYLOINFER_QSA_RAM_KV_BITS", "16");
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", std::to_string(1 << 20));
    constexpr int prompt = 8192, heads = 6, kh = 2, width = 63, iw = 4, n = 4;
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    tyloi::cuda::QsaTqCache cache(prompt + 64, heads, kh, width, 1, iw, 64, f, false);
    const auto pool = [](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
    const auto prefill = [&] {
        auto values = ::tyloi::cuda::full({1, prompt, kh, width}, .03125, f);
        auto q = ::tyloi::cuda::zeros({1, heads, prompt, width}, h), iq = ::tyloi::cuda::zeros({1, prompt, 1, iw}, f),
             raw = ::tyloi::cuda::zeros({1, prompt, iw}, f);
        auto position = ::tyloi::cuda::arange(0, prompt, f.dtype(::tyloi::kInt64)).reshape({1, prompt});
        auto gate = ::tyloi::cuda::zeros({1, prompt, heads, width}, h);
        cache.forward(q, values, values, iq, raw, position, pool, false, gate);
        cache.wait();
    };
    prefill();
    auto q = ::tyloi::cuda::zeros({1, heads, n, width}, h), kv = ::tyloi::cuda::full({1, n, kh, width}, .03125, f);
    auto iq = ::tyloi::cuda::zeros({1, n, 1, iw}, f), raw = ::tyloi::cuda::zeros({1, n, iw}, f);
    auto position = ::tyloi::cuda::zeros({1, n}, f.dtype(::tyloi::kInt64)),
         gate = ::tyloi::cuda::zeros({1, n, heads, width}, h), out = ::tyloi::cuda::empty({n, heads, width}, h);
    tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
    for (int iteration = 0; iteration < 4; ++iteration) {
        if (iteration == 3) {
            cache.reset();
            cache.release_idle();
            prefill();
        }
        const auto start = cache.position();
        position.copy_(::tyloi::cuda::arange(start, start + n, position.options()).reshape({1, n}));
        if (iteration == 1) {
            setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", std::to_string(9 << 20));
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
            capture(window, [&] { cache.forward_pending_graph(q, kv, kv, iq, raw, position, gate, out, pool); });
        window.run();
        cache.advance_graph(n);
        const auto actual = out.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
        for (int64_t i = 0; i < actual.numel(); ++i)
            if (std::abs(actual.data_ptr<float>()[i] - .015625f) > .001f)
                throw std::runtime_error("Retained RAM Graph lost its dynamic compact layout after quantization");
    }
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    std::cout
        << "RAM-only16/8/4 pressure, no SSD, retained M4 Graph across slot shrink and idle metadata release PASS\n";
}

void context_preallocation() {
    namespace tq = tyloinfer::qsa;
    using namespace tyloi;
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", "");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    constexpr int capacity = 32, rows = 37;
    const auto options = TensorOptions{}.device(kCUDA).dtype(kUInt8);
    auto live = cuda::zeros({capacity, int64_t(sizeof(tq::TqBlockView))}, options);
    cuda::QsaRamCache cache(
        capacity, rows, 4, 8, options, live, false, "",
        [](const auto&, const auto&) -> std::vector<tq::MicroblockImage> {
            throw std::runtime_error("fixed KV unexpectedly invoked encoding");
        },
        false);
    const auto initial = cache.memory().allocated;
    const auto bytes = ((3 * rows + 3) & ~3) + std::size_t(rows) * 256;
    const auto stride = 2 * ((bytes + 15) & ~std::size_t(15));
    cache.preallocate_context();
    const auto reserved = cache.memory().allocated;
    if (reserved < initial + capacity * stride || cache.memory().payload)
        throw std::runtime_error("KV preallocation did not reserve unused canonical capacity");
    cache.preallocate_context();
    cache.release_idle();
    if (cache.memory().allocated != reserved)
        throw std::runtime_error("KV preallocation repeated or idle cleanup released reserved pages");
    std::vector<std::uint8_t> payload(2 * bytes, 0x21);
    tq::RamKvImage image;
    image.key = payload.data();
    image.value = payload.data() + bytes;
    image.key_bytes = image.value_bytes = bytes;
    image.key_bits = image.value_bits = tq::affine8_tag;
    std::vector<tq::RamKvImage> images(capacity, image);
    cache.append_canonical_views(images, 0);
    cache.wait();
    const auto publication_bytes = capacity * (sizeof(std::int32_t) + sizeof(tq::RamBlockView));
    const auto published = cache.memory().allocated;
    if (cache.stats().blocks != capacity || published > reserved + publication_bytes)
        throw std::runtime_error("canonical appends allocated payload beyond the reserved KV storage");
    auto reader = cache.snapshot(capacity);
    cache.truncate(0);
    cache.release_idle();
    if (reader->blocks.front().read().key != std::vector<std::uint8_t>(bytes, 0x21))
        throw std::runtime_error("KV reset corrupted a retained prefix reader");
    reader.reset();
    cache.release_idle();
    if (cache.memory().allocated < reserved || cache.memory().allocated > published || cache.memory().payload)
        throw std::runtime_error(
            "KV reset did not preserve reusable preallocated storage: reserved=" + std::to_string(reserved) +
            " published=" + std::to_string(published) + " allocated=" + std::to_string(cache.memory().allocated) +
            " payload=" + std::to_string(cache.memory().payload));
    std::cout << "QSA context preallocation, reuse, reset and prefix lifetime PASS\n";
}

void restore_reservation_and_idle_release() {
    namespace tq = tyloinfer::qsa;
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", "");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    constexpr int count = 1024;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
    const auto make_state = [](int rows) {
        tq::RamKvSnapshot result;
        const auto bytes =
            ((2 * rows + (rows + 1) / 2 + (3 * rows + 7) / 8 + 3) & ~std::size_t(3)) + std::size_t(rows) * 128;
        for (int id = 0; id < count; ++id) {
            auto data = std::make_shared<std::vector<std::uint8_t>>(2 * bytes, std::uint8_t(id));
            auto image = std::make_shared<tq::RamKvImage>();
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
    const auto unexpected_codec = [](const auto&, const auto&) -> std::vector<tq::MicroblockImage> {
        throw std::runtime_error("Unpressured restore unexpectedly invoked the codec");
    };
    tyloi::cuda::QsaRamCache first(count, 32, 16, 4, options, first_live, false, "", unexpected_codec);
    tyloi::cuda::QsaRamCache second(count, 64, 16, 4, options, second_live, false, "", unexpected_codec);
    auto idle_live = ::tyloi::cuda::zeros_like(first_live);
    tyloi::cuda::QsaRamCache unused(count, 32, 16, 4, options, idle_live, false, "", unexpected_codec);
    // Enough for the two active layers. Dividing by an unused third cache
    // would incorrectly quantize/spill the larger layer during restore.
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", std::to_string(2 * bytes(second_state) + (1 << 20)));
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
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", "");
    std::cout << "All-layer prefix reservation with different geometry, unused cache excluded, interrupted restore and "
                 "cross-thread idle KV release PASS\n";
}

void fragmented_ram_capacity(const std::string& directory, bool foreground) {
    namespace tq = tyloinfer::qsa;
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_get_stream_from_pool();
    const MfqCudaStreamGuard guard(stream);
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", std::to_string(64u << 20));
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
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
        qsa_test::reader(*backing).read_range = [id, part](auto, auto) {
            return std::vector<std::uint8_t>(part * 2, std::uint8_t(id));
        };
        auto& block = state.blocks[id];
        block.backing = backing;
        block.bytes.fill(part * 2);
        block.access = id + 1;
        block.tier = tq::RamKvTier::Tq4;
    }
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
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
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", std::to_string(before.allocated * 3 / 4 + (1u << 20)));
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
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", "");
    std::cout << "Fragmented pinned KV: physical slab release, hot LRU/version preservation and GPU address "
                 "publication PASS\n";
}
void ssd_kv_preserves_expert_ram(const std::string& directory) {
    namespace tq = tyloinfer::qsa;
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    constexpr std::size_t shared_ram_cap = 4 << 20;
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", std::to_string(shared_ram_cap));
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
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
        qsa_test::reader(*backing).read_range = [id, part](std::size_t, std::size_t) {
            return std::vector<std::uint8_t>(2 * part, std::uint8_t(id));
        };
        auto& block = state.blocks[id];
        block.backing = std::move(backing);
        block.bytes = {2 * part, 2 * part, 2 * part};
        block.access = id + 1;
        block.tier = tq::RamKvTier::Tq4;
    }
    BoundBudget bound;
    auto& reservations = bound.sessions.reservations;
    const auto options = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8);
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
    tq::MicroblockImage appended;
    appended.key.resize(part, 19);
    appended.value = appended.key;
    appended.key_bits = appended.value_bits = 4;
    cache.append(std::vector<tq::MicroblockImage>(128, appended), (blocks + 128) * 4, false);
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
    setting("TYLOINFER_KV_RAM_LIMIT_BYTES", "");
    std::cout << "SSD KV restore/growth retains RAM experts, exact cold read and mixed RAM-only reservation PASS\n";
}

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
    capture(graph, [&] {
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

void mixed_prefix_graph(const std::string& directory, std::optional<int> fixed = {},
                        std::optional<bool> host_metadata = {}, bool cpu_indexer = false, bool scalar_indexer = false) {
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
            capture(window,
                    [&] { actual.forward_pending_graph(q, keys, keys, index_query, raw_next, next, gate, out, pool); });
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
    capture(window, [&] {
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

void prefill_loan_lifetime() {
    setting("TYLOINFER_QSA_RAM_KV_BITS", "16");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    auto cache = std::make_unique<tyloi::cuda::QsaTqCache>(128, 6, 2, 64, 3, 13, 128, f, false);
    tyloi::cuda::RotaryEmbedding rotary(8, 128, 10000., {}, false, true);
    const auto index_weight = ::tyloi::cuda::full({13}, 1, f);
    const auto append = [&](int start, int count) {
        auto q = ::tyloi::cuda::zeros({1, 6, count, 64}, h), v = ::tyloi::cuda::full({1, count, 2, 64}, .03125, f);
        auto raw = ::tyloi::cuda::zeros({1, count, 13}, f), iq = ::tyloi::cuda::zeros({1, count, 3, 13}, f),
             gate = ::tyloi::cuda::zeros({1, count, 6, 64}, h);
        auto positions = ::tyloi::cuda::arange(start, start + count, f.dtype(::tyloi::kInt64)).reshape({1, count});
        auto out = cache->forward(
            q, v, v, iq, raw, positions,
            [&](const auto& x, const auto& blocks) {
                if (start)
                    return rotary.pool_normalized(x, index_weight, blocks, 4, 1e-5);
                return ::tyloi::cuda::zeros({1, x.size(1) / 4, 13}, f);
            },
            false, gate);
        const auto actual = out.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
        for (int64_t i = 0; i < actual.numel(); ++i)
            if (std::abs(actual.data_ptr<float>()[i] - .015625f) > .00001f)
                throw std::runtime_error("QSA workspace loan changed causal attention");
    };
    append(0, 4);
    cache->wait();
    auto storage = ::tyloi::cuda::empty({8 << 20}, f.dtype(::tyloi::kUInt8));
    context->begin_workspace_loan({{storage.data_ptr(), storage.nbytes()}}, stream);
    try {
        append(4, 33);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        cache->collect();
        context->suspend_workspace_loan();
        context->end_workspace_loan();
    } catch (...) {
        context->suspend_workspace_loan();
        cache.reset();
        try {
            context->end_workspace_loan();
        } catch (...) {
        }
        throw;
    }
    append(37, 7);
    cache->wait();
    std::cout << "QSA growing prefill workspace survives expert-loan release and later continuation PASS\n";
}
bool prefill_allocation_plan_regression() {
    using namespace tyloi;
    constexpr std::size_t MiB = 1ULL << 20;
    // Earlier runtime tests can retain small tensors in their workspace pool.
    // Use a separate ordinary pool while keeping the real device-wide budget.
    cuda::ContextSet contexts;
    cuda::ContextGuard context_guard(contexts);
    const auto context = cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    context->reclaim_idle_memory();
    if (context->available_memory() < 512 * MiB) {
        std::cout << "SKIP: QSA allocation-plan fixture needs 512 MiB of available device memory\n";
        return false;
    }
    struct Environment {
        std::vector<std::pair<const char*, std::optional<std::string>>> saved;
        void set(const char* key, const char* value) {
            saved.emplace_back(key, cuda::env_value(key));
            cuda::env_set(key, value);
        }
        ~Environment() {
            for (auto it = saved.rbegin(); it != saved.rend(); ++it)
                if (it->second)
                    cuda::env_set(it->first, it->second->c_str());
                else
                    cuda::env_clear(it->first);
        }
    } environment;
    environment.set("TYLOINFER_QSA_CACHE_MODE", "fp16");
    environment.set("TYLOINFER_QSA_RAM_KV_BITS", "16");
    environment.set("TYLOINFER_QSA_RAM_BUDGET_BYTES", "134217728");
    environment.set("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    environment.set("TYLOINFER_QSA_PREFILL_SCORE_BYTES", "67108864");
    environment.set("TYLOINFER_QSA_CPU_INDEXER", "0");
    environment.set("TYLOINFER_QSA_PREFILL_STAGING", "1");
    const auto f = TensorOptions{}.device(Device(kCUDA, mfq_current_cuda_device())).dtype(kFloat32);
    const auto h = f.dtype(kFloat16);
    constexpr int heads = 16, index_width = 8;
    struct Case {
        const char* name;
        int requested, kv_heads, width;
        bool fragmented, reused;
        std::size_t loan;
        bool window = false;
        std::size_t ordinary_allowance = 4 * MiB;
    };
    const std::array cases{Case{"contiguous", 128, 1, 64, false, false, 32 * MiB},
                           Case{"fragmented", 128, 1, 64, true, false, 32 * MiB},
                           Case{"ordinary", 1280, 16, 256, false, false, 256 * MiB, false, 64 * MiB},
                           Case{"reused", 1280, 16, 256, false, true, 256 * MiB, false, 64 * MiB},
                           Case{"whole-window", 129, 1, 64, true, false, 32 * MiB, true}};
    for (const auto& test : cases) {
        const int attention_budget = (test.requested + 3) / 4 * 4;
        const auto make_cache = [&] {
            // Match QsaCore::State: persistent metadata must not pin ordinary
            // workspace pages that this fixture is trying to constrain.
            cuda::ResidentAllocationScope resident;
            return std::make_unique<cuda::QsaTqCache>(test.requested + 16, heads, test.kv_heads, test.width, 1,
                                                      index_width, attention_budget, f, false);
        };
        auto cache = make_cache();
        const auto fresh_growth = cache->prefill_resident_growth_bytes(test.requested);
        const auto value = [](int token, int column) {
            // Exactly representable FP16 values give a nonconstant independent
            // causal oracle without an extra quantization reference.
            return .03125f + float((token + 3 * column) % 17 - 8) / 512.f;
        };
        const auto verify = [&](const DenseTensor& result, int start, int count) {
            double squared_error = 0, energy = 0, maximum = 0;
            for (int row = 0; row < count; ++row)
                for (int column = 0; column < test.width; ++column) {
                    double expected = 0;
                    for (int token = 0; token <= start + row; ++token)
                        expected += value(token, column);
                    expected *= .5 / double(start + row + 1);
                    for (int head = 0; head < heads; ++head) {
                        const auto actual = result.data_ptr<float>()[(row * heads + head) * test.width + column];
                        if (!std::isfinite(actual))
                            throw std::runtime_error("QSA planned execution produced nonfinite values");
                        const auto difference = double(actual) - expected;
                        squared_error += difference * difference;
                        energy += expected * expected;
                        maximum = std::max(maximum, std::abs(difference));
                    }
                }
            // Use the same normalized error bound as the FP16 causal-cache
            // reference above; the canonical Hadamard image is rounded to FP16.
            if (squared_error > 2e-6 * energy)
                throw std::runtime_error(std::string("QSA planned causal reference mismatch: ") + test.name +
                                         " maximum=" + std::to_string(maximum) +
                                         " relative_mse=" + std::to_string(squared_error / energy) +
                                         " first=" + std::to_string(result.data_ptr<float>()[0]));
        };
        std::int64_t pooled_blocks = 0;
        const auto execute = [&](int start, int count, DenseTensor output = {}) {
            const bool own_output = !output.defined();
            auto query = cuda::zeros({1, heads, count, test.width}, h);
            auto key = cuda::zeros({1, count, test.kv_heads, test.width}, f);
            auto host_value = cuda::empty({1, count, test.kv_heads, test.width}, f.device(kCPU));
            for (int token = 0; token < count; ++token)
                for (int head = 0; head < test.kv_heads; ++head)
                    for (int column = 0; column < test.width; ++column)
                        host_value.data_ptr<float>()[(token * test.kv_heads + head) * test.width + column] =
                            value(start + token, column);
            auto values = host_value.to(f);
            auto iq = cuda::zeros({1, count, 1, index_width}, f);
            auto raw = cuda::zeros({1, count, index_width}, f);
            auto gate = cuda::zeros({1, count, heads, test.width}, h);
            if (own_output)
                output = cuda::empty({count, heads, test.width}, h);
            auto positions = cuda::arange(start, start + count, f.dtype(kInt64)).reshape({1, count});
            const auto pool = [&](const DenseTensor& raw_values, const DenseTensor& block_positions) {
                if (block_positions.numel() != raw_values.size(1) / 4)
                    throw std::runtime_error("QSA planned pooling lost its block positions");
                pooled_blocks += block_positions.numel();
                return cuda::zeros({1, raw_values.size(1) / 4, index_width}, f);
            };
            const auto result = cache->forward(query, key, values, iq, raw, positions, pool, false, gate, output);
            if (cache->position() != start + count)
                throw std::runtime_error("QSA plan execution lost selected rows");
            if (own_output) {
                const auto host = result.cpu().to(kFloat32).contiguous();
                cache->wait();
                verify(host, start, count);
            }
        };
        // Exercise the same public operator without a limit first. This warms
        // library state and independently verifies the numerical fixture.
        execute(0, test.requested);
        cache->truncate(0);
        cache->wait();
        pooled_blocks = 0;
        if (!test.reused) {
            cache.reset();
            context->reclaim_idle_memory();
            cache = make_cache();
        }
        const auto growth = cache->prefill_resident_growth_bytes(test.requested);
        if (test.reused && !(growth < fresh_growth))
            throw std::runtime_error("QSA append/archive reuse fixture did not preserve its allocations");

        struct BudgetLoan {
            std::shared_ptr<cuda::Context> context;
            std::unique_ptr<cuda::QsaTqCache>& cache;
            cudaStream_t stream;
            std::size_t saved_limit;
            bool active = false;
            ~BudgetLoan() {
                if (active) {
                    (void)cudaStreamSynchronize(stream);
                    context->suspend_workspace_loan();
                    cache.reset();
                    try {
                        context->end_workspace_loan();
                    } catch (...) {
                        context->retire_workspace_loan();
                    }
                }
                try {
                    context->set_memory_limit(saved_limit);
                } catch (...) {
                }
            }
            void finish() {
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                cache->collect();
                context->suspend_workspace_loan();
                context->end_workspace_loan();
                active = false;
                context->set_memory_limit(saved_limit);
            }
        } loan{context, cache, stream, context->memory_stats().limit};
        const auto blocks = test.fragmented ? 16 : 1;
        const auto block_bytes = test.loan / blocks;
        constexpr std::size_t guard_bytes = 256;
        // A loan backing is resident weight storage. Allocating it in the
        // temporary pool would leave its page padding available as extra scratch.
        auto backing = [&] {
            cuda::RoutedWeightAllocationScope resident;
            return std::make_shared<DenseTensor>(
                cuda::empty({std::int64_t(test.loan + blocks * guard_bytes)}, f.dtype(kUInt8)));
        }();
        backing->fill_(0x5a);
        std::vector<std::pair<void*, std::size_t>> regions;
        for (int block = 0; block < blocks; ++block)
            regions.emplace_back(backing->data_ptr<std::uint8_t>() + block * (block_bytes + guard_bytes), block_bytes);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        context->reclaim_idle_memory();
        // Retain otherwise reusable resident pages so cache growth is tested
        // against the controlled process allowance, not allocator page padding.
        std::vector<DenseTensor> occupied_resident_pages;
        for (int page = 0; page < 64; ++page) {
            const auto idle = context->allocation_headroom().resident_reusable;
            if (idle <= MiB)
                break;
            {
                cuda::ResidentAllocationScope resident;
                occupied_resident_pages.push_back(cuda::empty({std::int64_t(MiB)}, f.dtype(kUInt8)));
            }
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (context->allocation_headroom().resident_reusable >= idle)
                throw std::runtime_error("QSA fixture could not occupy reusable resident pages");
        }
        if (context->allocation_headroom().resident_reusable > MiB)
            throw std::runtime_error("QSA fixture resident padding exceeds its bounded setup");
        // Resident growth needs room for the allocator's physical pages. The
        // larger cases exceed that allowance even when their loan is sufficient.
        const auto ordinary_allowance = test.ordinary_allowance;
        std::size_t ordinary = 0;
        // Pool retirement can lower process residency during set_memory_limit.
        // Existing reusable bytes are part of the allowance, not extra capacity.
        // Establish the measured allowance after retirement, not its old peak.
        for (int attempt = 0; attempt < 4; ++attempt) {
            const auto reusable = context->reusable_workspace_bytes();
            if (reusable > ordinary_allowance)
                throw std::runtime_error("QSA fixture has excess live ordinary-pool padding: " +
                                         std::to_string(reusable));
            const auto baseline = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
            context->set_memory_limit(baseline + ordinary_allowance - reusable);
            ordinary = context->available_memory() + context->reusable_workspace_bytes();
            if (ordinary == ordinary_allowance)
                break;
        }
        if (ordinary != ordinary_allowance)
            throw std::runtime_error(
                "QSA fixture could not establish its ordinary allocation allowance: " + std::to_string(ordinary) +
                " reusable=" + std::to_string(context->reusable_workspace_bytes()));
        const auto room = context->allocation_headroom();
        if (test.kv_heads > 1 && ((growth > room.free + room.resident_reusable) == test.reused))
            throw std::runtime_error("QSA fixture failed to isolate ordinary growth from reusable buffers: growth=" +
                                     std::to_string(growth) + " free=" + std::to_string(room.free) +
                                     " resident_reusable=" + std::to_string(room.resident_reusable));
        context->begin_workspace_loan(regions, stream, backing);
        loan.active = true;
        if (context->workspace_available() != test.loan || context->workspace_largest_available(stream) != block_bytes)
            throw std::runtime_error("QSA fixture lost its controlled continuous/fragmented loan geometry");
        cuda::QsaTqCache::PrefillInputs inputs;
        // These are the actual tensors allocated by execute(), in that order;
        // no attention scratch or cache allocation formula is duplicated.
        inputs.per_row = {std::size_t(heads * test.width) * sizeof(std::uint16_t),
                          std::size_t(test.kv_heads * test.width) * sizeof(float),
                          std::size_t(test.kv_heads * test.width) * sizeof(float),
                          index_width * sizeof(float),
                          index_width * sizeof(float),
                          std::size_t(heads * test.width) * sizeof(std::uint16_t)};
        if (test.window)
            inputs.fixed.push_back(std::size_t(test.requested) * heads * test.width * sizeof(std::uint16_t));
        else
            inputs.per_row.push_back(std::size_t(heads * test.width) * sizeof(std::uint16_t));
        inputs.per_row.push_back(sizeof(std::int64_t));
        std::optional<cuda::QsaTqCache::PrefillScope> whole_window;
        if (test.window)
            whole_window.emplace(*cache, test.requested);
        const auto before = context->memory_stats().allocated;
        const auto selected = cache->prefill_rows(test.requested, inputs);
        if (context->memory_stats().allocated != before || cache->position() != 0)
            throw std::runtime_error("QSA row planning allocated memory or mutated request state");
        const bool complete = !test.fragmented && (test.kv_heads == 1 || test.reused);
        if (selected <= 8 || selected > test.requested ||
            (complete ? selected != test.requested : selected == test.requested))
            throw std::runtime_error(std::string("QSA exact allocation selection mismatch: ") + test.name +
                                     " selected=" + std::to_string(selected) + " ordinary=" + std::to_string(ordinary));
        if (test.window) {
            const auto tail = test.requested % selected;
            if (tail <= 0 || tail > 8 || tail % 4 == 0)
                throw std::runtime_error("QSA whole-window fixture did not reach its partial decode tail");
            // Match forward_adaptive: select once, then allocate the complete
            // output once, and keep that owner through every selected tile.
            auto full_output = cuda::empty({test.requested, heads, test.width}, h);
            inputs.fixed.clear();
            for (int begin = 0; begin < test.requested; begin += int(selected)) {
                const auto count = std::min(int(selected), test.requested - begin);
                cache->prepare_prefill_inputs(count, inputs);
                execute(begin, count, full_output.narrow(0, begin, count));
            }
            whole_window.reset();
            const auto result = full_output.cpu().to(kFloat32).contiguous();
            cache->wait();
            full_output = {};
            if (cache->position() != test.requested || pooled_blocks != test.requested / 4)
                throw std::runtime_error("QSA whole-window execution omitted a tile or pooled a prefix twice");
            verify(result, 0, test.requested);
        } else
            execute(0, int(selected));
        loan.finish();
        if (context->workspace_loan_active())
            throw std::runtime_error("QSA plan left a live workspace loan");
        const auto host_backing = backing->cpu();
        for (int block = 0; block < blocks; ++block) {
            const auto* guard =
                host_backing.data_ptr<std::uint8_t>() + block * (block_bytes + guard_bytes) + block_bytes;
            if (!std::all_of(guard, guard + guard_bytes, [](auto byte) { return byte == 0x5a; }))
                throw std::runtime_error("QSA selected allocation crossed a fragmented-loan guard");
        }
        std::cout << "QSA exact prefill allocation " << test.name << " rows=" << selected << '/' << test.requested
                  << " ordinary=" << ordinary << " loan=" << test.loan << " PASS\n";
    }
    return true;
}

void long_prefill_operand_reuse() {
    setting("TYLOINFER_QSA_RAM_KV_BITS", "16");
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", std::to_string(128ULL << 20));
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    setting("TYLOINFER_QSA_PREFILL_SCORE_BYTES", std::to_string(512ULL << 10));
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    constexpr int history = 17000, queries = 128, heads = 8, kh = 2, width = 256, iw = 13;
    tyloi::cuda::QsaTqCache cache(history + 8192, heads, kh, width, 3, iw, 2048, f, false);
    auto host = ::tyloi::cuda::empty({1, history + queries, kh, width}, f.device(::tyloi::kCPU));
    for (int i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = i % width < 2 ? .03125f : .04f * std::sin(float(i) * .013f);
    auto values = host.to(::tyloi::kCUDA);
    const auto pool = [&](const auto& x, const auto&) { return ::tyloi::cuda::zeros({1, x.size(1) / 4, iw}, f); };
    {
        auto q = ::tyloi::cuda::zeros({1, heads, history, width}, h),
             k = ::tyloi::cuda::zeros({1, history, kh, width}, f);
        auto iq = ::tyloi::cuda::zeros({1, history, 3, iw}, f), raw = ::tyloi::cuda::zeros({1, history, iw}, f);
        auto positions = ::tyloi::cuda::arange(history, f.dtype(::tyloi::kInt64)).reshape({1, history});
        (void)cache.forward(q, k, values.narrow(1, 0, history), iq, raw, positions, pool, true);
        cache.wait();
    }
    {
        const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
        const auto limit = context->memory_stats().limit;
        context->set_memory_limit(std::max(context->resident_memory_usage(), context->memory_stats().allocated) +
                                  (512ULL << 20));
        const auto available = context->available_memory() + context->reusable_workspace_bytes();
        const auto rows = cache.prefill_rows(8192);
        context->set_memory_limit(limit);
        const auto resident = cache.prefill_resident_growth_bytes(8192);
        const auto append_workspace = cache.prefill_workspace_bytes(8192);
        const auto decode_workspace = cache.prefill_workspace_bytes(8);
        if (append_workspace.ordinary != resident || !append_workspace.loanable || decode_workspace.ordinary ||
            decode_workspace.loanable)
            throw std::runtime_error("QSA prefill admission omitted score scratch or charged fixed decode scratch");
        if (rows != 8192)
            throw std::runtime_error("Tiled QSA scores unnecessarily split the outer PP/GEMM batch: rows=" +
                                     std::to_string(rows) + " available=" + std::to_string(available));
    }
    auto q = ::tyloi::cuda::zeros({1, heads, queries, width}, h), k = ::tyloi::cuda::zeros({1, queries, kh, width}, f);
    auto v = values.narrow(1, history, queries), iq = ::tyloi::cuda::zeros({1, queries, 3, iw}, f),
         raw = ::tyloi::cuda::zeros({1, queries, iw}, f);
    auto positions = ::tyloi::cuda::arange(history, history + queries, f.dtype(::tyloi::kInt64)).reshape({1, queries});
    auto gate = ::tyloi::cuda::zeros({1, queries, heads, width}, h);
    std::array<::tyloi::DenseTensor, 2> results;
    std::array<double, 2> elapsed{};
    for (int staged = 0; staged < 2; ++staged) {
        setting("TYLOINFER_QSA_PREFILL_STAGING", std::to_string(staged));
        const auto started = std::chrono::steady_clock::now();
        results[staged] = cache.forward(q, k, v, iq, raw, positions, pool, false, gate)
                              .to(::tyloi::kCPU, ::tyloi::kFloat32)
                              .contiguous();
        elapsed[staged] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        cache.wait();
        if (!staged)
            cache.truncate(history);
    }
    cache.truncate(history);
    const auto canonical = 2 * std::size_t(queries) * kh * width * sizeof(std::uint16_t);
    if (cache.prefill_resident_growth_bytes(queries) != canonical)
        throw std::runtime_error("QSA prefill budget charged reusable append and archive buffers");
    std::vector<tyloi::DenseTensor> tiles;
    {
        tyloi::cuda::QsaTqCache::PrefillScope layer(cache, history + queries);
        const int rows = queries / 2;
        for (int begin = 0; begin < queries; begin += rows) {
            tiles.push_back(cache.forward(q.narrow(2, begin, rows), k.narrow(1, begin, rows), v.narrow(1, begin, rows),
                                          iq.narrow(1, begin, rows), raw.narrow(1, begin, rows),
                                          positions.narrow(1, begin, rows), pool, false, gate.narrow(1, begin, rows)));
        }
    }
    auto layered = tyloi::cuda::cat(tiles, 0).to(tyloi::kCPU, tyloi::kFloat32).contiguous();
    cache.wait();
    const auto append = std::size_t(queries) * (2 * kh * width + iw) * sizeof(float);
    const auto archive = canonical + (queries / 4) * (8 * iw + 2 * (iw + 2));
    if (cache.prefill_resident_growth_bytes(queries) != append + canonical + archive)
        throw std::runtime_error("QSA prefill budget omitted append or archive growth");
    double maximum = 0, layer_difference = 0;
    for (int64_t i = 0; i < results[0].numel(); ++i) {
        const double difference = std::abs(results[0].data_ptr<float>()[i] - results[1].data_ptr<float>()[i]);
        if (!std::isfinite(difference))
            throw std::runtime_error("Long QSA prefill produced nonfinite output");
        maximum = std::max(maximum, difference);
        const double layered_error = std::abs(layered.data_ptr<float>()[i] - results[1].data_ptr<float>()[i]);
        if (!std::isfinite(layered_error))
            throw std::runtime_error("Scoped QSA staging produced nonfinite output");
        layer_difference = std::max(layer_difference, layered_error);
        if (i % width < 2 && std::abs(results[1].data_ptr<float>()[i] - .015625f) > 2e-5f)
            throw std::runtime_error("Long staged QSA changed constant-value causal attention");
    }
    if (maximum > 2e-4)
        throw std::runtime_error("Long staged QSA differs from direct mixed-precision attention");
    if (layer_difference > 2e-4 || cache.position() != history + queries)
        throw std::runtime_error("Scoped QSA staging changed attention or the final position");
    setting("TYLOINFER_QSA_PREFILL_STAGING", "1");
    setting("TYLOINFER_QSA_PREFILL_SCORE_BYTES", std::to_string(64ULL << 20));
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    std::cout << "Long QSA prefill beyond32MiB, multiple score tiles and direct-reference parity PASS max=" << maximum
              << " direct_ms=" << elapsed[0] << " staged_ms=" << elapsed[1] << '\n';
}

void cpu_indexer_prefill() {
    setting("TYLOINFER_QSA_RAM_KV_BITS", "8");
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    setting("TYLOINFER_QSA_PREFILL_SCORE_BYTES", "16384");
    setting("TYLOINFER_QSA_CPU_INDEXER", "");
    constexpr int history = 2049, rows = 48, heads = 4, kv_heads = 1;
    constexpr int width = 64, index_width = 16, budget = 32, index_heads = 1;
    constexpr int capacity = history + rows;
    const auto f = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat32);
    const auto pool = [](const auto& raw, const auto&) { return raw.slice(1, 0, raw.size(1), 4).contiguous(); };
    tyloi::cuda::QsaTqCache reference(capacity, heads, kv_heads, width, index_heads, index_width, budget, f, false, 8,
                                      {}, true);

    std::vector<float> indexed(history * index_width), values(history * width);
    for (int row = 0; row < budget; ++row) {
        indexed[row * index_width] = 2.f;
        indexed[(row + budget) * index_width + 1] = 2.f;
        for (int column = 0; column < width; ++column) {
            values[row * width + column] = .25f;
            values[(row + budget) * width + column] = -.25f;
        }
    }
    {
        auto query = tyloi::cuda::zeros({1, heads, history, width}, f);
        auto keys = tyloi::cuda::zeros({1, history, kv_heads, width}, f);
        auto index_query = tyloi::cuda::zeros({1, history, index_heads, index_width}, f);
        auto raw = tyloi::cuda::tensor(indexed, f).reshape({1, history, index_width});
        auto positions = tyloi::cuda::arange(history, f.dtype(tyloi::kInt64)).reshape({1, history});
        auto value = tyloi::cuda::tensor(values, f).reshape(keys.sizes());
        reference.forward(query, keys, value, index_query, raw, positions, pool, true);
        reference.wait();
    }
    const auto prefix = reference.capture_session(history);
    const auto cache = std::make_shared<tyloi::cuda::QsaTqCache>(capacity, heads, kv_heads, width, index_heads,
                                                                 index_width, budget, f, false, 8, std::string{}, true);
    auto& actual = *cache;
    const auto index_bytes = std::size_t((capacity + 3) / 4) * (index_width + 2) * sizeof(std::int16_t);
    actual.restore_session(*prefix, false);
    const auto restore_growth = actual.fresh_session_growth();
    const tyloi::Device device(tyloi::kCUDA, mfq_current_cuda_device());
    tyloi::cuda::KvMemoryManager placement;
    const auto slot = placement.register_compact_index(device, index_bytes);
    slot->cache = cache;
    setting("TYLOINFER_QSA_CPU_INDEXER", "0");
    if (placement.spill_compact_indexes(device, index_bytes))
        throw std::runtime_error("Automatic Indexer spill ignored an explicit GPU placement");
    setting("TYLOINFER_QSA_CPU_INDEXER", "");
    if (placement.spill_compact_indexes(device, index_bytes) != index_bytes)
        throw std::runtime_error("KV manager did not release the registered Indexer capacity");
    for (const auto& [name, bytes] : placement.metrics()) {
        if ((name == "kv_memory_gpu_bytes" && bytes != 0) || (name == "qsa_indexer_ram_bytes" && bytes != index_bytes))
            throw std::runtime_error("Indexer relocation was counted in the wrong tier");
    }
    if (reference.host_indexer_bytes() || actual.host_indexer_bytes() != index_bytes)
        throw std::runtime_error("QSA prefill test did not separate CPU and CUDA Indexer storage");
    if (actual.fresh_session_growth() != restore_growth)
        throw std::runtime_error("QSA restore lost the original device allocation requirement");

    std::vector<float> probes(rows * index_width);
    for (int row = 0; row < rows; ++row)
        probes[row * index_width + row % 2] = 1.f;
    const auto query = tyloi::cuda::zeros({1, heads, rows, width}, f);
    const auto kv = tyloi::cuda::zeros({1, rows, kv_heads, width}, f);
    const auto index_query = tyloi::cuda::tensor(probes, f).reshape({1, rows, index_heads, index_width});
    const auto raw = tyloi::cuda::zeros({1, rows, index_width}, f);
    const auto positions = tyloi::cuda::arange(history, capacity, f.dtype(tyloi::kInt64)).reshape({1, rows});
    const auto run = [&](tyloi::cuda::QsaTqCache& cache) {
        auto output =
            cache.forward(query, kv, kv, index_query, raw, positions, pool, false).to(tyloi::kCPU).contiguous();
        cache.wait();
        return output.reshape({rows, heads * width});
    };
    const auto expected = run(reference);
    const auto result = run(actual);
    for (int row = 0; row < rows; ++row) {
        const float sign = row % 2 == 0 ? 1.f : -1.f;
        for (int column = 0; column < heads * width; ++column) {
            const auto offset = row * heads * width + column;
            const auto a = result.data_ptr<float>()[offset], b = expected.data_ptr<float>()[offset];
            if (!(sign * a > .15f && std::abs(a - b) < 2e-4f))
                throw std::runtime_error("RAM Indexer prefill selected the wrong blocks at query " +
                                         std::to_string(row));
        }
    }
    if (actual.host_indexer_bytes() != index_bytes || actual.position() != capacity)
        throw std::runtime_error("QSA prefill failed to retain the host Indexer or commit the token range");
    actual.truncate(history);
    actual.relocate_indexer(false);
    const auto round_trip = run(actual);
    if (actual.host_indexer_bytes() || actual.position() != capacity ||
        std::memcmp(expected.data_ptr(), round_trip.data_ptr(), expected.nbytes()))
        throw std::runtime_error("Round-trip QSA Indexer relocation changed the CUDA result");
    std::cout << "RAM Affine16 Indexer relocation and multi-tile prefill match the VRAM Indexer PASS\n";
}

void offload_ram_lru(const std::string& directory) {
    using namespace tyloi;
    constexpr int width = 128, block_rows = 2;
    state::KvOffloadConfig config;
    config.device = Device(kCUDA, mfq_current_cuda_device());
    config.preallocate = true;
    config.gpu_budget_bytes = config.buffer_bytes = 4096;
    config.ram_budget_bytes = 3 * block_rows * width * sizeof(std::uint16_t);
    config.directory = directory;
    auto store = std::make_shared<state::KvOffloadStore>(config);
    const auto source = tyloi::cuda::arange(8 * width, TensorOptions().device(config.device).dtype(kInt64))
                            .to(kFloat16)
                            .reshape({8, width});
    const auto metric = [&](const char* key) {
        for (const auto& [name, value] : store->metrics())
            if (name == key)
                return value;
        throw std::runtime_error(std::string("missing KV metric ") + key);
    };
    const auto expect = [&](const DenseTensor& output, int begin, int count) {
        const auto actual = output.cpu().contiguous();
        const auto expected = source.narrow(0, begin, count).cpu().contiguous();
        if (actual.nbytes() != expected.nbytes() ||
            std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()))
            throw std::runtime_error("RAM KV LRU changed block data");
    };

    state::KvOffloadSequence sequence(store, width, block_rows);
    sequence.append(source.narrow(0, 0, 4));
    {
        state::KvOffloadSequence detached(store, width, block_rows);
        detached.append(source.narrow(0, 6, 2));
    }
    auto workspace = sequence.gather_workspace(1);
    sequence.gather_into({0}, *workspace);
    expect(workspace->rows.dense(), 0, 1);
    if (metric("qsa_kv_ram_hits") != 1)
        throw std::runtime_error("RAM KV gather missed its resident block");

    sequence.append(source.narrow(0, 4, 4));
    store->flush();
    expect(sequence.range(0, 2).dense(), 0, 2);
    if (metric("qsa_kv_ram_hits") != 2)
        throw std::runtime_error("RAM KV gather promotion failed to protect the selected block");
    expect(sequence.range(2, 2).dense(), 2, 2);
    if (metric("qsa_kv_ram_hits") != 2 || metric("qsa_kv_ssd_reads") != 1)
        throw std::runtime_error("RAM KV reclaimed the wrong block");

    sequence.reset();
    sequence.append(source.narrow(0, 0, 6));
    expect(sequence.range(0, 2).dense(), 0, 2);
    if (metric("qsa_kv_ram_hits") != 3)
        throw std::runtime_error("RAM KV released blocks did not return their slots");
    std::cout << "Streamed KV RAM LRU promotion, spill and slot reuse PASS\n";
}

void packed_latent_offload() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int latent = 37, rotary = 20, rows = 11;
    const Device device(kCUDA, mfq_current_cuda_device());
    const auto source = ((gpu::arange(rows * (latent + rotary), TensorOptions().device(device).dtype(kInt64))
                              .remainder(127)
                              .to(kFloat32) -
                          63.0) /
                         64.0)
                            .to(kFloat16)
                            .reshape({rows, latent + rotary});
    const auto equal = [](const DenseTensor& a, const DenseTensor& b) {
        const auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
        if (x.sizes() != y.sizes() || x.scalar_type() != y.scalar_type() ||
            std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()))
            throw std::runtime_error("packed latent KV changed cached rows");
    };
    for (int bits : {4, 8}) {
        const auto lhs = gpu::cuda_kv_encode(source.narrow(1, 0, latent), bits, false);
        const auto rhs = gpu::cuda_kv_encode(source.narrow(1, latent, rotary), bits, false);
        const auto encoded = gpu::cuda_kv_encode_latent(source, latent, rotary, bits);
        equal(encoded, gpu::cat({lhs, rhs}, 1));
        equal(gpu::cuda_kv_decode_latent(encoded, latent, rotary, bits),
              gpu::cat({gpu::cuda_kv_decode(lhs, latent, bits, false), gpu::cuda_kv_decode(rhs, rotary, bits, false)},
                       1));
        const auto bounded = encoded.narrow(0, 0, 6).reshape({2, 3, encoded.size(1)});
        const auto lengths = gpu::tensor(std::vector<std::int64_t>{2, 1}).to(device, kInt32);
        const auto decoded = gpu::cuda_kv_decode_latent(bounded, latent, rotary, bits, lengths);
        for (int lane = 0; lane < 2; ++lane)
            equal(decoded.select(0, lane).narrow(0, 0, 2 - lane),
                  gpu::cuda_kv_decode_latent(bounded.select(0, lane).narrow(0, 0, 2 - lane), latent, rotary, bits));
        const auto empty_lane = gpu::tensor(std::vector<std::int64_t>{2, 0}).to(device, kInt32);
        const auto padded = gpu::cuda_kv_decode_latent(bounded, latent, rotary, bits, empty_lane);
        equal(padded.select(0, 1).select(0, 0), gpu::zeros({latent + rotary}, padded.options()));

        state::KvOffloadConfig config;
        config.device = device;
        config.preallocate = true;
        config.ssd_enabled = false;
        config.gpu_budget_bytes = config.buffer_bytes = 4096;
        config.ram_budget_bytes = encoded.nbytes();
        auto store = std::make_shared<state::KvOffloadStore>(config);
        state::KvOffloadSequence sequence(store, encoded.size(1), 4, kInt32);
        sequence.append(encoded.narrow(0, 0, 3));
        sequence.append(encoded.narrow(0, 3, 6));
        const auto bookmark = sequence.bookmark();
        const auto prefix = sequence.range_host(0, 9);
        sequence.append(encoded.narrow(0, 9, rows - 9));
        {
            state::KvOffloadSequence restored(store, encoded.size(1), 4, kInt32);
            // The prior partial tail expired when the live sequence grew.
            // Sharing the complete prefix avoids storing two copies in this arena.
            restored.restore_host(prefix, bookmark);
            equal(restored.range_host(0, 9).dense(), encoded.narrow(0, 0, 9));
            equal(sequence.range_host(0, rows).dense(), encoded);
        }
        const auto snapshot = sequence.range_host(0, rows);
        equal(snapshot.dense(), encoded);
        sequence.reset();
        sequence.append_host(snapshot);
        sequence.truncate(5);
        sequence.append(encoded.narrow(0, 5, rows - 5));
        equal(sequence.range_host(0, rows).dense(), encoded);

        const auto selected =
            gpu::tensor(std::vector<std::int64_t>{7, 1, 7, -1, 10}).to(device, kInt32).reshape({1, 1, 5});
        const auto [got, remapped] =
            sequence.gather_selected(selected, reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream()));
        equal(got.dense(), encoded.index_select(0, gpu::tensor(std::vector<std::int64_t>{7, 1, 10}).to(device)));
        equal(remapped.dense(),
              gpu::tensor(std::vector<std::int64_t>{0, 1, 0, -1, 2}).to(device, kInt32).reshape({1, 1, 5}));

        const auto windows = gpu::tensor(std::vector<std::int64_t>{7, 1, -1, 10, 1, 10, 0, 2, -1, 0, 3, 3})
                                 .to(device, kInt32)
                                 .reshape({1, 4, 3});
        constexpr auto header = 4 * sizeof(std::int64_t);
        const auto per_row = state::KvOffloadStore::gather_layout(1, encoded.size(1), kInt32).gpu_bytes() - header;
        const auto extra = (config.buffer_bytes - header) / 3 - per_row;
        std::vector<std::pair<DenseTensor, DenseTensor>> gathered;
        sequence.gather_selected_windows(
            windows, reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream()), extra,
            [&](Tensor payload, Tensor indices, int64_t first) {
                if (first != int64_t(gathered.size()) * 2 || indices.size(1) != 2)
                    throw std::runtime_error(
                        "Streamed KV did not group overlapping queries within its staging reservation");
                gathered.emplace_back(payload.dense().clone(), indices.dense().clone());
            });
        if (gathered.size() != 2)
            throw std::runtime_error("Streamed KV ignored its admitted gather workspace");
        for (std::size_t blocks = 0; blocks < gathered.size(); ++blocks) {
            const auto& [payload, indices] = gathered[blocks];
            const auto source_ids =
                blocks == 0 ? std::vector<std::int64_t>{7, 1, 10} : std::vector<std::int64_t>{0, 2, 3};
            const auto remap = blocks == 0 ? std::vector<std::int64_t>{0, 1, -1, 2, 1, 2}
                                           : std::vector<std::int64_t>{0, 1, -1, 0, 2, 2};
            equal(payload, encoded.index_select(0, gpu::tensor(source_ids).to(device)));
            equal(indices, gpu::tensor(remap).to(device, kInt32).reshape({1, 2, 3}));
        }
    }
    std::cout << "Packed latent KV codec, host snapshots, rollback and selected gather PASS\n";
}

void weighted_indexer_parity() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    const auto options = TensorOptions().device(Device(kCUDA, mfq_current_cuda_device()));
    constexpr int heads = 2, queries = 3, pools = 4, group = 4, top = 2;
    const std::vector<std::int64_t> positions{3, 15, 15};
    const auto offsets = gpu::tensor(positions, options.dtype(kInt64));
    for (int width : {8, 13}) {
        std::vector<std::int16_t> records(std::size_t(pools) * (width + 2));
        const int first[]{3, 10, 6, 7}, second[]{0, 20, 2, 0};
        for (int i = 0; i < pools; ++i) {
            auto* record = records.data() + i * (width + 2);
            record[0] = std::int16_t(first[i] + 1);
            record[1] = std::int16_t(second[i] + 1);
            record[width] = 0x3c00;
            record[width + 1] = 1;
        }
        std::vector<float> q(queries * heads * width), weights(queries * heads);
        for (int i = 0; i < queries; ++i) {
            q[(i * heads) * width] = 1;
            q[(i * heads + 1) * width + 1] = 1;
            weights[i * heads] = 1;
            weights[i * heads + 1] = -.5f;
        }
        auto keys =
            gpu::tensor(std::vector<std::int64_t>(records.begin(), records.end()), options.dtype(kInt64)).to(kInt16);
        auto query = gpu::tensor(q, options.dtype(kFloat32));
        auto learned = gpu::tensor(weights, options.dtype(kFloat32));
        auto output = gpu::empty({queries, pools}, options.dtype(kFloat32));
        for (bool keep : {false, true}) {
            std::vector<std::int32_t> selected(queries * top);
            cpu::weighted_indexer_topk(q.data(), weights.data(), positions.data(), queries, heads, width,
                                       records.data(), pools, group, keep, top, 2, selected.data());
            TYLOINFER_CUDA_CHECK(static_cast<cudaError_t>(tyloinfer::qsa::index_pool_affine16_scores(
                query.data_ptr<float>(), keys.data_ptr<std::int16_t>(), learned.data_ptr<float>(),
                offsets.data_ptr<std::int64_t>(), output.data_ptr<float>(), queries, heads, width, pools, group, keep,
                mfq_current_cuda_stream(), nullptr, 0, 1)));
            const auto scores = output.cpu();
            for (int row = 0; row < queries; ++row) {
                const auto* values = scores.data_ptr<float>() + row * pools;
                std::vector<int> ranked;
                for (int pool = 0; pool < pools; ++pool)
                    if (std::isfinite(values[pool]))
                        ranked.push_back(pool);
                std::sort(ranked.begin(), ranked.end(),
                          [&](int a, int b) { return values[a] == values[b] ? a < b : values[a] > values[b]; });
                for (int i = 0; i < top; ++i) {
                    const auto expected = i < int(ranked.size()) ? ranked[i] : -1;
                    if (selected[row * top + i] != expected)
                        throw std::runtime_error("Weighted CPU Affine16 Indexer disagrees with CUDA selection");
                }
            }
            if (selected[2] != (keep ? 2 : 3) || selected[3] != (keep ? 0 : 2))
                throw std::runtime_error("IndexPool lost the signed head weights or causal tail mask");
        }
    }
    std::cout << "Weighted CPU/CUDA Affine16 IndexPool parity PASS\n";
}

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::cout << "SKIP: CUDA unavailable\n";
        return 77;
    }
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    if (argc == 2 && std::string(argv[1]) == "--plan-reuse-check") {
        check_batch_plan_reuse();
        std::cout << "Batch decode and verification plan reuse PASS\n";
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--batch-pool-check") {
        batch_pool_positions();
        shared_cache_late_session();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--resident-int8-check") {
        run(8, 8, 64, 0, 11, true);
        run(8, 16, 256, 0, 11, true);
        snapshot_roundtrip(8, true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--async-history-check") {
        run(8, 8, 64, 0, 11, true, true);
        run(8, 16, 256, 0, 11, true, true);
        run(8, 8, 64, 0, 11, false, true);
        run(4, 8, 64, 0, 11, false, true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--preallocation-check") {
        context_preallocation();
        restore_reservation_and_idle_release();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--prefill-pinning-check") {
        prefill_pinning();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--prefill-allocation-plan-check") {
        return prefill_allocation_plan_regression() ? 0 : 77;
    }
    if (argc == 2 && std::string(argv[1]) == "--rotary-yarn-check") {
        check_rotary_yarn_fusion();
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "--weighted-indexer") {
        weighted_indexer_parity();
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "--packed-latent") {
        packed_latent_offload();
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "--cpu-indexer") {
        int mapped = 0, unified = 0;
        TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, mfq_current_cuda_device()));
        TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, mfq_current_cuda_device()));
        if (!mapped || !unified)
            return 77;
        const auto directory = std::filesystem::path(argv[1]);
        mixed_prefix_graph((directory / "simd").string(), 8, {}, true);
        mixed_prefix_graph((directory / "scalar").string(), 8, {}, true, true);
        cpu_indexer_prefill();
        return 0;
    }
    check_batch_plan_reuse();
    if (argc > 2 && std::string(argv[2]) == "--fixed") {
        const std::filesystem::path directory = argv[1];
        for (int bits : {8, 4})
            mixed_prefix_graph((directory / "fixed" / std::to_string(bits)).string(), bits);
        for (const bool mapped : {false, true})
            mixed_prefix_graph((directory / (mapped ? "host-metadata" : "device-metadata")).string(), 8, mapped);
        return 0;
    }
    prefill_pinning();
    offload_ram_lru(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "offload-lru").string());
    packed_latent_offload();
    weighted_indexer_parity();
    reclaimer_lifetime();
    restore_reservation_and_idle_release();
    ssd_kv_preserves_expert_ram(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "expert-priority").string());
    for (bool foreground : {true, false})
        fragmented_ram_capacity((std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") /
                                 (foreground ? "fragmented-foreground" : "fragmented-capacity"))
                                    .string(),
                                foreground);
    prefill_loan_lifetime();
    (void)prefill_allocation_plan_regression();
    long_prefill_operand_reuse();
    prefill_layer_bytes(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "prefill-layer").string());
    prefill_pressure_recheck(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "prefill-pressure").string());
    prefill_recall_arena();
    shared_cache_late_session();
    const auto graph_pool = tyloi::cuda::GraphPoolLease::acquire(
        tyloi::cuda::default_context(mfq_current_cuda_device()), mfq_current_cuda_stream());
    graph_capability_is_read_only(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "capability").string());
    shared_stage_admission_lifetime(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "shared-stage").string());
    mixed_prefix_graph(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "mixed-prefix").string());
    graph_source_transaction();
    check_qsa_publication_batch();
    for (int bits : {16, 8, 4})
        for (std::size_t bytes : {std::size_t(0), std::size_t(1) << 20}) {
            run(bits, 6, 63, bytes);
            run(bits, 24, 256, bytes);
            run(bits, 12, 257, bytes);
        }
    // Force both eviction and a full working-set fit while replaying the
    // same graph after a reset with new values at the old block indices.
    for (std::size_t bytes : {std::size_t(96) << 10, std::size_t(1) << 20})
        run(8, 16, 256, bytes, 11, false, false, true);
    for (int bits : {16, 8, 4})
        snapshot_roundtrip(bits);
    ram_pressure_retained_graph();
    pressure(argc > 1 ? argv[1] : (std::filesystem::current_path() / "qsa-ram-runtime-ssd-test-data").string());
    combined_ram_caps(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "combined-caps").string());
    failed_ssd_copy((std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "failure").string());
    packed_spill_cache(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "packed-spill").string());
    std::cout << "QSA RAM runtime integration checks PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
