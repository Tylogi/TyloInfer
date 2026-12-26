#include "qsa_ram_runtime_cases.h"
#include "qsa_capture_fixture.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/state/kv/qsa/session.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace qsa_ram_runtime {

void setting(const char* name, const std::string& value) {
    // Empty means clear the override on every platform. A present empty RAM
    // limit is an explicit zero-byte cap in KvMemoryManager, not a reset.
    if (value.empty())
        tyloi::cuda::env_clear(name);
    else
        tyloi::cuda::env_set(name, value.c_str());
}
void run(int bits, int heads, int width, std::size_t cache_bytes, bool fixed_precision) {
    setting("TYLOINFER_QSA_RAM_KV_BITS", std::to_string(bits));
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", std::to_string(cache_bytes));
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32),
               h = f.dtype(::tyloi::kFloat16);
    constexpr int kh = 2, iw = 13, length = 192;
    if (heads < kh || heads % kh != 0)
        throw std::invalid_argument("QSA query heads must form complete KV groups");
    tyloi::cuda::QsaTqCache cache(192, heads, kh, width, 3, iw, 192, f, false, std::nullopt, {}, fixed_precision);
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
    for (int count : {11, 67, 1, 2, 3, 4, 5, 6, 7, 8}) {
        append(token, count);
        token += count;
    }
    tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
    auto query = ::tyloi::cuda::zeros({1, heads, 1, width}, h), raw = ::tyloi::cuda::zeros({1, 1, iw}, f),
         iq = ::tyloi::cuda::zeros({1, 1, 3, iw}, f);
    auto gate = ::tyloi::cuda::zeros({1, 1, heads, width}, h), destination = ::tyloi::cuda::empty({1, heads, width}, h);
    auto v = ::tyloi::cuda::empty({1, 1, kh, width}, f),
         positions = ::tyloi::cuda::empty({1, 1}, f.dtype(::tyloi::kInt64));
    for (int i = 0; i < 9; ++i, ++token) {
        v.copy_(values.narrow(1, token, 1));
        positions.copy_(::tyloi::cuda::tensor(std::vector<int64_t>{token}, f.dtype(::tyloi::kInt64)).reshape({1, 1}));
        cache.prepare_decode(true);
        const auto kind = cache.device_graph_kind(1);
        if (kind != 1)
            throw std::runtime_error("All-RAM decode did not reuse its single-token graph");
        if (!graph.valid())
            qsa_test::capture(
                graph, [&] { cache.forward_pending_graph(query, v, v, iq, raw, positions, gate, destination, pool); });
        if (cache.graph_history_requires_completion() != (token % 4 == 3))
            throw std::runtime_error("History completion guard missed a block publication boundary");
        graph.run();
        cache.advance_graph(1);
        verify(destination, token, 1);
    }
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
    if (!memory || memory->payload != before.resident_bytes || memory->allocated < memory->payload || memory->disk)
        throw std::runtime_error("QSA RAM telemetry lost payload, physical pages or placement");
    if (before.blocks != std::size_t(token / 4) || !before.resident_bytes)
        throw std::runtime_error("RAM cache accounting lost completed blocks");
    cache.truncate(5);
    append(5, 7);
    cache.reset();
    append(0, 3);
    append(3, 5);
    cache.wait();
    std::cout << "QSA RAM runtime causal M1..8, FP16 gate, immutable archive, Graph phases and rollback PASS bits="
              << bits << " heads=" << heads << " width=" << width << " cache=" << cache_bytes << "\n";
}
void snapshot_roundtrip(int bits) {
    setting("TYLOINFER_QSA_RAM_KV_BITS", std::to_string(bits));
    setting("TYLOINFER_QSA_RAM_BUDGET_BYTES", "0");
    setting("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", std::to_string(1 << 20));
    const auto f = ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
    constexpr int heads = 6, kh = 2, width = 63, iw = 7, length = 160;
    tyloi::cuda::QsaTqCache cache(length, heads, kh, width, 1, iw, 32, f, false, std::nullopt, {}, false);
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
} // namespace qsa_ram_runtime
