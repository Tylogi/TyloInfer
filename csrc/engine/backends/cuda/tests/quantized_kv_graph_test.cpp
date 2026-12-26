#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/ops/attention/kv/graph.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/models/session/state.h"
#include "engine/ops/ops.h"
#include "paged_quantized_attention_rows_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace tyloi;
namespace gpu = tyloi::cuda;

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

Tensor values(std::initializer_list<std::int64_t> shape, int seed, Device device, ScalarType dtype = kFloat32) {
    auto host = gpu::empty(shape, TensorOptions{}.device(kCPU).dtype(kFloat32));
    for (std::int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = .3f * std::sin(float(i + 13 * seed) * .173f);
    return host.to(device).to(dtype);
}

void exact(const Tensor& left, const Tensor& right, const char* message) {
    const auto a = left.dense().contiguous().cpu(), b = right.dense().contiguous().cpu();
    require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
                std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0,
            message);
}

// Codec quality is tested separately. This independent softmax reference uses
// the decoded packed rows and the actual per-request causal positions.
void oracle(const Tensor& result, const Tensor& query, const state::KvView& cache,
            const std::vector<std::int64_t>& positions, const std::vector<std::int64_t>& lengths) {
    const auto q = query.dense().to(kFloat32).cpu().contiguous();
    const auto k = gpu::cuda_kv_decode(cache.physical_key.dense(), int(cache.head_dim), cache.quantization.key_bits(),
                                       false, kFloat32)
                       .cpu()
                       .contiguous();
    const auto v = gpu::cuda_kv_decode(cache.physical_value.dense(), int(cache.head_dim),
                                       cache.quantization.value_bits(), true, kFloat32)
                       .cpu()
                       .contiguous();
    const auto output = result.dense().to(kFloat32).cpu().contiguous();
    const int batch = int(q.size(0)), heads = int(q.size(1)), tokens = int(q.size(2));
    const int width = int(q.size(3)), kv_heads = int(cache.heads), capacity = int(k.size(2));
    for (int b = 0; b < batch; ++b)
        for (int t = 0; t < tokens; ++t)
            for (int h = 0; h < heads; ++h) {
                const auto visible = std::min(positions[b * tokens + t] + 1, lengths[b]);
                std::vector<double> scores(static_cast<std::size_t>(visible));
                double maximum = -std::numeric_limits<double>::infinity(), mass = 0;
                for (int row = 0; row < visible; ++row) {
                    double dot = 0;
                    for (int d = 0; d < width; ++d)
                        dot +=
                            double(q.data_ptr<float>()[((b * heads + h) * tokens + t) * width + d]) *
                            k.data_ptr<float>()[((b * kv_heads + h / (heads / kv_heads)) * capacity + row) * width + d];
                    scores[row] = dot / std::sqrt(double(width));
                    maximum = std::max(maximum, scores[row]);
                }
                for (auto& score : scores) {
                    score = std::exp(score - maximum);
                    mass += score;
                }
                for (int d = 0; d < width; ++d) {
                    double expected = 0;
                    for (int row = 0; row < visible; ++row)
                        expected +=
                            scores[row] *
                            v.data_ptr<float>()[((b * kv_heads + h / (heads / kv_heads)) * capacity + row) * width + d];
                    expected /= mass;
                    const auto actual = output.data_ptr<float>()[((b * tokens + t) * heads + h) * width + d];
                    require(std::isfinite(actual) && std::abs(actual - expected) <= 3e-5,
                            "Packed KV graph differs from decoded causal CPU reference");
                }
            }
}

void check_layout(Device device) {
    for (const auto dtype : {kFloat16, kBFloat16})
        for (double bits : {0., 3.5, 8.}) {
            auto cache = state::allocate_kv(1, 2, 32, 64, false, device, dtype, {bits});
            require(gpu::supports_contiguous_kv_graph(cache, device), "Valid KV graph layout declined");
            auto bad = cache;
            bad.ring = true;
            require(!gpu::supports_contiguous_kv_graph(bad, device), "Ring storage accepted by contiguous graph");
            bad = cache;
            bad.page_size = 16;
            require(!gpu::supports_contiguous_kv_graph(bad, device), "Paged storage accepted by contiguous graph");
            bad = cache;
            ++bad.heads;
            require(!gpu::supports_contiguous_kv_graph(bad, device), "Mismatched head count accepted");
            bad = cache;
            bad.quantization.bits = std::numeric_limits<double>::quiet_NaN();
            require(!gpu::supports_contiguous_kv_graph(bad, device), "Invalid precision accepted");
            bad = cache;
            bad.physical_value = ops::slice(bad.physical_value, 3, 0, bad.physical_value.size(3) - 1);
            require(!gpu::supports_contiguous_kv_graph(bad, device), "Truncated value rows accepted");
        }
    const auto dense = state::allocate_kv(1, 1, 8, 513, false, device, kFloat16);
    require(!gpu::supports_contiguous_kv_graph(dense, device), "Dense graph width limit changed");
}

void check_packed_rope_write(Device device) {
    // This is the BF16 fusion geometry. A packed cache must decline the dense
    // writer without modifying even one word, then use rope + packed append.
    constexpr int capacity = 16, width = 128, heads = 32, kv_heads = 8;
    require(gpu::Executor::current().attention_options().fused_rope_kv,
            "Packed rope regression requires the dense rope fusion enabled");
    auto cache = state::allocate_kv(1, kv_heads, capacity, width, false, device, kBFloat16, {8.});
    auto reference = state::allocate_kv(1, kv_heads, capacity, width, false, device, kBFloat16, {8.});
    const auto q = values({1, heads, 1, width}, 51, device, kBFloat16);
    const auto k = values({1, kv_heads, 1, width}, 52, device, kBFloat16);
    const auto v = values({1, kv_heads, 1, width}, 53, device, kBFloat16);
    const auto position = ops::arange(3, 4, device);
    const auto length = ops::arange(4, 5, device);
    const auto rope = ops::make_rope(capacity, width, 10000., device, {}, false, true);
    require(!ops::rope_kv({q, k, v, position, position}, cache, rope),
            "Dense BF16 rope writer accepted packed KV storage");
    exact(cache.physical_key, reference.physical_key, "Declined BF16 rope fusion modified packed K");
    exact(cache.physical_value, reference.physical_value, "Declined BF16 rope fusion modified packed V");
    const auto body = [&] {
        auto query = ops::rope_kv({q, k, v, position, position}, cache, rope);
        if (!query) {
            query = ops::rope(q, position, rope, true);
            const auto key = ops::rope(k, position, rope, true);
            ops::append_kv(cache, key, v, position, 3);
        }
        return ops::attention({query, k, v, position, position, length, {}, 3, capacity}, cache, {.bf16 = true}).value;
    };
    Tensor output;
    gpu::DecodeWindow window(mfq_current_cuda_stream());
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            output = body();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (!warm)
            break;
        output = {};
        recording->release_warm_outputs();
        recording->pause();
        recording->resume();
    }
    recording->complete();
    ops::copy_into(cache.physical_key, reference.physical_key);
    ops::copy_into(cache.physical_value, reference.physical_value);
    for (std::int64_t start : {3, 7, 5}) {
        ops::copy_into(position, ops::arange(start, start + 1, device));
        ops::copy_into(length, ops::arange(start + 1, start + 2, device));
        window.run();
        const auto rotated_q = ops::rope(q, position, rope, true);
        const auto rotated_k = ops::rope(k, position, rope, true);
        ops::append_kv(reference, rotated_k, v, position, start);
        exact(cache.physical_key, reference.physical_key, "BF16 rope fallback wrote the wrong packed K bytes");
        exact(cache.physical_value, reference.physical_value, "BF16 rope fallback wrote the wrong packed V bytes");
        oracle(output, rotated_q, reference, {start}, {start + 1});
    }
}

void run(Device device, int batch, int width, int tokens, double bits, ScalarType dtype, int capacity = 64,
         int prefix = 16) {
    constexpr int kv_heads = 2, heads = 6;
    auto cache = state::allocate_kv(batch, kv_heads, capacity, width, false, device, dtype, {bits});
    auto reference = state::allocate_kv(batch, kv_heads, capacity, width, false, device, dtype, {bits});
    require(gpu::supports_contiguous_kv_graph(cache, device), "Packed graph backing declined");
    auto q = values({batch, heads, tokens, width}, 1, device);
    auto k = values({batch, kv_heads, tokens, width}, 2, device, dtype);
    auto v = values({batch, kv_heads, tokens, width}, 3, device, dtype);
    const auto initial_k = values({batch, kv_heads, prefix, width}, 4, device, dtype);
    const auto initial_v = values({batch, kv_heads, prefix, width}, 5, device, dtype);
    const auto initial_positions = ops::arange(0, prefix, device);
    ops::append_kv(reference, initial_k, initial_v, initial_positions, 0);
    ops::copy_into(cache.physical_key, reference.physical_key);
    ops::copy_into(cache.physical_value, reference.physical_value);
    const auto positions = ops::zeros({batch, tokens}, TensorOptions{}.device(device).dtype(kInt64));
    const auto lengths = ops::zeros({batch}, TensorOptions{}.device(device).dtype(kInt64));
    std::vector<std::int64_t> host_positions(batch * tokens), host_lengths(batch);
    const auto set_positions = [&](int start) {
        for (int b = 0; b < batch; ++b) {
            for (int t = 0; t < tokens; ++t)
                host_positions[b * tokens + t] = start + b + t;
            host_lengths[b] = start + b + tokens;
        }
        ops::copy_into(positions, ops::reshape(ops::tensor(host_positions, device), {batch, tokens}));
        ops::copy_into(lengths, ops::tensor(host_lengths, device));
    };
    const auto evaluate = [&](state::KvView target) {
        ops::append_kv(target, k, v, positions, prefix);
        auto output = ops::attention({q, k, v, positions, positions, lengths, {}, prefix, capacity}, target,
                                     {.bf16 = dtype == kBFloat16});
        require(output.token_major, "Packed KV output layout changed");
        return output.value;
    };
    set_positions(prefix);
    Tensor output;
    gpu::DecodeWindow window(mfq_current_cuda_stream());
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            output = evaluate(cache);
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (!warm)
            break;
        output = {};
        recording->release_warm_outputs();
        recording->pause();
        recording->resume();
    }
    recording->complete();
    ops::copy_into(cache.physical_key, reference.physical_key);
    ops::copy_into(cache.physical_value, reference.physical_value);
    int replay = 0;
    // The final replay rewinds into a previously written suffix and overwrites
    // it. Rejected later rows remain allocated but must not affect attention.
    for (int start : {prefix, prefix + tokens, prefix + std::max(1, tokens / 2)}) {
        set_positions(start);
        ops::copy_into(q, values({batch, heads, tokens, width}, 11 + replay, device));
        ops::copy_into(k, values({batch, kv_heads, tokens, width}, 21 + replay, device, dtype));
        ops::copy_into(v, values({batch, kv_heads, tokens, width}, 31 + replay, device, dtype));
        window.run();
        const auto expected = evaluate(reference);
        exact(output, expected, "Packed attention graph and eager output differ");
        exact(cache.physical_key, reference.physical_key, "Graph wrote stale K positions or changed untouched rows");
        exact(cache.physical_value, reference.physical_value,
              "Graph wrote stale V positions or changed untouched rows");
        oracle(output, q, reference, host_positions, host_lengths);
        ++replay;
    }
    if (batch == 1) {
        const auto end = host_lengths[0];
        std::size_t bytes = 0;
        const auto saved = ::capture_kv(cache, end, bytes, true);
        require(saved.k.is_cpu() && saved.v.is_cpu() && bytes == saved.k.nbytes() + saved.v.nbytes(),
                "Packed host snapshot changed placement or accounting");
        state::KvView restored;
        ::stage_kv(restored, saved, width, dtype, {bits});
        require(gpu::supports_contiguous_kv_graph(restored, device), "Restored packed backing declined");
        exact(ops::slice(restored.physical_key, 2, 0, end), saved.k, "Session restore changed packed K");
        exact(ops::slice(restored.physical_value, 2, 0, end), saved.v, "Session restore changed packed V");
        set_positions(int(end));
        window.run();
        const auto after_restore = evaluate(restored);
        exact(output, after_restore, "Packed session restore changed continuation");
    }
}
void check_paged_prefill(Device device) {
    constexpr int batch = 2, heads = 6, kv_heads = 2, length = 73, page_size = 16, chunk_pages = 4;
    constexpr int logical_pages = (length + page_size - 1) / page_size;
    for (double bits : {3.5, 8.})
        for (int width : {64, 256, 384}) {
            const state::KvQuantization quant{bits};
            const auto k = values({batch, kv_heads, length, width}, 41, device, kFloat16);
            const auto v = values({batch, kv_heads, length, width}, 42, device, kFloat16);
            const auto pk = gpu::cuda_kv_encode(k.dense(), quant.key_bits(), false);
            const auto pv = gpu::cuda_kv_encode(v.dense(), quant.value_bits(), true);
            std::vector<Tensor> key_chunks, value_chunks;
            std::vector<std::int64_t> key_addresses, value_addresses;
            for (int chunk = 0; chunk < (batch * logical_pages + chunk_pages - 1) / chunk_pages; ++chunk) {
                key_chunks.push_back(ops::zeros({chunk_pages, kv_heads, page_size, pk.size(-1)}, pk.options()));
                value_chunks.push_back(ops::zeros({chunk_pages, kv_heads, page_size, pv.size(-1)}, pv.options()));
                key_addresses.push_back(reinterpret_cast<std::int64_t>(key_chunks.back().dense().data_ptr()));
                value_addresses.push_back(reinterpret_cast<std::int64_t>(value_chunks.back().dense().data_ptr()));
            }
            auto host_table = gpu::empty({batch, logical_pages}, TensorOptions{}.device(kCPU).dtype(kInt32));
            for (int b = 0; b < batch; ++b)
                for (int page = 0; page < logical_pages; ++page)
                    host_table.data_ptr<std::int32_t>()[b * logical_pages + page] = batch * page + (1 - b);
            gpu::QuantizedKvPages pages{ops::tensor(key_addresses, device).dense(),
                                        ops::tensor(value_addresses, device).dense(),
                                        host_table.to(device),
                                        page_size,
                                        chunk_pages,
                                        kv_heads};
            gpu::cuda_kv_write_paged(pages, pk, pv, ops::arange(0, length, device).dense());
            for (auto dtype : {kFloat16, kFloat32}) {
                exact(gpu::cuda_kv_decode_paged(pages, batch, length, width, quant.key_bits(), false, dtype),
                      gpu::cuda_kv_decode(pk, width, quant.key_bits(), false, dtype), "Paged K prefix decode differs");
                exact(gpu::cuda_kv_decode_paged(pages, batch, length, width, quant.value_bits(), true, dtype),
                      gpu::cuda_kv_decode(pv, width, quant.value_bits(), true, dtype), "Paged V prefix decode differs");
            }
            if (width != 256)
                continue;
            auto contiguous = state::allocate_kv(batch, kv_heads, length, width, false, device, kFloat16, quant);
            ops::copy_into(contiguous.physical_key, pk);
            ops::copy_into(contiguous.physical_value, pv);
            auto paged = contiguous;
            paged.physical_key = {};
            paged.physical_value = {};
            paged.visible_key = {};
            paged.visible_value = {};
            paged.key_chunk_ptrs = pages.keys;
            paged.value_chunk_ptrs = pages.values;
            paged.page_table = pages.table;
            paged.page_size = page_size;
            paged.pages_per_chunk = chunk_pages;
            for (int prefix : {0, 32}) {
                const int tokens = length - prefix;
                const auto query = values({batch, heads, tokens, width}, 43, device);
                const auto positions = ops::arange(prefix, length, device);
                const auto key_rows = ops::slice(k, 2, prefix, length), value_rows = ops::slice(v, 2, prefix, length);
                ops::AttentionInput input{query, key_rows, value_rows, positions, positions, {}, {}, prefix, length};
                input.sequential_kv = true;
                const auto actual = ops::attention(input, paged, {}).value;
                exact(actual, ops::attention(input, contiguous, {}).value,
                      "Paged prefill differs from contiguous prefill");
                input.sequential_kv = false;
                const auto reference = ops::attention(input, paged, {}).value.dense().cpu().contiguous();
                const auto output = actual.dense().cpu().contiguous();
                for (std::int64_t i = 0; i < output.numel(); ++i)
                    require(std::isfinite(output.data_ptr<float>()[i]) &&
                                std::abs(output.data_ptr<float>()[i] - reference.data_ptr<float>()[i]) <= 3e-4f,
                            "Paged prefill differs from packed FP32 attention");
            }
        }
}

void benchmark(Device device, int capacity = 4096, int visible = 4096, int heads = 16) {
    constexpr int kv_heads = 4;
    if (capacity < 1 || visible < 1 || visible > capacity || heads < 1 || heads % kv_heads)
        throw std::invalid_argument("invalid packed attention benchmark geometry");
    for (int width : {128, 256, 512})
        for (int batch : {1, 2}) {
            auto cache = state::allocate_kv(batch, kv_heads, capacity, width, false, device, kFloat16, {8.});
            const auto k = values({batch, kv_heads, capacity, width}, 31, device, kFloat16);
            const auto v = values({batch, kv_heads, capacity, width}, 32, device, kFloat16);
            const auto positions = ops::arange(0, capacity, device);
            ops::append_kv(cache, k, v, positions, 0);
            const auto query = values({batch, heads, 1, width}, 33, device);
            const auto position = ops::arange(visible - 1, visible, device);
            const auto lengths = ops::full(std::array<std::int64_t, 1>{batch}, visible, device);
            Tensor output;
            gpu::DecodeWindow window(mfq_current_cuda_stream());
            auto recording = window.begin_capture();
            while (recording->next()) {
                bool warm;
                try {
                    output = ops::attention({query,
                                             ops::slice(k, 2, visible - 1, visible),
                                             ops::slice(v, 2, visible - 1, visible),
                                             position,
                                             position,
                                             lengths,
                                             {},
                                             visible - 1,
                                             capacity},
                                            cache, {})
                                 .value;
                    warm = recording->finish();
                } catch (...) {
                    if (!recording->retry(std::current_exception()))
                        throw;
                    warm = true;
                }
                if (!warm)
                    break;
                output = {};
                recording->release_warm_outputs();
                recording->pause();
                recording->resume();
            }
            recording->complete();
            cudaEvent_t begin{}, end{};
            TYLOINFER_CUDA_CHECK(cudaEventCreate(&begin));
            TYLOINFER_CUDA_CHECK(cudaEventCreate(&end));
            for (int i = 0; i < 5; ++i)
                window.run();
            TYLOINFER_CUDA_CHECK(cudaEventRecord(begin, mfq_get_current_cuda_stream()));
            for (int i = 0; i < 50; ++i)
                window.run();
            TYLOINFER_CUDA_CHECK(cudaEventRecord(end, mfq_get_current_cuda_stream()));
            TYLOINFER_CUDA_CHECK(cudaEventSynchronize(end));
            float ms = 0;
            TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
            TYLOINFER_CUDA_CHECK(cudaEventDestroy(begin));
            TYLOINFER_CUDA_CHECK(cudaEventDestroy(end));
            std::cout << "packed_attention batch=" << batch << " width=" << width << " context=" << visible
                      << " capacity=" << capacity << " heads=" << heads << " bits=8 ms=" << ms / 50 << '\n';
        }
}
} // namespace

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices || !mfq_cuda_graph_capture_supported())
        return 77;
    gpu::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    const Device device{kCUDA, mfq_current_cuda_device()};
    if (argc == 2 && std::string_view(argv[1]) == "--benchmark") {
        benchmark(device);
        return 0;
    }
    if (argc == 5 && std::string_view(argv[1]) == "--benchmark") {
        benchmark(device, std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
        return 0;
    }
    check_layout(device);
    check_packed_rope_write(device);
    check_paged_prefill(device);
    paged_quantized_attention_rows_test::verify();
    int cases = 0;
    for (double bits : {2.5, 8.})
        for (int width : {1, 2, 4, 8, 16}) {
            run(device, 1, width, 3, bits, kFloat16);
            ++cases;
        }
    for (double bits : {3.5, 8.})
        for (int batch : {1, 2})
            for (int width : {64, 384, 1024})
                for (int tokens : {1, 3, 4, 8}) {
                    run(device, batch, width, tokens, bits, kFloat16);
                    ++cases;
                }
    for (double bits : {3.5, 8.}) {
        // Replays activate and then empty partitions within the same graph.
        run(device, 2, 64, 8, bits, kFloat16, 512, 1);
        ++cases;
        run(device, 2, 256, 4, bits, kFloat16, 8192, 4091);
        ++cases;
    }
    run(device, 1, 128, 3, 8., kBFloat16);
    ++cases;
    std::cout << "PASS: packed KV graph " << cases
              << " cases, dynamic positions, suffix overwrite, causal oracle, host snapshot continuation\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
