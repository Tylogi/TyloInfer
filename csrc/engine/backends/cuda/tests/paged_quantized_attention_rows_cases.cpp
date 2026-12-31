#include "paged_quantized_attention_rows_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <vector>

namespace paged_quantized_attention_rows_test {
using namespace tyloi;
namespace gpu = tyloi::cuda;

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

tyloi::tensor::Tensor data(std::initializer_list<std::int64_t> shape, int seed, tyloi::tensor::Device device,
                           tyloi::tensor::ScalarType type) {
    auto host =
        gpu::empty(shape, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
    for (std::int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = .07f * std::sin(float(i + seed * 17) * .127f);
    return host.to(device).to(type);
}

void exact(const tyloi::tensor::Tensor& actual, const tyloi::tensor::Tensor& expected, const char* message) {
    const auto a = actual.dense().contiguous().cpu(), b = expected.dense().contiguous().cpu();
    require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
                std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0,
            message);
}

struct Profile {
    CudaProfiler& active;
    CudaProfiler saved;
    explicit Profile(CudaProfiler& value) : active(value), saved(std::move(value)) {
        active = {};
        active.enabled = true;
    }
    ~Profile() {
        active.reset();
        active = std::move(saved);
    }
    std::int64_t attention_calls() const {
        const auto found = active.stats.find("full.attention");
        return found == active.stats.end() ? 0 : found->second.calls;
    }
};

struct Pages {
    static constexpr int capacity = 64, page_size = 16, chunk_pages = 64, heads = 2, width = 64;
    tyloi::tensor::Tensor keys, values, key_table, value_table;
    std::array<models::AttentionRow, 2> rows;

    Pages(tyloi::tensor::Device device, const std::array<double, 2>& bits, int tokens) {
        // Keep the two sequences far apart. Different precision is valid for
        // each independent view, but cannot be interpreted by one joined view.
        // Packed rows themselves are produced only by the public codec.
        const auto maximum_width = state::kv_packed_width(width, 8);
        const auto integer = tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kInt32);
        keys = ops::zeros({chunk_pages, heads, page_size, maximum_width}, integer);
        values = ops::zeros({chunk_pages, heads, page_size, maximum_width}, integer);
        const std::array<std::int64_t, 1> key_address{reinterpret_cast<std::int64_t>(keys.dense().data_ptr())};
        const std::array<std::int64_t, 1> value_address{reinterpret_cast<std::int64_t>(values.dense().data_ptr())};
        key_table = ops::tensor(key_address, device);
        value_table = ops::tensor(value_address, device);
        for (int lane = 0; lane < 2; ++lane) {
            auto& [step, cache] = rows[lane];
            const std::array<std::int32_t, 4> pages{16 * lane + 2, 16 * lane, 16 * lane + 3, 16 * lane + 1};
            cache.key_chunk_ptrs = key_table;
            cache.value_chunk_ptrs = value_table;
            cache.page_table = ops::reshape(ops::tensor(pages, device), {1, 4});
            cache.page_size = page_size;
            cache.pages_per_chunk = chunk_pages;
            cache.batch = 1;
            cache.heads = heads;
            cache.head_dim = width;
            cache.dtype = tyloi::tensor::kFloat16;
            cache.quantization = {bits[lane]};
            step.positions = ops::arange(0, tokens, device);
            step.cache_positions = ops::arange(0, tokens, device);
            step.sequence_lengths = ops::arange(1, 2, device);
            step.cache_position = lane ? 23 : 11;
            step.planned_kv_length = capacity;
            ops::append_kv(cache, data({1, heads, capacity, width}, 11 + lane, device, tyloi::tensor::kFloat16),
                           data({1, heads, capacity, width}, 21 + lane, device, tyloi::tensor::kFloat16),
                           ops::arange(0, capacity, device), 0);
        }
    }

    void positions(tyloi::tensor::Device device, int tokens, int shift) {
        for (int lane = 0; lane < 2; ++lane) {
            auto& step = rows[lane].step;
            const int start = (lane ? 23 : 11) + shift;
            ops::copy_into(step.cache_positions, ops::arange(start, start + tokens, device));
            // RoPE positions differ from physical cache positions as well.
            ops::copy_into(step.positions, ops::arange(start + 5, start + 5 + tokens, device));
            ops::copy_into(step.sequence_lengths, ops::arange(start + tokens, start + tokens + 1, device));
        }
    }
};

models::FullAttention attention(tyloi::tensor::Device device) {
    models::FullAttention result;
    constexpr int hidden = 32, heads = 6, width = Pages::width;
    result.attention_heads = heads;
    result.kv_heads = Pages::heads;
    result.attention_head_dim = result.attention_rotary_dim = width;
    result.max_position_embeddings = 96;
    result.norm_weight_offset = 0.;
    result.rms_norm_eps = 1e-6;
    result.attn_norm =
        gpu::ones({hidden}, tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kFloat32));
    result.qkv = {data({heads * width, hidden}, 1, device), data({Pages::heads * width, hidden}, 2, device),
                  data({Pages::heads * width, hidden}, 3, device)};
    result.o = data({hidden, heads * width}, 4, device);
    return result;
}

void run(tyloi::tensor::Device device, double bits, int tokens, int mismatch) {
    const std::array<double, 2> precision{bits, mismatch == 1 ? (bits == 8. ? 3.5 : 8.) : bits};
    Pages actual(device, precision, tokens), reference(device, precision, tokens);
    if (mismatch == 2) {
        // Equal addresses in an independently owned pointer table must not be
        // treated as one storage identity by the metadata cache.
        actual.rows[1].cache.value_chunk_ptrs = ops::clone(actual.value_table);
    }
    if (mismatch == 3) {
        actual.rows[1].cache.page_table = ops::slice(actual.rows[1].cache.page_table, 1, 0, 3);
        reference.rows[1].cache.page_table = ops::slice(reference.rows[1].cache.page_table, 1, 0, 3);
        actual.rows[1].step.planned_kv_length = reference.rows[1].step.planned_kv_length = 48;
    }
    // Force the oracle to retain the identical grouped projections and output
    // projection, but compute each request's attention separately.
    reference.rows[1].cache.value_chunk_ptrs = ops::clone(reference.value_table);
    const auto block = attention(device);
    const auto rope = ops::make_rope(96, Pages::width, 10000., device, {}, false, false);
    const auto input = data({2, tokens, 32}, 31, device);
    const auto evaluate = [&](Pages& pages, bool packed) {
        models::AttentionRowBatch metadata;
        if (!packed)
            return block.forward_rows(input, pages.rows, rope, metadata);
        const std::array<std::int64_t, 3> offsets{0, tokens, 2 * tokens};
        auto result =
            block.forward_packed(ops::reshape(input, {1, 2 * tokens, 32}), pages.rows, offsets, rope, metadata);
        for (auto& value : result)
            value = ops::reshape(value, {2, tokens, value.size(2)});
        return result;
    };
    const auto check = [&](const std::array<tyloi::tensor::Tensor, 2>& got,
                           const std::array<tyloi::tensor::Tensor, 2>& expected) {
        exact(got[0], expected[0], "Paged joined attention changed residuals");
        exact(got[1], expected[1], "Paged joined attention differs from independent request attention");
        exact(actual.keys, reference.keys, "Paged batch wrote incorrect packed key rows or gaps");
        exact(actual.values, reference.values, "Paged batch wrote incorrect packed value rows or gaps");
    };
    actual.positions(device, tokens, 0);
    reference.positions(device, tokens, 0);
    std::array<tyloi::tensor::Tensor, 2> output;
    {
        Profile profile(gpu::Executor::current().profiler());
        output = evaluate(actual, false);
        require(profile.attention_calls() == (mismatch ? 2 : 1),
                "Paged precision/layout capability did not select the expected joined attention call count");
    }
    check(output, evaluate(reference, false));
    {
        Profile profile(gpu::Executor::current().profiler());
        output = evaluate(actual, true);
        require(profile.attention_calls() == (mismatch ? 2 : 1),
                "Packed equal-width requests did not reuse the paged attention capability");
    }
    check(output, evaluate(reference, true));

    if (!mismatch) {
        gpu::DecodeWindow window(mfq_current_cuda_stream());
        auto recording = window.begin_capture();
        while (recording->next()) {
            bool warm;
            try {
                output = evaluate(actual, false);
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
        // Capture/warmup only rewrites the already checked rows. Successive
        // replays change positions, lengths and input values without recapture.
        for (int shift : {3, 7, 2}) {
            actual.positions(device, tokens, shift);
            reference.positions(device, tokens, shift);
            ops::copy_into(input, data({2, tokens, 32}, 40 + shift, device));
            window.run();
            check(output, evaluate(reference, false));
        }
    }
}

void verify() {
    const tyloi::tensor::Device device{tyloi::tensor::kCUDA, mfq_current_cuda_device()};
    int cases = 0;
    for (double bits : {3.5, 8.})
        for (int tokens : {1, 3})
            for (int mismatch : {0, 1, 2, 3}) {
                run(device, bits, tokens, mismatch);
                ++cases;
            }
    std::cout << "PASS: paged packed attention " << cases
              << " cases, joined/independent calls, precision/table/extent rejection, changing Graph replay\n";
}

} // namespace paged_quantized_attention_rows_test
