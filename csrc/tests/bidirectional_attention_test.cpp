#include "engine/backends/cuda/executor/executor.h"
#include "engine/models/common/prefill_rows.h"
#include "engine/state/kv/view.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    tyloi::cuda::Executor executor({}, 0);
    auto scope = executor.enter();
    using namespace tyloi;
    const Device device{kCUDA, 0};
    constexpr std::int64_t tokens = 41, prefix = 34, heads = 2, width = 256;
    std::vector<float> q(heads * tokens * width), k(tokens * width), v(k.size());
    for (std::size_t i = 0; i < q.size(); ++i)
        q[i] = std::sin(float(i) * .137f);
    for (std::size_t i = 0; i < k.size(); ++i) {
        k[i] = std::cos(float(i) * .171f);
        v[i] = std::sin(float(i) * .071f);
    }
    const auto query = ops::reshape(ops::tensor(q, device), {1, heads, tokens, width});
    const auto key = ops::reshape(ops::tensor(k, device), {1, 1, tokens, width});
    const auto value = ops::reshape(ops::tensor(v, device), {1, 1, tokens, width});
    const auto positions = ops::arange(0, tokens, device);
    auto arena = cuda::empty({8 * 1024 * 1024}, TensorOptions{}.device(device).dtype(kUInt8));
    auto context = cuda::default_context(0);
    context->begin_workspace_loan({{arena.data_ptr(), arena.nbytes()}}, cuda::current_stream(0).stream());
    cuda::Context lender(0);
    context->transfer_workspace_loan(lender, lender.stream().get());
    lender.transfer_workspace_loan(*context, cuda::current_stream(0).stream(), true);
    std::vector<float> reference(q.size());
    for (std::int64_t h = 0; h < heads; ++h)
        for (std::int64_t t = 0; t < tokens; ++t) {
            const auto end = t < prefix ? prefix : tokens;
            std::vector<double> probabilities(end);
            for (std::int64_t s = 0; s < end; ++s)
                for (std::int64_t d = 0; d < width; ++d)
                    probabilities[s] +=
                        double(q[(h * tokens + t) * width + d]) * k[s * width + d] / std::sqrt(double(width));
            const auto peak = *std::max_element(probabilities.begin(), probabilities.end());
            double total = 0;
            for (auto& probability : probabilities)
                total += probability = std::exp(probability - peak);
            for (std::int64_t d = 0; d < width; ++d)
                for (std::int64_t s = 0; s < end; ++s)
                    reference[(h * tokens + t) * width + d] += float(probabilities[s] / total * v[s * width + d]);
        }
    for (const double bits : {0., 8.}) {
        auto cache = state::allocate_kv(1, 1, tokens, width, false, device, kFloat16, {bits});
        auto visible = ops::append_kv(cache, key, value, positions, 0, true);
        cache.visible_key = visible.first;
        cache.visible_value = visible.second;
        std::vector<float> whole;
        for (const std::int64_t chunk : {tokens, std::int64_t(7)}) {
            ops::AttentionWindow window;
            std::vector<Tensor> pieces;
            for (std::int64_t first = 0; first < tokens; first += chunk) {
                const auto last = std::min(first + chunk, tokens);
                auto qpart = ops::contiguous(ops::slice(query, 2, first, last));
                auto kpart = ops::contiguous(ops::slice(key, 2, first, last));
                auto vpart = ops::contiguous(ops::slice(value, 2, first, last));
                auto pos = ops::contiguous(ops::slice(positions, 0, first, last));
                ops::AttentionInput input{qpart, kpart, vpart, pos, pos};
                input.cache_position = first;
                input.bidirectional_prefix = prefix;
                input.complete_kv_length = tokens;
                if (chunk < tokens)
                    input.window = &window;
                auto output = ops::attention(input, cache, {});
                if (output.token_major)
                    throw std::runtime_error("unexpected attention output layout");
                pieces.push_back(output.value);
            }
            const auto output = ops::read_floats(ops::cat(pieces, 2));
            float reference_error = 0, tile_error = 0;
            for (std::size_t i = 0; i < output.size(); ++i) {
                reference_error = std::max(reference_error, std::abs(output[i] - reference[i]));
                if (!whole.empty())
                    tile_error = std::max(tile_error, std::abs(output[i] - whole[i]));
            }
            if (reference_error > (bits ? .02f : .002f) || tile_error > .002f)
                throw std::runtime_error("bidirectional tiled attention differs from the dense reference");
            if (whole.empty())
                whole = output;
            std::cout << "bits=" << bits << " tile=" << chunk << " reference_error=" << reference_error
                      << " tile_error=" << tile_error << '\n';
        }
    }
    {
        constexpr std::int64_t hidden = 32;
        const auto tensor = [&](std::int64_t rows, std::int64_t cols, float phase) {
            std::vector<float> values(rows * cols);
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = .08f * std::sin(float(i) * .037f + phase);
            return ops::reshape(ops::tensor(values, device), {rows, cols});
        };
        models::FullAttention layer;
        layer.attention_heads = heads;
        layer.kv_heads = 1;
        layer.attention_head_dim = width;
        layer.norm_weight_offset = 0;
        layer.attention_output_gate = true;
        layer.attn_norm = ops::tensor(std::vector<float>(hidden, 1.f), device);
        layer.q_norm = layer.k_norm = ops::tensor(std::vector<float>(width, 1.f), device);
        layer.qkv = {tensor(heads * width * 2, hidden, .1f), tensor(width, hidden, .2f), tensor(width, hidden, .3f)};
        layer.o = tensor(hidden, heads * width, .4f);
        const auto hidden_rows = ops::reshape(tensor(tokens, hidden, .5f), {1, tokens, hidden});
        const auto rope = ops::make_rope(tokens, width, 10000., device, {}, false, false);
        for (const double bits : {0., 8.}) {
            models::AttentionStep step;
            step.positions = positions;
            step.bidirectional_prefix = prefix;
            auto original = state::allocate_kv(1, 1, tokens, width, false, device, kFloat16, {bits});
            const auto expected = ops::read_floats(layer.forward(hidden_rows, step, original, rope)[1]);
            auto staged = state::allocate_kv(1, 1, tokens, width, false, device, kFloat16, {bits});
            for (std::int64_t first = 0; first < tokens; first += 7) {
                const auto last = std::min(first + 7, tokens);
                layer.forward(ops::contiguous(ops::slice(hidden_rows, 1, first, last)),
                              models::prefill_row_step(step, first, last), staged, rope, nullptr, true);
            }
            ops::AttentionWindow window;
            auto result = models::map_prefill_rows(hidden_rows, 7,
                                                   [&](const Tensor& rows, std::int64_t first, std::int64_t last) {
                                                       auto tile = models::prefill_row_step(step, first, last, tokens);
                                                       tile.window = &window;
                                                       return layer.forward(rows, tile, staged, rope)[1];
                                                   });
            const auto actual = ops::read_floats(result);
            float error = 0;
            for (std::size_t i = 0; i < actual.size(); ++i)
                error = std::max(error, std::abs(actual[i] - expected[i]));
            std::cout << "staged_projection bits=" << bits << " error=" << error << '\n';
            if (error > .002f)
                throw std::runtime_error("staged QKV projection changed attention output");
        }
    }
    executor.drain();
    executor.clear();
    context->end_workspace_loan();
    context->begin_workspace_loan({{arena.data_ptr(), arena.nbytes()}}, cuda::current_stream(0).stream());
    {
        auto cache = state::allocate_kv(1, 1, tokens, width, false, device, kFloat16, {6.});
        ops::append_kv(cache, key, value, positions, 0, true);
    }
    executor.drain();
    context->end_workspace_loan();
    executor.clear();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
