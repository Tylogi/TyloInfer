#include "engine/backends/metal/executor/executor.h"
#include "engine/backends/metal/native/stream.h"
#include "engine/backends/metal/native/device.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/ops/qsa.h"
#include "engine/backends/metal/ops/common/mlx_sparse_attention.h"
#include "engine/ops/tree.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>

namespace {
namespace mx = mlx::core;
using namespace tyloi;
using ops::Qsa;
tyloi::tensor::Tensor data(mx::Shape shape, float phase) {
    std::vector<float> values(std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>()));
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = .05f * std::sin(float(i) * .13f + phase);
    return metal::tensor(mx::array(values.data(), shape));
}
tyloi::tensor::Tensor duplicate(const tyloi::tensor::Tensor& value) { return ops::cat(std::array{value, value}, 0); }
void compare(const tyloi::tensor::Tensor& actual, const tyloi::tensor::Tensor& expected, const char* message) {
    auto a = mx::contiguous(mx::astype(metal::as_array(actual), mx::float32));
    auto b = mx::contiguous(mx::astype(metal::as_array(expected), mx::float32));
    if (a.shape() != b.shape())
        throw std::runtime_error("QSA bridge output geometry differs");
    metal::eval({a, b});
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a.data<float>()[i]) || !std::isfinite(b.data<float>()[i]) ||
            std::abs(a.data<float>()[i] - b.data<float>()[i]) > 5e-3f * (1 + std::abs(b.data<float>()[i])))
            throw std::runtime_error(message);
}
void sparse16(int offset, int count) {
    constexpr int heads = 16, width = 256, budget = 512;
    const int length = offset + count;
    auto input = [](mx::Shape shape, float phase) {
        return mx::astype(metal::as_array(data(shape, phase)) * mx::array(9.f), mx::float16);
    };
    auto q = input({1, heads, count, width}, .5f);
    auto k = input({1, 2, length, width}, .2f);
    auto v = input({1, 2, length, width}, .7f);
    if (!metal::mlx_sparse_block_gqa_supported(q, k, v, 4))
        return;
    std::vector<int> selected(count * budget);
    std::vector<float> mask(count * length, -std::numeric_limits<float>::infinity());
    for (int row = 0; row < count; ++row) {
        const int visible = offset + row + 1, full = visible / 4;
        for (int col = 0; col < budget; ++col) {
            const int block = full <= budget ? col : (col + row * 7 + 13) % full;
            selected[row * budget + col] = block;
            if (block < full)
                std::fill_n(mask.begin() + row * length + block * 4, 4, 0.f);
        }
        std::fill(mask.begin() + row * length + full * 4, mask.begin() + row * length + visible, 0.f);
    }
    auto blocks = mx::array(selected.data(), {1, count, budget});
    auto out = metal::mlx_sparse_block_gqa_attention(q, k, v, blocks, offset, 4);
    auto bias = mx::astype(mx::array(mask.data(), {1, 1, count, length}), mx::float16);
    auto reference = mx::fast::scaled_dot_product_attention(q, k, v, 1.f / 16, "", bias);
    compare(metal::tensor(out), metal::tensor(mx::transpose(reference, {0, 2, 1, 3})),
            "16-head sparse attention differs from the masked reference");
}

void sparse_branches(int heads) {
    if (!metal::metal_supports_nax())
        return;
    // Make the few speculative rows dominate the 2048 history values.
    // A wrong sibling, tail mask, or branch-local top-k is then visible.
    constexpr int history = 10003, count = 8;
    const std::array parents{-1, 0, 0, 1, 2, 3, 5, 6};
    std::array<int, count * 9> paths{};
    std::vector<float> expected(count * heads * 256), values(2 * count * 256);
    for (int row = 0; row < count; ++row) {
        const auto path = ops::tree_path(parents, row);
        paths[row * 9] = int(path.size());
        std::copy(path.begin(), path.end(), paths.begin() + row * 9 + 1);
        for (int kv = 0; kv < 2; ++kv) {
            double sum = 0.;
            for (int node : path)
                sum += node + 1 + kv;
            const int selected = 2048 + (history + int(path.size())) % 4;
            const double average = sum / (path.size() + (selected - path.size()) * std::exp(-8.));
            // Distinguish each channel, including the two halves of an eight-channel tile.
            for (int d = 0; d < 256; ++d) {
                const float factor = ((d * 73) % 256 + 1) / 256.f;
                values[(kv * count + row) * 256 + d] = (row + 1 + kv) * factor;
                for (int h = 0; h < heads / 2; ++h)
                    expected[(row * heads + kv * heads / 2 + h) * 256 + d] = float(average) * factor;
            }
        }
    }
    const auto q = mx::ones({1, heads, count, 256}, mx::float16);
    const auto cache = mx::zeros({1, 2, history, 256}, mx::float16);
    const auto k = mx::full({1, 2, count, 256}, .5f, mx::float16);
    const auto v = mx::astype(mx::array(values.data(), k.shape()), mx::float16);
    const int width = history / 4 + 2;
    const auto scores = mx::broadcast_to(mx::arange(width, mx::float32), {1, count, 4, width});
    const auto result = metal::mlx_sparse_tree_attention(q, cache, cache, k, v, scores, paths);
    compare(metal::tensor(result), metal::tensor(mx::array(expected.data(), {1, count, heads, 256})),
            "sparse tree read a rejected sibling or selected the wrong tail");
}

void check(int index_width) {
    constexpr int hidden = 16, heads = 4, kv = 2, width = 64, index_heads = 2;
    ops::QsaWeights weights;
    weights.input_projection = {data({heads * 2 * width, hidden}, .1f), data({kv * width, hidden}, .2f),
                                data({kv * width, hidden}, .3f), data({(index_heads + 1) * index_width, hidden}, .4f)};
    weights.output = data({hidden, heads * width}, .5f);
    weights.query_norm = data({width}, .6f);
    weights.key_norm = data({width}, .7f);
    weights.index_query_norm = data({index_width}, .8f);
    weights.index_key_norm = data({index_width}, .9f);
    ops::QsaConfig config{heads, kv, width, index_heads, index_width,
                          4,     16, 128,   1e-6,        32,
                          10000, {}, false, {},          tyloi::tensor::Device{tyloi::tensor::DeviceType::metal}};
    metal::MlxKernelPreparation preparation(32, 17);
    Qsa model(weights, config);
    if (!preparation.size())
        throw std::runtime_error("QSA load did not collect its kernels");
    preparation.finish();
    {
        metal::MlxKernelPreparation small(1, 1);
        auto limited = config;
        limited.maximum = 1;
        Qsa minimal(weights, limited);
        small.finish();
    }
    Qsa::State state(model);
    const auto hidden_rows = data({1, 41, hidden}, 1.2f);
    const auto positions = metal::tensor(mx::arange(41, mx::int32));
    auto run = [&](Qsa::State& cache, int start, int count) {
        return model.forward(cache, ops::slice(hidden_rows, 1, start, start + count),
                             ops::slice(positions, 0, start, start + count), ops::slice(positions, 0, 0, start + count),
                             true);
    };
    auto reference = [&](int start, int count) {
        Qsa::State cache(model);
        auto input = duplicate(ops::slice(hidden_rows, 1, 0, start + count));
        auto p = ops::slice(positions, 0, 0, start + count);
        return ops::slice(ops::slice(model.forward(cache, input, p, p, false), 0, 0, 1), 1, start, start + count);
    };
    compare(run(state, 0, 19), reference(0, 19), "QSA sparse prefill differs from full reference");
    compare(run(state, 19, 5), reference(19, 5), "QSA fused verification differs from full reference");
    model.truncate(state, 20);
    compare(run(state, 20, 3), reference(20, 3), "QSA rollback retained rejected index pools");
    Qsa::Snapshot snapshot;
    std::size_t bytes = 0;
    model.capture_session(state, snapshot, 23, bytes, true);
    Qsa::State restored(model);
    model.restore_session(restored, snapshot, 23);
    compare(run(restored, 23, 1), reference(23, 1), "QSA prefix restore failed to rebuild index pools");
    compare(run(state, 23, 1), reference(23, 1), "QSA snapshot changed the source request");
    for (int start = 24; start < 31; ++start)
        compare(run(restored, start, 1), reference(start, 1), "QSA incremental index pool differs after append");

    const auto coordinates = ops::expand(ops::reshape(positions, {1, 1, 41}), {3, 1, 41});
    Qsa::State primed(model);
    auto prefix = ops::slice(coordinates, -1, 0, 19);
    if (model.forward(primed, ops::slice(hidden_rows, 1, 0, 19), prefix, prefix, true, nullptr, {}, true, true))
        throw std::runtime_error("QSA history priming returned an unused attention output");
    compare(model.forward(primed, ops::slice(hidden_rows, 1, 19, 24), ops::slice(coordinates, -1, 19, 24),
                          ops::slice(coordinates, -1, 0, 24), true),
            reference(19, 5), "MTP coordinate history differs from ordinary QSA positions");
    const auto original = model.position(primed);
    bool invalid = false;
    try {
        model.forward(primed, ops::slice(hidden_rows, 1, 24, 25),
                      ops::expand(ops::reshape(ops::slice(positions, 0, 24, 25), {1, 1, 1}), {3, 2, 1}),
                      ops::slice(coordinates, -1, 0, 25), true);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    if (!invalid || model.position(primed) != original)
        throw std::runtime_error("invalid QSA coordinates changed committed history");

    config.sections = {4, 6, 6};
    Qsa grid_model(weights, config);
    const auto offsets = metal::tensor(mx::reshape(mx::array({0, 2, 5}, mx::int32), {3, 1, 1}));
    const auto spatial_first = ops::add(coordinates, offsets);
    const auto spatial =
        ops::cat(std::array{spatial_first,
                            ops::add(spatial_first,
                                     ops::cast(ops::full(std::array<std::int64_t, 3>{3, 1, 41}, 3, positions.device()),
                                               positions.scalar_type()))},
                 1);
    std::vector<tyloi::tensor::Tensor> expected;
    for (int lane = 0; lane < 2; ++lane) {
        Qsa::State independent(grid_model);
        auto p = ops::slice(spatial, 1, lane, lane + 1);
        expected.push_back(grid_model.forward(independent, hidden_rows, p, p, false));
    }
    Qsa::State grouped(grid_model);
    compare(grid_model.forward(grouped, duplicate(hidden_rows), spatial, spatial, false), ops::cat(expected, 0),
            "batched spatial QSA positions mixed request coordinates");
    auto four_axes = ops::cat(std::array{ops::zeros({1, 2, 41}, positions.options()), spatial}, 0);
    compare(grid_model.forward(grouped, duplicate(hidden_rows), four_axes, four_axes, false), ops::cat(expected, 0),
            "four-axis QSA positions retained the non-rotary axis");
}
void trees(int heads, int width, mx::Dtype dtype, bool block_drafting = true, int prefix_size = 19, int rotary = 32) {
    constexpr int hidden = 16, kv = 2;
    const bool sparse = prefix_size >= 2048;
    const int index_width = sparse ? 128 : 32, index_heads = sparse ? 4 : 2;
    const auto weight = [&](mx::Shape shape, float phase) {
        return metal::tensor(mx::astype(metal::as_array(data(std::move(shape), phase)), dtype));
    };
    ops::QsaWeights weights;
    weights.input_projection = {weight({heads * 2 * width, hidden}, .1f), weight({kv * width, hidden}, .2f),
                                weight({kv * width, hidden}, .3f),
                                weight({(index_heads + 1) * index_width, hidden}, .4f)};
    weights.output = weight({hidden, heads * width}, .5f);
    weights.query_norm = data({width}, .6f);
    weights.key_norm = data({width}, .7f);
    weights.index_query_norm = data({index_width}, .8f);
    weights.index_key_norm = data({index_width}, .9f);
    const bool long_prefix = prefix_size >= 128;
    ops::QsaConfig config{heads,
                          kv,
                          width,
                          index_heads,
                          index_width,
                          4,
                          long_prefix ? 2048 : 128,
                          long_prefix ? 4096 : 256,
                          1e-6,
                          rotary,
                          10000,
                          {},
                          false,
                          {},
                          tyloi::tensor::Device{tyloi::tensor::DeviceType::metal}};
    metal::MlxKernelPreparation preparation(32, 16);
    preparation.set_block_drafting(block_drafting);
    Qsa model(weights, config);
    preparation.finish();
    if (sparse && !metal::metal_supports_nax())
        return;
    std::array<std::vector<int>, 4> parents{
        {{-1, 0, 0, 1, 2, 3, 5, 6}, {-1, 0, 1}, {-1, 0, 0, 2}, {-1, 0, 0, 2, 0, 4, 3, 5}}};
    if (!sparse && prefix_size >= 128) {
        parents[1].resize(1);
        parents[2].resize(2);
    }
    for (int lanes : {1, 2, 3, 4}) {
        if ((sparse && lanes != 2) || (prefix_size == 1024 && lanes > 2))
            continue;
        std::vector<Qsa::State> states;
        std::vector<tyloi::tensor::Tensor> prefix, input;
        for (int lane = 0; lane < lanes; ++lane) {
            states.emplace_back(model);
            prefix.push_back(weight({1, prefix_size + lane, hidden}, float(lane)));
            input.push_back(weight({1, int(parents[lane].size()), hidden}, float(lane) + 2));
            auto p = metal::tensor(mx::arange(prefix_size + lane, mx::int32));
            model.forward(states.back(), prefix.back(), p, p, true);
        }
        std::vector<Qsa::TreeRow> rows;
        for (int lane = 0; lane < lanes; ++lane)
            rows.push_back({&states[lane], input[lane], {}, parents[lane]});
        const auto packed = lanes > 1 ? model.project_inputs(ops::cat(input, 1)) : std::vector<tyloi::tensor::Tensor>{};
        tyloi::tensor::Tensor packed_output;
        if (sparse && !model.supports_tree(states.front(), 8))
            throw std::runtime_error("NAX QSA lost sparse tree support");
        const auto output = model.forward_tree_batch(rows, true, heads == 16 ? 0 : 4, packed, &packed_output);
        compare(packed_output, ops::cat(output, 1), "packed QSA tree output lost request rows");
        for (int lane = 0; lane < lanes; ++lane) {
            const int start = prefix_size + lane;
            if (model.position(states[lane]) != start)
                throw std::runtime_error("QSA tree changed committed cursor");
            for (int node = 0; node < int(parents[lane].size()); ++node) {
                auto path = ops::tree_path(parents[lane], node);
                auto selected = metal::tensor(mx::array(path.data(), {int(path.size())}, mx::int32));
                auto sequence = ops::cat(std::array{prefix[lane], ops::index_select(input[lane], 1, selected)}, 1);
                Qsa::State reference(model);
                auto p = metal::tensor(mx::arange(int(sequence.size(1)), mx::int32));
                auto expected = model.forward(reference, sequence, p, p, false);
                compare(ops::slice(output[lane], 1, node, node + 1),
                        ops::slice(expected, 1, sequence.size(1) - 1, sequence.size(1)),
                        "QSA tree branch differs from independent path");
            }
            const int accepted = lane == 1 ? -1 : int(parents[lane].size()) - 1;
            auto path = ops::tree_path(parents[lane], accepted);
            auto selected = metal::tensor(mx::array(path.data(), {int(path.size())}, mx::int32));
            auto prior = path.empty()
                             ? prefix[lane]
                             : ops::cat(std::array{prefix[lane], ops::index_select(input[lane], 1, selected)}, 1);
            model.resolve_tree(states[lane], accepted);
            if (model.position(states[lane]) != start + int(path.size()))
                throw std::runtime_error("QSA tree committed rejected branch rows");
            auto next = weight({1, 1, hidden}, 7.f);
            const int length = int(prior.size(1));
            auto all_positions = metal::tensor(mx::arange(length + 1, mx::int32));
            auto actual = model.forward(states[lane], next, ops::slice(all_positions, 0, length, length + 1),
                                        all_positions, true);
            Qsa::State reference(model);
            auto expected =
                model.forward(reference, ops::cat(std::array{prior, next}, 1), all_positions, all_positions, false);
            compare(actual, ops::slice(expected, 1, length, length + 1),
                    "QSA tree continuation retained rejected keys");
        }
    }
}
} // namespace
int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        auto stream = std::make_shared<tyloi::metal::Stream>(mx::default_stream(mx::Device::gpu));
        tyloi::metal::Executor executor(stream);
        auto scope = executor.enter();
        sparse16(2039, 35);
        sparse16(4093, 37);
        sparse16(4096, 1);
        sparse16(4097, 8);
        check(32);
        check(128);
        trees(4, 64, mx::float16);
        trees(24, 256, mx::bfloat16);
        trees(16, 256, mx::bfloat16);
        trees(16, 256, mx::bfloat16, false);
        sparse_branches(16);
        sparse_branches(24);
        trees(16, 256, mx::bfloat16, true, 160);
        trees(16, 256, mx::bfloat16, true, 1024);
        trees(16, 256, mx::bfloat16, true, 2051);
        // Two adjacent histories per run cover every partial four-token pool.
        trees(16, 256, mx::bfloat16, true, 2051, 64);
        trees(16, 256, mx::bfloat16, true, 2053, 64);
        executor.drain();
        std::cout << "Metal QSA: fused decode, incremental pools, truncation and prefix restore PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
