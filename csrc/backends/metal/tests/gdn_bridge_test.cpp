#include "engine/backends/metal/executor/executor.h"
#include "engine/backends/metal/native/stream.h"
#include "engine/backends/metal/native/device.h"
#include "engine/backends/metal/native/env.h"
#include "engine/backends/metal/ops/gguf/native/mlx_native_gguf.h"
#include "ggml.h"
#include <mlx/backend/metal/utils.h>
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/common/mlx_linear_attention.h"
#include "engine/ops/gdn.h"
#include "engine/ops/ops.h"
#include "engine/state/recurrent/state.h"
#include "backends/metal/runtime/mlx_kernel_prepare.h"

#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
namespace mx = mlx::core;
using namespace tyloi;
using ops::Gdn;
constexpr int nk = 2, nv = 4, width = 128, channels = (2 * nk + nv) * width;
const Device device{DeviceType::metal};

void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
Tensor data(mx::Shape shape, float phase, mx::Dtype dtype = mx::float32, float scale = .1f) {
    const auto count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) values[i] = scale * std::sin(float(i) * .071f + phase);
    return metal::tensor(mx::astype(mx::array(values.data(), shape), dtype));
}
void compare(const Tensor& actual, const Tensor& expected, const char* message, float tolerance = 2e-3f) {
    auto a = mx::contiguous(mx::astype(metal::as_array(actual), mx::float32));
    auto b = mx::contiguous(mx::astype(metal::as_array(expected), mx::float32));
    require(a.shape() == b.shape(), "GDN bridge shape mismatch");
    metal::eval({a, b});
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a.data<float>()[i]) || !std::isfinite(b.data<float>()[i]) ||
            std::abs(a.data<float>()[i] - b.data<float>()[i]) > tolerance * (1 + std::abs(b.data<float>()[i])))
            throw std::runtime_error(message);
}
Tensor doubled(const Tensor& value) { return ops::cat(std::array{value, value}, 0); }
Tensor first(const Tensor& value) { return ops::slice(value, 0, 0, 1); }
std::vector<Tensor> projections(int tokens, mx::Dtype dtype, float phase) {
    return {data({1, tokens, channels}, phase, dtype), data({1, tokens, nv * width}, phase + 1, dtype),
            data({1, tokens, nv}, phase + 2, dtype), data({1, tokens, nv}, phase + 3, dtype)};
}
Gdn::State state(bool duplicate = false) {
    Gdn::State result;
    result.conv = data({1, 3, channels}, .7f);
    result.recurrent = data({1, nv, width, width}, .3f, mx::float32, .01f);
    if (duplicate) { result.conv = doubled(result.conv); result.recurrent = doubled(result.recurrent); }
    return result;
}
ops::GdnWeights weights(bool tiled, int key_heads = nk, int value_heads = nv) {
    const int input_width = (2 * key_heads + value_heads) * width;
    ops::GdnWeights result;
    result.conv = data({input_width, 4}, 1.1f);
    result.dt_bias = data({value_heads}, 2.3f);
    result.a_log = data({value_heads}, 3.1f);
    result.norm = metal::tensor(mx::ones({width}));
    result.output = data({16, value_heads * width}, 4.1f, mx::float16);
    result.input_projection = {data({input_width, 16}, .2f, mx::float16),
        data({value_heads * width, 16}, .3f, mx::float16), data({value_heads, 16}, .4f, mx::float16),
        data({value_heads, 16}, .5f, mx::float16)};
    result.tiled_heads = tiled;
    return result;
}
void gdn(mx::Dtype dtype, bool tiled) {
    const auto parameters = weights(tiled);
    metal::MlxKernelPreparation preparation(8, 8);
    Gdn mixer(parameters, nk, nv, width, 4, 1e-6, true, device);
    require(preparation.size() != 0, "GDN load did not collect its decode kernels");
    const auto prepared = preparation.size();
    preparation.collect([&] {
        Gdn::State cached;
        mixer.initialize_request_cache(cached, false);
        const Gdn::RequestRow row{&cached, metal::tensor(mx::zeros({1, 1, 16}, dtype)), {}, 0, 127};
        for (const auto& output : mixer.forward_batch(std::span(&row, 1))) preparation.add(metal::as_array(output));
        preparation.add(metal::as_array(cached.conv));
        preparation.add(metal::as_array(cached.recurrent));
        std::vector<Gdn::State> states(3);
        std::vector<Gdn::RequestRow> rows;
        for (auto& state : states) {
            mixer.initialize_request_cache(state, false);
            rows.push_back({&state, metal::tensor(mx::zeros({1, 6, 16}, dtype)), {}, 1, 127});
        }
        for (const auto& output : mixer.forward_batch(rows)) preparation.add(metal::as_array(output));
        for (auto& state : states) {
            mixer.rollback(state, 129);
            preparation.add(metal::as_array(state.conv));
            preparation.add(metal::as_array(state.recurrent));
        }
    });
    require(preparation.size() == prepared, "GDN load omitted the cached single-token decode path");
    preparation.finish();
    for (int tokens : {1, 2, 5, 8}) {
        auto input = data({1, tokens, 16}, .1f, dtype);
        auto projected = projections(tokens, dtype, .2f);
        auto actual = state(), reference = state(true);
        std::vector<Tensor> combined;
        for (const auto& value : projected) combined.push_back(doubled(value));
        auto expected = mixer.forward_chunk(reference, doubled(input), true, combined, false);
        auto result = mixer.forward_chunk(actual, input, true, projected, false);
        compare(result, first(expected), "fused GDN differs from decomposed recurrence");
        compare(actual.conv, first(reference.conv), "fused convolution state differs");
        compare(actual.recurrent, first(reference.recurrent), "fused recurrent state differs");
    }
    std::array<Gdn::State, 3> states{state(), state(), state()};
    std::vector<Gdn::RequestRow> rows;
    for (int row = 0; row < 3; ++row) {
        const int tokens = row == 1 ? 3 : 5;
        rows.push_back({&states[row], data({1, tokens, 16}, float(row), dtype),
            projections(tokens, dtype, float(row)), 1, 17 + row});
    }
    auto output = mixer.forward_batch(rows, false);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        auto reference = state(true);
        std::vector<Tensor> combined;
        for (const auto& value : rows[row].projections) combined.push_back(doubled(value));
        auto expected = mixer.forward_chunk(reference, doubled(rows[row].input), true, combined, false);
        compare(output[row], first(expected), "independent GDN batch crossed request rows");
        const int retained = int(row) + 1;
        mixer.rollback(states[row], rows[row].position + retained);
        reference = state(true); combined.clear();
        for (const auto& value : rows[row].projections)
            combined.push_back(doubled(ops::slice(value, 1, 0, retained)));
        (void)mixer.forward_chunk(reference, doubled(ops::slice(rows[row].input, 1, 0, retained)), true, combined, false);
        compare(states[row].conv, first(reference.conv), "partial acceptance kept rejected convolution rows");
        compare(states[row].recurrent, first(reference.recurrent), "partial acceptance kept rejected recurrence");
        require(!states[row].saved_conv, "GDN rollback retained its checkpoint");
    }
}
void linear(bool transposed) {
    const auto parameters = weights(false);
    std::array<Tensor, 3> conv, recurrent, workspace;
    std::vector<state::RecurrentView> views;
    for (int row = 0; row < 3; ++row) {
        conv[row] = data({1, 3, channels}, float(row));
        recurrent[row] = data({1, nv, width, width}, float(row), mx::float32, .01f);
        views.push_back({conv[row], recurrent[row], transposed, workspace[row]});
    }
    auto prepared = ops::prepare_linear_decode_rows(views, nk, nv, width, 4);
    require(bool(prepared), "Metal linear decode did not prepare independent rows");
    for (int tokens : {1, 5}) {
        std::vector<Tensor> qkv, z, alpha, beta, initial_conv, initial_state;
        for (int row = 0; row < 3; ++row) {
            auto p = projections(tokens, mx::bfloat16, float(row));
            qkv.push_back(p[0]); z.push_back(p[1]); alpha.push_back(p[2]); beta.push_back(p[3]);
            initial_conv.push_back(ops::clone(conv[row])); initial_state.push_back(ops::clone(recurrent[row]));
        }
        auto result = ops::linear_decode(ops::cat(qkv, 0), ops::cat(z, 0), ops::cat(alpha, 0), ops::cat(beta, 0),
            conv[0], recurrent[0], workspace[0], parameters.conv, parameters.dt_bias, parameters.a_log,
            parameters.norm, parameters.output, nk, nv, width, 1e-6, transposed, false, tokens > 1, prepared, false);
        require(bool(result), "Metal linear decode returned unsupported for fused geometry");
        for (int row = 0; row < 3; ++row) {
            auto c = initial_conv[row], s = initial_state[row];
            auto gates = ops::linear_gates(alpha[row], beta[row], parameters.dt_bias, parameters.a_log);
            auto q = ops::linear_conv(c, qkv[row], {}, parameters.conv, {}, nk, nv, width, width, 1e-6);
            auto value = ops::linear_recur(q[0], q[1], q[2], gates[0], gates[1], s, transposed, false);
            auto normalized = metal::gated_delta_output_norm(metal::as_array(value), metal::as_array(z[row]),
                metal::as_array(parameters.norm), 1e-6f, true, mx::float32);
            compare(ops::slice(result->output, 0, row, row + 1), metal::tensor(normalized), "linear batched output differs");
            compare(conv[row], c, "linear prepared rows lost convolution alias");
            compare(recurrent[row], s, "linear prepared rows lost recurrent alias");
            if (tokens > 1) {
                compare(ops::slice(result->gate, 0, row, row + 1), gates[0], "linear journal gate differs");
                compare(ops::slice(result->beta, 0, row, row + 1), gates[1], "linear journal beta differs");
            }
        }
    }
}
// The 16/32-head single-tree kernel splits each value head across more
// SIMD groups. Compare both its output and its accepted-path tape with
// the same tree in a two-request batch, on both sides of the 8-row boundary.
void single_tree_groups() {
    constexpr int keys = 16, heads = 32, dim = 128, total = 8192;
    const auto make = [](mx::Shape shape, float phase, mx::Dtype dtype = mx::float32) {
        return metal::as_array(data(std::move(shape), phase, dtype));
    };
    const auto weight = make({total, 4}, .4f), bias = make({heads}, .5f);
    const auto decay = make({heads}, .1f) - 1.f, norm = make({dim}, .7f) + 1.f;
    for (int count : {6, 16}) {
        std::vector<int> parents(count, -1);
        for (int i = 1; i < count; ++i) parents[i] = i < 8 ? i - 1 : (i - 8) % 7;
        const metal::MlxGatedDeltaTreeLane lane{parents, make({1, 3, total}, .3f),
            make({1, heads, dim, dim}, .8f)};
        const std::array lanes{lane, lane};
        std::vector<mx::array> single, pair;
        for (int n : {4096, 4096, 4096, heads, heads}) {
            single.push_back(make({1, count, n}, float(single.size()), mx::bfloat16));
            pair.push_back(mx::concatenate({single.back(), single.back()}, 1));
        }
        const auto run = [&](const auto& projected, int size) {
            return metal::gated_delta_decode_packed_trees(projected, std::span(lanes).first(size),
                weight, bias, decay, norm, keys, heads, 1e-6f, true, count == 16, mx::bfloat16).tapes.front();
        };
        const auto a = run(single, 1), b = run(pair, 2);
        compare(metal::tensor(a.output), metal::tensor(b.output), "single tree output differs");
        compare(metal::tensor(a.keys), metal::tensor(b.keys), "single tree keys differ");
        compare(metal::tensor(a.values), metal::tensor(b.values), "single tree values differ");
        compare(metal::tensor(a.decay), metal::tensor(b.decay), "single tree decay differs");
        compare(metal::tensor(a.beta), metal::tensor(b.beta), "single tree beta differs");
    }
}

// Compare a changing batch against independent single-request trees. Consume
// some states between rounds, leaving the rest lazy for combined execution.
void changing_trees(mx::Dtype dtype, bool tiled) {
    constexpr int keys = 16, heads = 32, total = (2 * keys + heads) * width;
    Gdn mixer(weights(tiled, keys, heads), keys, heads, width, 4, 1e-6, true, device);
    const std::array<std::vector<int>, 5> trees{{{-1}, {-1, 0, 1}, {-1, 0, 1, 1, 0},
        {-1, 0, 1, 2, 3, 4, 5, 6}, {-1, 0, 1, 2, 3, 4, 5, 6, 5}}};
    std::array<Gdn::State, 8> batched, single;
    for (int i = 0; i < 8; ++i) {
        single[i].conv = batched[i].conv = data({1, 3, total}, float(i));
        single[i].recurrent = batched[i].recurrent = data({1, heads, width, width}, float(i), mx::float32, .01f);
    }
    int round = 0;
    for (int count : {8, 8, 7, 5, 4, 1, 3, 8, 2, 8, 8, 8, 6, 8}) {
        std::vector<Gdn::TreeRow> rows;
        for (int j = 0; j < count; ++j) {
            const int i = (j + round) % 8;
            const auto& tree = trees[round == 3 && j == 1 ? 4 : (round + i) % 4];
            const int n = int(tree.size());
            const float seed = .53f * i + .71f * round;
            rows.push_back({&batched[i], data({1, n, 16}, seed, dtype),
                {data({1, n, total}, seed, dtype), data({1, n, heads * width}, seed + 1, dtype),
                 data({1, n, heads}, seed + 2, dtype), data({1, n, heads}, seed + 3, dtype)}, tree});
        }
        auto outputs = mixer.forward_tree_batch(rows, false);
        for (int j = 0; j < count; ++j) {
            const int i = (j + round) % 8;
            auto row = rows[j];
            row.state = &single[i];
            auto reference = mixer.forward_tree_batch(std::span(&row, 1), false);
            compare(outputs[j], reference.front(), "GDN changing batch output");
            const int node = round < 9 && (round + j) % 5 == 0 ? -1 : int(row.parents.size()) - 1;
            mixer.resolve_tree(batched[i], node);
            mixer.resolve_tree(single[i], node);
            if ((round < 9 && j == 1) || round == 13) {
                compare(batched[i].conv, single[i].conv, "GDN retained history", 1e-5f);
                compare(batched[i].recurrent, single[i].recurrent, "GDN retained state", 1e-5f);
            }
        }
        ++round;
    }
}

void trees(mx::Dtype dtype, bool tiled) {
    Gdn mixer(weights(tiled), nk, nv, width, 4, 1e-6, true, device);
    const std::array<std::vector<int>, 8> parents{{{-1, 0, 0, 1, 2, 3}, {-1, 0, 1},
        {-1, 0, 0, 2, 3}, {-1, 0, 1, 1}, {-1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 11},
        {-1}, {-1, 0, 1, 2, 2, 3, 4, 5, 6}, {-1, 0, 0, 2, 3, 4, 5, 6}}};
    for (const int lanes : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
        std::vector<Gdn::State> states;
        std::vector<Gdn::TreeRow> rows;
        states.reserve(lanes);
        for (int lane = 0; lane < lanes; ++lane) states.push_back(state());
        for (int lane = 0; lane < lanes; ++lane) {
            const auto& p = parents[lane % parents.size()];
            rows.push_back({&states[lane], data({1, int(p.size()), 16}, float(lane), dtype),
                projections(int(p.size()), dtype, float(lane)), p});
        }
        std::vector<Tensor> packed;
        if (lanes > 1 && lanes != 2 && lanes != 7) for (int field = 0; field < 4; ++field) {
            std::vector<Tensor> parts;
            for (const auto& row : rows) parts.push_back(row.projections[field]);
            packed.push_back(ops::cat(parts, 1));
        }
        Tensor packed_output;
        auto output = mixer.forward_tree_batch(rows, false, packed, &packed_output);
        compare(packed_output, ops::cat(output, 1), "packed GDN tree output lost request rows");
        for (int lane = 0; lane < lanes; ++lane) {
            auto initial = state();
            compare(states[lane].conv, initial.conv, "tree verification mutated committed convolution");
            compare(states[lane].recurrent, initial.recurrent, "tree verification mutated committed recurrence");
            const auto& row = rows[lane];
            for (int leaf = 0; leaf < int(row.parents.size()); ++leaf) {
                std::vector<int> path;
                for (int node = leaf; node >= 0; node = row.parents[node]) path.push_back(node);
                std::reverse(path.begin(), path.end());
                auto reference = state(true);
                Tensor expected;
                for (int node : path) {
                    std::vector<Tensor> p;
                    for (const auto& value : row.projections) p.push_back(doubled(ops::slice(value, 1, node, node + 1)));
                    expected = mixer.forward_chunk(reference, doubled(ops::slice(row.input, 1, node, node + 1)), true, p, false);
                }
                compare(ops::slice(output[lane], 1, leaf, leaf + 1), first(expected), "tree branch differs from independent path");
            }
            const int retained = lane == 1 ? -1 : int(row.parents.size()) - 1;
            auto reference = state(true);
            std::vector<int> path;
            for (int node = retained; node >= 0; node = row.parents[node]) path.push_back(node);
            std::reverse(path.begin(), path.end());
            for (int node : path) {
                std::vector<Tensor> p;
                for (const auto& value : row.projections) p.push_back(doubled(ops::slice(value, 1, node, node + 1)));
                mixer.forward_chunk(reference, doubled(ops::slice(row.input, 1, node, node + 1)), true, p, false);
            }
            mixer.resolve_tree(states[lane], retained);
            compare(states[lane].conv, first(reference.conv), "tree commit retained a rejected convolution branch");
            compare(states[lane].recurrent, first(reference.recurrent), "tree commit retained a rejected recurrent branch");
        }
    }
    auto s = state();
    const std::array<int, 3> invalid{-1, 2, 0};
    const Gdn::TreeRow row{&s, data({1, 3, 16}, 0, dtype), projections(3, dtype, 0), invalid};
    bool rejected = false;
    try { mixer.forward_tree_batch(std::span(&row, 1)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "forward tree parent was accepted");
}
void shared_graph(metal::Executor& executor) {
    std::vector<Tensor> results;
    {
        auto source = mx::arange(4096, mx::float32);
        metal::eval(source);
        auto common = source * 2.0f + 1.0f;
        for (int i = 0; i < 24; ++i) results.push_back(metal::tensor(common + float(i)));
        executor.submit(results);
    }
    executor.drain();
    for (int i = 0; i < 24; ++i)
        compare(results[i], metal::tensor(mx::arange(4096, mx::float32) * 2.0f + float(i + 1)),
            "shared lazy graph lost its input owner", 1e-6f);
}

void q8_projections() {
    constexpr int hidden = 2048, row_bytes = 34 * hidden / 32;
    std::vector<metal::MlxNativeGgufWeight> weights;
    std::uint32_t seed = 6395;
    for (int outputs : {8192, 4096, 32, 32}) {
        std::vector<std::uint8_t> bytes(outputs * row_bytes);
        for (std::size_t i = 0; i < bytes.size(); i += 34) {
            bytes[i + 1] = i % 68 ? 0x20 : 0x9c;
            for (int k = 2; k < 34; ++k) {
                seed = seed * 1664525 + 1013904223;
                bytes[i + k] = static_cast<std::uint8_t>(seed >> 24);
            }
        }
        weights.push_back(metal::mlx_native_gguf_pack(mx::array(bytes.begin(), {int(bytes.size())}, mx::uint8),
            GGML_TYPE_Q8_0, outputs, hidden, row_bytes));
    }
    auto full = mx::reshape(mx::astype(mx::cos(mx::arange(33 * (hidden + 2), mx::float32) * .0791f),
        mx::bfloat16), {1, 33, hidden + 2});
    const bool supported = metal::metal_apple_gpu_core_count() >= 32 && !metal::mlx_metal_nax_disabled() &&
        mx::metal::device(mx::Device::gpu).mtl_device()->supportsFamily(MTL::GPUFamilyApple10);
    for (int rows : {4, 5, 15, 16, 17, 24, 32, 33}) {
        auto x = mx::slice(full, {0, 0, 1}, {1, rows, hidden + 1});
        auto actual = metal::mlx_native_gguf_gdn_project(weights, x);
        if (!supported || rows < 5 || rows > 32) {
            require(actual.empty(), "unexpected GDN projection tile");
            continue;
        }
        require(actual.size() == 4, "missing four-way GDN projection");
        const auto all = std::span(weights);
        auto reference = metal::mlx_native_gguf_project(all.first(3), x);
        reference.push_back(metal::mlx_native_gguf_project(all.last(1), x).front());
        mx::eval(actual);
        mx::eval(reference);
        for (int i = 0; i < 4; ++i) {
            require(actual[i].shape() == reference[i].shape(), "GDN projection shape");
            require(mx::array_equal(actual[i], reference[i]).item<bool>(), "GDN projection changed");
        }
    }
    weights.back().draft = true;
    auto x = mx::slice(full, {0, 0, 1}, {1, 8, hidden + 1});
    require(metal::mlx_native_gguf_gdn_project(weights, x).empty(), "GDN projection accepted draft");
}
} // namespace
int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        auto stream = std::make_shared<metal::Stream>(mx::default_stream(mx::Device::gpu));
        metal::Executor executor(stream);
        auto scope = executor.enter();
        for (auto dtype : {mx::float16, mx::bfloat16})
            for (bool tiled : {false, true}) { gdn(dtype, tiled); trees(dtype, tiled); }
        linear(false); linear(true); shared_graph(executor); q8_projections(); single_tree_groups();
        changing_trees(mx::bfloat16, true);
        changing_trees(mx::float16, false);
        executor.drain();
        std::cout << "Metal GDN: fused sequence, independent rows, partial acceptance and shared ownership PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
