#include "tests/support/check.h"
#include "execution_fixture.h"
#include "engine/backends/cuda/ops/vision/attention.h"
#include "engine/models/common/vision/block.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

using tyloi::test::require;

static void check_pre_norm_block(tyloi::tensor::Device device) {
    using namespace tyloi;
    const auto tensor = [&](std::vector<float> data) { return ops::tensor(data, device); };
    const auto identity = ops::reshape(tensor({1, 0, 0, 1}), {2, 2});
    const auto zero = ops::reshape(tensor({0, 0, 0, 0}), {2, 2});
    models::vision::PreNormBlock block;
    block.heads = 1;
    block.head_dim = 2;
    block.norm1_weight = block.norm2_weight = tensor({1, 1});
    block.norm1_bias = block.norm2_bias = tensor({0, 0});
    block.query.weight = block.key.weight = zero;
    block.value.weight = block.output.weight = block.fc1.weight = block.fc2.weight = identity;

    // Uniform attention cancels opposite tokens. Masking the second key doubles the first token.
    const auto input = ops::reshape(tensor({-1, 1, 1, -1}), {1, 2, 2});
    const auto mask = ops::reshape(tensor({0, -std::numeric_limits<float>::infinity()}), {1, 1, 1, 2});
    auto radio = ops::read_floats(block.forward(input));
    block.approximate_gelu = true;
    auto siglip = ops::read_floats(block.forward(input, mask));
    require(radio.size() == 4 && siglip.size() == 4);
    require(std::abs(radio[0] - (-1.f - .15865525f)) < 3e-5f);
    require(std::abs(siglip[0] - (-2.f - .15880801f)) < 3e-5f);
}

static void check_attention_widths(tyloi::tensor::Device device) {
    using namespace tyloi;
    const std::vector<std::int32_t> lengths{1, 17, 65, 129};
    constexpr int tokens = 212, heads = 2;
    for (const int width : {64, 72, 80, 96, 112, 128, 132, 256, 260, 516}) {
        const auto input = [&](float phase) {
            std::vector<float> data(tokens * heads * width);
            for (std::size_t i = 0; i < data.size(); ++i)
                data[i] = .5f * std::sin(.017f * i + phase);
            return ops::reshape(ops::cast(ops::tensor(data, device), tyloi::tensor::kFloat16), {tokens, heads, width});
        };
        const auto q = input(.1f), k = input(.8f), v = input(1.7f);
        const auto reference =
            ops::read_floats(cuda::ops::segmented_attention(q.dense(), k.dense(), v.dense(), lengths, false));
        auto result = ops::segmented_attention(q, k, v, lengths);
        require(result.dense().sizes() == q.dense().sizes());
        const auto actual = ops::read_floats(result);
        require(actual.size() == reference.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
            require(std::abs(actual[i] - reference[i]) < .001f);
    }
}

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    TestExecution execution;
    check_attention_widths(execution.device);
    using namespace tyloi;
    constexpr int heads = 2, width = 72, tokens = 64;
    const auto input = [&](float phase) {
        std::vector<float> data(tokens * heads * width);
        for (std::size_t i = 0; i < data.size(); ++i)
            data[i] = std::sin(.017f * i + phase);
        return ops::reshape(ops::cast(ops::tensor(data, execution.device), tyloi::tensor::kFloat16),
                            {tokens, heads, width});
    };
    const auto q = input(.1f), k = input(.7f), v = input(1.f);
    const auto run = [&](const std::vector<std::int32_t>& lengths) {
        return ops::read_floats(ops::segmented_attention(q, k, v, lengths));
    };
    const auto whole = run({tokens});
    const auto reference_input = [](const tyloi::tensor::Tensor& tensor) {
        return ops::unsqueeze(ops::contiguous(ops::transpose(ops::cast(tensor, tyloi::tensor::kFloat32), 0, 1)), 0);
    };
    const auto reference =
        ops::attention(reference_input(q), reference_input(k), reference_input(v), {}, 1.0 / std::sqrt(double(width)));
    const auto expected_whole = ops::read_floats(ops::contiguous(ops::transpose(reference, 1, 2)));
    require(whole.size() == expected_whole.size());
    for (std::size_t i = 0; i < whole.size(); ++i)
        require(std::abs(whole[i] - expected_whole[i]) < .001f);
    const auto split = run({17, tokens - 17});
    const auto prefix = [](const tyloi::tensor::Tensor& t) { return ops::slice(t, 0, 0, 17); };
    const auto first = ops::read_floats(ops::segmented_attention(prefix(q), prefix(k), prefix(v), {17}));
    require(std::equal(first.begin(), first.end(), split.begin()));
    require(split != whole);
    for (const auto& invalid : std::vector<std::vector<std::int32_t>>{{}, {0, tokens}, {-1}, {1}, {tokens, 1}}) {
        try {
            run(invalid);
            require(false);
        } catch (const std::invalid_argument&) {
        }
    }

    // Two orthogonal keys give scaled logits [1, 0] and [0, 1].
    auto keys = ops::reshape(ops::tensor(std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0}, execution.device), {2, 1, 4});
    auto queries = ops::reshape(ops::tensor(std::vector<float>{2, 0, 0, 0, 0, 2, 0, 0}, execution.device), {2, 1, 4});
    auto result = ops::read_floats(ops::segmented_attention(queries, keys, keys, {2}));
    const float p = 1.f / (1.f + std::exp(-1.f));
    const std::vector<float> expected{p, 1 - p, 0, 0, 1 - p, p, 0, 0};
    require(result.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
        require(std::abs(result[i] - expected[i]) < .001f);

    const auto pair = [&](std::vector<float> data) {
        return ops::reshape(ops::tensor(data, execution.device), {1, 1, 2, 1});
    };
    const auto mask = pair({0, -std::numeric_limits<float>::infinity()});
    auto masked = ops::attention(pair({1, 1}), pair({1, 1}), pair({2, 9}), ops::transpose(mask, 2, 3), 1.);
    require(ops::read_floats(masked) == std::vector<float>({2, 2}));
    check_pre_norm_block(execution.device);
    std::cout << "Vision attention segments, scaled softmax and padding mask passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
