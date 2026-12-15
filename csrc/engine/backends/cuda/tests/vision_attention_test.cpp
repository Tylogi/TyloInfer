#include "execution_fixture.h"
#include "engine/ops/ops.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    TestExecution execution;
    using namespace tyloi;
    constexpr int heads = 2, width = 72, tokens = 1024;
    const auto input = [&](float phase) {
        std::vector<float> data(tokens * heads * width);
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = std::sin(.017f * i + phase);
        return ops::reshape(ops::cast(ops::tensor(data, execution.device), kFloat16), {tokens, heads, width});
    };
    const auto q = input(.1f), k = input(.7f), v = input(1.f);
    const auto run = [&](const std::vector<std::int32_t>& lengths) {
        return ops::read_floats(ops::segmented_attention(q, k, v, lengths));
    };
    const auto whole = run({tokens});
    const auto split = run({17, tokens - 17});
    const auto prefix = [](const Tensor& t) { return ops::slice(t, 0, 0, 17); };
    const auto first = ops::read_floats(ops::segmented_attention(prefix(q), prefix(k), prefix(v), {17}));
    assert(std::equal(first.begin(), first.end(), split.begin()));
    assert(split != whole);
    for (const auto& invalid : std::vector<std::vector<std::int32_t>>{{}, {0, tokens}, {-1}, {1}, {tokens, 1}}) {
        try {
            run(invalid);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }

    // Only the streaming path fits when the FP16 score matrix alone would need 4 MiB.
    auto context = cuda::default_context(execution.device.index);
    context->reclaim_idle_memory();
    context->set_memory_limit(context->local_memory_usage() + (3u << 20));
    const auto streamed = run({tokens});
    context->set_memory_limit(0);
    for (std::size_t i = 0; i < whole.size(); ++i)
        assert(std::abs(whole[i] - streamed[i]) < .003f);

    const auto pair = [&](std::vector<float> data) {
        return ops::reshape(ops::tensor(data, execution.device), {1, 1, 2, 1});
    };
    const auto mask = pair({0, -std::numeric_limits<float>::infinity()});
    auto masked = ops::attention(pair({1, 1}), pair({1, 1}), pair({2, 9}), ops::transpose(mask, 2, 3), 1.);
    assert(ops::read_floats(masked) == std::vector<float>({2, 2}));
    std::cout << "Vision attention segments, low-memory fallback and padding mask passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
