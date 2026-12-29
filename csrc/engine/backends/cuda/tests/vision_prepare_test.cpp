#include "tests/support/check.h"
#include "execution_fixture.h"
#include "engine/generation/prefill/prefill.h"
#include "engine/models/common/vision/prepare.h"
#include "engine/ops/ops.h"

#include <array>
#include <iostream>
#include <string>

using test_check::require;

namespace {
using namespace tyloi;

StepSequence<Tensor> encode(Tensor features, int& calls) {
    ++calls;
    co_yield StepState::advanced;
    co_yield std::move(features);
}

void invalid(auto operation) {
    try {
        operation();
        require(false);
    } catch (const std::invalid_argument&) {
    }
}
} // namespace

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    TestExecution execution;
    namespace vision = models::vision;
    const auto input = ops::tensor(std::vector<float>{1, 2, 3, 4}, execution.device);
    const auto features = ops::reshape(input, {2, 2});
    int calls = 0;
    cache::Media cache;
    Tensor output;
    const auto prepare = [&](std::string key, int rows = 2, bool multi_media = false) {
        auto job = vision::encode_cached(encode(features, calls), cache, key, rows, 2, output, multi_media);
        while (auto step = job.next())
            require(!step.value);
    };
    prepare("image");
    prepare("image");
    require(calls == 1 && output.same_view(features));
    invalid([&] { prepare("bad layout", 3); });
    require(!cache.find("bad layout") && !cache.find("image"));
    prepare("video");
    require(calls == 3 && !cache.find("image") && cache.find("video") && cache.storage().size() == 1);
    prepare("image", 2, true);
    require(calls == 4 && cache.find("image") && cache.find("video") && cache.storage().size() == 2);
    prepare("image", 2, true);
    require(calls == 4 && output.same_view(features));

    cache.clear();
    calls = 0;
    const auto turn = [&](std::vector<std::string> keys, int expected) {
        cache.retain(keys);
        for (const auto& key : keys)
            prepare(key, 2, true);
        require(calls == expected);
    };
    turn({"A", "A"}, 1);
    turn({"A", "B"}, 2);
    turn({"A", "B"}, 2);
    turn({"B", "A"}, 2);
    turn({"A", "C"}, 3);
    require(!cache.find("B") && cache.storage().size() == 2);

    models::Prepared prompt;
    prompt.token_ids.resize(5);
    auto zeros = ops::tensor(std::vector<float>(10), execution.device);
    prompt.embeddings = ops::cast(ops::reshape(zeros, {1, 5, 2}), kFloat16);
    vision::inject(prompt, features, std::array<int64_t, 2>{0, 4});
    vision::inject(prompt, features, 1, 3);
    const std::vector<float> expected{1, 2, 1, 2, 3, 4, 0, 0, 3, 4};
    require(ops::read_floats(prompt.embeddings) == expected);
    invalid([&] { vision::inject(prompt, features, -1, 1); });
    invalid([&] { vision::inject(prompt, features, 3, 4); });
    invalid([&] { vision::inject(prompt, features, 4, 6); });
    invalid([&] { vision::inject(prompt, features, std::array<int64_t, 2>{1, 1}); });
    invalid([&] { vision::inject(prompt, features, std::array<int64_t, 2>{1, 5}); });
    invalid([&] { vision::inject(prompt, ops::reshape(input, {1, 4}), 0, 1); });
    require(ops::read_floats(prompt.embeddings) == expected);

    // Embeddings cover only the suffix. Positions still address the complete prompt.
    prompt.required_prefix_tokens = 3;
    prompt.token_ids.resize(8);
    prompt.positions = ops::tensor(std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7}, execution.device);
    models::Input chunk;
    invalid([&] { engine::slice_prepared_prefill(chunk, prompt, 2, 1); });
    engine::slice_prepared_prefill(chunk, prompt, 4, 2);
    require(ops::read_floats(chunk.embeddings) == std::vector<float>({1, 2, 3, 4}));
    require(ops::read_floats(ops::cast(chunk.positions, kFloat32)) == std::vector<float>({4, 5}));
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
