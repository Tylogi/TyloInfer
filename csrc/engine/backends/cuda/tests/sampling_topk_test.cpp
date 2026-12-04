#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/generation/mtp/sampling.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check_verification_rows(tyloi::Device device) {
    namespace engine = tyloi::engine;
    namespace ops = tyloi::ops;
    constexpr int vocabulary = 257;
    for (const int rows : {2, 33}) {
        std::vector<float> logits(rows * vocabulary);
        std::vector<MfqSamplingParams> parameters(rows);
        for (int row = 0; row < rows; ++row) {
            parameters[row].top_k = row % 3 == 0 ? 100 : row % 3 == 1 ? 128 : 41;
            parameters[row].temperature = row % 2 ? 0.6 : 0.8;
            parameters[row].top_p = 0.95;
            for (int token = 0; token < vocabulary; ++token)
                logits[row * vocabulary + token] = float((token * 17 + row * 83) % vocabulary) / 100.0f;
        }
        auto packed = ops::reshape(ops::tensor(logits, device), {rows, vocabulary});
        const auto greedy = ops::read_integers(ops::sample_greedy(packed));
        const auto selected = engine::mtp::compact_rows(packed, parameters);
        for (int row = 0; row < rows; ++row) {
            const auto values = ops::contiguous(ops::slice(packed, 0, row, row + 1));
            if (greedy[row] != ops::item(ops::sample_greedy(values)))
                throw std::runtime_error("packed verification selected a different greedy token");
            const auto expected = engine::mtp::compact_rows(values, parameters[row]).front();
            const auto& actual = selected[row];
            if (actual.tokens != expected.tokens)
                throw std::runtime_error("packed verification selected different top-k candidates");
            for (std::size_t i = 0; i < actual.probabilities.size(); ++i)
                if (std::abs(actual.probabilities[i] - expected.probabilities[i]) > 1e-6f)
                    throw std::runtime_error("packed verification changed a candidate probability");
        }
    }
}

void setting(const char* key, const char* value) {
#ifdef _WIN32
    if (_putenv_s(key, value) != 0) throw std::runtime_error("cannot set sampling test option");
#else
    if (setenv(key, value, 1) != 0) throw std::runtime_error("cannot set sampling test option");
#endif
}

void check_compact_rankings(tyloi::Device device) {
    namespace ops = tyloi::ops;
    constexpr int vocabulary = 4099;
    for (const auto dtype : {tyloi::kFloat32, tyloi::kFloat16, tyloi::kBFloat16}) {
        for (const int rows : {1, 4}) {
            std::vector<float> values(rows * vocabulary);
            for (int i = 0; i < int(values.size()); ++i)
                values[i] = float((i * 37) % 257 - 128) / 32.f;
            const auto logits = ops::cast(ops::reshape(ops::tensor(values, device), {rows, vocabulary}), dtype);
            for (const int count : {40, 64, 65, 100, 128}) {
                setting("TYLOINFER_MTP_RADIX_TOPK", "0");
                const auto expected = ops::read_topk(logits, count);
                const auto actual = ops::read_topk(logits, count, true);
                if (actual != expected)
                    throw std::runtime_error("compact top-k differs from the full ranking, including tied logits");
                MfqSamplingParams parameters;
                parameters.temperature = 0.6;
                parameters.top_k = count;
                if (!tyloi::engine::mtp::compact_sampling(parameters, device))
                    throw std::runtime_error("available compact sampler was not selected");
            }
        }
    }
    setting("TYLOINFER_MTP_RADIX_TOPK", "1");
}
}

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    check_compact_rankings(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
    check_verification_rows(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
    const auto cpu = tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kFloat32);
    setting("TYLOINFER_SAMPLE_RADIX_ITEMS", "8");
    setting("TYLOINFER_SAMPLE_KEY_BITONIC", "1");
    for (const int vocabulary : {257, 2049, 65539, 151939}) {
        std::vector<float> values(vocabulary);
        for (int i = 0; i < vocabulary; ++i)
            values[i] = vocabulary > 100000 ? static_cast<float>((i * 37) % 257) / 257.0f
                                           : std::sin(i * 0.101f) + std::cos(i * 0.202f) * 0.27f;
        auto logits = tyloi::cuda::tensor(values, cpu).reshape({1, vocabulary}).to(tyloi::kCUDA);
        for (const int top_k : {40, 64, 65, 100, 127, 128, 129}) {
            for (const float draw : {0.07f, 0.51f, 0.92f}) {
                auto random = tyloi::cuda::tensor(std::vector<float>{draw}, cpu).to(tyloi::kCUDA);
                setting("TYLOINFER_SAMPLE_RADIX_TOPK", "0");
                const auto expected = sample_top_k_top_p_cuda(
                    logits, random, 0.6, top_k, 0.95).item<std::int64_t>();
                setting("TYLOINFER_SAMPLE_RADIX_TOPK", "1");
                for (const char* keys : {"0", "1"}) {
                    setting("TYLOINFER_SAMPLE_RADIX_KEYS", keys);
                    const auto actual = sample_top_k_top_p_cuda(
                        logits, random, 0.6, top_k, 0.95).item<std::int64_t>();
                    if (actual != expected)
                        throw std::runtime_error("radix sampler differs from reference at top_k=" +
                            std::to_string(top_k) + " and vocab=" + std::to_string(vocabulary));
                }
            }
        }
    }
    setting("TYLOINFER_SAMPLE_RADIX_KEYS", "1");
    for (const int rows : {1, 2, 3}) {
        constexpr int vocabulary = 65539;
        std::vector<float> logits(rows * vocabulary), draws(rows);
        for (int row = 0; row < rows; ++row) {
            draws[row] = 0.12f + row * 0.31f;
            for (int i = 0; i < vocabulary; ++i)
                logits[row * vocabulary + i] = std::sin((i + row * 37) * 0.107f) + std::cos(i * 0.197f) * 0.33f;
        }
        const auto input = tyloi::cuda::tensor(logits, cpu).reshape({rows, vocabulary}).to(tyloi::kCUDA);
        const auto random = tyloi::cuda::tensor(draws, cpu).to(tyloi::kCUDA);
        auto host_draws = tyloi::cuda::empty({rows}, cpu.pinned_memory(true));
        std::copy(draws.begin(), draws.end(), host_draws.data_ptr<float>());
        auto host_ids = tyloi::cuda::empty({rows}, cpu.dtype(tyloi::kInt64).pinned_memory(true));
        for (const char* bitonic : {"0", "1"}) {
            setting("TYLOINFER_SAMPLE_KEY_BITONIC", bitonic);
            const auto sampled = sample_top_k_top_p_cuda(input, random, 0.6, 60, 0.95).to(tyloi::kCPU);
            if (sample_top_k_top_p_host_cuda(input, host_draws, host_ids, 0.6, 60, 0.95) &&
                !std::equal(host_ids.data_ptr<std::int64_t>(), host_ids.data_ptr<std::int64_t>() + rows,
                    sampled.data_ptr<std::int64_t>()))
                throw std::runtime_error("mapped sampling changed a token for the same draw");
            for (int row = 0; row < rows; ++row) {
                const auto single = sample_top_k_top_p_cuda(input.narrow(0, row, 1), random.narrow(0, row, 1),
                    0.6, 60, 0.95).item<std::int64_t>();
                if (sampled.data_ptr<std::int64_t>()[row] != single)
                    throw std::runtime_error("batched radix sampling changed a token for the same draw");
            }
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
