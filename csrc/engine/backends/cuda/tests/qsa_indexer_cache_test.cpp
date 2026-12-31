#include "engine/backends/cuda/executor/qsa_indexer.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/ops/qsa.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <cstring>
#include <vector>

using namespace tyloi::cuda;

namespace {
void check_split_projections(const tyloi::tensor::TensorOptions& options) {
    using namespace ::tyloi;
    constexpr int width = 64, tokens = 4;
    constexpr double eps = 1e-6;
    std::vector<float> source(tokens * width), scale(width, .5f), diagonal(width * width);
    for (std::size_t i = 0; i < source.size(); ++i)
        source[i] = std::sin(float(i) * .137f);
    for (int i = 0; i < width; ++i)
        diagonal[i * width + i] = 1.f;
    const auto input = cuda::tensor(source, options).reshape({1, tokens, width}).to(tyloi::tensor::kFloat16);
    const auto identity = cuda::tensor(diagonal, options).reshape({width, width});
    const auto twice = identity * 2;
    const auto pair = cuda::cat({identity, twice}, 0);
    ::tyloi::ops::QsaWeights weights;
    weights.input_projection = {identity, identity, identity, twice};
    weights.has_gate = true;
    weights.split_index_projection = {identity, twice};
    weights.index_pre_key_norm = cuda::tensor(scale, options);
    ::tyloi::ops::Qsa qsa(weights,
                          {1, 1, width, 1, width, 4, 4, 16, eps, width, 10000., {}, false, {}, input.device(), {}});
    const auto parts = qsa.project_inputs(input);
    if (parts.size() != 4 || parts[3].scalar_type() != tyloi::tensor::kFloat32 ||
        (parts[3].dense().narrow(-1, 0, width) - input.to(tyloi::tensor::kFloat32)).abs().max().item<float>() > 1e-6f)
        throw std::runtime_error("QSA split Indexer lost the FP32 query projection");
    const auto gate = parts[0].dense().narrow(-1, width, width);
    if ((gate - input * 2).abs().max().item<float>() > 1e-6f)
        throw std::runtime_error("QSA moved the gate of a split Indexer");

    const auto from_pair = weights.index_key(parts[3], width, width, eps).dense().cpu();
    const auto from_key = weights.project_index_key(input, width, width, eps).dense().cpu();
    const auto cpu = input.to(tyloi::tensor::kFloat32).cpu();
    for (int row = 0; row < tokens; ++row) {
        const auto start = row * width;
        double squares = 0;
        for (int i = 0; i < width; ++i) {
            const auto value = 2. * cpu.data_ptr<float>()[start + i];
            squares += value * value;
        }
        for (int i = 0; i < width; ++i) {
            const auto expected = cpu.data_ptr<float>()[start + i] / std::sqrt(squares / width + eps);
            if (std::abs(from_pair.data_ptr<float>()[start + i] - expected) > 3e-6 ||
                std::abs(from_key.data_ptr<float>()[start + i] - expected) > 3e-6)
                throw std::runtime_error("Indexer pre-key normalization disagrees with the history projection");
        }
    }

    weights.input_projection = {identity, identity, identity, pair, twice};
    weights.split_index_projection = {};
    ::tyloi::ops::Qsa joined(weights,
                             {1, 1, width, 1, width, 4, 4, 16, eps, width, 10000., {}, false, {}, input.device(), {}});
    const auto combined = joined.project_inputs(input);
    if ((combined[3].dense().to(tyloi::tensor::kFloat32) - parts[3].dense()).abs().max().item<float>() > 1e-6f)
        throw std::runtime_error("QSA joined Indexer projection changed");
}

void check_complete_pool(const tyloi::tensor::TensorOptions& options) {
    constexpr int width = 64, pool = 4;
    const auto positions = options.dtype(tyloi::tensor::kInt64);
    RotaryEmbedding rotary(width, 256, 10000., {16, 8, 8}, true, true);
    std::vector<float> values(pool * width);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = std::sin(float(i) * .137f);
    const auto raw = ::tyloi::cuda::tensor(values, options).reshape({1, pool, width});
    const auto weight = ::tyloi::cuda::zeros({width}, options);
    const auto completion = ::tyloi::cuda::tensor(std::vector<int64_t>{35}, positions);
    const auto absolute = ::tyloi::cuda::tensor(std::vector<int64_t>{70, 110, 21}, positions).reshape({3, 1, 1});
    for (const bool explicit_first : {false, true}) {
        const auto first = ::tyloi::cuda::tensor(std::vector<int64_t>{17, 62, 5, int64_t(explicit_first)}, positions);
        const auto starts = explicit_first ? first.narrow(0, 0, 3).reshape({3, 1, 1}) : absolute - 3;
        for (const auto& input : {raw, raw.to(tyloi::tensor::kFloat16), qsa_indexer::encode(raw)}) {
            const auto reference = rotary.pool_normalized(input, weight, starts, pool, 1e-6).cpu();
            const auto result = rotary.pool_normalized(input, weight, absolute, pool, 1e-6, completion, first).cpu();
            if (result.sizes() != reference.sizes() || result.scalar_type() != reference.scalar_type() ||
                std::memcmp(result.data_ptr(), reference.data_ptr(), reference.nbytes()))
                throw std::runtime_error("Compact Indexer pool used the wrong block start");
        }
    }
}
} // namespace

int main() try {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || !devices) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }
    TYLOINFER_RUNTIME_CHECK(status == cudaSuccess, "CUDA device query failed");
    Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    check_split_projections(f);
    check_complete_pool(f);
    int cases = 0;
    double affine_sse = 0, half_sse = 0;
    for (int w : {17, 64, 128, 256})
        for (int m : {1, 2, 3, 4, 7, 8, 16, 39}) {
            std::vector<float> x(2 * 65 * w), q(2 * m * 3 * w);
            for (size_t i = 0; i < x.size(); ++i)
                x[i] = std::sin(float(i) * .071f) * .45f + std::cos(float(i) * .011f) * .13f;
            for (size_t i = 0; i < q.size(); ++i)
                q[i] = std::sin(float(i) * .017f) * .09f;
            auto source = ::tyloi::cuda::tensor(x, f).reshape({2, 65, w}),
                 query = ::tyloi::cuda::tensor(q, f).reshape({2, m, 3, w});
            auto codes = qsa_indexer::encode(source);
            if (codes.scalar_type() != tyloi::tensor::kInt16 || codes.size(2) != w + 2)
                throw std::runtime_error("Indexer stored as non-affine values");
            auto decoded = qsa_indexer::decode(codes), cpu = decoded.cpu(),
                 half = source.to(tyloi::tensor::kFloat16).to(tyloi::tensor::kFloat32).cpu();
            for (size_t i = 0; i < x.size(); ++i) {
                double d = cpu.data_ptr<float>()[i] - x[i];
                affine_sse += d * d;
                d = half.data_ptr<float>()[i] - x[i];
                half_sse += d * d;
            }
            auto actual = qsa_indexer::scores(query, codes).cpu();
            for (int b = 0; b < 2; ++b)
                for (int row = 0; row < m; ++row)
                    for (int k = 0; k < 65; ++k) {
                        double expected = 0;
                        for (int h = 0; h < 3; ++h) {
                            double dot = 0;
                            for (int d = 0; d < w; ++d)
                                dot += double(q[((b * m + row) * 3 + h) * w + d]) *
                                       cpu.data_ptr<float>()[(b * 65 + k) * w + d];
                            expected += std::max(0.0, dot);
                        }
                        expected /= std::sqrt(double(w));
                        float got = actual.data_ptr<float>()[(b * m + row) * 65 + k];
                        if (!std::isfinite(got) || std::abs(got - expected) > 2e-6 + std::abs(expected) * 4e-5)
                            throw std::runtime_error("INT16 scores differ from independent FP64 reference");
                    }
            ++cases;
        }
    if (affine_sse >= half_sse * .05)
        throw std::runtime_error("Affine encoding accidentally inherited FP16 rounding");
    for (int width : {17, 64, 128, 256}) {
        auto rope =
            std::make_shared<RotaryEmbedding>(width - width % 2, 256, 10000., std::vector<int64_t>{}, false, true);
        std::vector<float> values(52 * width), weights(width);
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = std::sin(float(i) * .137f) * .4f;
        for (int i = 0; i < width; ++i)
            weights[i] = .01f * std::cos(float(i));
        auto raw = ::tyloi::cuda::tensor(values, f).reshape({1, 52, width});
        auto weight = ::tyloi::cuda::tensor(weights, f);
        auto encoded = qsa_indexer::encode(raw);
        auto decoded = qsa_indexer::decode(encoded);
        for (int pool : {1, 4}) {
            auto pos = ::tyloi::cuda::arange(52 / pool, f.dtype(tyloi::tensor::kInt64)) * pool;
            auto pooled = rope->pool_normalized(decoded, weight, pos, pool, 1e-6);
            auto mean = decoded.reshape({1, 52 / pool, pool, width}).mean(2);
            auto normalized = grouped_rms_norm_cuda(mean, weight, width, 1e-6, 1.0);
            auto reference = rope->forward(normalized.unsqueeze(1), pos).squeeze(1).contiguous().cpu();
            auto fused = pooled.contiguous().cpu();
            for (int64_t i = 0; i < fused.numel(); ++i)
                if (std::abs(fused.data_ptr<float>()[i] - reference.data_ptr<float>()[i]) > 2e-6f)
                    throw std::runtime_error("Fused pooling differs from the composed FP32 path");
            auto expected = qsa_indexer::encode(pooled);
            auto actual = rope->pool_normalized(encoded, weight, pos, pool, 1e-6);
            auto a = actual.contiguous().cpu(), e = expected.contiguous().cpu();
            if (std::memcmp(a.data_ptr(), e.data_ptr(), size_t(a.numel() * 2)))
                throw std::runtime_error("Fused INT16 pool differs from FP32 source -> affine reference");
            auto cache = ::tyloi::cuda::zeros({1, 52 / pool, width + 2}, f.dtype(tyloi::tensor::kInt16));
            auto cp = ::tyloi::cuda::arange(48, 52, f.dtype(tyloi::tensor::kInt64)), p = cp;
            if (!rope->pool_normalized_into(encoded, weight, p, cp, cache, pool, 52, 1e-6))
                throw std::runtime_error("INT16 live pooling not dispatched");
            auto first = 48 / pool, count = 52 / pool - first;
            a = cache.narrow(1, first, count).contiguous().cpu();
            e = expected.narrow(1, first, count).contiguous().cpu();
            if (std::memcmp(a.data_ptr(), e.data_ptr(), size_t(a.numel() * 2)))
                throw std::runtime_error("Live INT16 pool differs from compact reference");
            ++cases;
        }
    }
    std::cout << "INT16 default raw/pooled Indexer: " << cases
              << " score/pool cases PASS; affine/FP16 SSE=" << affine_sse / half_sse << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
