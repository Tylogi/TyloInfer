#include "execution_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/verification_readout.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/kernels/attention_mma_verify.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/copy_batch.h"
#include "engine/backends/cuda/native/collectives.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/attention/gdn/launch.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/sampling/sampler.h"
#include "engine/weights/encoding/tq/table.h"
#include "engine/weights/sharded.h"
#include "engine/weights/moe/residency/kv_expert_loan.h"
#include "engine/weights/tq/cache.h"
#include "engine/weights/tq/image.h"
#include "engine/models/minicpmo45/tts.h"
#include "engine/ops/ffn.h"
#include "engine/ops/ops.h"
#include "engine/state/kv/offload.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

using namespace tyloi;
using namespace tyloi::cuda;

static void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <class Body> static void capture_window(DecodeWindow& window, Body body) {
    auto capture = window.begin_capture();
    while (capture->next()) {
        bool repeat;
        try {
            body();
            repeat = capture->finish();
        } catch (...) {
            if (!capture->retry(std::current_exception()))
                throw;
            repeat = true;
        }
        if (repeat) {
            capture->pause();
            capture->resume();
        }
    }
    capture->complete();
}

static void check_captured_cat() {
    namespace tb = tyloi::cuda;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto pool = GraphPoolLease::acquire(context, stream);
    const auto opts = TensorOptions().device(kCUDA).dtype(kUInt8);
    for (const int count : {2, 4, 33, 67}) {
        std::vector<DenseTensor> inputs;
        for (int i = 0; i < count; ++i) {
            const int offset = i % 5;
            const int length = i == 2 ? 0 : (i % 4 == 1 ? 8193 : i + 1);
            inputs.push_back(tb::empty({1, length + offset}, opts).narrow(1, offset, length));
        }
        DenseTensor output;
        const auto body = [&] { output = tb::cat(inputs, -1); };
        {
            GraphWarmupScope warmup(context, stream);
            body();
        }
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        output = {};
        Graph graph;
        graph.capture_begin_shared();
        body();
        graph.capture_end();
        for (int delta : {1, 70}) {
            for (int i = 0; i < count; ++i)
                if (inputs[i].numel())
                    inputs[i].fill_(delta + i);
            graph.replay();
            auto actual = output.to(kCPU);
            std::int64_t at = 0;
            for (int i = 0; i < count; ++i)
                for (std::int64_t j = 0; j < inputs[i].numel(); ++j)
                    check(actual.data_ptr<std::uint8_t>()[at++] == delta + i, "captured cat row differs");
            check(at == actual.numel(), "captured cat length differs");
        }
    }
}

static void check_attention_logical_prefix() {

    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto pool = GraphPoolLease::acquire(context, stream);
    int cases = 0, skipped = 0;
    for (auto [width, capacity] :
         {std::pair{64, 1024}, std::pair{128, 1024}, std::pair{256, 32768}, std::pair{512, 1024}})
        for (int ratio : {6, 10})
            for (int tokens : {2, 3, 4})
                for (auto query_type : {::tyloi::kFloat16, ::tyloi::kFloat32}) {
                    constexpr int batch = 2, kv_heads = 2, initialized_rows = 160;
                    const int heads = kv_heads * ratio;
                    const auto cpu = ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32);
                    auto query_cpu = ::tyloi::cuda::empty({batch, heads, tokens, width}, cpu);
                    auto key_cpu = ::tyloi::cuda::empty({batch, kv_heads, initialized_rows, width}, cpu);
                    auto value_cpu = ::tyloi::cuda::empty({batch, kv_heads, initialized_rows, width}, cpu);
                    for (int64_t i = 0; i < query_cpu.numel(); ++i)
                        query_cpu.data_ptr<float>()[i] = .6f * std::sin(float(i % 1009) * .173f);
                    for (int64_t i = 0; i < key_cpu.numel(); ++i) {
                        key_cpu.data_ptr<float>()[i] = .7f * std::cos(float(i % 2003) * .079f);
                        value_cpu.data_ptr<float>()[i] = .8f * std::sin(float(i % 1019) * .053f);
                    }
                    query_cpu = query_cpu.to(query_type).to(::tyloi::kFloat32);
                    key_cpu = key_cpu.to(::tyloi::kFloat16).to(::tyloi::kFloat32);
                    value_cpu = value_cpu.to(::tyloi::kFloat16).to(::tyloi::kFloat32);
                    auto query = query_cpu.to(query_type).to(::tyloi::kCUDA);
                    auto cache_options = cpu.device(::tyloi::kCUDA).dtype(::tyloi::kFloat16);
                    auto keys = ::tyloi::cuda::full({batch, kv_heads, capacity, width}, NAN, cache_options);
                    auto values = ::tyloi::cuda::full({batch, kv_heads, capacity, width}, NAN, cache_options);
                    keys.narrow(2, 0, initialized_rows).copy_(key_cpu.to(::tyloi::kFloat16).to(::tyloi::kCUDA));
                    values.narrow(2, 0, initialized_rows).copy_(value_cpu.to(::tyloi::kFloat16).to(::tyloi::kCUDA));
                    auto lengths_cpu = ::tyloi::cuda::empty({batch}, cpu.dtype(::tyloi::kInt64));
                    lengths_cpu.data_ptr<int64_t>()[0] = 19;
                    lengths_cpu.data_ptr<int64_t>()[1] = 11;
                    auto lengths = lengths_cpu.to(::tyloi::kCUDA);
                    ::tyloi::DenseTensor output;
                    const double scale = 1. / std::sqrt(double(width));
                    const auto body = [&] {
                        output = {};
                        output = try_attention_mma_verify_cuda(query, keys, values, lengths, scale, capacity);
                    };
                    {
                        GraphWarmupScope warmup(context, stream);
                        body();
                    }
                    if (!output.defined()) {
                        ++skipped;
                        continue;
                    }
                    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                    output = {};
                    Graph graph;
                    graph.capture_begin_shared();
                    body();
                    graph.capture_end();
                    for (int length : {19, 129, 37}) {
                        lengths_cpu.data_ptr<int64_t>()[0] = length;
                        lengths_cpu.data_ptr<int64_t>()[1] = length - 7;
                        lengths.copy_(lengths_cpu.to(::tyloi::kCUDA));
                        graph.replay();
                        auto actual = output.to(::tyloi::kCPU, ::tyloi::kFloat32).contiguous();
                        const auto* q = query_cpu.data_ptr<float>();
                        const auto* k = key_cpu.data_ptr<float>();
                        const auto* v = value_cpu.data_ptr<float>();
                        for (int b = 0; b < batch; ++b)
                            for (int t = 0; t < tokens; ++t)
                                for (int h = 0; h < heads; ++h) {
                                    const int count = int(lengths_cpu.data_ptr<int64_t>()[b]) - tokens + t + 1;
                                    std::vector<double> scores(count);
                                    double maximum = -INFINITY;
                                    for (int s = 0; s < count; ++s) {
                                        double score = 0;
                                        for (int d = 0; d < width; ++d)
                                            score +=
                                                double(q[((b * heads + h) * tokens + t) * width + d]) *
                                                k[((int64_t(b) * kv_heads + h / ratio) * initialized_rows + s) * width +
                                                  d];
                                        scores[s] = score * scale;
                                        maximum = std::max(maximum, scores[s]);
                                    }
                                    double total = 0;
                                    for (auto& score : scores) {
                                        score = std::exp(score - maximum);
                                        total += score;
                                    }
                                    for (int d = 0; d < width; ++d) {
                                        double reference = 0;
                                        for (int s = 0; s < count; ++s)
                                            reference +=
                                                scores[s] *
                                                v[((int64_t(b) * kv_heads + h / ratio) * initialized_rows + s) * width +
                                                  d];
                                        const float value =
                                            actual.data_ptr<float>()[((b * tokens + t) * heads + h) * width + d];
                                        check(std::isfinite(value) && std::abs(value - reference / total) < .002,
                                              "logical-prefix attention differs from independent causal reference");
                                    }
                                }
                        ++cases;
                    }
                }
    std::cout << "Logical-prefix attention: " << cases << " changing Graph/reference cases passed; " << skipped
              << " variants unavailable with current MMA resources\n";
}

static void check_sampling_fallback() {
    namespace tb = tyloi::cuda;
    int checks = 0;
    auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto pool = GraphPoolLease::acquire(context, stream);
    for (auto [vocab, k] : {std::pair{129, 65}, std::pair{4096, 257}, std::pair{4096, 1024}, std::pair{248320, 65}})
        for (int rows : {1, 2})
            for (auto dtype : {tyloi::kFloat16, tyloi::kBFloat16, tyloi::kFloat32})
                for (float p : {0.f, .8f, 1.f}) {
                    auto cpu =
                        tb::empty({rows, vocab}, tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kFloat32));
                    auto logits = tb::zeros({rows, vocab}, cpu.options().device(tyloi::kCUDA).dtype(dtype));
                    auto random = tb::zeros({rows}, logits.options().dtype(tyloi::kFloat32));
                    DenseTensor actual;
                    const auto body = [&] {
                        actual = {};
                        actual = sample_top_k_top_p_cuda(logits, random, .7, k, p);
                    };
                    {
                        GraphWarmupScope warmup(context, stream);
                        body();
                    }
                    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                    actual = {};
                    Graph graph;
                    graph.capture_begin_shared();
                    body();
                    graph.capture_end();
                    for (float u : {0.f, .137f, .731f, .99999994f}) {
                        for (int i = 0; i < rows * vocab; ++i)
                            cpu.data_ptr<float>()[i] = u == 0.f ? 0.f : std::sin(float(i) * .037f) * 5.f;
                        logits.copy_(cpu.to(tyloi::kCUDA).to(dtype));
                        random.fill_(u);
                        graph.replay();
                        auto sampled = actual.cpu(), values = logits.to(tyloi::kCPU, tyloi::kFloat32);
                        for (int row = 0; row < rows; ++row) {
                            std::vector<int> order(vocab);
                            std::iota(order.begin(), order.end(), 0);
                            const auto* v = values.data_ptr<float>() + row * vocab;
                            std::vector<float> scaled(vocab);
                            for (int i = 0; i < vocab; ++i)
                                scaled[i] = v[i] / .7f;
                            std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
                                return scaled[a] > scaled[b] || (scaled[a] == scaled[b] && a < b);
                            });
                            std::vector<float> probabilities(k);
                            float sum = 0;
                            for (int i = 0; i < k; ++i) {
                                probabilities[i] = std::exp(scaled[order[i]] - scaled[order[0]]);
                                sum += probabilities[i];
                            }
                            int keep = k;
                            float keep_sum = sum;
                            if (p > 0 && p < 1) {
                                float cumulative = 0;
                                for (int i = 0; i < k; ++i)
                                    if ((cumulative += probabilities[i]) >= p * sum) {
                                        keep = i + 1;
                                        keep_sum = cumulative;
                                        break;
                                    }
                            }
                            float cdf = 0;
                            int expected = order[keep - 1];
                            for (int i = 0; i < keep; ++i)
                                if ((cdf += probabilities[i]) >= u * keep_sum) {
                                    expected = order[i];
                                    break;
                                }
                            check(sampled.data_ptr<int64_t>()[row] == expected,
                                  "fallback top-k/top-p differs from CPU distribution");
                            ++checks;
                        }
                    }
                }
    std::cout << "Fallback sampling CPU/graph checks=" << checks
              << " top-k65/257/1024, Half/BFloat16/Float, ties and top-p PASS\n";
}

static void check_sampling_storage() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    auto ids = tensor(std::vector<int64_t>{1, 2, 1}, TensorOptions().device(kCUDA).dtype(kInt64));
    auto storage = full({6}, 99, ids.options().dtype(kInt32));
    auto counts = SamplingOps::token_counts(ids, 6, storage);
    auto owned = SamplingOps::token_counts(ids, 6);
    check(counts.data_ptr() == storage.data_ptr(), "sampling replaced graph count storage");
    const auto expected = tensor(std::vector<int32_t>{0, 2, 1, 0, 0, 0});
    for (const auto& value : {counts, owned}) {
        auto host = value.cpu().contiguous();
        check(host.scalar_type() == kInt32 && host.nbytes() == expected.nbytes() &&
                  std::memcmp(host.data_ptr(), expected.data_ptr(), host.nbytes()) == 0,
              "sampling counts were not reset from the prompt");
    }
    MfqSamplingParams params;
    params.temperature = 0.8;
    params.top_k = 4;
    params.top_p = 0.9;
    params.seed = 73;
    params.repetition_penalty = 1.2;
    Sampler first(params, ids.device()), second(params, ids.device());
    check(first.random_host().dense().data_ptr() != second.random_host().dense().data_ptr(),
          "samplers share their host random buffer");
    auto logits =
        tensor(std::vector<float>{1, 2, 3, 4, 5, 6}, TensorOptions().device(kCUDA).dtype(kFloat32)).reshape({1, 6});
    for (int i = 0; i < 16; ++i)
        check(tyloi::ops::item(engine::sample_logits(first, logits.clone(), counts)) ==
                  tyloi::ops::item(engine::sample_logits(second, logits.clone(), owned)),
              "owned/reused sampling storage changed seeded output");
    (void)SamplingOps::token_counts(ids, 6, storage);
    check(owned.sum().item<int64_t>() == 3, "resetting one sampler changed another");
}

static void check_tts_sampling() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    MiniCPMO45TtsSamplingOps ops;
    auto float_options = TensorOptions().dtype(kFloat32).device(kCUDA);
    auto scores = tensor(std::vector<float>{-2, 4, 3, 1, 0, 20}, float_options).reshape({1, 6});
    auto token = tensor(std::vector<int64_t>{1}, TensorOptions().dtype(kInt64).device(kCUDA));
    std::vector<DenseTensor> history(16, token);
    auto penalized = ops.penalties(scores.clone(), history, 1.1).cpu();
    check(std::abs(penalized.data_ptr<float>()[1] - 4.0F / std::pow(1.1F, 16)) < 2e-6F,
          "TTS repeated-token penalty changed");
    auto top = ops.top_k(scores.clone(), 3).cpu();
    check(std::isinf(top.data_ptr<float>()[0]) && top.data_ptr<float>()[2] == 3, "TTS top-k filtering changed");
    tyloi::models::minicpmo45::TtsSampling options{5, 1, 3, 0, 0.8, 0.0001, 1.1, 0.0};
    std::mt19937 rng(42);
    for (bool reference : {false, true}) {
        ops.evaluator_rng = reference ? &rng : nullptr;
        auto sample = [&](int64_t step) {
            return tyloi::models::minicpmo45::sample_tts(ops, scores.clone(), options,
                                                         std::span<const DenseTensor>(history), step, reference)
                .item<int64_t>();
        };
        check(sample(0) == 2, "TTS did not mask EOS or penalize history before selection");
        check(sample(1) == 5, "TTS did not release EOS after minimum length");
    }
}

static void check_gemma_composition(Device device) {
    const auto fp32 = TensorOptions{}.device(device).dtype(kFloat32);
    auto values = cuda::arange(16, fp32).reshape({2, 8});
    auto dense = ((values - 8) * .09).to(kFloat16);
    auto experts = ((values + 2) * .13).to(kFloat16);
    auto residual = ((values - 3) * .05).to(kFloat16);
    auto norm = cuda::arange(8, fp32) * .02 + 1;
    auto expert_norm = norm + .1, output_norm = norm + .2;
    auto scale = cuda::full({1}, .8, fp32).to(kFloat16);
    constexpr double eps = 1e-6;
    const auto separately_normalized =
        rms_norm_f16_cuda(dense, norm, eps, 0) + rms_norm_f16_cuda(experts, expert_norm, eps, 0);
    const auto expected = acc_cuda(residual, rms_norm_f16_cuda(separately_normalized, output_norm, eps, 0)) * scale;
    const auto actual = tyloi::ops::merge_norms(dense, experts, residual, norm, expert_norm, output_norm, scale, eps);
    check((actual.dense().to(kFloat32) - expected.to(kFloat32)).abs().max().item<float>() < 3e-3f,
          "shared Gemma FFN composition differs from the fused kernel");
}

static void check_ffn_branches(TestExecution& execution) {
    using tyloi::ops::Ffn;
    using tyloi::ops::MlpActivation;
    const auto fp32 = TensorOptions{}.device(execution.device).dtype(kFloat32);
    const auto linear = [&](int out, int in, float scale) {
        return Tensor(((cuda::arange(out * in, fp32).reshape({out, in}) - out * in / 2) * scale).to(kFloat16));
    };
    const std::array low{linear(16, 8, .01f), linear(16, 8, .005f)};
    const std::array high{linear(16, 8, .015f), linear(16, 8, .0075f)};
    const auto low_down = linear(8, 16, .01f / 3), high_down = linear(8, 16, .005f);
    auto input = ((cuda::arange(24, fp32).reshape({3, 8}) - 12) * .05).to(kFloat16);
    auto decode = input.narrow(0, 0, 1);
    const auto expected = acc_cuda(Ffn::dense(decode, low, low_down, MlpActivation::silu_gated, 0).dense(),
                                   Ffn::dense(decode, high, high_down, MlpActivation::silu_gated, 0).dense());
    for (bool serial : {true, false}) {
        auto mode = tyloi::cuda::Executor::current_ffn();
        mode.serial = serial;
        auto scope = execution.executor.enter(mode);
        const auto actual = Ffn::additive(decode, low, low_down, MlpActivation::silu_gated, 0, high, high_down,
                                          MlpActivation::silu_gated, 0)
                                .dense();
        check((actual.to(kFloat32) - expected.to(kFloat32)).abs().max().item<float>() < 1e-3f,
              "important-neuron branch composition changed");
        const auto& options = execution.executor.options();
        if (!serial && options.projection.parallel && options.dense.important_parallel)
            check(!execution.executor.branches().empty(), "parallel FFN did not prepare shared branch streams");
    }
    const auto shard = [&](Tensor weight, TensorParallelAxis axis) -> Tensor {
        const auto out = weight.size(0), in = weight.size(1);
        return std::make_shared<ShardedTensor>(
            out, in, weight.scalar_type(), axis,
            std::vector{ShardedTensor::Shard{execution.device.index, 0, in, 0, out, std::move(weight)}});
    };
    const std::array parallel{shard(low[0], TensorParallelAxis::Output), shard(low[1], TensorParallelAxis::Output)};
    const auto parallel_down = shard(low_down, TensorParallelAxis::Input);
    for (int kind = 0; kind < 3; ++kind) {
        const auto activation = kind == 1 ? MlpActivation::gelu_gated : MlpActivation::silu_gated;
        const auto limit = kind == 2 ? .1 : 0.;
        const auto expected = Ffn::dense(input, low, low_down, activation, limit).dense().to(kFloat32);
        const auto actual = Ffn::dense(input, parallel, parallel_down, activation, limit).dense().to(kFloat32);
        check((actual - expected).abs().max().item<float>() < 1e-3f,
              "tensor-parallel gated MLP differs from local composition");
    }
}

static std::vector<std::uint8_t> tq_test_image(int outputs, int width, bool columns) {
    std::size_t packed = 0;
    for (int row = 0; row < outputs; ++row)
        packed += width * (row % 8 + 1) / 8;
    const auto groups = (width + 511) / 512;
    const auto scale_bytes = columns ? width * 2 : (outputs * groups + 1) / 2;
    std::vector<std::uint8_t> blob(64 + outputs * 8 + scale_bytes + packed, 0);
    std::memcpy(blob.data(), "RTRELL05", 8);
    for (const auto [offset, value] : std::vector<std::pair<unsigned, unsigned>>{{8, 5},
                                                                                 {12, unsigned(outputs)},
                                                                                 {16, unsigned(width)},
                                                                                 {20, unsigned(columns)},
                                                                                 {24, 512},
                                                                                 {28, unsigned(packed)}})
        tyloi::TqLayout::integer(blob.data() + offset, value, 4);
    std::size_t cursor = 0;
    for (int row = 0; row < outputs; ++row) {
        tyloi::TqLayout::integer(blob.data() + 64 + row * 8,
                                 cursor / 4 | (std::uint64_t(row % 8) << 32) | (std::uint64_t(0x2400) << 40), 8);
        cursor += width * (row % 8 + 1) / 8;
    }
    auto* scales = blob.data() + 64 + outputs * 8;
    if (columns)
        for (int col = 0; col < width; ++col)
            tyloi::TqLayout::integer(scales + col * 2, 0x3800 + col % 256, 2);
    else
        for (int i = 0; i < scale_bytes; ++i)
            scales[i] = std::uint8_t(i * 37 + 19);
    for (std::size_t i = 0; i < packed; ++i)
        scales[scale_bytes + i] = std::uint8_t(i * 17 + i / 11 + 71);
    return blob;
}

static std::shared_ptr<TqRows> tq_test_rows(std::vector<std::uint8_t> blob) {
    const auto source = std::make_shared<const std::vector<std::uint8_t>>(std::move(blob));
    return std::make_shared<TqRows>(source->size(),
                                    [source](std::uint64_t offset, std::byte* output, std::size_t bytes) {
                                        if (offset > source->size() || bytes > source->size() - offset)
                                            throw std::out_of_range("TQ test read exceeds its packed source");
                                        std::memcpy(output, source->data() + offset, bytes);
                                    });
}

static std::shared_ptr<TqBank> tq_test_bank(const std::shared_ptr<TqCache>& cache,
                                            const std::shared_ptr<TqTable>& table, int experts, int outputs,
                                            const char* name) {
    auto result = std::make_shared<TqBank>();
    result->cache = cache;
    result->experts = experts;
    result->out = outputs;
    result->input = table->width();
    result->source_id = cache->add(table, outputs, false, name);
    return result;
}

static float projection_error(const DenseTensor& actual, const DenseTensor& expected) {
    const auto reference = expected.to(kFloat32);
    const auto difference = actual.to(kFloat32) - reference;
    const auto sum = (reference * reference).sum().item<float>();
    return std::sqrt((difference * difference).sum().item<float>() / std::max(sum, 1e-20f));
}

static DenseTensor decode_tq(const Tensor& weight) {
    auto decoded =
        cuda::empty({weight.size(0), weight.size(1)}, TensorOptions{}.device(weight.device()).dtype(kFloat16));
    const auto* encoded = weight.representation<encoding::TqTensor>();
    check(encoded && mfq_tq_decode_rows(tq::view(*encoded), 0, int(weight.size(0)), decoded.data_ptr(),
                                        current_stream(weight.device().index).stream()) == 0,
          "TQ shard reference could not decode its compressed weight");
    return decoded;
}

static void check_tq_expert_parallel(TestExecution& execution, int devices) {
    constexpr int experts = 3, width = 256, routes = 2;
    auto& executor = execution.executor;
    const auto gpu = TensorOptions{}.device(execution.device).dtype(kFloat32);
    const auto project = executor.projector(tyloi::cuda::Executor::current_ffn());
    for (bool columns : {false, true}) {
        auto wire = tq_test_image(experts * width, width, columns);
        const auto stored_bytes = wire.size();
        auto table =
            std::make_shared<TqTable>(std::vector{tq_test_rows(std::move(wire))}, width, experts * width, stored_bytes);
        table->prepare_routed_metadata();
        auto cache = std::make_shared<TqCache>(8 << 20, 8 << 20, 0, false, executor.tq());
        TqMoeBanks banks;
        banks.gate = tq_test_bank(cache, table, experts, width, "gate");
        banks.up = tq_test_bank(cache, table, experts, width, "up");
        banks.down = tq_test_bank(cache, table, experts, width, "down");
        auto partitioned = banks;
        const auto second = devices >= 2 ? 1 : execution.device.index;
        partitioned.slices = {{execution.device.index, 0, 1}, {second, 1, experts}};
        executor.collectives().configure({execution.device.index, second}, second == execution.device.index);
        for (int tokens : {1, 2, 6, 16, 64, 257})
            for (bool one_owner : {false, true})
                for (auto dtype : {kFloat16, kBFloat16, kFloat32})
                    for (float limit : {0.f, .05f}) {
                        std::vector<std::int64_t> selected(tokens * routes);
                        for (int i = 0; i < tokens * routes; ++i)
                            selected[i] = one_owner ? 0 : i % experts;
                        auto ids = cuda::tensor(selected, gpu.dtype(kInt64)).reshape({tokens, routes});
                        auto scores = cuda::full({tokens, routes}, .5, gpu);
                        auto input =
                            ((cuda::arange(tokens * width, gpu).reshape({tokens, width}).remainder(31) - 15) * .01)
                                .to(dtype);
                        auto expected = banks.forward(*executor.tq(), input, ids, scores, limit);
                        auto actual = project.run(partitioned, input, ids, scores, limit);
                        check(projection_error(actual, expected) < (dtype == kBFloat16 ? .01f : .0025f),
                              "TQ expert parallelism changed routed FFN values");
                        auto empty = banks.forward(*executor.tq(), input, ids, scores, limit, nullptr, 0, 0);
                        check(empty.abs().max().item<float>() == 0, "TQ empty expert partition did not return zero");
                    }
    }
    std::cout << "TQ expert-partitioned decode and prefill checks passed\n";
}

static void check_tq_parallel(TestExecution& execution, int devices) {
    constexpr int outputs = 17, width = 768;
    const auto gpu = TensorOptions{}.device(execution.device).dtype(kFloat32);
    auto& executor = execution.executor;
    const auto project = executor.projector(tyloi::cuda::Executor::current_ffn());
    for (bool columns : {false, true}) {
        const auto blob = tq_test_image(outputs, width, columns);
        auto rows = tq_test_rows(blob);
        const auto encode = [&](const std::vector<std::uint8_t>& image, int columns) {
            return Tensor(std::make_shared<encoding::TqTensor>(to_device_tq(image, columns, execution.device.index)));
        };
        const auto local = encode(blob, width);
        const auto reference = decode_tq(local);
        for (const auto axis : {TensorParallelAxis::Output, TensorParallelAxis::Input}) {
            const bool input_axis = axis == TensorParallelAxis::Input;
            const int split = input_axis ? 256 : 5, extent = input_axis ? width : outputs;
            std::vector<ShardedTensor::Shard> shards;
            for (const auto [begin, end] : {std::pair{0, split}, std::pair{split, extent}}) {
                const auto image = input_axis ? rows->slice_columns(begin, end) : rows->slice_rows(begin, end);
                auto piece = encode(image, input_axis ? end - begin : width);
                const auto expected = reference.narrow(input_axis ? 1 : 0, begin, end - begin);
                check((decode_tq(piece) - expected).abs().max().item<float>() == 0,
                      "TQ compressed shard changed decoded weights");
                shards.push_back({execution.device.index, input_axis ? begin : 0, input_axis ? end : width,
                                  input_axis ? 0 : begin, input_axis ? outputs : end, std::move(piece)});
            }
            const Tensor parallel(std::make_shared<ShardedTensor>(outputs, width, kFloat16, axis, std::move(shards)));
            check(parallel.size(0) == outputs && parallel.size(1) == width, "TQ TP logical dimensions lost");
            for (int tokens : {1, 2, 6, 8, 32})
                for (auto dtype : {kFloat16, kBFloat16, kFloat32}) {
                    auto input = ((cuda::arange(tokens * width, gpu).reshape({tokens, width}).remainder(31) - 15) * .01)
                                     .to(dtype);
                    const auto actual = ::tyloi::ops::linear(Tensor(input), parallel).dense();
                    check(actual.equal(project.run(parallel, input)), "ordinary TQ linear bypassed its TP shards");
                    check(projection_error(actual, project.run(local, input)) < .01f,
                          "TQ TP projection differs from local execution");
                    for (auto mode : {InputGateMode::Sigmoid, InputGateMode::Silu})
                        check(projection_error(project.gated(parallel, input, input, mode),
                                               project.gated(local, input, input, mode)) < .01f,
                              "TQ TP gated projection differs from local execution");
                }
        }
        auto table = std::make_shared<TqTable>(std::vector{std::move(rows)}, width, outputs, blob.size());
        table->prepare_routed_metadata();
        auto storage = std::make_shared<weights::RoutedExpertCache>(1 << 20, 1 << 20, 0);
        auto cache = std::make_shared<TqCache>(storage, executor.tq());
        const Tensor bank(tq_test_bank(cache, table, 1, outputs, "weight"));
        // The routed kernel uses decoded F16 weights. The standalone short
        // projection may fold column scales into Q8 activation blocks.
        const auto decoded = reference.cpu().to(kFloat32).contiguous();
        const auto routed_reference = [&](const DenseTensor& activation) {
            const auto source = activation.cpu().to(kFloat32).contiguous();
            const auto* values = source.data_ptr<float>();
            const auto* matrix = decoded.data_ptr<float>();
            std::vector<float> output(outputs);
            for (int row = 0; row < outputs; ++row) {
                double sum = 0;
                for (int column = 0; column < width; ++column)
                    sum += double(values[column]) * matrix[row * width + column];
                output[row] = float(sum);
            }
            return cuda::tensor(output).reshape({1, outputs}).to(kFloat16).to(execution.device);
        };
        const auto input = cuda::ones({1, width}, gpu.dtype(kFloat16));
        const auto ids = cuda::zeros({1, 1}, gpu.dtype(kInt64));
        const auto expected = routed_reference(input);
        for (int pass = 0; pass < 2; ++pass) {
            const auto actual = project.run(bank, input, ids).reshape({1, outputs});
            const auto error = projection_error(actual, expected);
            if (!(error < .0015f)) {
                const auto a = actual.to(kFloat32).cpu(), e = expected.to(kFloat32).cpu();
                throw std::runtime_error(
                    "TQ default residency changed expert projection values: columns=" + std::to_string(columns) +
                    " pass=" + std::to_string(pass) + " relative=" + std::to_string(error) + " actual0=" +
                    std::to_string(a.data_ptr<float>()[0]) + " expected0=" + std::to_string(e.data_ptr<float>()[0]));
            }
        }
        const auto metrics = storage->metrics();
        const auto hits = std::ranges::find(metrics, "expert_cache_hits", &std::pair<std::string, double>::first);
        check(hits != metrics.end() && hits->second == 1, "TQ demand loading lost a resident hit");
        storage->resize(0);
        check(storage->budget() == 0 && storage->resident_bytes() == 0,
              "TQ explicit zero budget did not disable expert residency");
        if (devices >= 2) {
            auto shared_storage = std::make_shared<weights::RoutedExpertCache>(1 << 20, 1, 0);
            auto shared_cache = std::make_shared<TqCache>(shared_storage, executor.tq());
            const Tensor shared_bank(tq_test_bank(shared_cache, table, 1, outputs, "device_local_weight"));
            const auto device_input =
                ((cuda::arange(width, gpu).remainder(31) - 15) * .01).to(kFloat16).reshape({1, width});
            const auto expected = routed_reference(device_input);
            for (int index : {execution.device.index, 1, execution.device.index, 1}) {
                const Device target(kCUDA, index);
                const DeviceGuard guard(index);
                auto actual = project.run(shared_bank, device_input.to(target), ids.to(target));
                check(actual.device() == target, "TQ cache returned an image on the wrong device");
                check(projection_error(actual.reshape({1, outputs}).to(execution.device), expected) < .0015f,
                      "TQ device-local expert cache changed projection values");
            }
            const auto metrics = shared_storage->metrics();
            const auto hits = std::ranges::find(metrics, "expert_cache_hits", &std::pair<std::string, double>::first);
            check(hits != metrics.end() && hits->second == 2,
                  "TQ cache shared images across devices or lost resident hits");
        }
    }
    if (devices < 2)
        std::cout << "TQ cross-device expert cache check requires two GPUs\n";
    check_tq_expert_parallel(execution, devices);
    std::cout << "TQ compressed input/output sharding and projection checks passed\n";
}

static void check_kv_memory(TestExecution& execution) {
    namespace tb = tyloi::cuda;
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kFloat16);
    engine::KvOptions config;
    config.dynamic = true;
    KvMemoryManager manager(config);
    // The arena receives encoded row width, including both affine records.
    auto allocation = manager.add(32768, 2, 128, 128, 16 + 2, 4, options);
    manager.finalize(execution.weights);
    check(allocation->index.scalar_type() == ::tyloi::kInt16 && allocation->pooled.scalar_type() == ::tyloi::kInt16 &&
              allocation->index.size(-1) == 18 && allocation->pooled.size(-1) == 18,
          "QSA Indexer allocation lost INT16 affine scale/zero records");
    const auto bytes = allocation->gpu_bytes();
    auto* address = allocation->keys.dense().data_ptr();
    auto prefix = tb::full({1, 2, 16, 128}, 3.0, options);
    allocation->keys.dense().narrow(2, 0, 16).copy_(prefix);
    manager.ensure(24576);
    check(allocation->keys.dense().data_ptr() == address, "dynamic KV moved its virtual address");
    check(allocation->gpu_bytes() > bytes, "dynamic KV failed to map growth pages");
    auto host = allocation->keys.dense().narrow(2, 0, 16).to(tyloi::kCPU, tyloi::kFloat32).contiguous();
    for (int i = 0; i < host.numel(); ++i)
        check(host.data_ptr<float>()[i] == 3.0f, "dynamic KV growth corrupted existing values");
    // Allocation admission must fail before creating any SSD fallback.
    engine::KvOptions constrained;
    constrained.gpu_limit = 8192;
    constrained.ram_limit_set = true;
    constrained.ram_limit = 0;
    KvMemoryManager rejected(constrained);
    auto pending = rejected.add(128, 1, 32, 32, 32, 2, options);
    bool failed = false;
    try {
        rejected.finalize(execution.weights);
    } catch (const std::runtime_error& e) {
        failed = std::string(e.what()).find("kv_memory_insufficient:") == 0;
    }
    check(failed && !pending->ready, "automatic KV silently exceeded RAM/VRAM capacity");

    // A small resident window deliberately overflows the selected-row union.
    // Both GPU hits and direct RAM reads must agree with a GPU-only oracle.
    for (int width : {32, 256})
        for (double bits : {0., 2.5, 4.}) {
            engine::KvOptions automatic;
            automatic.auto_stream_threshold = 128;
            automatic.resident_cells = 4;
            automatic.ram_limit_set = true;
            automatic.ram_limit = 1 << 20;
            KvMemoryManager tiered(automatic);
            const auto floating = options.dtype(tyloi::kFloat32);
            const int key_bits = int(std::floor(bits)), value_bits = int(std::ceil(bits));
            const int key_width = bits ? cuda_kv_packed_width(width, key_bits) : width;
            const int value_width = bits ? cuda_kv_packed_width(width, value_bits) : width;
            auto memory =
                tiered.add(128, 1, key_width, value_width, 8, 4, options.dtype(bits ? tyloi::kInt32 : tyloi::kFloat16));
            tiered.finalize(execution.weights);
            check(memory->host && memory->hot.defined() && !memory->offload,
                  "automatic RAM KV did not keep a graph-compatible resident window");
            check(memory->ram_bytes() == memory->layout.raw_bytes() &&
                      memory->gpu_bytes() < memory->layout.raw_bytes() + memory->layout.index_bytes() + 4096,
                  "automatic RAM KV incorrectly charged the full raw cache to VRAM");
            auto raw = tb::arange(128 * width, floating).remainder(23).reshape({1, 1, 128, width}) / 23.;
            auto encoded_keys = bits ? cuda_kv_encode(raw, key_bits, false) : raw.to(tyloi::kFloat16);
            auto encoded_values = bits ? cuda_kv_encode(raw * .5, value_bits, true) : (raw * .5).to(tyloi::kFloat16);
            memory->keys.dense().copy_(encoded_keys);
            memory->values.dense().copy_(encoded_values);
            auto query = tb::full({1, 2, 2, width}, .125, floating);
            auto selected =
                tb::tensor(std::vector<int32_t>{1, 2, 3, 4, 127, 2, 1, 5, 6, 126}, options.dtype(tyloi::kInt32))
                    .reshape({1, 2, 5});
            const auto check_published = [&](const std::vector<int>& rows) {
                const auto tags = memory->hot.mapping.cpu().contiguous();
                const auto slots = memory->hot.slot_ids.cpu().contiguous();
                for (int row : rows)
                    check(tags.data_ptr<int32_t>()[row] >= 0, "published KV row was not resident");
                for (const auto& pair : {std::pair{memory->keys.dense(), memory->hot.keys},
                                         std::pair{memory->values.dense(), memory->hot.values}}) {
                    const auto raw = pair.first.cpu().contiguous(), hot = pair.second.cpu().contiguous();
                    const auto bytes = raw.size(3) * raw.element_size();
                    for (int row = 0; row < 128; ++row) {
                        const int slot = tags.data_ptr<int32_t>()[row];
                        if (slot < 0)
                            continue;
                        check(slot < 4 && slots.data_ptr<int32_t>()[slot] == row,
                              "published KV has inconsistent row/slot ownership");
                        check(std::memcmp(static_cast<const char*>(raw.data_ptr()) + row * bytes,
                                          static_cast<const char*>(hot.data_ptr()) + slot * bytes, bytes) == 0,
                              "published KV retained stale encoded data");
                    }
                }
            };
            memory->hot.publish(memory->keys.dense(), memory->values.dense(),
                                tb::arange(4, options.dtype(tyloi::kInt64)));
            check_published({0, 1, 2, 3});
            auto prefix = tb::tensor(std::vector<int32_t>{0, 1, 2, 3}, options.dtype(tyloi::kInt32)).reshape({1, 1, 4});
            memory->hot.prepare(memory->keys.dense(), memory->values.dense(), prefix,
                                tb::tensor(std::vector<int64_t>{3}, options.dtype(tyloi::kInt64)), 128, true);
            check(memory->hot.control.cpu().contiguous().data_ptr<int64_t>()[2] == 0,
                  "resident short prefix still queued RAM reads");
            // One append larger than the cache must retain the final window.
            memory->hot.publish(memory->keys.dense(), memory->values.dense(),
                                tb::arange(10, options.dtype(tyloi::kInt64)));
            check_published({6, 7, 8, 9});
            const auto wrapped = memory->hot.mapping.cpu().contiguous();
            for (int row = 0; row < 6; ++row)
                check(wrapped.data_ptr<int32_t>()[row] < 0, "wrapped KV append retained an overwritten row tag");
            const auto compare = [&] {
                auto key = memory->keys.dense().clone(), value = memory->values.dense().clone();
                memory->hot.prepare(memory->keys.dense(), memory->values.dense(), selected);
                auto expected =
                    bits ? cuda_kv_attention(query, key, value, state::KvQuantization{double(bits)}, selected)
                         : mfq_qwen4_exp::sparse_gqa_attention(query, key, value, selected);
                auto actual =
                    bits ? cuda_kv_attention(query, memory->keys.dense(), memory->values.dense(),
                                             state::KvQuantization{double(bits)}, selected, {}, 0, {}, 0, {}, {}, 0,
                                             memory->hot.view())
                         : mfq_qwen4_exp::sparse_gqa_attention(query, memory->keys.dense(), memory->values.dense(),
                                                               selected, memory->hot.view());
                auto a = actual.cpu().contiguous(), e = expected.cpu().contiguous();
                for (int64_t i = 0; i < a.numel(); ++i)
                    check(std::abs(a.data_ptr<float>()[i] - e.data_ptr<float>()[i]) < 1e-5,
                          "resident/RAM selected attention changed the GPU-only result");
            };
            compare();
            compare();
            memory->hot.prepare(memory->keys.dense(), memory->values.dense(),
                                tb::tensor(std::vector<int32_t>{1}, options.dtype(tyloi::kInt32)).reshape({1, 1, 1}));
            check(memory->hot.mapping.cpu().contiguous().data_ptr<int32_t>()[1] >= 0,
                  "KV overwrite test did not begin with a resident old row");
            auto replacement = tb::full({1, 1, 1, width}, .875, floating);
            memory->keys.dense().narrow(2, 1, 1).copy_(bits ? cuda_kv_encode(replacement, key_bits, false)
                                                            : replacement.to(tyloi::kFloat16));
            memory->values.dense().narrow(2, 1, 1).copy_(bits ? cuda_kv_encode(replacement, value_bits, true)
                                                              : replacement.to(tyloi::kFloat16));
            memory->hot.publish(memory->keys.dense(), memory->values.dense(),
                                tb::tensor(std::vector<int64_t>{1}, options.dtype(tyloi::kInt64)));
            check_published({1});
            // Rewind below the hot-window boundary after a long-prefix lookup.
            memory->hot.publish(memory->keys.dense(), memory->values.dense(),
                                tb::arange(2, options.dtype(tyloi::kInt64)));
            check_published({0, 1});
            compare();
            memory->hot.reset();
            compare();
            auto counters = memory->hot.control.cpu().contiguous();
            check(counters.data_ptr<int64_t>()[4] > 0 && counters.data_ptr<int64_t>()[5] > 0,
                  "resident KV test failed to exercise cold fills and bounded overflow");
        }
    engine::KvOptions no_ram;
    no_ram.auto_stream_threshold = 128;
    no_ram.resident_cells = 4;
    no_ram.ram_limit_set = true;
    no_ram.ram_limit = 0;
    KvMemoryManager gpu_only(no_ram);
    auto resident = gpu_only.add(128, 1, 32, 32, 8, 4, options);
    gpu_only.finalize(execution.weights);
    check(!resident->host && !resident->hot.defined(), "automatic KV ignored an unavailable RAM budget");
}

static void check_exclusive_kv(TestExecution& execution) {
    namespace tb = tyloi::cuda;
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA);
    for (int width : {32, 256})
        for (double bits : {0., 2.5, 4.}) {
            const int maximum = 128, heads = 2, cells = 5;
            const int kw = bits ? cuda_kv_packed_width(width, int(std::floor(bits))) : width;
            const int vw = bits ? cuda_kv_packed_width(width, int(std::ceil(bits))) : width;
            engine::KvOptions policy;
            policy.budget_policy = true;
            policy.ram_limit_set = true;
            policy.ram_limit = 1 << 20;
            policy.gpu_budget = (maximum + maximum / 4) * (8 + 2) * 2 + cells * heads * (kw + vw) * (bits ? 4 : 2);
            KvMemoryManager manager(policy);
            auto memory =
                manager.add(maximum, heads, kw, vw, 8 + 2, 4, options.dtype(bits ? tyloi::kInt32 : tyloi::kFloat16));
            manager.finalize(execution.weights);
            check(memory->hot.exclusive(), "budgeted KV did not use exclusive GPU/RAM tiers");
            check(memory->ram_bytes() == std::size_t(maximum - cells) * heads * (kw + vw) * (bits ? 4 : 2),
                  "RAM KV duplicated GPU capacity");
            auto raw = tb::arange(heads * maximum * width, options.dtype(tyloi::kFloat32))
                           .remainder(29)
                           .reshape({1, heads, maximum, width}) /
                       29.;
            auto k = bits ? cuda_kv_encode(raw, int(std::floor(bits)), false) : raw.to(tyloi::kFloat16);
            auto v = bits ? cuda_kv_encode(raw * .5, int(std::ceil(bits)), true) : (raw * .5).to(tyloi::kFloat16);
            auto positions = tb::arange(maximum, options.dtype(tyloi::kInt64));
            memory->hot.append(k.narrow(2, 0, 31), v.narrow(2, 0, 31), positions.narrow(0, 0, 31));
            memory->hot.append(k.narrow(2, 31, 97), v.narrow(2, 31, 97), positions.narrow(0, 31, 97));
            auto selected =
                tb::tensor(std::vector<int32_t>{1, 2, 3, 4, 127, 2, 1, 5, 6, 126}, options.dtype(tyloi::kInt32))
                    .reshape({1, 2, 5});
            auto query = tb::full({1, 4, 2, width}, .125, options.dtype(tyloi::kFloat32));
            const auto compare = [&] {
                memory->hot.prepare(memory->keys.dense(), memory->values.dense(), selected);
                auto expected = bits ? cuda_kv_attention(query, k, v, state::KvQuantization{bits}, selected)
                                     : mfq_qwen4_exp::sparse_gqa_attention(query, k, v, selected);
                auto actual =
                    bits ? cuda_kv_attention(query, memory->keys.dense(), memory->values.dense(),
                                             state::KvQuantization{bits}, selected, {}, 0, {}, 0, {}, {}, 0,
                                             memory->hot.view())
                         : mfq_qwen4_exp::sparse_gqa_attention(query, memory->keys.dense(), memory->values.dense(),
                                                               selected, memory->hot.view());
                auto a = actual.cpu().contiguous(), e = expected.cpu().contiguous();
                for (int64_t i = 0; i < a.numel(); ++i)
                    check(std::abs(a.data_ptr<float>()[i] - e.data_ptr<float>()[i]) < 1e-5,
                          "exclusive KV attention differs from GPU-only oracle");
                auto saved = memory->hot.gather(maximum);
                for (const auto& pair : {std::pair{saved.first, k}, std::pair{saved.second, v}}) {
                    auto found = pair.first.cpu().contiguous(), oracle = pair.second.cpu().contiguous();
                    check(std::memcmp(found.data_ptr(), oracle.data_ptr(), found.nbytes()) == 0,
                          "exclusive KV migration corrupted encoded rows");
                }
            };
            compare();
            compare();
            // Rewrites at full capacity must reuse free GPU slots as well as RAM
            // slots; a fixed ring destination would require an extra cold row.
            for (int row : {1, 127, 4, 126, 2, 3}) {
                auto kr = k.narrow(2, row, 1).contiguous(), vr = v.narrow(2, row, 1).contiguous();
                memory->hot.append(kr, vr, positions.narrow(0, row, 1));
                compare();
            }
            memory->hot.reset();
            memory->hot.append(k, v, positions);
            compare();
        }
}

static void check_decode_kv_append() {
    namespace tb = tyloi::cuda;
    auto stream = mfq_get_stream_from_pool();
    MfqCudaStreamGuard guard(stream);
    auto context = default_context();
    const auto pool = GraphPoolLease::acquire(context, stream.stream());
    constexpr int maximum = 96, cells = 32, heads = 2, width = 32, iw = 8;
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA);
    for (auto type : {tyloi::kFloat16, tyloi::kFloat32, tyloi::kInt32})
        for (auto index_type : {tyloi::kFloat16, tyloi::kFloat32})
            for (bool cast : {false, true}) {
                if (cast && type != tyloi::kFloat16)
                    continue;
                auto hot = HotKvCache::allocate(heads, maximum, cells, width, width, options.dtype(type));
                hot.set_cold_storage(tb::empty({1, heads, maximum - cells, width}, options.dtype(type)),
                                     tb::empty({1, heads, maximum - cells, width}, options.dtype(type)));
                // Both KV and indexer inputs retain a larger row stride.
                auto k = tb::arange(heads * maximum * (width + 8), options.dtype(tyloi::kFloat32))
                             .remainder(71)
                             .reshape({1, maximum, heads, width + 8})
                             .narrow(3, 0, width)
                             .permute({0, 2, 1, 3})
                             .to(type);
                if (cast)
                    k = k.to(tyloi::kFloat32) + .00031;
                auto v = (k.to(tyloi::kFloat32) * 2).to(type);
                if (cast)
                    v = v.to(tyloi::kFloat32) - .00039;
                auto raw = tb::arange(maximum * iw * 3, options.dtype(tyloi::kFloat32))
                               .remainder(53)
                               .reshape({1, maximum, iw * 3})
                               .to(index_type)
                               .narrow(2, iw, iw);
                auto stored = tb::zeros(
                    {1, maximum, iw}, options.dtype(index_type == tyloi::kFloat16 ? tyloi::kFloat32 : tyloi::kFloat16));
                auto positions = tb::arange(maximum, options.dtype(tyloi::kInt64));
                int begin = 0;
                for (int count : {1, 2, 3, 4, 5, 6, 11, 32, 32}) {
                    const bool fused =
                        hot.append_decode(k.narrow(2, begin, count), v.narrow(2, begin, count),
                                          positions.narrow(0, begin, count), raw.narrow(1, begin, count), stored);
                    check(fused || count > 8, "short KV append did not dispatch");
                    if (!fused) {
                        hot.append(k.narrow(2, begin, count).to(type), v.narrow(2, begin, count).to(type),
                                   positions.narrow(0, begin, count));
                        stored.index_copy_(1, positions.narrow(0, begin, count),
                                           raw.narrow(1, begin, count).to(stored.scalar_type()));
                    }
                    begin += count;
                }
                const auto compare = [&] {
                    auto saved = hot.gather(maximum);
                    for (const auto& pair : {std::pair{saved.first, k.to(type)}, std::pair{saved.second, v.to(type)},
                                             std::pair{stored, raw.to(stored.scalar_type())}}) {
                        auto a = pair.first.contiguous().cpu(), b = pair.second.contiguous().cpu();
                        check(a.nbytes() == b.nbytes() && !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()),
                              "fused KV/index append changed stored rows");
                    }
                };
                compare();
                // Replay the same graph at new positions, rewriting both RAM and VRAM
                // rows at full capacity; every cold allocation must reuse freed space.
                auto pos = positions.narrow(0, 0, 6).clone();
                auto key = k.narrow(2, 0, 6).contiguous(), value = v.narrow(2, 0, 6).contiguous();
                auto index = raw.narrow(1, 0, 6).contiguous();
                auto source_k = k.to(type).contiguous(), source_v = v.to(type).contiguous();
                DecodeWindow window(mfq_current_cuda_stream(), false);
                capture_window(window, [&] {
                    check(hot.append_decode(key, value, pos, index, stored, true), "captured KV append rejected");
                    hot.prepare(source_k, source_v, pos.reshape({1, 1, 6}), pos, 6, true, true);
                });
                for (int start : {0, 90, 31, 12, 60, 1}) {
                    pos.copy_(positions.narrow(0, start, 6));
                    key.copy_(k.narrow(2, start, 6));
                    value.copy_(v.narrow(2, start, 6));
                    index.copy_(raw.narrow(1, start, 6));
                    window.run();
                    compare();
                }
            }
}

static void check_kv_expert_loan() {
    namespace tb = tyloi::cuda;
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8);
    auto arena = tb::zeros({512 << 10}, options), destination = tb::empty({128 << 10}, options);
    auto source = tb::full({128 << 10}, 73, options.device(tyloi::kCPU));
    Stream copy(0);
    KvExpertLoan loan;
    loan.add(arena, 128, 4096, true);
    bool hit = false;
    check(loan.copy({0, 1, 2}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit) && !hit &&
              loan.bytes() == source.nbytes(),
          "unused KV storage did not accept an expert field");
    check(loan.copy({0, 1, 2}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit) && hit,
          "extra expert cache missed a resident field");
    int uploads = 0;
    const auto stage = [&]() -> const void* {
        ++uploads;
        return source.data_ptr();
    };
    const auto* cached = loan.pin({0, 2, 2}, nullptr, source.nbytes(), copy.get(), hit, nullptr, stage);
    check(cached && !hit && uploads == 1, "pageable expert miss did not request its staged source");
    check(loan.pin({0, 2, 2}, nullptr, source.nbytes(), copy.get(), hit, nullptr, stage) == cached && hit &&
              uploads == 1,
          "pageable expert hit staged its CPU weights again");
    loan.ensure(128);
    arena.zero_();
    check(!loan.pin({0, 3, 2}, nullptr, source.nbytes(), copy.get(), hit, nullptr, stage) && uploads == 1,
          "unavailable expert cache unnecessarily staged CPU weights");
    check(loan.bytes() == 0 &&
              !loan.copy({0, 1, 2}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "KV growth did not reclaim expert pages");
    auto result = destination.cpu().contiguous();
    for (int64_t i = 0; i < result.numel(); ++i)
        check(result.data_ptr<uint8_t>()[i] == 73, "KV reclamation raced an expert transfer");
    KvExpertLoan retired;
    auto retirement_arena = tb::zeros({512 << 10}, options);
    retired.add(retirement_arena, 128, 4096, true);
    for (const auto key : {KvExpertLoan::Key{1, 2, 0}, {1, 2, 1}, {2, 2, 0}, {1, 3, 0}})
        check(retired.copy(key, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit) && !hit,
              "retirement fixture did not fill all expert pages");
    retired.retire_expert(1, 2, 2);
    retired.retire_expert(1, 2, 2);
    check(retired.bytes() == 4 * source.nbytes(), "promotion reclaimed an in-flight expert address");
    // Reuse before the next publication cancels retirement for that field.
    check(retired.pin({1, 2, 1}, source.data_ptr(), source.nbytes(), copy.get(), hit) && hit,
          "retired expert address vanished before its packet completed");
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    retired.next_packet();
    check(retired.bytes() == 3 * source.nbytes() && retired.retired_bytes() == source.nbytes(),
          "promotion retirement reclaimed the wrong expert fields");
    for (const auto key : {KvExpertLoan::Key{1, 2, 1}, {2, 2, 0}, {1, 3, 0}})
        check(retired.pin(key, source.data_ptr(), source.nbytes(), copy.get(), hit) && hit,
              "retirement evicted an unrelated or reused field");
    check(retired.copy({3, 4, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit) && !hit,
          "promotion did not return reusable expert pages");
    retired.retire_expert(3, 4, 1);
    retired.ensure(128);
    retirement_arena.zero_();
    check(retired.bytes() == 0, "KV growth did not revoke a retired expert field");
    result = destination.cpu().contiguous();
    for (int64_t i = 0; i < result.numel(); ++i)
        check(result.data_ptr<uint8_t>()[i] == 73, "retirement raced a pending expert copy");

    // Non-KV expert pages must be independently reclaimable for graph
    // widening, without dropping unrelated KV-backed entries or accounting
    // their bytes as occupied KV storage.
    KvExpertLoan flexible;
    flexible.add(tb::zeros({256 << 10}, options), 64, 4096, true);
    check(flexible.copy({10, 1, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "flexible fixture did not cache its KV-backed expert");
    const auto region = flexible.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
    check(flexible.copy({10, 2, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "flexible fixture did not fill the remaining KV pages");
    check(flexible.copy({11, 3, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "flexible expert allocation was not usable");
    check(flexible.external_bytes() == source.nbytes(), "non-KV expert pages were not accounted separately");
    const auto other_region = flexible.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
    for (int expert : {4, 5})
        check(
            flexible.copy({11, expert, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
            "second external expert allocation was not usable");
    check(flexible.region_bytes(region) == 2 * source.nbytes() &&
              flexible.region_bytes(other_region) == source.nbytes() &&
              flexible.external_bytes() == 3 * source.nbytes(),
          "independent graph and transfer regions were combined in per-region accounting");
    flexible.remove(other_region);
    flexible.remove(region);
    check(flexible.external_bytes() == 0 && flexible.bytes() == 2 * source.nbytes(),
          "reclaiming graph capacity erased unrelated KV experts");
    check(flexible.pin({10, 1, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit) && hit,
          "reclaiming graph capacity invalidated an unrelated expert address");
    result = destination.cpu().contiguous();
    for (int64_t i = 0; i < result.numel(); ++i)
        check(result.data_ptr<uint8_t>()[i] == 73, "graph capacity reclamation raced a pending expert upload");
    const auto reused = flexible.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
    check(reused == region, "repeated depth changes leaked expert-region descriptors");
    check(flexible.copy({11, 4, 0}, source.data_ptr(), destination.data_ptr(), source.nbytes(), copy.get(), hit),
          "reclaimed graph capacity was not reusable by experts");
    check(flexible.external_bytes() == source.nbytes(), "reused graph capacity has incorrect accounting");
    flexible.remove(reused);
    {
        KvExpertLoan protected_cache;
        protected_cache.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
        for (int expert : {1, 2})
            check(protected_cache.pin({31, expert, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
                  "exchange-read fixture did not fill its cache");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
        const auto* borrowed = protected_cache.find_for_exchange({31, 1, 0}, source.nbytes());
        std::optional<KvExpertLoan::ExchangeReadGuard> guard(protected_cache.retain_exchange_reads());
        protected_cache.next_packet();
        protected_cache.retire_expert(31, 1, 1);
        protected_cache.next_packet();
        check(protected_cache.find_for_exchange({31, 1, 0}, source.nbytes()) == borrowed,
              "predictor packet reclaimed an exchange's retired source");
        check(!protected_cache.pin({31, 3, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
              "predictor pressure evicted an exchange's source instead of using its wire fallback");
        guard.reset();
        protected_cache.next_packet();
        check(!protected_cache.find_for_exchange({31, 1, 0}, source.nbytes()) &&
                  protected_cache.pin({31, 3, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
              "finished exchange kept blocking ordinary cache reclamation");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
        std::optional<KvExpertLoan::ExchangeReadGuard> growth(protected_cache.retain_exchange_reads());
        std::atomic<bool> released = false;
        std::thread releaser([hold = std::move(growth), &released]() mutable {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            released = true;
            hold.reset();
        });
        protected_cache.protect(0, 256 << 10);
        const bool respected = released.load();
        releaser.join();
        check(respected && !protected_cache.bytes(), "KV growth reclaimed an exchange source before it finished");
    }
    {
        KvExpertLoan scoped;
        scoped.add(tb::zeros({256 << 10}, options), 256 << 10, 1, true, 1, true, true);
        for (int expert : {1, 2})
            check(scoped.pin({41, expert, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
                  "scoped exchange fixture could not fill its cache");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
        scoped.next_packet();
        std::optional<KvExpertLoan::ExchangeReadGuard> guard(scoped.retain_exchange_reads(false));
        const auto* borrowed = scoped.find_for_exchange({41, 1, 0}, source.nbytes(), &*guard);
        check(borrowed && scoped.pin({41, 3, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit) &&
                  !scoped.find_for_exchange({41, 2, 0}, source.nbytes()) &&
                  scoped.find_for_exchange({41, 1, 0}, source.nbytes()) == borrowed,
              "scoped exchange pinned unrelated entries or lost its borrowed source");
        // Nonadjacent repeated pins must balance, including retired entries.
        check(scoped.find_for_exchange({41, 3, 0}, source.nbytes(), &*guard), "second scoped pin failed");
        check(scoped.find_for_exchange({41, 1, 0}, source.nbytes(), &*guard) == borrowed,
              "repeated scoped pin changed address");
        scoped.retire_expert(41, 1, 1);
        scoped.next_packet();
        check(scoped.find_for_exchange({41, 1, 0}, source.nbytes()) == borrowed,
              "scoped retirement freed a borrowed source");
        guard.reset();
        scoped.next_packet();
        check(!scoped.find_for_exchange({41, 1, 0}, source.nbytes()) &&
                  scoped.pin({41, 4, 0}, source.data_ptr(), source.nbytes(), copy.get(), hit),
              "released scoped pins kept their retired payloads alive");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    }
}

static void check_kv_projection_loan() {
    namespace tb = tyloi::cuda;
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8);
    auto arena = tb::zeros({512 << 10}, options), source = tb::full({128 << 10}, 73, options.device(tyloi::kCPU));
    auto destination = tb::empty({128 << 10}, options);
    Stream copy(0);
    KvExpertLoan loan;
    loan.add(arena, 128, 4096, true);
    const std::vector<int64_t> sizes = {64 << 10, 17, 4097, 0};
    std::map<int64_t, const void*> visible;
    int publications = 0, invalidations = 0;
    loan.observe_projections(7, [&](int64_t expert, const void* pointer, const auto&) {
        if (pointer) {
            visible[expert] = pointer;
            ++publications;
        } else {
            visible.erase(expert);
            ++invalidations;
        }
    });
    int uploads = 0;
    bool hit = false;
    std::array<std::size_t, 8> existing_offsets{};
    std::size_t existing_bytes = 0;
    check(!loan.pin_existing_projection(7, 11, sizes, existing_offsets, existing_bytes) && !loan.bytes(),
          "lookup-only miss allocated a projection");
    const auto fill = [&](void* pointer, const std::array<std::size_t, 8>& offsets) {
        ++uploads;
        for (std::size_t f = 0; f < sizes.size(); ++f)
            if (sizes[f])
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(pointer) + offsets[f],
                                                            source.data_ptr(), std::size_t(sizes[f]),
                                                            cudaMemcpyHostToDevice, copy.get()));
    };
    const auto* first = loan.pin_projection(7, 11, sizes, copy.get(), hit, fill);
    check(first && !hit && uploads == 1, "projection miss did not populate exactly once");
    check(visible.empty(), "new projection became GPU-visible before its reader boundary");
    for (std::size_t f = 0; f < sizes.size(); ++f)
        if (sizes[f]) {
            const auto* field = loan.find_for_exchange({7, 11, int64_t(f)}, std::size_t(sizes[f]));
            check(field != nullptr, "exchange could not find a compact projection field");
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(destination.data_ptr(), field, std::size_t(sizes[f]),
                                                        cudaMemcpyDeviceToDevice, copy.get()));
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
            auto value = destination.narrow(0, 0, sizes[f]).cpu();
            for (int64_t i = 0; i < sizes[f]; ++i)
                check(value.data_ptr<uint8_t>()[i] == 73, "compact metadata bytes changed");
        }
    check(loan.pin_projection(7, 11, sizes, copy.get(), hit, fill) == first && hit && uploads == 1,
          "complete projection hit re-uploaded small metadata");
    check(loan.pin_existing_projection(7, 11, sizes, existing_offsets, existing_bytes) == first &&
              existing_bytes == (64 << 10) + 17 + 4097 && uploads == 1,
          "early projection hit changed bytes or staged RAM");
    for (std::size_t f = 0; f < sizes.size(); ++f)
        if (sizes[f])
            check(static_cast<const uint8_t*>(first) + existing_offsets[f] ==
                      loan.find_for_exchange({7, 11, int64_t(f)}, sizes[f]),
                  "early projection offsets differ from exchange lookup");
    bool rejected = false;
    auto invalid = sizes;
    invalid[1] = 18;
    try {
        loan.pin_projection(7, 11, invalid, copy.get(), hit, fill);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    check(rejected && uploads == 1, "same-size projection layout mismatch was accepted");
    rejected = false;
    try {
        loan.pin_existing_projection(7, 11, invalid, existing_offsets, existing_bytes);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    check(rejected, "early projection hit ignored changed field geometry");
    check(loan.pin_projection(7, 12, sizes, copy.get(), hit, fill) && !hit, "second projection did not fit");
    check(loan.pin_projection(7, 13, sizes, copy.get(), hit, fill) && !hit, "third projection did not fit");
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    loan.next_packet();
    loan.protect_packet_fields({{7, 11, -1}});
    check(publications == 3 && visible.at(11) == first,
          "completed projections were not published at the route boundary");
    int late_observed = 0;
    loan.observe_projections(7, [&](int64_t, const void* pointer, const auto&) { late_observed += pointer ? 1 : -1; });
    check(late_observed == 3, "new observer missed already published projections");
    auto observer_owner = std::make_shared<int>(0);
    int scoped_observed = 0;
    loan.observe_projections(7, [&](int64_t, const void*, const auto&) { ++scoped_observed; }, observer_owner);
    check(scoped_observed == 3, "scoped observer missed published projections");
    observer_owner.reset();
    const std::vector<int64_t> large = {192 << 10};
    const auto large_fill = [&](void* pointer, const auto&) {
        ++uploads;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(pointer, 41, 192 << 10, copy.get()));
    };
    check(loan.pin_projection(8, 1, large, copy.get(), hit, large_fill) && !hit,
          "projection eviction did not recover contiguous pages");
    check(loan.pin_projection(7, 11, sizes, copy.get(), hit, fill) == first && hit && uploads == 4,
          "an earlier miss evicted a protected later projection");
    check(!loan.find_for_exchange({7, 12, 0}, sizes[0]) && !loan.find_for_exchange({7, 13, 0}, sizes[0]),
          "projection LRU did not evict unprotected entries");
    check(visible.size() == 1 && invalidations == 2 && late_observed == 1, "evicted projections stayed GPU-visible");
    check(scoped_observed == 3, "released graph metadata still received projection callbacks");
    loan.retire_expert(7, 11, 4);
    loan.retire_expert(7, 11, 4);
    check(visible.empty() && invalidations == 3, "retirement did not invalidate GPU eligibility exactly once");
    check(loan.find_for_exchange({7, 11, 1}, sizes[1]) != nullptr, "retirement freed a live compact field");
    check(loan.pin_existing_projection(7, 11, sizes, existing_offsets, existing_bytes) == first,
          "early projection hit could not revive a deferred retirement");
    check(visible.empty(), "revived projection was republished before its reader boundary");
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    loan.next_packet();
    check(visible.at(11) == first && publications == 4,
          "revived projection did not become visible at the next boundary");
    loan.retire_expert(7, 11, 4);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(copy.get()));
    loan.next_packet();
    check(!loan.find_for_exchange({7, 11, 1}, sizes[1]), "retired projection survived its packet");
    loan.ensure(128);
    arena.zero_();
    check(loan.bytes() == 0, "KV growth did not reclaim compact projections");
    check(!loan.pin_existing_projection(8, 1, large, existing_offsets, existing_bytes),
          "early lookup returned KV-reclaimed pages");
    check(!loan.pin_projection(7, 11, sizes, copy.get(), hit, fill) && uploads == 4,
          "failed projection allocation staged data");
    std::cout << "KV compact projection bytes, metadata hits, geometry, packet protection, LRU, retirement and KV "
                 "growth PASS\n";
}

static void check_reused_projection_observer() {
    namespace tb = tyloi::cuda;
    auto storage =
        tb::empty({4 * int64_t(KvExpertLoan::page)}, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
    KvExpertLoan loan;
    loan.set_reuse_priority(true);
    const auto region = loan.add(storage, 4, KvExpertLoan::page, true);
    std::map<int64_t, bool> reusable;
    int publications = 0;
    loan.observe_projections(3, [&](int64_t, const void* base, const auto&) {
        if (base)
            ++publications;
    });
    loan.observe_projections(
        3, [&](int64_t expert, const void* base, const auto&) { reusable[expert] = base != nullptr; }, {}, true);
    const std::vector<int64_t> sizes = {int64_t(KvExpertLoan::page)};
    std::array<std::size_t, 8> offsets{};
    std::size_t logical = 0;
    bool hit = false;
    const auto stream = mfq_current_cuda_stream();
    for (int64_t expert = 0; expert < 4; ++expert) {
        check(loan.pin_projection(3, expert, sizes, stream, hit,
                                  [&](void* base, const auto&) {
                                      TYLOINFER_NATIVE_CUDA_CHECK(
                                          cudaMemsetAsync(base, int(expert), KvExpertLoan::page, stream));
                                  }) &&
                  !hit,
              "reusable projection fixture failed to allocate");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
        loan.next_packet();
        check(!reusable.at(expert), "one-use GPU projection displaced a protected RAM image");
        check(loan.pin_existing_projection(3, expert, sizes, offsets, logical) != nullptr && reusable.at(expert),
              "repeated GPU projection was not offered as a RAM eviction candidate");
        check(publications == expert + 1, "reuse notifications changed ordinary projection publication");
    }
    check(!reusable.at(0), "GPU reuse quota demotion retained a RAM eviction hint");
    loan.retire_expert(3, 3, 1);
    check(!reusable.at(3), "retired GPU projection retained a RAM eviction hint");
    loan.set_reuse_priority(false);
    for (const auto& [expert, valid] : reusable)
        check(!valid, "disabled GPU protection retained an eviction hint");
    loan.remove(region);
    std::cout << "GPU projection reuse eligibility, quota demotion and retirement observers PASS\n";
}

static void check_workspace_loan() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    const auto context = tyloi::cuda::default_context();
    const auto stream = mfq_current_cuda_stream();
    auto arena = full({4096}, 7, TensorOptions().device(kCUDA).dtype(kUInt8));
    const auto address = arena.data_ptr();
    context->begin_workspace_loan({{arena.data_ptr(), arena.nbytes()}}, stream);
    const auto charged = context->memory_stats().allocated;
    auto a = empty({1024}, arena.options()), b = empty({1024}, arena.options());
    check(a.data_ptr() == address && b.data_ptr() == static_cast<uint8_t*>(address) + 1024,
          "prefill did not borrow expert storage");
    check(context->memory_stats().allocated == charged, "loaned bytes were charged twice");
    a.zero_();
    b.zero_();
    a = {};
    b = {};
    const auto touched = context->workspace_touched_regions();
    check(touched.size() == 1 && touched[0].first == address && touched[0].second == 2048,
          "prefill restore included unused expert storage or lost a freed slice");
    auto whole = empty({4096}, arena.options());
    check(whole.data_ptr() == address, "workspace slices did not coalesce for the next phase");
    bool rejected = false;
    try {
        context->end_workspace_loan();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "expert storage was returned with a live workspace tensor");
    whole = {};
    {
        tyloi::cuda::ResidentAllocationScope resident;
        auto state = empty({4096}, arena.options());
        check(state.data_ptr() != address, "persistent request state borrowed expert storage");
    }
    context->suspend_workspace_loan();
    auto detached = empty({4096}, arena.options());
    check(detached.data_ptr() != address, "escaped prefill output still aliases experts");
    context->end_workspace_loan();
    arena.copy_(full({4096}, 7, arena.options()));
    check(arena.data_ptr() == address && arena.cpu().data_ptr<uint8_t>()[2048] == 7,
          "restoring expert bytes changed its address or contents");
}

static void check_graph_workspace_reuse() {
    namespace tb = tyloi::cuda;
    auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto before = context->memory_stats().allocated;
    auto pool = GraphPoolLease::acquire(context, stream);
    DenseTensor retained;
    {
        GraphWarmupScope warmup(context, stream);
        auto large = tb::empty({65536}, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
        const auto* address = large.data_ptr();
        large = {};
        retained = tb::empty({49152}, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
        check(retained.data_ptr() == address, "smaller graph shape did not reuse available scratch");
        retained.fill_(7);
    }
    pool.reset();
    check(context->memory_stats().allocated == before + 65536, "retained graph block lost its allocation capacity");
    check(retained.cpu().data_ptr<uint8_t>()[49151] == 7, "retired graph pool invalidated a live tensor");
    retained = {};
    context->reclaim_idle_memory();
    check(context->memory_stats().allocated == before, "oversized graph block was not fully released");
}

void check_gelu_approximations() {
    namespace tb = tyloi::cuda;
    std::vector<float> values(289);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = float(i - 144.0) / 32;
    for (auto dtype : {tyloi::kFloat32, tyloi::kFloat16})
        for (bool strided : {false, true}) {
            auto input = tb::tensor(values, tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kFloat32))
                             .reshape({17, 17})
                             .to(tyloi::kCUDA)
                             .to(dtype);
            if (strided)
                input = input.transpose(0, 1);
            auto source = input.contiguous().to(tyloi::kFloat32).to(tyloi::kCPU);
            for (const std::string mode : {"none", "tanh"}) {
                auto output = tb::gelu(input, mode).to(tyloi::kFloat32).to(tyloi::kCPU);
                for (int i = 0; i < 289; ++i) {
                    const double x = source.data_ptr<float>()[i];
                    const auto reference = mode == "tanh"
                                               ? .5 * x * (1 + std::tanh(.7978845608028654 * (x + .044715 * x * x * x)))
                                               : .5 * x * (1 + std::erf(x / std::sqrt(2.0)));
                    const auto tolerance = dtype == tyloi::kFloat32 ? 2e-6 : 5e-4;
                    check(std::abs(output.data_ptr<float>()[i] - reference) <= tolerance * std::max(1.0, std::abs(x)),
                          "GELU approximation differs from its scalar reference");
                }
            }
        }
}

void check_dma_copy_buckets() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    namespace tb = tyloi::cuda;
    constexpr int rows = 129, width = 32;
    auto host =
        tb::empty({rows, width}, tyloi::TensorOptions().device(tyloi::kCPU).dtype(tyloi::kUInt8).pinned_memory(true));
    auto device = tb::empty({rows, width}, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8));
    auto* source = host.data_ptr<uint8_t>();
    for (int i = 0; i < rows * width; ++i)
        source[i] = uint8_t(i % 251);
    DmaCopyBatch batch(mfq_current_cuda_stream());
    batch.prepare(128, device.data_ptr(), source);
    for (int count : {1, 17, 65, 128, 3, 73, 2, 0, 129}) {
        device.fill_(255);
        std::vector<DmaCopy> copies;
        for (int i = 0; i < count; ++i)
            copies.push_back({device.data_ptr<uint8_t>() + i * width, source + i * width, width});
        check(batch.submit(copies) == (count > 0 && count <= 128), "DMA capacity dispatch mismatch");
        auto actual = device.cpu().contiguous();
        for (int i = 0; i < rows * width; ++i)
            check(actual.data_ptr<uint8_t>()[i] == (i < count * width ? source[i] : 255),
                  "DMA capacity reused an inactive copy or lost an active copy");
    }
}

static void check_streamed_graph_segments() {
    auto input = cuda::ones({16}, TensorOptions{}.device(kCUDA).dtype(kFloat32));
    auto first = cuda::empty_like(input), second = cuda::empty_like(input), output = cuda::empty_like(input);
    int calls = 0;
    bool fail = false;
    DecodeWindow window(mfq_current_cuda_stream());
    capture_window(window, [&] {
        first.copy_(input * 2);
        window.host_barrier([&] {
            ++calls;
            check(first.cpu().data_ptr<float>()[0] == input.cpu().data_ptr<float>()[0] * 2,
                  "host I/O ran before its GPU producer");
            if (fail)
                throw std::runtime_error("injected KV read failure");
            first.copy_(first + 3);
        });
        second.copy_(first * 4);
        window.host_barrier([&] {
            ++calls;
            second.copy_(second + 5);
        });
        output.copy_(second * 6);
    });
    check(calls == 0 && window.segments() == 3, "capture executed host I/O or lost a boundary");
    for (int value : {1, 2, 3}) {
        input.fill_(value);
        window.run();
        const auto host = output.cpu();
        for (int j = 0; j < 16; ++j)
            check(host.data_ptr<float>()[j] == ((value * 2 + 3) * 4 + 5) * 6,
                  "segmented graph replay changed its data dependency");
    }
    check(calls == 6, "host I/O was duplicated during replay");
    fail = true;
    bool caught = false;
    try {
        window.run();
    } catch (const std::runtime_error& error) {
        caught = std::string_view(error.what()) == "injected KV read failure";
    }
    check(caught && calls == 7, "failed I/O ran a dependent segment");
}

static void check_streamed_kv_gather(TestExecution& execution) {
    namespace tb = tyloi::cuda;
    using namespace tyloi::state;
    for (const auto dtype : {tyloi::kFloat16, tyloi::kInt32})
        for (bool preallocate_ram : {false, true}) {
            KvOffloadConfig config;
            config.preallocate = true;
            config.ram_preallocated = preallocate_ram;
            config.buffer_bytes = 4096;
            config.gpu_budget_bytes = 6144;
            config.ram_budget_bytes = 1024;
            config.directory = (std::filesystem::current_path() / "streamed-kv-test").string();
            auto store = std::make_shared<KvOffloadStore>(config, &execution.executor);
            KvOffloadSequence sequence(store, 128, 2, dtype);
            auto source = tb::arange(64 * 128, tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kInt64))
                              .remainder(997)
                              .to(dtype)
                              .reshape({64, 128});
            sequence.append(source);
            for (int planar : {0, 32}) {
                auto workspace = sequence.gather_workspace(16, 2, planar);
                for (int pass = 0; pass < 2; ++pass) {
                    std::vector<int64_t> selected{63, 0, 7, 62, 12, 0, 61};
                    if (pass)
                        std::reverse(selected.begin(), selected.end());
                    sequence.gather_into(selected, *workspace);
                    DenseTensor actual;
                    if (planar) {
                        auto flat = workspace->rows.dense().reshape({-1});
                        auto keys =
                            flat.narrow(0, 0, 16 * 64).reshape({2, 16, 32}).permute({1, 0, 2}).reshape({16, 64});
                        auto values =
                            flat.narrow(0, 16 * 64, 16 * 64).reshape({2, 16, 32}).permute({1, 0, 2}).reshape({16, 64});
                        actual = tb::cat({keys, values}, 1).narrow(0, 0, selected.size());
                    } else
                        actual = workspace->rows.dense().narrow(0, 0, selected.size());
                    auto expected = source.index_select(0, tb::tensor(selected).to(tyloi::kCUDA)).cpu().contiguous();
                    auto host = actual.cpu().contiguous();
                    check(host.nbytes() == expected.nbytes() &&
                              !std::memcmp(host.data_ptr(), expected.data_ptr(), host.nbytes()),
                          "fixed KV gather changed RAM/SSD/GPU rows");
                }
            }
            double reads = 0, hits = 0;
            for (const auto& [name, value] : store->metrics()) {
                if (name == "qsa_kv_ssd_reads")
                    reads = value;
                if (name == "qsa_kv_gpu_hits")
                    hits = value;
            }
            check(reads > 0 && hits > 0, "streamed gather test missed cold or hot rows");
        }
}

#include "kv_cache_bench.h"
#include "kv_speculative_lru_test.h"
#include "mapped_copy_bench.h"
#include "sampling_bench.h"
#include "transfer_copy_bench.h"
#include "inline_tensor_test.h"

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        return 77;
    TestExecution execution;
    if (argc == 2) {
        const std::string_view option(argv[1]);
        if (option == "--attention-prefix-check")
            check_attention_logical_prefix();
        else if (option == "--tq-tp-check")
            check_tq_parallel(execution, devices);
        else if (option == "--kv-expert-loan-check") {
            check_kv_expert_loan();
            check_kv_projection_loan();
            check_reused_projection_observer();
        } else if (option == "--kv-speculative-lru-check")
            check_kv_speculative_lru();
        else if (option == "--kv-speculative-lru-bench")
            benchmark_kv_speculative_lru();
        else if (option == "--kv-cache-bench")
            benchmark_decode_kv_cache();
        else if (option == "--route-export-bench")
            benchmark_route_export();
        else if (option == "--kv-append-check") {
            check_exclusive_kv(execution);
            check_decode_kv_append();
        } else if (option == "--workspace-loan-check") {
            check_workspace_loan();
            check_graph_workspace_reuse();
        } else if (option == "--sampling-bench")
            benchmark_sampling_keys();
        else if (option == "--conditional-compact-sampling-check")
            check_conditional_compact_sampling();
        else if (option == "--inline-tensor-check") {
            check_inline_tensors(execution.device);
            check_captured_cat();
        } else if (option == "--sampling-fallback-check")
            check_sampling_fallback();
        else if (option == "--sampling-check")
            benchmark_sampling_keys(false);
        else if (option == "--transfer-copy-bench")
            benchmark_transfer_copy();
        else if (option == "--transfer-copy-check")
            benchmark_transfer_copy(false);
        else if (option == "--mapped-copy-bench")
            benchmark_mapped_copy();
        else if (option == "--mapped-copy-check")
            benchmark_mapped_copy(false);
        else if (option == "--mapped-copy-pcie-bench")
            benchmark_mapped_copy(true, true);
        else
            throw std::invalid_argument("unknown CUDA runtime state check");
        return 0;
    }
    check(argc == 1, "usage: mfq-cuda-engine-state-test [check]");
    check_dma_copy_buckets();
    check_inline_tensors(execution.device);
    check_captured_cat();
    check_workspace_loan();
    check_kv_memory(execution);
    check_exclusive_kv(execution);
    check_decode_kv_append();
    check_kv_expert_loan();
    check_kv_projection_loan();
    check_reused_projection_observer();
    check_graph_workspace_reuse();
    check_gelu_approximations();
    check_streamed_graph_segments();
    check_streamed_kv_gather(execution);
    check_gemma_composition(execution.device);
    check_tts_sampling();
    check_ffn_branches(execution);
    check_attention_logical_prefix();
    check_sampling_storage();
    check_tq_parallel(execution, devices);
    std::cout << "CUDA runtime state checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
