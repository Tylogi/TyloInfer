#include "execution_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/kernels/attention_mma_verify.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/collectives.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/sampling/sampler.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/layout/placement.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"
#include "engine/models/minicpmo45/tts.h"
#include "engine/ops/ffn.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "runtime_state_cases.h"

namespace tyloi::cuda::test::runtime_state {
using namespace tyloi;
using namespace tyloi::cuda;

void check_captured_cat() {
    namespace tb = tyloi::cuda;
    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto pool = GraphPoolLease::acquire(context, stream);
    const auto opts = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kUInt8);
    for (const int count : {2, 4, 33, 67}) {
        std::vector<tensor::DenseTensor> inputs;
        for (int i = 0; i < count; ++i) {
            const int offset = i % 5;
            const int length = i == 2 ? 0 : (i % 4 == 1 ? 8193 : i + 1);
            inputs.push_back(tb::empty({1, length + offset}, opts).narrow(1, offset, length));
        }
        tensor::DenseTensor output;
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
            auto actual = output.to(tensor::kCPU);
            std::int64_t at = 0;
            for (int i = 0; i < count; ++i)
                for (std::int64_t j = 0; j < inputs[i].numel(); ++j)
                    check(actual.data_ptr<std::uint8_t>()[at++] == delta + i, "captured cat row differs");
            check(at == actual.numel(), "captured cat length differs");
        }
    }
}

bool check_attention_logical_prefix() {
    int major = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, mfq_current_cuda_device()));
    if (major < 7)
        return false;

    const auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto pool = GraphPoolLease::acquire(context, stream);
    int cases = 0, skipped = 0;
    for (auto [width, capacity] :
         {std::pair{64, 1024}, std::pair{128, 1024}, std::pair{256, 32768}, std::pair{512, 1024}})
        for (int ratio : {6, 10})
            for (int tokens : {2, 3, 4})
                for (auto query_type : {tensor::kFloat16, tensor::kFloat32}) {
                    constexpr int batch = 2, kv_heads = 2, initialized_rows = 160;
                    const int heads = kv_heads * ratio;
                    const auto cpu = tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kFloat32);
                    auto query_cpu = ::tyloi::cuda::empty({batch, heads, tokens, width}, cpu);
                    auto key_cpu = ::tyloi::cuda::empty({batch, kv_heads, initialized_rows, width}, cpu);
                    auto value_cpu = ::tyloi::cuda::empty({batch, kv_heads, initialized_rows, width}, cpu);
                    for (int64_t i = 0; i < query_cpu.numel(); ++i)
                        query_cpu.data_ptr<float>()[i] = .6f * std::sin(float(i % 1009) * .173f);
                    for (int64_t i = 0; i < key_cpu.numel(); ++i) {
                        key_cpu.data_ptr<float>()[i] = .7f * std::cos(float(i % 2003) * .079f);
                        value_cpu.data_ptr<float>()[i] = .8f * std::sin(float(i % 1019) * .053f);
                    }
                    query_cpu = query_cpu.to(query_type).to(tensor::kFloat32);
                    key_cpu = key_cpu.to(tensor::kFloat16).to(tensor::kFloat32);
                    value_cpu = value_cpu.to(tensor::kFloat16).to(tensor::kFloat32);
                    auto query = query_cpu.to(query_type).to(tensor::kCUDA);
                    auto cache_options = cpu.device(tensor::kCUDA).dtype(tensor::kFloat16);
                    auto keys = ::tyloi::cuda::full({batch, kv_heads, capacity, width}, NAN, cache_options);
                    auto values = ::tyloi::cuda::full({batch, kv_heads, capacity, width}, NAN, cache_options);
                    keys.narrow(2, 0, initialized_rows).copy_(key_cpu.to(tensor::kFloat16).to(tensor::kCUDA));
                    values.narrow(2, 0, initialized_rows).copy_(value_cpu.to(tensor::kFloat16).to(tensor::kCUDA));
                    auto lengths_cpu = ::tyloi::cuda::empty({batch}, cpu.dtype(tensor::kInt64));
                    lengths_cpu.data_ptr<int64_t>()[0] = 19;
                    lengths_cpu.data_ptr<int64_t>()[1] = 11;
                    auto lengths = lengths_cpu.to(tensor::kCUDA);
                    tensor::DenseTensor output;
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
                        lengths.copy_(lengths_cpu.to(tensor::kCUDA));
                        graph.replay();
                        auto actual = output.to(tensor::kCPU, tensor::kFloat32).contiguous();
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
    check(cases > 0, "no logical-prefix MMA geometry ran");
    std::cout << "Logical-prefix attention: " << cases << " changing Graph/reference cases passed; " << skipped
              << " variants unavailable with current MMA resources\n";
    return true;
}

void check_sampling_fallback() {
    namespace tb = tyloi::cuda;
    int checks = 0;
    auto context = default_context();
    const auto stream = mfq_current_cuda_stream();
    const auto pool = GraphPoolLease::acquire(context, stream);
    for (auto [vocab, k] : {std::pair{129, 65}, std::pair{4096, 257}, std::pair{4096, 1024}, std::pair{248320, 65}})
        for (int rows : {1, 2})
            for (auto dtype : {tensor::kFloat16, tensor::kBFloat16, tensor::kFloat32})
                for (float p : {0.f, .8f, 1.f}) {
                    auto cpu =
                        tb::empty({rows, vocab}, tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kFloat32));
                    auto logits = tb::zeros({rows, vocab}, cpu.options().device(tensor::kCUDA).dtype(dtype));
                    auto random = tb::zeros({rows}, logits.options().dtype(tensor::kFloat32));
                    tensor::DenseTensor actual;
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
                        logits.copy_(cpu.to(tensor::kCUDA).to(dtype));
                        random.fill_(u);
                        graph.replay();
                        auto sampled = actual.cpu(), values = logits.to(tensor::kCPU, tensor::kFloat32);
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

void check_sampling_storage() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    auto ids =
        tensor(std::vector<int64_t>{1, 2, 1}, tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kInt64));
    auto storage = full({6}, 99, ids.options().dtype(tensor::kInt32));
    auto counts = SamplingOps::token_counts(ids, 6, storage);
    auto owned = SamplingOps::token_counts(ids, 6);
    check(counts.data_ptr() == storage.data_ptr(), "sampling replaced graph count storage");
    const auto expected = tensor(std::vector<int32_t>{0, 2, 1, 0, 0, 0});
    for (const auto& value : {counts, owned}) {
        auto host = value.cpu().contiguous();
        check(host.scalar_type() == tensor::kInt32 && host.nbytes() == expected.nbytes() &&
                  std::memcmp(host.data_ptr(), expected.data_ptr(), host.nbytes()) == 0,
              "sampling counts were not reset from the prompt");
    }
    engine::SamplingParams params;
    params.temperature = 0.8;
    params.top_k = 4;
    params.top_p = 0.9;
    params.seed = 73;
    params.repetition_penalty = 1.2;
    Sampler first(params, ids.device()), second(params, ids.device());
    check(first.random_host().dense().data_ptr() != second.random_host().dense().data_ptr(),
          "samplers share their host random buffer");
    auto logits = tensor(std::vector<float>{1, 2, 3, 4, 5, 6},
                         tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kFloat32))
                      .reshape({1, 6});
    for (int i = 0; i < 16; ++i)
        check(tyloi::ops::item(engine::sample_logits(first, logits.clone(), counts)) ==
                  tyloi::ops::item(engine::sample_logits(second, logits.clone(), owned)),
              "owned/reused sampling storage changed seeded output");
    (void)SamplingOps::token_counts(ids, 6, storage);
    check(owned.sum().item<int64_t>() == 3, "resetting one sampler changed another");
}

void check_tts_sampling() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    MiniCPMO45TtsSamplingOps ops;
    auto float_options = tensor::TensorOptions().dtype(tensor::kFloat32).device(tensor::kCUDA);
    auto scores = tensor(std::vector<float>{-2, 4, 3, 1, 0, 20}, float_options).reshape({1, 6});
    auto token = tensor(std::vector<int64_t>{1}, tensor::TensorOptions().dtype(tensor::kInt64).device(tensor::kCUDA));
    std::vector<tensor::DenseTensor> history(16, token);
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
                                                         std::span<const tensor::DenseTensor>(history), step, reference)
                .item<int64_t>();
        };
        check(sample(0) == 2, "TTS did not mask EOS or penalize history before selection");
        check(sample(1) == 5, "TTS did not release EOS after minimum length");
    }
}

void check_gemma_composition(tensor::Device device) {
    const auto fp32 = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat32);
    auto values = cuda::arange(16, fp32).reshape({2, 8});
    auto dense = ((values - 8) * .09).to(tensor::kFloat16);
    auto experts = ((values + 2) * .13).to(tensor::kFloat16);
    auto residual = ((values - 3) * .05).to(tensor::kFloat16);
    auto norm = cuda::arange(8, fp32) * .02 + 1;
    auto expert_norm = norm + .1, output_norm = norm + .2;
    auto scale = cuda::full({1}, .8, fp32).to(tensor::kFloat16);
    constexpr double eps = 1e-6;
    const auto separately_normalized =
        rms_norm_f16_cuda(dense, norm, eps, 0) + rms_norm_f16_cuda(experts, expert_norm, eps, 0);
    const auto expected = acc_cuda(residual, rms_norm_f16_cuda(separately_normalized, output_norm, eps, 0)) * scale;
    const auto actual = tyloi::ops::merge_norms(dense, experts, residual, norm, expert_norm, output_norm, scale, eps);
    check((actual.dense().to(tensor::kFloat32) - expected.to(tensor::kFloat32)).abs().max().item<float>() < 3e-3f,
          "shared Gemma FFN composition differs from the fused kernel");
}

void check_ffn_branches(TestExecution& execution) {
    using tyloi::ops::Ffn;
    using tyloi::ops::MlpActivation;
    const auto fp32 = tensor::TensorOptions{}.device(execution.device).dtype(tensor::kFloat32);
    const auto linear = [&](int out, int in, float scale) {
        return tensor::Tensor(
            ((cuda::arange(out * in, fp32).reshape({out, in}) - out * in / 2) * scale).to(tensor::kFloat16));
    };
    const std::array low{linear(16, 8, .01f), linear(16, 8, .005f)};
    const std::array high{linear(16, 8, .015f), linear(16, 8, .0075f)};
    const auto low_down = linear(8, 16, .01f / 3), high_down = linear(8, 16, .005f);
    auto input = ((cuda::arange(24, fp32).reshape({3, 8}) - 12) * .05).to(tensor::kFloat16);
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
        check((actual.to(tensor::kFloat32) - expected.to(tensor::kFloat32)).abs().max().item<float>() < 1e-3f,
              "important-neuron branch composition changed");
        const auto& options = execution.executor.options();
        if (!serial && options.projection.parallel && options.dense.important_parallel)
            check(!execution.executor.branches().empty(), "parallel FFN did not prepare shared branch streams");
    }
    const auto shard = [&](tensor::Tensor weight, weights::TensorParallelAxis axis) -> tensor::Tensor {
        const auto out = weight.size(0), in = weight.size(1);
        return std::make_shared<weights::ShardedTensor>(
            out, in, weight.scalar_type(), axis,
            std::vector{weights::ShardedTensor::Shard{execution.device.index, 0, in, 0, out, std::move(weight)}});
    };
    const std::array parallel{shard(low[0], weights::TensorParallelAxis::Output),
                              shard(low[1], weights::TensorParallelAxis::Output)};
    const auto parallel_down = shard(low_down, weights::TensorParallelAxis::Input);
    for (int kind = 0; kind < 3; ++kind) {
        const auto activation = kind == 1 ? MlpActivation::gelu_gated : MlpActivation::silu_gated;
        const auto limit = kind == 2 ? .1 : 0.;
        const auto expected = Ffn::dense(input, low, low_down, activation, limit).dense().to(tensor::kFloat32);
        const auto actual = Ffn::dense(input, parallel, parallel_down, activation, limit).dense().to(tensor::kFloat32);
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
        encoding::TqLayout::integer(blob.data() + offset, value, 4);
    std::size_t cursor = 0;
    for (int row = 0; row < outputs; ++row) {
        encoding::TqLayout::integer(blob.data() + 64 + row * 8,
                                    cursor / 4 | (std::uint64_t(row % 8) << 32) | (std::uint64_t(0x2400) << 40), 8);
        cursor += width * (row % 8 + 1) / 8;
    }
    auto* scales = blob.data() + 64 + outputs * 8;
    if (columns)
        for (int col = 0; col < width; ++col)
            encoding::TqLayout::integer(scales + col * 2, 0x3800 + col % 256, 2);
    else
        for (int i = 0; i < scale_bytes; ++i)
            scales[i] = std::uint8_t(i * 37 + 19);
    for (std::size_t i = 0; i < packed; ++i)
        scales[scale_bytes + i] = std::uint8_t(i * 17 + i / 11 + 71);
    return blob;
}

static std::shared_ptr<encoding::TqRows> tq_test_rows(std::vector<std::uint8_t> blob) {
    const auto source = std::make_shared<const std::vector<std::uint8_t>>(std::move(blob));
    return std::make_shared<encoding::TqRows>(source->size(),
                                              [source](std::uint64_t offset, std::byte* output, std::size_t bytes) {
                                                  if (offset > source->size() || bytes > source->size() - offset)
                                                      throw std::out_of_range("TQ test read exceeds its packed source");
                                                  std::memcpy(output, source->data() + offset, bytes);
                                              });
}

static std::shared_ptr<TqBank> tq_test_bank(const std::shared_ptr<TqCache>& cache,
                                            const std::shared_ptr<encoding::TqTable>& table, int experts, int outputs,
                                            const char* name) {
    auto result = std::make_shared<TqBank>();
    result->cache = cache;
    result->experts = experts;
    result->out = outputs;
    result->input = table->width();
    result->source_id = cache->add(table, outputs, false, name);
    return result;
}

static float projection_error(const tensor::DenseTensor& actual, const tensor::DenseTensor& expected) {
    const auto reference = expected.to(tensor::kFloat32);
    const auto difference = actual.to(tensor::kFloat32) - reference;
    const auto sum = (reference * reference).sum().item<float>();
    return std::sqrt((difference * difference).sum().item<float>() / std::max(sum, 1e-20f));
}

static tensor::DenseTensor decode_tq(const tensor::Tensor& weight) {
    auto decoded = cuda::empty({weight.size(0), weight.size(1)},
                               tensor::TensorOptions{}.device(weight.device()).dtype(tensor::kFloat16));
    const auto* encoded = weight.representation<encoding::TqTensor>();
    check(encoded && mfq_tq_decode_rows(tq::view(*encoded), 0, int(weight.size(0)), decoded.data_ptr(),
                                        current_stream(weight.device().index).stream()) == 0,
          "TQ shard reference could not decode its compressed weight");
    return decoded;
}

void check_tq_expert_parallel(TestExecution& execution, int devices) {
    constexpr int experts = 3, width = 256, routes = 2;
    auto& executor = execution.executor;
    const auto gpu = tensor::TensorOptions{}.device(execution.device).dtype(tensor::kFloat32);
    const auto project = executor.projector(tyloi::cuda::Executor::current_ffn());
    for (bool columns : {false, true}) {
        auto wire = tq_test_image(experts * width, width, columns);
        const auto stored_bytes = wire.size();
        auto table = std::make_shared<encoding::TqTable>(std::vector{tq_test_rows(std::move(wire))}, width,
                                                         experts * width, stored_bytes);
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
                for (auto dtype : {tensor::kFloat16, tensor::kBFloat16, tensor::kFloat32})
                    for (float limit : {0.f, .05f}) {
                        std::vector<std::int64_t> selected(tokens * routes);
                        for (int i = 0; i < tokens * routes; ++i)
                            selected[i] = one_owner ? 0 : i % experts;
                        auto ids = cuda::tensor(selected, gpu.dtype(tensor::kInt64)).reshape({tokens, routes});
                        auto scores = cuda::full({tokens, routes}, .5, gpu);
                        auto input =
                            ((cuda::arange(tokens * width, gpu).reshape({tokens, width}).remainder(31) - 15) * .01)
                                .to(dtype);
                        auto expected = banks.forward(*executor.tq(), input, ids, scores, limit);
                        auto actual = project.run(partitioned, input, ids, scores, limit);
                        check(projection_error(actual, expected) < (dtype == tensor::kBFloat16 ? .01f : .0025f),
                              "TQ expert parallelism changed routed FFN values");
                        auto empty = banks.forward(*executor.tq(), input, ids, scores, limit, nullptr, 0, 0);
                        check(empty.abs().max().item<float>() == 0, "TQ empty expert partition did not return zero");
                    }
    }
    std::cout << "TQ expert-partitioned decode and prefill checks passed\n";
}

void check_tq_parallel(TestExecution& execution, int devices) {
    constexpr int outputs = 17, width = 768;
    const auto gpu = tensor::TensorOptions{}.device(execution.device).dtype(tensor::kFloat32);
    auto& executor = execution.executor;
    const auto project = executor.projector(tyloi::cuda::Executor::current_ffn());
    for (bool columns : {false, true}) {
        const auto blob = tq_test_image(outputs, width, columns);
        auto rows = tq_test_rows(blob);
        const auto encode = [&](const std::vector<std::uint8_t>& image, int columns) {
            return tensor::Tensor(
                std::make_shared<encoding::TqTensor>(to_device_tq(image, columns, execution.device.index)));
        };
        const auto local = encode(blob, width);
        const auto reference = decode_tq(local);
        for (const auto axis : {weights::TensorParallelAxis::Output, weights::TensorParallelAxis::Input}) {
            const bool input_axis = axis == weights::TensorParallelAxis::Input;
            const int split = input_axis ? 256 : 5, extent = input_axis ? width : outputs;
            std::vector<weights::ShardedTensor::Shard> shards;
            for (const auto [begin, end] : {std::pair{0, split}, std::pair{split, extent}}) {
                const auto image = input_axis ? rows->slice_columns(begin, end) : rows->slice_rows(begin, end);
                auto piece = encode(image, input_axis ? end - begin : width);
                const auto expected = reference.narrow(input_axis ? 1 : 0, begin, end - begin);
                check((decode_tq(piece) - expected).abs().max().item<float>() == 0,
                      "TQ compressed shard changed decoded weights");
                shards.push_back({execution.device.index, input_axis ? begin : 0, input_axis ? end : width,
                                  input_axis ? 0 : begin, input_axis ? outputs : end, std::move(piece)});
            }
            const tensor::Tensor parallel(
                std::make_shared<weights::ShardedTensor>(outputs, width, tensor::kFloat16, axis, std::move(shards)));
            check(parallel.size(0) == outputs && parallel.size(1) == width, "TQ TP logical dimensions lost");
            for (int tokens : {1, 2, 6, 8, 32})
                for (auto dtype : {tensor::kFloat16, tensor::kBFloat16, tensor::kFloat32}) {
                    auto input = ((cuda::arange(tokens * width, gpu).reshape({tokens, width}).remainder(31) - 15) * .01)
                                     .to(dtype);
                    const auto actual = ::tyloi::ops::linear(tensor::Tensor(input), parallel).dense();
                    check(actual.equal(project.run(parallel, input)), "ordinary TQ linear bypassed its TP shards");
                    check(projection_error(actual, project.run(local, input)) < .01f,
                          "TQ TP projection differs from local execution");
                    for (auto mode : {InputGateMode::Sigmoid, InputGateMode::Silu})
                        check(projection_error(project.gated(parallel, input, input, mode),
                                               project.gated(local, input, input, mode)) < .01f,
                              "TQ TP gated projection differs from local execution");
                }
        }
        auto table = std::make_shared<encoding::TqTable>(std::vector{std::move(rows)}, width, outputs, blob.size());
        table->prepare_routed_metadata();
        auto storage = std::make_shared<weights::RoutedExpertCache>(1 << 20, 1 << 20, 0);
        auto cache = std::make_shared<TqCache>(storage, executor.tq());
        const tensor::Tensor bank(tq_test_bank(cache, table, 1, outputs, "weight"));
        // The routed kernel uses decoded F16 weights. The standalone short
        // projection may fold column scales into Q8 activation blocks.
        const auto decoded = reference.cpu().to(tensor::kFloat32).contiguous();
        const auto routed_reference = [&](const tensor::DenseTensor& activation) {
            const auto source = activation.cpu().to(tensor::kFloat32).contiguous();
            const auto* values = source.data_ptr<float>();
            const auto* matrix = decoded.data_ptr<float>();
            std::vector<float> output(outputs);
            for (int row = 0; row < outputs; ++row) {
                double sum = 0;
                for (int column = 0; column < width; ++column)
                    sum += double(values[column]) * matrix[row * width + column];
                output[row] = float(sum);
            }
            return cuda::tensor(output).reshape({1, outputs}).to(tensor::kFloat16).to(execution.device);
        };
        const auto input = cuda::ones({1, width}, gpu.dtype(tensor::kFloat16));
        const auto ids = cuda::zeros({1, 1}, gpu.dtype(tensor::kInt64));
        const auto expected = routed_reference(input);
        for (int pass = 0; pass < 2; ++pass) {
            const auto actual = project.run(bank, input, ids).reshape({1, outputs});
            const auto error = projection_error(actual, expected);
            if (!(error < .0015f)) {
                const auto a = actual.to(tensor::kFloat32).cpu(), e = expected.to(tensor::kFloat32).cpu();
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
            const tensor::Tensor shared_bank(tq_test_bank(shared_cache, table, 1, outputs, "device_local_weight"));
            const auto device_input =
                ((cuda::arange(width, gpu).remainder(31) - 15) * .01).to(tensor::kFloat16).reshape({1, width});
            const auto expected = routed_reference(device_input);
            for (int index : {execution.device.index, 1, execution.device.index, 1}) {
                const tensor::Device target(tensor::kCUDA, index);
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
} // namespace tyloi::cuda::test::runtime_state
