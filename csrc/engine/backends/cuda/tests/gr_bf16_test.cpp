#include "engine/backends/cuda/kernels/projection/dense.h"
#include "engine/backends/cuda/ops/projection/quant_linear.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/ffn/experts/shared_gate.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/ops/residual.h"
#include <cmath>
#include <iostream>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <utility>
#include <vector>

namespace {
template <class Forward, class Release = void (*)()>
void capture_window(tyloi::cuda::DecodeWindow& window, Forward&& forward, Release release = +[] {}) {
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            forward();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (!warm)
            break;
        release();
        recording->release_warm_outputs();
        recording->pause();
        recording->resume();
    }
    recording->complete();
}

tyloi::ops::Residual make_residual(const ::tyloi::DenseTensor& norm, const ::tyloi::DenseTensor& down,
                                   const ::tyloi::DenseTensor& up, const ::tyloi::DenseTensor& injection,
                                   int64_t streams) {
    return tyloi::ops::Residual({norm, down, up, injection},
                                {norm.size(0) / streams, streams, 1e-6, false, norm.device()});
}

std::vector<::tyloi::DenseTensor> residual_outputs(const tyloi::ops::Residual& layer, const ::tyloi::DenseTensor& input,
                                                   const ::tyloi::DenseTensor& branch,
                                                   const ::tyloi::DenseTensor& prior) {
    auto output = branch.defined() ? layer.pre_after(branch, input, prior) : layer.pre(input);
    return {std::move(output.mixed.dense()), std::move(output.residual.dense()), std::move(output.gate.dense())};
}

::tyloi::DenseTensor pattern(int64_t count, float phase) {
    auto x = ::tyloi::cuda::empty({count}, ::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
    for (int64_t i = 0; i < count; ++i)
        x.data_ptr<float>()[i] = std::sin(float(i) * .17f + phase) * .08f;
    return x.to(::tyloi::kCUDA);
}
void check_prefill(int width, int outputs, int rows, bool strided) {
    auto x = pattern(int64_t(rows) * width + 1, .21f).narrow(0, 1, int64_t(rows) * width).reshape({1, rows, width});
    auto w = pattern(int64_t(outputs) * width + 1, .43f)
                 .to(::tyloi::kBFloat16)
                 .narrow(0, 1, int64_t(outputs) * width)
                 .reshape({outputs, width});
    if (strided) {
        x = x.transpose(1, 2).contiguous().transpose(1, 2);
        w = w.transpose(0, 1).contiguous().transpose(0, 1);
    }
    auto actual = try_gr_bf16_prefill_projection_cuda(x, w);
    int major = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device()));
    const auto* setting = tyloi::cuda::env_lookup("TYLOINFER_GR_PREFILL_BF16");
    if (major < 8 || (setting && setting[0] == '0')) {
        if (actual.defined())
            throw std::runtime_error("BF16 GR prefill ignored the capability/explicit override");
        return;
    }
    if (!actual.defined() || actual.scalar_type() != ::tyloi::kFloat32)
        throw std::runtime_error("BF16 GR prefill rejected a valid tensor or rounded its FP32 output");
    auto source = x.to(::tyloi::kBFloat16).to(::tyloi::kFloat32).contiguous().cpu();
    auto weight = w.to(::tyloi::kFloat32).contiguous().cpu(), values = actual.cpu();
    for (int m = 0; m < rows; ++m)
        for (int n = 0; n < outputs; ++n) {
            double expected = 0, magnitude = 0;
            for (int k = 0; k < width; ++k) {
                const double term =
                    double(source.data_ptr<float>()[m * width + k]) * weight.data_ptr<float>()[n * width + k];
                expected += term;
                magnitude += std::abs(term);
            }
            const float got = values.data_ptr<float>()[m * outputs + n];
            if (!std::isfinite(got) || std::abs(got - expected) > magnitude * 2e-5 + 1e-6)
                throw std::runtime_error("BF16 GR prefill differs from Strata-precision CPU dot at [" +
                                         std::to_string(m) + "," + std::to_string(n) + "]: " + std::to_string(got) +
                                         " vs " + std::to_string(expected));
        }
}
void check_dense(int width, int outputs, int rows, ::tyloi::ScalarType dtype, int offset = 1) {
    auto x = pattern(int64_t(rows) * width + offset, .27f)
                 .to(dtype)
                 .narrow(0, offset, int64_t(rows) * width)
                 .reshape({1, rows, width});
    auto weight = pattern(int64_t(outputs) * width + offset, .59f)
                      .to(::tyloi::kBFloat16)
                      .narrow(0, offset, int64_t(outputs) * width)
                      .reshape({outputs, width});
    const auto actual = try_dense_bf16_projection_cuda(x, weight);
    if (!actual.defined() ||
        actual.scalar_type() != (dtype == ::tyloi::kFloat32 ? ::tyloi::kFloat32 : ::tyloi::kFloat16))
        throw std::runtime_error("BF16 dense projection rejected a window or changed its output precision");
    const auto source = x.to(::tyloi::kBFloat16).to(::tyloi::kFloat32).cpu();
    const auto weights = weight.to(::tyloi::kFloat32).cpu(), values = actual.to(::tyloi::kFloat32).cpu();
    for (int m = 0; m < rows; ++m)
        for (int n = 0; n < outputs; ++n) {
            double sum = 0, magnitude = 0;
            for (int k = 0; k < width; ++k) {
                const double v =
                    double(source.data_ptr<float>()[m * width + k]) * weights.data_ptr<float>()[n * width + k];
                sum += v;
                magnitude += std::abs(v);
            }
            if (std::abs(values.data_ptr<float>()[m * outputs + n] - sum) > .004 * magnitude + 1e-6)
                throw std::runtime_error("BF16 dense projection differs from rounded-input CPU dot");
        }
    if ((actual.to(::tyloi::kBFloat16).to(::tyloi::kFloat32) - actual.to(::tyloi::kFloat32))
            .abs()
            .max()
            .item<float>() != 0)
        throw std::runtime_error("BF16 dense projection skipped its original BF16 output rounding");
    const auto integrated = dense_projection(x, weight);
    if ((integrated.to(::tyloi::kFloat32) - actual.to(::tyloi::kFloat32)).abs().max().item<float>() != 0)
        throw std::runtime_error("BF16 dense projection was not integrated into the common adapter");
    const auto subset = weight.narrow(0, 1, outputs - 1);
    const std::array<::tyloi::Tensor, 3> group{::tyloi::Tensor(weight), {}, ::tyloi::Tensor(subset)};
    std::array<::tyloi::DenseTensor, 3> grouped;
    if (!try_dense_bf16_projection_group_cuda(x, group, grouped) || grouped[1].defined() ||
        (grouped[0].to(::tyloi::kFloat32) - actual.to(::tyloi::kFloat32)).abs().max().item<float>() != 0 ||
        (grouped[2].to(::tyloi::kFloat32) - actual.narrow(-1, 1, outputs - 1).to(::tyloi::kFloat32))
                .abs()
                .max()
                .item<float>() != 0)
        throw std::runtime_error("BF16 grouped projection changed a projection or wrote an unused slot");
    for (int m = 0; m < rows; ++m) {
        const auto single = try_dense_bf16_projection_cuda(x.narrow(1, m, 1), weight);
        if ((single.to(::tyloi::kFloat32) - actual.narrow(1, m, 1).to(::tyloi::kFloat32)).abs().max().item<float>() !=
            0)
            throw std::runtime_error("BF16 dense projection changed a token when grouped with other tokens");
    }
}
void check_prefill_mix(int hidden, int rank, int streams, int rows, bool strided, bool graph = false) {
    auto input = pattern(int64_t(rows) * rank + 1, .17f).narrow(0, 1, int64_t(rows) * rank).reshape({1, rows, rank});
    auto weight = pattern(int64_t(hidden) * streams * rank + 1, .31f)
                      .to(::tyloi::kBFloat16)
                      .narrow(0, 1, int64_t(hidden) * streams * rank)
                      .reshape({hidden * streams, rank});
    auto norm = pattern(int64_t(rows) * hidden * streams + 1, .53f)
                    .narrow(0, 1, int64_t(rows) * hidden * streams)
                    .reshape({1, rows, hidden * streams});
    if (strided) {
        input = input.transpose(1, 2).contiguous().transpose(1, 2);
        weight = weight.transpose(0, 1).contiguous().transpose(0, 1);
        norm = norm.transpose(1, 2).contiguous().transpose(1, 2);
    }
    for (bool half : {false, true}) {
        const auto normalized = half ? norm.to(::tyloi::kFloat16) : norm;
        const auto compute = [&] { return try_gr_bf16_up_mix_cuda(input, normalized, weight, streams); };
        auto output = compute();
        int major = 0;
        TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, input.get_device()));
        const auto* setting = tyloi::cuda::env_lookup("TYLOINFER_GR_PREFILL_BF16");
        if (major < 8 || (setting && setting[0] == '0')) {
            if (output.defined())
                throw std::runtime_error("BF16 GR prefill mix ignored capability/explicit disable");
            continue;
        }
        const auto compare = [&](const ::tyloi::DenseTensor& actual) {
            const auto projected = try_gr_bf16_prefill_projection_cuda(input, weight);
            const auto expected = mfq_qwen4_exp::gated_residual_mix(projected, normalized.contiguous(), streams);
            if (!actual.defined() || actual.scalar_type() != ::tyloi::kFloat32 || actual.sizes() != expected.sizes())
                throw std::runtime_error("BF16 GR prefill mix rejected valid shape or changed output dtype");
            const auto error = (actual - expected).abs().max().item<float>();
            const auto scale = normalized.abs().max().item<float>();
            if (!std::isfinite(error) || error > scale * 2e-5f + 1e-7f)
                throw std::runtime_error("BF16 GR prefill fused projection/mix differs from independent GEMM/mix");
        };
        compare(output);
        if (graph) {
            const auto context = tyloi::cuda::default_context(input.get_device());
            context->begin_graph_pool(mfq_current_cuda_stream());
            struct PoolEnd {
                std::shared_ptr<tyloi::cuda::Context> context;
                ~PoolEnd() { context->end_graph_pool(mfq_current_cuda_stream()); }
            } pool_end{context};
            tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
            capture_window(window, [&] { output = compute(); });
            for (float value : {.001f, -.007f}) {
                input.fill_(value);
                window.run();
                compare(output);
            }
        }
    }
}
std::vector<::tyloi::DenseTensor>
prefill_read_reference(const ::tyloi::DenseTensor& input, const ::tyloi::DenseTensor& norm,
                       const ::tyloi::DenseTensor& down, const ::tyloi::DenseTensor& up,
                       const ::tyloi::DenseTensor& injection, int streams, const ::tyloi::DenseTensor& branch = {},
                       const ::tyloi::DenseTensor& prior = {}) {
    ::tyloi::DenseTensor updated = input, normalized;
    if (branch.defined()) {
        auto p = mfq_qwen4_exp::gated_residual_post_norm(branch, input, prior, norm, streams, 1e-6);
        updated = p[0];
        normalized = p[1];
    } else
        normalized = mfq_qwen4_exp::grouped_rms_norm(input, norm, input.size(-1) / streams, 1e-6);
    const auto project = [](const ::tyloi::DenseTensor& x, const ::tyloi::DenseTensor& w) {
        if (auto result = try_gr_bf16_prefill_projection_cuda(x, w); result.defined())
            return result;
        return ::tyloi::cuda::matmul(x.to(::tyloi::kFloat32), w.transpose(0, 1).to(::tyloi::kFloat32));
    };
    auto low = mfq_qwen4_exp::gated_residual_bottleneck(project(normalized, down), streams);
    auto mixed = mfq_qwen4_exp::gated_residual_mix(project(low, up), normalized, streams);
    return {mixed, updated, mfq_qwen4_exp::gated_residual_injection(project(normalized, injection), streams)};
}
void check_prefill_read(int hidden, int rank, int streams, int rows, bool after, bool strided, bool graph = false,
                        int types = 3) {
    const int width = hidden * streams;
    auto input = pattern(int64_t(rows) * width + 1, .17f).narrow(0, 1, int64_t(rows) * width).reshape({1, rows, width});
    if (!(types & 2))
        input = input.to(::tyloi::kFloat16);
    auto norm = pattern(width, .23f);
    const auto matrix = [&](int n, int k, float phase) {
        return pattern(int64_t(n) * k + 1, phase).to(::tyloi::kBFloat16).narrow(0, 1, int64_t(n) * k).reshape({n, k});
    };
    auto down = matrix(rank, width, .31f), up = matrix(width, rank, .43f), injection = matrix(streams, width, .59f);
    auto branch = after ? pattern(int64_t(rows) * hidden, .67f)
                              .to(types & 4 ? ::tyloi::kFloat32 : ::tyloi::kFloat16)
                              .reshape({1, rows, hidden})
                        : ::tyloi::DenseTensor{};
    auto prior = after ? pattern(int64_t(rows) * streams, .71f)
                             .to(types & 1 ? ::tyloi::kFloat32 : ::tyloi::kFloat16)
                             .reshape({1, rows, streams})
                       : ::tyloi::DenseTensor{};
    if (strided) {
        input = input.transpose(1, 2).contiguous().transpose(1, 2);
        down = down.transpose(0, 1).contiguous().transpose(0, 1);
        up = up.transpose(0, 1).contiguous().transpose(0, 1);
    }
    const auto layer = make_residual(norm, down, up, injection, streams);
    const auto compute = [&] { return residual_outputs(layer, input, branch, prior); };
    auto actual = compute();
    const auto compare = [&](const auto& values) {
        const auto expected = prefill_read_reference(input, norm, down, up, injection, streams, branch, prior);
        if (values.size() != 3)
            throw std::runtime_error("GR prefill did not produce three outputs");
        for (int i = 0; i < 3; ++i) {
            if (values[i].sizes() != expected[i].sizes() || values[i].scalar_type() != expected[i].scalar_type())
                throw std::runtime_error("GR prefill changed output shape/dtype");
            const auto error = (values[i] - expected[i]).abs().max().template item<float>();
            const auto scale = expected[i].abs().max().template item<float>();
            if (!std::isfinite(error) || error > (i == 1 ? 0.f : scale * 1e-4f + 2e-6f))
                throw std::runtime_error("GR prefill mismatch: output=" + std::to_string(i) +
                                         " rows=" + std::to_string(rows) + " hidden=" + std::to_string(hidden) +
                                         " rank=" + std::to_string(rank) + " streams=" + std::to_string(streams) +
                                         " types=" + std::to_string(types) + " error=" + std::to_string(error) +
                                         " scale=" + std::to_string(scale));
        }
    };
    compare(actual);
    if (graph) {
        const auto context = tyloi::cuda::default_context(input.get_device());
        context->begin_graph_pool(mfq_current_cuda_stream());
        struct PoolEnd {
            std::shared_ptr<tyloi::cuda::Context> context;
            ~PoolEnd() { context->end_graph_pool(mfq_current_cuda_stream()); }
        } pool_end{context};
        tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
        capture_window(window, [&] { actual = compute(); });
        for (float value : {0.f, -.007f}) {
            input.fill_(value);
            window.run();
            compare(actual);
        }
    }
    norm.fill_(-1);
    actual = compute();
    if (actual[0].abs().max().item<float>() != 0 || (actual[2] - 1).abs().max().item<float>() != 0)
        throw std::runtime_error("GR prefill lost norm offset/zero projection identity");
}
void check_shared_gate_multiply(int width, int rows, ::tyloi::ScalarType input_type, ::tyloi::ScalarType expert_type,
                                bool graph, int output_width = 259) {
    auto x = pattern(int64_t(rows) * width + 1, .29f)
                 .to(input_type)
                 .narrow(0, 1, int64_t(rows) * width)
                 .reshape({rows, width});
    auto weight = pattern(width + 1, .57f).narrow(0, 1, width).reshape({1, width});
    auto expert = pattern(int64_t(rows) * output_width + 1, .41f)
                      .to(expert_type)
                      .narrow(0, 1, int64_t(rows) * output_width)
                      .reshape({rows, output_width});
    const auto compute = [&] {
        auto result = try_shared_gate_multiply_cuda(x, weight, expert);
        if (!result || result->scalar_type() != ::tyloi::kFloat32 || result->sizes() != expert.sizes())
            throw std::runtime_error("FP32 shared gate scaling changed its dtype/shape or rejected a valid case");
        return *result;
    };
    const auto compare = [&](const ::tyloi::DenseTensor& actual) {
        const auto reference = ::tyloi::cuda::sigmoid(dense_projection(x, weight)) * expert;
        if (reference.scalar_type() != ::tyloi::kFloat32)
            throw std::runtime_error("Shared gate FP32 reference precision changed");
        const auto error = (actual - reference).abs().max().item<float>();
        if (!std::isfinite(error) || error > 2e-6f)
            throw std::runtime_error("FP32 shared gate scaling exceeded float-addition allowance");
    };
    compare(compute());
    if (graph) {
        const auto context = tyloi::cuda::default_context(x.get_device());
        context->begin_graph_pool(mfq_current_cuda_stream());
        struct PoolEnd {
            std::shared_ptr<tyloi::cuda::Context> context;
            ~PoolEnd() { context->end_graph_pool(mfq_current_cuda_stream()); }
        } pool_end{context};
        ::tyloi::DenseTensor actual;
        tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
        capture_window(window, [&] { actual = compute(); }, [&] { actual = {}; });
        for (float value : {.01f, -.07f, 100.f}) {
            x.fill_(value);
            expert.fill_(value * .001f);
            window.run();
            compare(actual);
        }
    }
    for (float sign : {-1.f, 1.f}) {
        x.fill_(100.f);
        weight.fill_(sign * 100.f);
        compare(compute());
    }
    if (rows <= 6 && input_type == ::tyloi::kFloat16 && expert_type == ::tyloi::kFloat16) {
        const auto bf16 = weight.to(::tyloi::kBFloat16);
        const auto gate = try_shared_gate_sigmoid_cuda(x, bf16);
        const auto scaled = try_shared_gate_multiply_cuda(x, bf16, expert);
        if (!gate || !scaled || scaled->scalar_type() != ::tyloi::kFloat16 ||
            (*scaled - (*gate * expert)).abs().max().item<float>() != 0.f)
            throw std::runtime_error("fused BF16 shared gate changed its FP16 output");
    }
    if (try_shared_gate_multiply_cuda(x, weight.to(::tyloi::kFloat16), expert) ||
        try_shared_gate_multiply_cuda(x, weight, expert.narrow(0, 0, rows - 1)) ||
        (rows > 1 && try_shared_gate_multiply_cuda(x, weight, expert.narrow(1, 0, 257))))
        throw std::runtime_error("FP32 shared gate accepted incompatible weight, row count or strided expert output");
}
void check_shared_gate(int width, int rows, bool graph) {
    auto x = pattern(int64_t(rows) * width + 1, .29f)
                 .to(::tyloi::kFloat16)
                 .narrow(0, 1, int64_t(rows) * width)
                 .reshape({rows, width});
    auto weight = pattern(width + 1, .57f).to(::tyloi::kBFloat16).narrow(0, 1, width).reshape({1, width});
    const auto compute = [&] {
        const auto result = try_shared_gate_sigmoid_cuda(x, weight);
        if (!result || result->scalar_type() != ::tyloi::kFloat16 ||
            result->sizes().vec() != std::vector<int64_t>({rows, 1}))
            throw std::runtime_error("shared gate fusion rejected arbitrary width/rows or changed output precision");
        return *result;
    };
    const auto compare = [&](const ::tyloi::DenseTensor& actual) {
        const auto reference = ::tyloi::cuda::sigmoid(dense_projection(x, weight));
        const auto error = (actual.to(::tyloi::kFloat32) - reference.to(::tyloi::kFloat32)).abs().max().item<float>();
        // Small windows use the dense adapter's identical dot/reduction tree.
        // Larger rows use BLAS there; the fused dot has the same precision.
        if (!std::isfinite(error) || error > (rows <= 6 ? 0.f : .002f))
            throw std::runtime_error("shared gate fusion differs from dense projection and sigmoid");
    };
    compare(compute());
    if (graph) {
        const auto context = tyloi::cuda::default_context(x.get_device());
        context->begin_graph_pool(mfq_current_cuda_stream());
        struct PoolEnd {
            std::shared_ptr<tyloi::cuda::Context> context;
            ~PoolEnd() { context->end_graph_pool(mfq_current_cuda_stream()); }
        } pool_end{context};
        ::tyloi::DenseTensor actual;
        tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
        capture_window(window, [&] { actual = compute(); }, [&] { actual = {}; });
        for (float value : {.01f, -.07f, 100.f}) {
            x.fill_(value);
            window.run();
            compare(actual);
        }
    }
    for (float sign : {-1.f, 1.f}) {
        x.fill_(100.f);
        weight.fill_(sign * 100.f);
        compare(compute());
    }
    if (try_shared_gate_sigmoid_cuda(x.to(::tyloi::kFloat32), weight))
        throw std::runtime_error("shared gate fusion accepted an unsupported activation precision");
}
void check(int hidden, int rank, int streams, int rows, ::tyloi::ScalarType type, bool unaligned) {
    const int width = hidden * streams, offset = int(unaligned);
    auto input = pattern(int64_t(rows) * width + offset, .1f)
                     .to(type)
                     .narrow(0, offset, int64_t(rows) * width)
                     .reshape({1, rows, width});
    auto down = pattern(int64_t(rank) * width + offset, .3f)
                    .to(::tyloi::kBFloat16)
                    .narrow(0, offset, int64_t(rank) * width)
                    .reshape({rank, width});
    auto up = pattern(int64_t(width) * rank + offset, .7f)
                  .to(::tyloi::kBFloat16)
                  .narrow(0, offset, int64_t(width) * rank)
                  .reshape({width, rank});
    auto low = try_gr_bf16_down_cuda(input, down, streams);
    if (!low.defined())
        throw std::runtime_error("generic BF16 residual Down rejected a valid shape");
    const auto x = input.to(::tyloi::kFloat32).cpu(), w = down.to(::tyloi::kFloat32).cpu(), actual_low = low.cpu();
    for (int m = 0; m < rows; ++m)
        for (int r = 0; r < rank; ++r) {
            double sum = 0;
            for (int k = 0; k < width; ++k)
                sum += double(w.data_ptr<float>()[r * width + k]) * x.data_ptr<float>()[m * width + k];
            sum /= streams;
            const auto expected = sum / (1 + std::exp(-sum));
            if (std::abs(actual_low.data_ptr<float>()[m * rank + r] - expected) > 2e-5 * (1 + std::abs(expected)))
                throw std::runtime_error("generic BF16 residual Down differs from CPU projection and SiLU");
        }
    auto output = try_gr_bf16_up_mix_cuda(low, input, up, streams);
    if (!output.defined())
        throw std::runtime_error("generic BF16 residual Up rejected a valid shape");
    const auto v = up.to(::tyloi::kFloat32).cpu(), actual = output.cpu();
    for (int m = 0; m < rows; ++m)
        for (int h = 0; h < hidden; ++h) {
            double expected = 0;
            for (int s = 0; s < streams; ++s) {
                double sum = 0;
                for (int r = 0; r < rank; ++r)
                    sum += double(v.data_ptr<float>()[(s * hidden + h) * rank + r]) *
                           actual_low.data_ptr<float>()[m * rank + r];
                expected += x.data_ptr<float>()[m * width + s * hidden + h] / (1 + std::exp(-sum));
            }
            expected /= streams;
            if (std::abs(actual.data_ptr<float>()[m * hidden + h] - expected) > 2e-5 * (1 + std::abs(expected)))
                throw std::runtime_error("generic BF16 residual Up differs from CPU projection and stream mix");
        }
}
void check_combined(int hidden, int rank, int streams, int rows, ::tyloi::ScalarType type, bool after, bool graph) {
    const int width = hidden * streams;
    auto x = pattern(int64_t(rows) * width, .1f).to(type).reshape({1, rows, width});
    const auto norm = pattern(width, .2f),
               down = pattern(int64_t(rank) * width, .3f).to(::tyloi::kBFloat16).reshape({rank, width});
    const auto up = pattern(int64_t(width) * rank, .4f).to(::tyloi::kBFloat16).reshape({width, rank});
    const auto inject = pattern(int64_t(streams) * width, .5f).to(::tyloi::kBFloat16).reshape({streams, width});
    ::tyloi::DenseTensor branch, prior;
    if (after) {
        branch = pattern(int64_t(rows) * hidden, .7f).to(::tyloi::kFloat16).reshape({1, rows, hidden});
        prior = pattern(int64_t(rows) * streams, .9f).to(type).reshape({1, rows, streams});
    }
    const auto reference = [&] {
        auto residual = after ? mfq_qwen4_exp::gated_residual_post(branch, x, prior, streams) : x;
        return mfq_qwen4_exp::gated_residual_pre(residual, norm, down, up, inject, hidden, streams, 1e-6);
    };
    const auto compare = [&](const std::vector<::tyloi::DenseTensor>& actual) {
        if (actual.size() != 3)
            throw std::runtime_error("combined BF16 GR rejected valid inputs");
        const auto expected = reference();
        for (int i = 0; i < 3; ++i) {
            const auto error =
                (actual[i].to(::tyloi::kFloat32) - expected[i].to(::tyloi::kFloat32)).abs().max().item<float>();
            const auto scale = expected[i].to(::tyloi::kFloat32).abs().max().item<float>();
            if (!std::isfinite(error) || error > 2e-5f * (1.f + scale))
                throw std::runtime_error("combined BF16 GR differs from independent norm/projections/post");
        }
    };
    const auto layer = make_residual(norm, down, up, inject, streams);
    const auto compute = [&] { return residual_outputs(layer, x, branch, prior); };
    compare(compute());
    if (graph) {
        const auto context = tyloi::cuda::default_context(x.get_device());
        context->begin_graph_pool(mfq_current_cuda_stream());
        struct PoolEnd {
            std::shared_ptr<tyloi::cuda::Context> context;
            ~PoolEnd() { context->end_graph_pool(mfq_current_cuda_stream()); }
        } pool_end{context};
        std::vector<::tyloi::DenseTensor> actual;
        tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
        capture_window(window, [&] { actual = compute(); }, [&] { actual.clear(); });
        for (float value : {.01f, -.07f}) {
            x.fill_(value);
            if (after)
                branch.fill_(value * 2);
            window.run();
            compare(actual);
        }
    }
}
void check_post_mixed(int hidden, int streams, int rows, int mode, bool graph = false) {
    auto branch = pattern(int64_t(rows) * hidden, .17f)
                      .to(mode & 4 ? ::tyloi::kFloat32 : ::tyloi::kFloat16)
                      .reshape({1, rows, hidden});
    auto residual = pattern(int64_t(rows) * hidden * streams, .31f)
                        .to(mode & 2 ? ::tyloi::kFloat32 : ::tyloi::kFloat16)
                        .reshape({1, rows, hidden * streams});
    auto injection = pattern(int64_t(rows) * streams, .53f)
                         .to(mode & 1 ? ::tyloi::kFloat32 : ::tyloi::kFloat16)
                         .reshape({1, rows, streams});
    const auto reference = [&] {
        return residual + (branch.unsqueeze(-2) * injection.unsqueeze(-1)).reshape(residual.sizes());
    };
    const auto compare = [&](const ::tyloi::DenseTensor& actual, const ::tyloi::DenseTensor& expected) {
        if (actual.sizes() != expected.sizes() || actual.scalar_type() != expected.scalar_type())
            throw std::runtime_error("mixed GR residual post changed shape/dtype");
        auto a = actual.contiguous().cpu(), b = expected.contiguous().cpu();
        if (std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()))
            throw std::runtime_error("mixed GR residual post changed product/add rounding");
    };
    compare(mfq_qwen4_exp::gated_residual_post(branch, residual, injection, streams), reference());
    auto destination = ::tyloi::cuda::empty_like(reference());
    if (!mfq_qwen4_exp::try_gated_residual_post_out(branch, residual, injection, destination, streams))
        throw std::runtime_error("mixed GR residual post rejected compatible destination");
    compare(destination, reference());
    auto saved = residual.clone();
    const auto expected = reference();
    const bool inplace = mfq_qwen4_exp::try_gated_residual_post_out(branch, residual, injection, residual, streams);
    if (residual.scalar_type() == expected.scalar_type()) {
        if (!inplace)
            throw std::runtime_error("mixed GR residual post rejected exact alias");
        compare(residual, expected);
    } else {
        if (inplace)
            throw std::runtime_error("mixed GR residual post wrote to an incompatible output dtype");
        compare(residual, saved);
    }
    residual.copy_(saved);
    if (graph) {
        const auto context = tyloi::cuda::default_context(residual.get_device());
        context->begin_graph_pool(mfq_current_cuda_stream());
        struct PoolEnd {
            std::shared_ptr<tyloi::cuda::Context> context;
            ~PoolEnd() { context->end_graph_pool(mfq_current_cuda_stream()); }
        } pool_end{context};
        ::tyloi::DenseTensor output;
        tyloi::cuda::DecodeWindow window(mfq_current_cuda_stream());
        capture_window(window,
                       [&] { output = mfq_qwen4_exp::gated_residual_post(branch, residual, injection, streams); });
        for (float value : {.007f, -.003f}) {
            branch.fill_(value);
            window.run();
            compare(output, reference());
        }
    }
}
void check_post_alias_rejection() {
    auto storage = pattern(4 * 37 * 3 + 1, .17f);
    auto out = storage.narrow(0, 0, 4 * 37 * 3).reshape({1, 4, 37 * 3});
    auto branch = storage.narrow(0, 0, 4 * 37).reshape({1, 4, 37});
    auto residual = pattern(4 * 37 * 3, .31f).reshape({1, 4, 37 * 3});
    auto injection = pattern(4 * 3, .53f).reshape({1, 4, 3});
    if (mfq_qwen4_exp::try_gated_residual_post_out(branch, residual, injection, out, 3))
        throw std::runtime_error("GR post accepted branch/output overlap");
    branch = pattern(4 * 37, .17f).reshape({1, 4, 37});
    injection = storage.narrow(0, 0, 4 * 3).reshape({1, 4, 3});
    if (mfq_qwen4_exp::try_gated_residual_post_out(branch, residual, injection, out, 3))
        throw std::runtime_error("GR post accepted injection/output overlap");
    injection = pattern(4 * 3, .53f).reshape({1, 4, 3});
    residual = out;
    out = storage.narrow(0, 1, 4 * 37 * 3).reshape({1, 4, 37 * 3});
    if (mfq_qwen4_exp::try_gated_residual_post_out(branch, residual, injection, out, 3))
        throw std::runtime_error("GR post accepted shifted residual/output overlap");
}
} // namespace
int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    try {
        const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
        tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
        auto scope = executor.enter();
        std::cout << std::unitbuf;
        if (argc == 2 && std::string(argv[1]) == "--post-mixed-check") {
            for (int mode = 0; mode < 8; ++mode) {
                check_post_mixed(37, 5, 4, mode, mode == 3);
                check_post_mixed(129, 3, 133, mode);
                check_post_mixed(768, 3, 137, mode);
            }
            check_post_mixed(2560, 4, 4, 3);
            check_post_alias_rejection();
            std::cout << "GR post all8 dtype modes/bit-exact product rounding/exact-alias/overlap-rejection/changed "
                         "graphs PASS\n";
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--prefill-read-check") {
            check_prefill_read(37, 35, 5, 33, false, true);
            check_prefill_read(65, 47, 1, 129, true, false, true);
            check_prefill_read(127, 96, 3, 137, false, false);
            check_prefill_read(129, 128, 17, 35, false, false);
            check_prefill_read(29, 7, 3, 67, false, false);
            check_prefill_read(2560, 320, 4, 133, true, false);
            for (int types = 1; types < 8; ++types)
                check_prefill_read(37, 35, 3, 33, true, false, false, types);
            std::cout << "BF16 GR prefill reference/FP32 injection/narrow rank/arbitrary streams/views/graphs PASS\n";
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--prefill-mix-check") {
            check_prefill_mix(37, 35, 5, 33, true);
            check_prefill_mix(65, 47, 1, 129, false, true);
            check_prefill_mix(127, 96, 3, 137, false);
            check_prefill_mix(129, 128, 7, 257, false);
            check_prefill_mix(2560, 320, 4, 133, false);
            std::cout << "BF16 GR prefill up/mix arbitrary streams/tails/offsets/views/changed graphs PASS\n";
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--shared-gate-multiply-check") {
            for (int width : {1, 127, 257, 2560, 4097, 8193})
                for (int rows : {1, 2, 3, 4, 6, 8, 32, 97})
                    for (auto input : {::tyloi::kFloat16, ::tyloi::kFloat32})
                        for (auto expert : {::tyloi::kFloat16, ::tyloi::kFloat32})
                            check_shared_gate_multiply(width, rows, input, expert,
                                                       (width == 257 && rows == 4) || (width == 2560 && rows == 4) ||
                                                           (width == 4097 && (rows == 2 || rows == 32)));
            for (int width : {2048, 4097})
                for (int rows : {1, 2, 8, 32})
                    for (auto input : {::tyloi::kFloat16, ::tyloi::kFloat32})
                        for (auto expert : {::tyloi::kFloat16, ::tyloi::kFloat32})
                            check_shared_gate_multiply(width, rows, input, expert, true, width + 3);
            std::cout << "FP32 shared gate224cases+changinggraphs+overflow/views/precision checks PASS\n";
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--shared-gate-check") {
            for (int width : {1, 127, 257, 2560, 4097, 8193})
                for (int rows : {1, 2, 3, 4, 6, 8, 32, 97})
                    check_shared_gate(width, rows, width == 257 && rows == 4);
            check_shared_gate(8193, 4, true);
            std::cout << "shared gate48cases+changinggraphs+overflow/precision checks PASS\n";
            return 0;
        }
        check_prefill(129, 17, 33, true);
        check_prefill(768, 129, 97, false);
        check_prefill(10240, 320, 33, false);
        for (int rows : {1, 2, 3, 4, 5, 6})
            for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32, ::tyloi::kBFloat16})
                check_dense(257, 17, rows, dtype);
        check_dense(2560, 513, 4, ::tyloi::kFloat16);
        check_dense(2560, 48, 2, ::tyloi::kFloat32);
        check_dense(2560, 48, 1, ::tyloi::kFloat16, 0);
        if (try_dense_bf16_projection_cuda(pattern(8 * 2560, .1f).reshape({8, 2560}),
                                           pattern(48 * 2560, .2f).to(::tyloi::kBFloat16).reshape({48, 2560}))
                .defined())
            throw std::runtime_error("BF16 dense dot replaced the existing larger-window GEMM");
        for (int rows : {1, 2, 3, 4, 5, 6})
            for (auto type : {::tyloi::kFloat16, ::tyloi::kFloat32}) {
                check(37, 35, 5, rows, type, true);
                check(64, 48, 3, rows, type, false);
                check_combined(37, 35, 5, rows, type, false, false);
                check_combined(64, 48, 3, rows, type, true, false);
            }
        check(2560, 320, 4, 1, ::tyloi::kFloat32, false);
        check_combined(2560, 320, 4, 1, ::tyloi::kFloat32, false, true);
        check_combined(2560, 320, 4, 4, ::tyloi::kFloat32, true, true);
        std::cout << "BF16 residual projections: row reuse, arbitrary streams, tails, unaligned views and combined "
                     "graph replay passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
