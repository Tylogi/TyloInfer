#include "decode_window_cases.h"
#include "tensor_comparison.h"

#include "capture_fixture.h"
#include "attention_window_fixture.h"
#include "execution_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/models/source/model.h"
#include "attention_runtime_fixture.h"
#include "engine/backends/cuda/ops/attention/gdn/launch.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/norm/rms.h"

#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>

namespace tyloi::cuda::test::decode_window_gdn {
namespace tb = ::tyloi::cuda;
using namespace ::tyloi;
using namespace ::tyloi::cuda;
using namespace ::tyloi::models::qwen4_exp;
using ::tyloi::cuda::test::gdn_weights;
using ::tyloi::cuda::test::GdnFixture;
using ::tyloi::cuda::test::attention_window::Cell;
using ::tyloi::cuda::test::attention_window::data;
using ::tyloi::cuda::test::attention_window::equal;
using ::tyloi::cuda::test::attention_window::linear;

tensor::DenseTensor composed_gdn_output(const tensor::DenseTensor& attended, const tensor::DenseTensor& projection,
                                        const tensor::DenseTensor& weight, double eps, bool silu_gate,
                                        bool output_half) {
    const auto batch = attended.size(0), heads = attended.size(1), tokens = attended.size(2), width = attended.size(3);
    // Evaluate the sigmoid in FP32 before changing the physical layout.
    auto z = projection.reshape({batch, tokens, heads, width}).to(tensor::kFloat32);
    auto gate = tb::sigmoid(z);
    if (silu_gate)
        gate = z * gate;
    auto normalized = attention_ops::rms_norm(attended, weight, eps) * gate.permute({0, 2, 1, 3});
    return normalized.permute({0, 2, 1, 3})
        .reshape({batch, tokens, heads * width})
        .to(output_half ? tensor::kFloat16 : tensor::kFloat32);
}
void gdn_output_case() {
    int cases = 0;
    for (int width : {17, 32, 64, 128, 129, 320})
        for (int tokens : {1, 3, 8, 35})
            for (auto gate_dtype : {tensor::kFloat16, tensor::kFloat32})
                for (bool silu : {false, true})
                    for (bool half : {false, true}) {
                        const int batch = tokens == 3 ? 2 : 1, heads = 48;
                        auto attended = data({batch, heads, tokens, width}, 132, .17f).to(tensor::kFloat32);
                        auto projection = data({batch, tokens, heads * width}, 133, 88.f).to(gate_dtype);
                        auto weight = data({width}, 134, 1.3f).to(tensor::kFloat32);
                        const double eps = half ? 1e-6 : 0.013456789123;
                        auto output = gdn_rms_norm_gate_cuda(attended, projection, weight, eps, silu, half);
                        equal(output, composed_gdn_output(attended, projection, weight, eps, silu, half),
                              "GDN fused RMSNorm/gate/layout", 0, 0);
                        if (output.scalar_type() != (half ? tensor::kFloat16 : tensor::kFloat32) ||
                            !output.is_contiguous())
                            throw std::runtime_error("GDN fused output dtype/layout changed");
                        ++cases;
                    }
    for (int tokens : {1, 3, 8})
        for (auto dtype : {tensor::kFloat16, tensor::kFloat32}) {
            auto attended = data({1, 48, tokens, 128}, 141, .00013f).to(tensor::kFloat32);
            auto projection = data({1, tokens, 48 * 128}, 142, 14.f).to(dtype);
            auto weight = data({128}, 143, 1.1f).to(tensor::kFloat32);
            tensor::DenseTensor output;
            DecodeWindow window(mfq_current_cuda_stream());
            tyloi::cuda::test::capture_test_window(
                window, [&] { output = gdn_rms_norm_gate_cuda(attended, projection, weight, 1e-6, true, true); }, [] {},
                [&] { output = {}; });
            for (int replay = 0; replay < 3; ++replay) {
                attended.copy_(replay == 1 ? tb::zeros_like(attended)
                                           : data(attended.sizes().vec(), 144 + replay, replay == 2 ? .17f : .00013f)
                                                 .to(tensor::kFloat32));
                projection.copy_(data(projection.sizes().vec(), 147 + replay, 88.f).to(dtype));
                window.run();
                equal(output, composed_gdn_output(attended, projection, weight, 1e-6, true, true),
                      "GDN changing-input fused output graph", 1e-5f, 1e-3f);
                ++cases;
            }
        }
    std::cout << "GDN fused output FP32 reference cases=" << cases << " PASS\n";
}
void gdn_case(bool model_shape) {
    TestExecution execution;
    const int hidden = model_shape ? 256 : 32, d = model_shape ? 128 : 32, nk = model_shape ? 16 : 1,
              nv = model_shape ? 48 : 2;
    const int channels = (2 * nk + nv) * d;
    auto gpu = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kFloat32);
    auto weights = gdn_weights(linear(hidden, channels, 1), linear(hidden, nv * d, 2), linear(hidden, nv, 3),
                               linear(hidden, nv, 4), linear(nv * d, hidden, 5), data({channels, 4}, 6),
                               tb::zeros({nv}, gpu), tb::zeros({nv}, gpu), tb::ones({d}, gpu));
    GdnFixture actual(weights, nk, nv, d, 4, 1e-6, false), oracle(weights, nk, nv, d, 4, 1e-6, false, false);
    // Isolate recurrence layout: both sides use the same fused preparation.
    // The independent unfused oracle above still checks the complete result.
    GdnFixture row_reference(weights, nk, nv, d, 4, 1e-6, false, true, false, false, true, true);
    auto graph_scope = actual.executor.enter();
    const int prefix = model_shape ? 2 : 5;
    auto input = data({1, model_shape ? 5 : 32, hidden}, 12, .5f);
    actual.forward_chunk(input.narrow(1, 0, prefix), true);
    oracle.forward_chunk(input.narrow(1, 0, prefix), true);
    row_reference.forward_chunk(input.narrow(1, 0, prefix), true);
    equal(actual.recurrent_state(), row_reference.recurrent_state(), "GDN prefill transposed state", 0, 0);
    const auto* conv = actual.conv_state().data_ptr();
    const auto* recurrent = actual.recurrent_state().data_ptr();
    std::map<int, std::unique_ptr<Cell>> cells;
    int position = prefix;
    const std::vector<int> lengths = model_shape ? std::vector<int>{1, 1, 1} : std::vector<int>{1, 3, 8, 1, 3, 1, 3};
    for (int t : lengths) {
        auto& cell = cells[t];
        if (!cell)
            cell = std::make_unique<Cell>(t, hidden);
        cell->x.copy_(input.narrow(1, position, t));
        if (!cell->window.valid()) {
            auto saved_conv = actual.conv_state().clone(), saved_state = actual.graph_state()[1]->clone();
            tyloi::cuda::test::capture_test_window(
                cell->window, [&] { cell->output = actual.forward_chunk(cell->x, true); },
                [&] {
                    actual.graph_state()[0]->copy_(saved_conv);
                    actual.graph_state()[1]->copy_(saved_state);
                },
                [&] { cell->output = {}; });
        }
        cell->window.run();
        equal(cell->output, oracle.forward_chunk(input.narrow(1, position, t), true), "GDN changing-input graph");
        equal(cell->output, row_reference.forward_chunk(input.narrow(1, position, t), true),
              "GDN transposed recurrence output", 0, 0);
        equal(actual.recurrent_state(), row_reference.recurrent_state(), "GDN transposed recurrence state", 0, 0);
        equal(actual.conv_state(), oracle.conv_state(), "GDN convolution state");
        equal(actual.recurrent_state(), oracle.recurrent_state(), "GDN recurrent state");
        if (actual.conv_state().data_ptr() != conv || actual.recurrent_state().data_ptr() != recurrent)
            throw std::runtime_error("GDN graph changed recurrent addresses");
        position += t;
    }
    std::cout << "GDN model_shape=" << model_shape << " changing_graph=" << lengths.size()
              << " capture restore and persistent conv/recurrent addresses PASS\n";
}

void gdn_prefix_checkpoint_case() {
    TestExecution execution;
    const auto bits = [](const tensor::DenseTensor& a, const tensor::DenseTensor& b, const char* label) {
        auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
        if (!same_host_tensor(x, y))
            throw std::runtime_error(std::string(label) + " changed bytes");
    };
    int checked = 0;
    for (int width : {32, 128})
        for (int tokens : {2, 3, 4, 6})
            for (int confirmed : {1, tokens - 1}) {
                const int hidden = 32, nk = width == 128 ? 16 : 1, nv = nk * 3, channels = (2 * nk + nv) * width;
                auto gpu = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kFloat32);
                auto weights =
                    gdn_weights(linear(hidden, channels, 11), linear(hidden, nv * width, 12), linear(hidden, nv, 13),
                                linear(hidden, nv, 14), linear(nv * width, hidden, 15), data({channels, 4}, 16),
                                tb::zeros({nv}, gpu), tb::zeros({nv}, gpu), tb::ones({width}, gpu));
                GdnFixture actual(weights, nk, nv, width, 4, 1e-6, false),
                    reference(weights, nk, nv, width, 4, 1e-6, false);
                auto graph_scope = actual.executor.enter();
                auto history = data({1, 3, hidden}, 17, .4f), input = data({1, tokens, hidden}, 18, .3f);
                actual.forward_chunk(history, true);
                reference.restore_session(actual.conv_state(), *actual.graph_state()[1]);
                auto initial_conv = actual.conv_state().clone(), initial_state = actual.graph_state()[1]->clone();
                std::vector<tensor::DenseTensor> conv, state, expected_conv, expected_state;
                for (int i = 0; i < tokens - confirmed; ++i) {
                    conv.push_back(tb::empty_like(initial_conv));
                    state.push_back(tb::empty_like(initial_state));
                    expected_conv.push_back(tb::empty_like(initial_conv));
                    expected_state.push_back(tb::empty_like(initial_state));
                }
                auto expected = reference.forward_graph(input, confirmed, expected_conv, expected_state).clone();
                tensor::DenseTensor output;
                DecodeWindow window(mfq_current_cuda_stream());
                tyloi::cuda::test::capture_test_window(
                    window, [&] { output = actual.forward_graph(input, confirmed, conv, state); },
                    [&] {
                        actual.graph_state()[0]->copy_(initial_conv);
                        actual.graph_state()[1]->copy_(initial_state);
                    },
                    [&] { output = {}; });
                window.run();
                bits(output, expected, "GDN fused checkpoint output");
                bits(actual.conv_state(), reference.conv_state(), "GDN final convolution");
                bits(*actual.graph_state()[1], *reference.graph_state()[1], "GDN final recurrent state");
                for (int i = 0; i < tokens - confirmed; ++i) {
                    bits(conv[i], expected_conv[i], "GDN prefix convolution");
                    bits(state[i], expected_state[i], "GDN prefix recurrence");
                    actual.bind_graph_checkpoint(conv, state, confirmed);
                    actual.rollback(confirmed + i);
                    bits(actual.conv_state(), expected_conv[i], "GDN rejected-prefix convolution");
                    bits(*actual.graph_state()[1], expected_state[i], "GDN rejected-prefix recurrence");
                    ++checked;
                }
            }
    std::cout << "GDN fused prefix checkpoint bytes/graph/rejection checks=" << checked << " PASS\n";
}

void gdn_preparation_case() {
    int ordinary = 0, changing = 0;
    const auto bits = [](const tensor::DenseTensor& a, const tensor::DenseTensor& b, const char* label) {
        auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
        if (!same_host_tensor(x, y))
            throw std::runtime_error(std::string(label) + " dtype/shape/bytes differ");
    };
    for (int width : {32, 64, 128, 256})
        for (int batch : {1, 2})
            for (bool channel_first : {false, true})
                for (auto gate_dtype : {tensor::kFloat16, tensor::kFloat32}) {
                    const int nk = width == 128 ? 16 : 2, nv = nk * 3, dv = width == 32 ? 17 : width,
                              K = width == 64 ? 7 : 4, C = 2 * nk * width + nv * dv;
                    auto qk = data({batch, 1, 2 * nk * width}, 311, .31f), v = data({batch, 1, nv * dv}, 312, .23f);
                    auto alpha = data({batch, 1, nv * 2}, 313, 88.f).to(gate_dtype).narrow(-1, 0, nv);
                    auto beta = data({batch, 1, nv * 2}, 314, 88.f).to(gate_dtype).narrow(-1, 0, nv);
                    auto dt = data({nv}, 315, .31f).to(tensor::kFloat32),
                         a = data({nv}, 316, .37f).to(tensor::kFloat32);
                    auto weight = data({C, K}, 317, .09f).to(tensor::kFloat32);
                    weight = channel_first ? weight.reshape({C, 1, K}) : weight.transpose(0, 1).contiguous();
                    auto state = data({batch, K - 1, C}, 318, .13f).to(tensor::kFloat32),
                         reference_state = state.clone();
                    const auto separate = [&] {
                        auto qkv = linear_conv_qkv_decode_cuda(reference_state, qk, v, weight,
                                                               tb::empty({0}, dt.options()), nk, nv, width, dv, 1e-6);
                        auto gates =
                            linear_gate_beta_cuda(alpha.to(tensor::kFloat32), beta.to(tensor::kFloat32), dt, a, true);
                        qkv.push_back(gates[0]);
                        qkv.push_back(gates[1]);
                        return qkv;
                    };
                    const auto combined = [&] {
                        return linear_conv_qkv_gate_decode_cuda(state, qk, v, weight, alpha, beta, dt, a, nk, nv, width,
                                                                dv, 1e-6);
                    };
                    auto expected = separate(), actual = combined();
                    for (int i = 0; i < 5; ++i)
                        bits(actual[i], expected[i], "GDN combined preparation ordinary");
                    bits(state, reference_state, "GDN combined convolution state");
                    ++ordinary;
                    std::vector<tensor::DenseTensor> output;
                    DecodeWindow window(mfq_current_cuda_stream());
                    auto saved = state.clone();
                    tyloi::cuda::test::capture_test_window(
                        window, [&] { output = combined(); }, [&] { state.copy_(saved); }, [&] { output.clear(); });
                    for (float amplitude : {0.f, .13f, 8.f}) {
                        qk.copy_(data(qk.sizes().vec(), 321, amplitude));
                        v.copy_(data(v.sizes().vec(), 322, amplitude));
                        alpha.copy_(data(alpha.sizes().vec(), 323, amplitude * 11).to(gate_dtype));
                        beta.copy_(data(beta.sizes().vec(), 324, amplitude * 11).to(gate_dtype));
                        reference_state.copy_(state);
                        expected = separate();
                        window.run();
                        for (int i = 0; i < 5; ++i)
                            bits(output[i], expected[i], "GDN combined preparation changing graph");
                        bits(state, reference_state, "GDN changing convolution state");
                        ++changing;
                    }
                }
    std::cout
        << "GDN combined preparation ordinary=" << ordinary << " changing_graph=" << changing
        << " all5outputs/state bytes exact, Half/Float strided gates, batch1/2, layouts2, widths32/64/128/256 PASS\n";
}
void gdn_short_preparation_case() {
    int ordinary = 0, changing = 0;
    const auto bits = [](const tensor::DenseTensor& a, const tensor::DenseTensor& b) {
        auto x = a.contiguous().cpu(), y = b.contiguous().cpu();
        if (!same_host_tensor(x, y))
            throw std::runtime_error("short GDN preparation changed tensor bytes");
    };
    for (int width : {32, 64, 128, 256})
        for (int tokens : {2, 3, 4, 5, 6})
            for (int combination = 0; combination < 4; ++combination) {
                const int batch = 1 + (combination & 1), nk = width == 128 ? 16 : 2, nv = 3 * nk;
                const int channels = (2 * nk + nv) * width, taps = combination & 1 ? 7 : 4;
                const auto dtype = combination & 2 ? tensor::kFloat32 : tensor::kFloat16;
                auto qkv = data({batch, tokens, channels}, 421, .31f);
                auto conv = data({batch, taps - 1, channels}, 422, .14f).to(tensor::kFloat32);
                auto weight = data(combination & 1 ? std::vector<int64_t>{taps, channels}
                                                   : std::vector<int64_t>{channels, 1, taps},
                                   423, .29f)
                                  .to(tensor::kFloat32);
                auto alpha = data({batch, tokens, nv}, 424, 18.f).to(dtype),
                     beta = data({batch, tokens, nv}, 425, 18.f).to(dtype);
                auto dt = data({nv}, 426, .9f).to(tensor::kFloat32), log = data({nv}, 427, .3f).to(tensor::kFloat32);
                const auto fused = [&] {
                    return linear_conv_qkv_gate_short_cuda(conv, qkv, weight, alpha, beta, dt, log, nk, nv, width,
                                                           1e-6);
                };
                const auto check = [&](const std::vector<tensor::DenseTensor>& result) {
                    auto reference =
                        linear_conv_qkv_prefill_cuda(conv, qkv.narrow(-1, 0, 2 * nk * width).contiguous(),
                                                     qkv.narrow(-1, 2 * nk * width, nv * width).contiguous(), weight,
                                                     tb::empty({0}, conv.options()), nk, nv, width, width, 1e-6);
                    auto gates =
                        linear_gate_beta_cuda(alpha.to(tensor::kFloat32), beta.to(tensor::kFloat32), dt, log, true);
                    reference.push_back(gates[0]);
                    reference.push_back(gates[1]);
                    for (int index = 0; index < 6; ++index)
                        bits(result[index], reference[index]);
                    if (width <= 128) {
                        auto initial = data({batch, nv, width, width}, 431, .08f).to(tensor::kFloat32);
                        auto baseline = gdn_transposed_cuda(reference[0], reference[1], reference[2], reference[4],
                                                            reference[5], initial);
                        auto inplace = initial.clone();
                        auto actual =
                            gdn_inplace_transposed_cuda(result[0], result[1], result[2], result[4], result[5], inplace);
                        if (actual[1].data_ptr() != inplace.data_ptr())
                            throw std::runtime_error("short GDN replaced inplace state");
                        bits(actual[0], baseline[0]);
                        bits(actual[1], baseline[1]);
                    }
                };
                check(fused());
                ++ordinary;
                std::vector<tensor::DenseTensor> result;
                DecodeWindow window(mfq_current_cuda_stream());
                tyloi::cuda::test::capture_test_window(
                    window, [&] { result = fused(); }, [] {}, [&] { result.clear(); });
                for (int step = 0; step < 3; ++step) {
                    qkv.copy_(data(qkv.sizes().vec(), 432 + step, step == 0 ? 0.f : .11f * step));
                    conv.copy_(data(conv.sizes().vec(), 436 + step, .09f * step).to(tensor::kFloat32));
                    alpha.copy_(data(alpha.sizes().vec(), 439 + step, 35.f * step).to(dtype));
                    beta.copy_(data(beta.sizes().vec(), 442 + step, 35.f * step).to(dtype));
                    window.run();
                    check(result);
                    ++changing;
                }
            }
    std::cout << "short_gdn_preparation ordinary=" << ordinary << " changing_graph=" << changing
              << " 6 outputs/state and inplace recurrence exact; 2-6 tokens, model heads16/48, batch1/2, Half/Float, "
                 "layouts2 PASS\n";
}
void gdn_scaled_conv_case() {
    constexpr int batch = 2, tokens = 513, width = 128, nk = 2, nv = 4, channels = (2 * nk + nv) * width;
    auto product = data({batch, tokens, channels}, 341).to(tensor::kFloat16);
    auto state = data({batch, 3, channels}, 342).to(tensor::kFloat32);
    auto filter = data({channels, 1, 4}, 343).to(tensor::kFloat32);
    auto a = data({batch, tokens, nv}, 344).to(tensor::kFloat32),
         b = data({batch, tokens, nv}, 345).to(tensor::kFloat32);
    auto dt = data({nv}, 346).to(tensor::kFloat32), log = data({nv}, 347).to(tensor::kFloat32);
    auto restored = product.to(tensor::kFloat32).cpu().contiguous();
    const auto host = tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kInt32);
    auto rows = tb::empty({batch * tokens}, host), columns = tb::empty({channels}, host);
    auto* re = rows.data_ptr<int32_t>();
    auto* ce = columns.data_ptr<int32_t>();
    auto* values = restored.data_ptr<float>();
    for (int c = 0; c < channels; ++c)
        ce[c] = c % 9 - 4;
    for (int r = 0; r < batch * tokens; ++r) {
        re[r] = r % 7 - 3;
        for (int c = 0; c < channels; ++c)
            values[r * channels + c] = std::ldexp(values[r * channels + c], re[r] + ce[c]);
    }
    const auto reference = linear_conv_qkv_gate_prefill_cuda(state.clone(), restored.to(product.device()), filter, a, b,
                                                             dt, log, nk, nv, width, 1e-6);
    const auto scaled = linear_conv_qkv_gate_scaled_prefill_cuda(state, product, rows.to(product.device()),
                                                                 columns.to(product.device()), filter, a, b, dt, log,
                                                                 nk, nv, width, 1e-6, true);
    for (int i = 0; i < 6; ++i)
        equal(scaled.at(i), reference.at(i), "GDN scaled convolution, state and gates", 0, 0);
}
void gdn_prefill_case() {
    gdn_scaled_conv_case();
    int cases = 0;
    for (int width : {32, 64, 128})
        for (bool model_shape : {false, true}) {
            if (model_shape && width != 128)
                continue;
            const int hidden = model_shape ? 2560 : 96, nk = model_shape ? 16 : 2, nv = 3 * nk,
                      channels = (2 * nk + nv) * width;
            auto gpu = tensor::TensorOptions().device(tensor::kCUDA).dtype(tensor::kFloat32);
            auto weights = gdn_weights(linear(hidden, channels, 331), linear(hidden, nv * width, 332),
                                       linear(hidden, nv, 333), linear(hidden, nv, 334),
                                       linear(nv * width, hidden, 335), data({channels, 4}, 336).to(tensor::kFloat32),
                                       tb::zeros({nv}, gpu), tb::zeros({nv}, gpu), tb::ones({width}, gpu));
            GdnFixture actual(weights, nk, nv, width, 4, 1e-6, true, true, true, true, false, true),
                oracle(weights, nk, nv, width, 4, 1e-6, true, false, false, false, false, false);
            TestExecution execution;
            // Compare the recurrence without rounding split-K partial sums to FP16
            // inside the dense projections. Each fixture owns its cuBLAS handles.
            const auto stream = mfq_current_cuda_stream();
            for (auto* fixture : {&actual, &oracle}) {
                auto scope = fixture->executor.enter();
                auto context = tb::default_context(mfq_current_cuda_device());
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cublasSetMathMode(context->blas(stream).get(), CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
            }
            for (int tokens : {31, 256, 1024, 1, 257}) {
                auto input = data({1, tokens, hidden}, 337 + tokens, .13f);
                auto expected = oracle.forward_chunk(input, true);
                auto result = actual.forward_chunk(input, true);
                equal(result, expected, "GDN fused prefill output");
                equal(actual.conv_state(), oracle.conv_state(), "GDN fused prefill convolution state", 0, 0);
                equal(actual.recurrent_state(), oracle.recurrent_state(), "GDN fused prefill recurrent state");
                ++cases;
            }
        }
    std::cout << "GDN fused prefill cases=" << cases
              << " widths32/64/128, model heads16/48, continued state and prefill/decode transition PASS\n";
}
void gdn_core_case() {
    int ordinary = 0, changing = 0;
    const auto bits = [](const tensor::DenseTensor& a, const tensor::DenseTensor& b, const char* label) {
        auto x = a.contiguous().cpu(), y = b.contiguous().cpu();
        if (!same_host_tensor(x, y))
            throw std::runtime_error(std::string(label) + " dtype/shape/bytes differ");
    };
    for (int width : {32, 64, 128})
        for (int combination : {0, 31, 21, 10, 3, 28, 15, 16}) {
            const int batch = 1 + (combination & 1), nk = combination & 2 ? 16 : 2, nv = nk * 3,
                      taps = combination & 16 ? 7 : 4;
            const int channels = (2 * nk + nv) * width;
            const auto dtype = combination & 8 ? tensor::kFloat32 : tensor::kFloat16;
            const bool half = combination & 1, silu = combination & 2, transposed = combination & 4;
            const double eps = half ? 1e-6 : .013456789123;
            auto qkv = data({batch, 1, channels}, 151, .4f);
            auto gate = data({batch, 1, nv * width}, 152, 88.f).to(dtype);
            auto alpha = data({batch, 1, nv * 2}, 153, 88.f).to(dtype).slice(-1, 0, 2 * nv, 2);
            auto beta = data({batch, 1, nv * 2}, 154, 88.f).to(dtype).slice(-1, 0, 2 * nv, 2);
            auto conv = data({batch, taps - 1, channels}, 155, .3f).to(tensor::kFloat32);
            auto state = data({batch, nv, width, width}, 156, .17f).to(tensor::kFloat32);
            auto weight =
                data(combination & 1 ? std::vector<int64_t>{taps, channels} : std::vector<int64_t>{channels, 1, taps},
                     157, .19f)
                    .to(tensor::kFloat32);
            auto bias = data({nv}, 158, 1.3f).to(tensor::kFloat32), a = data({nv}, 159, .3f).to(tensor::kFloat32);
            auto norm = data({width}, 160, 1.3f).to(tensor::kFloat32);
            auto workspace = tb::zeros({batch, nv, width + 1}, conv.options());
            auto expected_counter = tb::zeros({batch, nv}, conv.options());
            const auto reference = [&] {
                auto next = conv.clone();
                auto prepared =
                    linear_conv_qkv_gate_decode_cuda(next, qkv.narrow(-1, 0, 2 * nk * width).contiguous(),
                                                     qkv.narrow(-1, 2 * nk * width, nv * width).contiguous(), weight,
                                                     alpha, beta, bias, a, nk, nv, width, width, 1e-6);
                auto result = (transposed ? gdn_transposed_cuda : gdn_cuda)(prepared[0], prepared[1], prepared[2],
                                                                            prepared[3], prepared[4], state);
                return std::vector<tensor::DenseTensor>{gdn_rms_norm_gate_cuda(result[0], gate, norm, eps, silu, half),
                                                        next, result[1]};
            };
            const auto fused = [&] {
                auto result = gdn_decode_core_cuda(qkv, gate, alpha, beta, conv, state, weight, bias, a, norm, nk, nv,
                                                   width, 1e-6, eps, silu, half, transposed, workspace);
                if (result[1].data_ptr() == conv.data_ptr())
                    throw std::runtime_error("GDN convolution unexpectedly reused input storage");
                return result;
            };
            const auto check = [&](const std::vector<tensor::DenseTensor>& result) {
                auto expected = reference();
                for (size_t i = 0; i < 3; ++i)
                    bits(result[i], expected[i], "GDN complete core exact");
                bits(workspace.select(-1, width), expected_counter, "GDN reusable counter reset");
            };
            check(fused());
            ++ordinary;
            std::vector<tensor::DenseTensor> result;
            DecodeWindow window(mfq_current_cuda_stream());
            tyloi::cuda::test::capture_test_window(window, [&] { result = fused(); }, [] {}, [&] { result.clear(); });
            for (int step = 0; step < 3; ++step) {
                const float amplitude = step == 0 ? 0.f : step == 1 ? .13f : 8.f;
                qkv.copy_(data(qkv.sizes().vec(), 161 + step, amplitude));
                conv.copy_(data(conv.sizes().vec(), 164 + step, amplitude).to(tensor::kFloat32));
                state.copy_(data(state.sizes().vec(), 167 + step, amplitude).to(tensor::kFloat32));
                window.run();
                check(result);
                ++changing;
            }
        }
    std::cout << "GDN complete core ordinary=" << ordinary << " changing_graph=" << changing
              << " output/conv/FP32state bytes exact; reused counters reset; widths32/64/128, batch1/2, layouts2, "
                 "strided Half/Float gates PASS\n";
}
void gdn_independent_state_case() {
    int cases = 0, replays = 0;
    const auto bits = [](const tensor::DenseTensor& actual, const tensor::DenseTensor& expected) {
        auto a = actual.contiguous().cpu(), b = expected.contiguous().cpu();
        if (!same_host_tensor(a, b))
            throw std::runtime_error("independent GDN graph output/state bytes differ");
    };
    for (int width : {32, 64, 128})
        for (int batch : {2, 4, 6, 8, 16, 32})
            for (bool float_gate : {false, true}) {
                constexpr int nk = 2, nv = 6;
                const int taps = width == 64 ? 7 : 4, channels = (2 * nk + nv) * width;
                const auto dtype = float_gate ? tensor::kFloat32 : tensor::kFloat16;
                auto qkv = data({batch, 1, channels}, 180, .4f);
                auto gate = data({batch, 1, nv * width}, 181, .5f).to(dtype);
                auto alpha = data({batch, 1, nv}, 182, .3f).to(dtype), beta = data({batch, 1, nv}, 183, .2f).to(dtype);
                auto weight = data({channels, 1, taps}, 184, .19f).to(tensor::kFloat32);
                auto bias = data({nv}, 185, 1.3f).to(tensor::kFloat32), a = data({nv}, 186, .3f).to(tensor::kFloat32);
                auto norm = data({width}, 187, 1.3f).to(tensor::kFloat32);
                std::vector<tensor::DenseTensor> conv, state, counters, expected_conv, expected_state,
                    expected_counters;
                for (int row = 0; row < batch; ++row) {
                    expected_conv.push_back(data({1, taps - 1, channels}, 190 + row, .3f).to(tensor::kFloat32));
                    expected_state.push_back(data({1, nv, width, width}, 230 + row, .17f).to(tensor::kFloat32));
                    conv.push_back(expected_conv.back().clone());
                    state.push_back(expected_state.back().clone());
                    counters.push_back(tb::zeros({1, nv, width + 1}, conv.back().options()));
                    expected_counters.push_back(tb::zeros_like(counters.back()));
                }
                auto host = tb::empty({batch, 3}, state[0].options().device(tensor::kCPU).dtype(tensor::kInt64));
                auto addresses = host.to(state[0].device());
                const auto set_order = [&](bool reversed) {
                    for (int row = 0; row < batch; ++row) {
                        const int owner = reversed ? batch - 1 - row : row;
                        host.data_ptr<int64_t>()[3 * row] = reinterpret_cast<int64_t>(conv[owner].data_ptr());
                        host.data_ptr<int64_t>()[3 * row + 1] = reinterpret_cast<int64_t>(state[owner].data_ptr());
                        host.data_ptr<int64_t>()[3 * row + 2] = reinterpret_cast<int64_t>(counters[owner].data_ptr());
                    }
                    addresses.copy_(host);
                };
                set_order(false);
                tensor::DenseTensor output;
                DecodeWindow window(mfq_current_cuda_stream());
                const bool silu = float_gate, half = width != 64, transposed = width != 32;
                tyloi::cuda::test::capture_test_window(
                    window,
                    [&] {
                        auto result = gdn_decode_core_cuda(qkv, gate, alpha, beta, conv[0], state[0], weight, bias, a,
                                                           norm, nk, nv, width, 1e-6, .013456789123, silu, half,
                                                           transposed, counters[0], true, addresses);
                        if (result[2].data_ptr() != state[0].data_ptr())
                            throw std::runtime_error("independent GDN replaced row-zero state");
                        output = result[0];
                    },
                    [&] {
                        for (int row = 0; row < batch; ++row) {
                            conv[row].copy_(expected_conv[row]);
                            state[row].copy_(expected_state[row]);
                            counters[row].fill_(0);
                        }
                    },
                    [&] { output = {}; });
                for (int step = 0; step < 3; ++step) {
                    const bool reversed = step == 1;
                    set_order(reversed);
                    qkv.copy_(data(qkv.sizes().vec(), 270 + step, step == 0 ? 0.f : step == 1 ? .7f : 8.f));
                    gate.copy_(data(gate.sizes().vec(), 274 + step, .8f).to(dtype));
                    alpha.copy_(data(alpha.sizes().vec(), 278 + step, 88.f).to(dtype));
                    beta.copy_(data(beta.sizes().vec(), 282 + step, 88.f).to(dtype));
                    std::vector<tensor::DenseTensor> expected_output;
                    for (int row = 0; row < batch; ++row) {
                        const int owner = reversed ? batch - 1 - row : row;
                        auto r = gdn_decode_core_cuda(
                            qkv.narrow(0, row, 1), gate.narrow(0, row, 1), alpha.narrow(0, row, 1),
                            beta.narrow(0, row, 1), expected_conv[owner], expected_state[owner], weight, bias, a, norm,
                            nk, nv, width, 1e-6, .013456789123, silu, half, transposed, expected_counters[owner], true);
                        expected_conv[owner].copy_(r[1]);
                        expected_output.push_back(r[0]);
                    }
                    window.run();
                    bits(output, tb::cat(expected_output, 0));
                    bits(tb::cat(conv, 0), tb::cat(expected_conv, 0));
                    bits(tb::cat(state, 0), tb::cat(expected_state, 0));
                    for (int row = 0; row < batch; ++row)
                        bits(counters[row].select(-1, width), expected_counters[row].select(-1, width));
                    ++replays;
                }
                ++cases;
            }
    std::cout << "GDN independent state cases=" << cases << " changing_graph=" << replays
              << " rows2/4/6/8/16/32, Half/Float gates, widths32/64/128, changing state addresses and zeroed counters "
                 "EXACT PASS\n";
}

} // namespace tyloi::cuda::test::decode_window_gdn
