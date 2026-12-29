#include "model_optimization_cases.h"
#include "engine/plugins/qwen4/bridge.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "capture_fixture.h"
#include "engine/plugins/qwen4/prefill_adapter.h"
#include "plugins/cuda/qwen4/prefill.h"
#include "plugins/cuda/qwen4/decode.h"
#include "plugins/cuda/qwen4/mmq_prepare.h"
#include "engine/backends/cuda/ops/ffn/experts/shared_gate.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/executor/residency/tq/device.h"
#include "tests/packed_tq_fixture.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>

namespace model_optimization {
void test_tq_prefill(models::qwen4::Model& model) {
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_PREFILL");
    PackageEnvironment tensorcore("TYLOINFER_PREFILL_TENSORCORE");
    tensorcore.set("0");
    int blas_major = 0, blas_minor = 0, blas_patch = 0;
    const bool available = optimizations::qwen4::tq_prefill_f32_available() &&
                           cublasGetProperty(MAJOR_VERSION, &blas_major) == CUBLAS_STATUS_SUCCESS &&
                           cublasGetProperty(MINOR_VERSION, &blas_minor) == CUBLAS_STATUS_SUCCESS &&
                           cublasGetProperty(PATCH_LEVEL, &blas_patch) == CUBLAS_STATUS_SUCCESS && blas_major == 13 &&
                           blas_minor == 1 && blas_patch == 0;
    const auto saved = model.source;
    auto source = std::make_shared<PackageSource>();
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    model.source = source;
    auto layer = model.layer_factory()();
    layer->device = Device(kCUDA, 0);
    ops::GdnWeights gdn;
    ops::QsaWeights qsa;
    layer->configure_gdn(gdn);
    layer->configure_qsa(qsa);
    require(gdn.projection.function && qsa.projection.function, "TQ prefill callbacks missing");
    struct Shape {
        int outputs, columns;
    };
    for (bool columns : {false, true})
        for (const auto shape :
             {Shape{8192, 2048}, Shape{9216, 2048}, Shape{12288, 2048}, Shape{2048, 4096}, Shape{1024, 8192}}) {
            ::tyloi::test::packed_tq::Fixture fixture(shape.outputs, shape.columns, columns, 6, 193);
            for (auto& descriptor : fixture.descriptors)
                descriptor =
                    (descriptor & ~(std::uint64_t(0xffff) << 40)) | (std::uint64_t(ggml_fp32_to_fp16(.125f)) << 40);
            Tensor weight(std::make_shared<encoding::TqTensor>(to_device_tq(fixture.wire(), shape.columns, 0)));
            auto input = random_values({1, 128, shape.columns}, kFloat32, 74);
            auto expected = ops::project(input, weight);
            auto actual = gdn.projection.function(input, weight);
            if (!available) {
                require(!actual, "TQ exact prefill admitted an unsupported backend");
                continue;
            }
            require(bool(actual), "supported exact TQ prefill declined");
            same(actual, expected);
            for (int rows : {1, 4, 127, 129})
                require(!optimizations::qwen4::project_tq_prefill(random_values({1, rows, shape.columns}, kFloat32, 13),
                                                                  weight),
                        "TQ prefill changed unsupported token count");
            for (auto dtype : {kFloat16, kBFloat16})
                require(!gdn.projection.function(ops::cast(input, dtype), weight), "TQ prefill narrowed input");
            setting.set("0");
            require(!gdn.projection.function(input, weight), "TQ prefill opt-out ignored");
            setting.set("1");
            if (shape.outputs == 8192 && shape.columns == 2048 && !columns) {
                cuda::DecodeWindow graph(mfq_current_cuda_stream());
                cuda::test::capture_test_window(
                    graph, [&] { actual = gdn.projection.function(input, weight); }, [] {}, [&] { actual = {}; });
                require(graph.valid(), "TQ prefill graph capture failed");
                for (float v : {.017f, -.093f}) {
                    input.dense().fill_(v);
                    graph.run();
                    same(actual, ops::project(input, weight));
                }
                const std::array<Tensor, 3> mixed{weight, random_values({32, shape.columns}, kBFloat16, 61), weight};
                const auto before = ops::project_group(input, mixed, 2), after = gdn.projection.group(input, mixed, 2);
                require(before.size() == after.size(), "TQ prefill group join changed");
                for (std::size_t i = 0; i < before.size(); ++i)
                    same(after[i], before[i]);
                const auto short_input = random_values({1, 4, shape.columns}, kFloat32, 11);
                const auto short_before = ops::project_group(short_input, mixed, 2),
                           short_after = gdn.projection.group(short_input, mixed, 2);
                for (std::size_t i = 0; i < short_before.size(); ++i)
                    same(short_after[i], short_before[i]);
            }
        }
    model.source = saved;
    auto gguf_layer = model.layer_factory()();
    gguf_layer->device = Device(kCUDA, 0);
    ops::GdnWeights gguf_gdn;
    ops::QsaWeights gguf_qsa;
    gguf_layer->configure_gdn(gguf_gdn);
    gguf_layer->configure_qsa(gguf_qsa);
    const bool gguf_preparation = optimizations::qwen4::mmq_scaled_available();
    require(bool(gguf_gdn.projection.function) == gguf_preparation &&
                bool(gguf_qsa.projection.function) == gguf_preparation,
            "GGUF preparation availability differs");
    if (gguf_preparation) {
        require(gguf_gdn.projection.function != gdn.projection.function &&
                    gguf_qsa.projection.function != qsa.projection.function,
                "TQ prefill callback selected for GGUF");
        auto input = random_values({1, 128, 2048}, kFloat32, 73);
        ::tyloi::test::packed_tq::Fixture fixture(256, 2048, true, 5, 51);
        Tensor tq_weight(std::make_shared<encoding::TqTensor>(to_device_tq(fixture.wire(), 2048, 0)));
        require(!gguf_gdn.projection.function(input, tq_weight), "GGUF preparation admitted TQ weights");
        auto weight = quantized_residual_weight(256, 2048, GGML_TYPE_Q8_0);
        same(gguf_gdn.projection.function(input, weight), ops::project(input, weight));
        const std::array<Tensor, 3> mixed{weight, random_values({32, 2048}, kBFloat16, 61), weight};
        const auto before = ops::project_group(input, mixed, 2), after = gguf_gdn.projection.group(input, mixed, 2);
        require(before.size() == after.size(), "GGUF preparation changed joined prefix");
        for (std::size_t i = 0; i < before.size(); ++i)
            same(after[i], before[i]);
        PackageEnvironment preparation("TYLOINFER_QWEN4_GGUF_PREPARE");
        preparation.set("0");
        ops::GdnWeights disabled_gdn;
        ops::QsaWeights disabled_qsa;
        gguf_layer->configure_gdn(disabled_gdn);
        gguf_layer->configure_qsa(disabled_qsa);
        require(!disabled_gdn.projection.function && !disabled_qsa.projection.function,
                "GGUF preparation opt-out ignored");
        std::cout << "GGUF preparation: format separation, mixed BF16 group, joined prefix and opt-out PASS\n";
    }
    std::cout << (available ? "TQ exact prefill: packed scales, mixed group, fallback and changed graph PASS\n"
                            : "TQ exact prefill: unsupported backend fallback PASS\n");
}

void test_tq_decode() {
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_DECODE");
    using optimizations::qwen4::project_tq_decode;
    const bool available = optimizations::qwen4::tq_decode_f32_available();
    for (bool columns : {false, true})
        for (int width : {2048, 4096, 8192}) {
            ::tyloi::test::packed_tq::Fixture fixture(2048, width, columns, 6, 217);
            for (auto& descriptor : fixture.descriptors)
                descriptor =
                    (descriptor & ~(std::uint64_t(0xffff) << 40)) | (std::uint64_t(ggml_fp32_to_fp16(.125f)) << 40);
            Tensor weight(std::make_shared<encoding::TqTensor>(to_device_tq(fixture.wire(), width, 0)));
            for (int tokens : {1, 2, 4})
                for (auto dtype : {kFloat32, kFloat16, kBFloat16}) {
                    auto input = random_values({1, tokens, width}, dtype, 97);
                    auto actual = project_tq_decode(input, weight);
                    const bool supported = available && columns && width >= 4096 && tokens == 1 && dtype == kFloat32;
                    require(bool(actual) == supported, "TQ decode admission differs");
                    if (!supported)
                        continue;
                    same(actual, ops::project(input, weight));
                    setting.set("0");
                    require(!project_tq_decode(input, weight), "TQ decode opt-out ignored");
                    setting.set("1");
                    cuda::DecodeWindow graph(mfq_current_cuda_stream());
                    cuda::test::capture_test_window(
                        graph, [&] { actual = project_tq_decode(input, weight); }, [] {}, [&] { actual = {}; });
                    require(graph.valid(), "TQ decode graph capture failed");
                    for (float value : {.019f, -.077f, 0.f}) {
                        input.dense().fill_(value);
                        graph.run();
                        same(actual, ops::project(input, weight));
                    }
                    const std::array<Tensor, 3> group{weight, random_values({32, width}, kBFloat16, 83), weight};
                    ops::ProjectionOverride policy{optimizations::qwen4::project_tq};
                    const auto before = ops::project_group(input, group, 2), after = policy.group(input, group, 2);
                    require(before.size() == after.size(), "TQ decode mixed group changed length");
                    for (std::size_t i = 0; i < before.size(); ++i)
                        same(after[i], before[i]);
                }
        }
    std::cout << (available ? "TQ static decode: real packing, mixed row bits, changed graph and fallback PASS\n"
                            : "TQ static decode: unsupported backend fallback PASS\n");
}

void test_tq_wide() {
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_WIDE");
    std::vector<Tensor> packed;
    for (int rows : {12288, 6144, 1024}) {
        ::tyloi::test::packed_tq::Fixture f(rows, 2048, true, 6, rows + 7);
        packed.emplace_back(std::make_shared<encoding::TqTensor>(to_device_tq(f.wire(), 2048, 0)));
    }
    std::vector<Tensor> weights{packed[0], packed[1], random_values({32, 2048}, kBFloat16, 13), packed[2],
                                random_values({32, 2048}, kBFloat16, 19)};
    auto input = random_values({1, 1, 2048}, kFloat32, 101);
    ops::ProjectionOverride numeric;
    numeric.function = optimizations::qwen4::project_tq;
    numeric.group_function = optimizations::qwen4::project_tq_group;
    for (std::size_t prefix : {1, 2, 3}) {
        auto baseline = ops::project_group(input, weights, prefix), actual = numeric.group(input, weights, prefix);
        require(baseline.size() == actual.size(), "wide TQ joined output count changed");
        for (std::size_t i = 0; i < baseline.size(); ++i)
            same(actual[i], baseline[i]);
        cuda::DecodeWindow graph(mfq_current_cuda_stream());
        std::vector<Tensor> captured;
        cuda::test::capture_test_window(
            graph, [&] { captured = numeric.group(input, weights, prefix); }, [] {}, [&] { captured.clear(); });
        require(graph.valid(), "wide TQ mixed group capture failed");
        for (float value : {.013f, -.023f, 0.f}) {
            input.dense().fill_(value);
            graph.run();
            auto expected = ops::project_group(input, weights, prefix);
            for (std::size_t i = 0; i < expected.size(); ++i)
                same(captured[i], expected[i]);
        }
    }
    setting.set("0");
    require(optimizations::qwen4::project_tq_group(input, weights, 1).empty(), "wide TQ opt-out ignored");
    setting.set("1");
    for (auto bad : {random_values({1, 2, 2048}, kFloat32, 3), random_values({1, 1, 2048}, kFloat16, 7)})
        require(optimizations::qwen4::project_tq_group(bad, weights, 1).empty(),
                "wide TQ shape/dtype admission too broad");
    ::tyloi::test::packed_tq::Fixture fallback(1024, 2048, false, 6, 29);
    weights[1] = Tensor(std::make_shared<encoding::TqTensor>(to_device_tq(fallback.wire(), 2048, 0)));
    auto expected = ops::project_group(input, weights, 1), actual = numeric.group(input, weights, 1);
    for (std::size_t i = 0; i < expected.size(); ++i)
        same(actual[i], expected[i]);
    std::vector<Tensor> small;
    for (int rows : {16, 32}) {
        ::tyloi::test::packed_tq::Fixture f(rows, 2048, true, 6, rows + 7);
        small.emplace_back(std::make_shared<encoding::TqTensor>(to_device_tq(f.wire(), 2048, 0)));
    }
    auto a = numeric.group(input, small, 1), b = ops::project_group(input, small, 1);
    for (std::size_t i = 0; i < b.size(); ++i)
        same(a[i], b[i]);
    std::cout << "TQ wide group: real mixed-bit weights, mixed BF16 branch, joined prefixes, graph replay and fallback "
                 "PASS\n";
}

void test_tq_fixed(ops::ExpertFixed override) {
    require(override != nullptr, "TQ fixed numeric override missing");
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_FIXED");
    const bool available = optimizations::qwen4::supports_fixed_experts(2048, 512, 2048, 8);
    require(available && !optimizations::qwen4::supports_fixed_experts(2048, 512, 2048, 7),
            "fixed expert shape negotiation failed");
    constexpr int experts = 8;
    const auto stream = mfq_current_cuda_stream();
    for (bool columns : {false, true})
        for (bool padded : {false, true})
            for (int misaligned : {0, 1, 2}) {
                if (!columns && misaligned == 2)
                    continue;
                std::vector<Tensor> retained;
                std::array<DenseTensor, 3> tables;
                std::array<std::vector<TrellisProjectionView>, 3> host;
                for (int role = 0; role < 3; ++role) {
                    for (int e = 0; e < experts; ++e) {
                        const int rows = role == 2 ? 2048 : 512, width = role == 2 ? 512 : 2048;
                        ::tyloi::test::packed_tq::Fixture f(rows, width + (padded ? 256 : 0), columns, 6,
                                                            101 + e + role * 17);
                        for (auto& d : f.descriptors)
                            d = (d & ~(std::uint64_t(0xffff) << 40)) |
                                (std::uint64_t(ggml_fp32_to_fp16(.015625f)) << 40);
                        Tensor w(std::make_shared<encoding::TqTensor>(to_device_tq(f.wire(), width, 0)));
                        host[role].push_back(cuda::tq::view(*w.representation<encoding::TqTensor>()));
                        retained.push_back(w);
                        if (misaligned == 2) {
                            const auto stored = host[role].back().stored_columns;
                            auto storage = cuda::empty({int64_t(stored + 1)},
                                                       TensorOptions{}.device(Device(kCUDA, 0)).dtype(kFloat16));
                            auto shifted = storage.narrow(0, 1, stored);
                            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(shifted.data_ptr(), host[role].back().scales,
                                                                 stored * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                                                                 stream));
                            host[role].back().scales = shifted.data_ptr();
                            retained.emplace_back(std::move(storage));
                        }
                    }
                    tables[role] = cuda::empty({int64_t(experts * sizeof(TrellisProjectionView))},
                                               TensorOptions{}.device(Device(kCUDA, 0)).dtype(kUInt8));
                    TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(tables[role].data_ptr(), host[role].data(),
                                                         tables[role].nbytes(), cudaMemcpyHostToDevice, stream));
                }
                auto input_storage = random_values({1, 2048 + (misaligned == 1)}, kFloat16, 43).dense();
                auto input = input_storage.narrow(1, misaligned == 1 ? 1 : 0, 2048);
                auto coefficients = random_values({1, 8}, kFloat32, 21).dense();
                auto a = cuda::empty({1, 2048}, input.options()), b = cuda::empty_like(a);
                auto ha = cuda::empty({8, 512}, input.options()), hb = cuda::empty_like(ha);
                for (auto dtype : {kInt32, kInt64})
                    for (float limit : {0.f, .05f}) {
                        auto ids = cuda::empty({1, 8}, input.options().dtype(dtype));
                        const auto run = [&] {
                            return override(tables[0], tables[1], tables[2], ids, input.data_ptr(),
                                            coefficients.data_ptr<float>(), hb, b, 2048, 512, 2048, experts, limit,
                                            reinterpret_cast<std::uintptr_t>(stream));
                        };
                        const auto baseline = [&] {
                            TYLOINFER_CUDA_CHECK(cudaError_t(mfq_tq_fixed_resident_swiglu_f16(
                                tables[0].data_ptr<TrellisProjectionView>(),
                                tables[1].data_ptr<TrellisProjectionView>(),
                                tables[2].data_ptr<TrellisProjectionView>(), ids.data_ptr(), int(ids.element_size()),
                                input.data_ptr(), ha.data_ptr(), 8, 512, experts, limit, stream)));
                            TYLOINFER_CUDA_CHECK(cudaError_t(mfq_tq_fixed_resident_down_reduce_f16(
                                tables[0].data_ptr<TrellisProjectionView>(),
                                tables[1].data_ptr<TrellisProjectionView>(),
                                tables[2].data_ptr<TrellisProjectionView>(), ids.data_ptr(), int(ids.element_size()),
                                ha.data_ptr(), coefficients.data_ptr<float>(), a.data_ptr(), 2048, 512, experts,
                                stream)));
                        };
                        ids.fill_(0);
                        if (!available) {
                            require(!run(), "unsupported fixed TQ arithmetic admitted");
                            continue;
                        }
                        baseline();
                        require(run(), "supported fixed TQ declined");
                        same(b, a);
                        same(hb, ha);
                        setting.set("0");
                        require(!run(), "TQ fixed opt-out ignored");
                        setting.set("1");
                        require(!override(tables[0], tables[1], tables[2], ids, input.data_ptr(),
                                          coefficients.data_ptr<float>(), hb, b, 2047, 512, 2048, experts, limit,
                                          reinterpret_cast<std::uintptr_t>(stream)),
                                "TQ fixed shape fallback failed");
                        cuda::DecodeWindow graph(stream);
                        cuda::test::capture_test_window(
                            graph, [&] { require(run(), "TQ fixed capture declined"); }, [] {}, [] {});
                        require(graph.valid(), "TQ fixed graph not captured");
                        for (int replay = 0; replay < 4; ++replay) {
                            std::array<int64_t, 8> selected{7, 6, 5, 4, 3, 2, 1, 0};
                            if (replay == 1)
                                selected.fill(3);
                            if (replay == 2)
                                selected = {-1, 8, 2, 3, 4, 5, 6, 7};
                            if (dtype == kInt32) {
                                std::array<int32_t, 8> small;
                                std::copy(selected.begin(), selected.end(), small.begin());
                                TYLOINFER_CUDA_CHECK(
                                    cudaMemcpyAsync(ids.data_ptr(), small.data(), 32, cudaMemcpyHostToDevice, stream));
                                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                            } else {
                                if (replay == 3)
                                    selected[0] = INT64_MAX;
                                TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(ids.data_ptr(), selected.data(), 64,
                                                                     cudaMemcpyHostToDevice, stream));
                                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                            }
                            input.fill_(replay % 2 ? .007f : -.003f);
                            baseline();
                            graph.run();
                            same(b, a);
                            same(hb, ha);
                        }
                    }
            }
    std::cout << (available
                      ? "TQ fixed experts: mixed bits, changed IDs/input graph, alignment, clamp and fallback PASS\n"
                      : "TQ fixed experts: unsupported backend fallback PASS\n");
}

void test_tq_shared_scale(ops::SharedExpertScale function) {
    require(function != nullptr, "shared gate numeric callback missing");
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_SHARED_GATE");
    const auto stream = mfq_current_cuda_stream();
    auto input = random_values({1, 2048}, kFloat16, 19).dense(),
         weight = random_values({1, 2048}, kBFloat16, 7).dense();
    auto expert = random_values({1, 2048}, kFloat16, 13).dense();
    auto baseline = try_shared_gate_multiply_cuda(input, weight, expert);
    require(bool(baseline), "shared gate baseline declined");
    auto candidate = function(input, weight, expert);
    require(candidate.defined(), "shared gate candidate declined");
    same(candidate, *baseline);
    setting.set("0");
    require(!function(input, weight, expert).defined(), "shared gate opt-out ignored");
    setting.set("1");
    require(!function(input.to(kFloat32), weight, expert).defined(), "shared gate dtype fallback ignored");
    auto short_input = random_values({1, 1024}, kFloat16, 7).dense();
    require(!function(short_input, weight, expert).defined(), "shared gate shape fallback ignored");
    cuda::DecodeWindow graph(stream);
    cuda::test::capture_test_window(
        graph, [&] { candidate = function(input, weight, expert); }, [] {}, [&] { candidate = {}; });
    require(graph.valid(), "shared gate graph capture failed");
    for (float value : {.013f, -.071f, 0.f, INFINITY, NAN}) {
        input.fill_(value);
        expert.fill_(-.1f);
        graph.run();
        auto expected = try_shared_gate_multiply_cuda(input, weight, expert);
        same(candidate, *expected);
    }
    std::cout << "TQ shared gate: rounding, NaN/Inf, changed graph and shape/dtype/opt-out fallback PASS\n";
}
} // namespace model_optimization
