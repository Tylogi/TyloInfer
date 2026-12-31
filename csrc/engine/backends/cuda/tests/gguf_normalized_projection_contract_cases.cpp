#include "gguf_storage_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/ops/ops.h"

namespace gguf_storage_test {
namespace normalized_projection_detail {

void exact(const tyloi::tensor::DenseTensor& actual, const tyloi::tensor::DenseTensor& expected, const char* message) {
    const auto a = actual.cpu().contiguous();
    const auto b = expected.cpu().contiguous();
    require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
                std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0,
            message);
}

} // namespace normalized_projection_detail

void verify_gguf_weight_packet_preferences() {
    using namespace tyloi;
    using normalized_projection_detail::exact;
    namespace gg = tyloi::cuda::gguf;
    const Execution execution;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    const auto cpu = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    const auto stream = mfq_current_cuda_stream();
    for (auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS})
        for (int width : {256, 768})
            for (int rows : {24, 260}) {
                Source source;
                source.add("w", {rows, width}, type);
                const auto canonical = load_canonical(source, "w", device.index);
                const auto quad = load_quad(source, "w", device.index);
                require(complete_quad_rows(quad) && !canonical.quad_storage_rows,
                        "IQ3 packet fixture did not load both physical storage layouts");
                const auto norm = cuda::ones({width}, cpu.device(device));
                for (int tokens : {2, 3, 4})
                    for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
                        require(!gg::position_major_q8(quad, tokens) && gg::position_major_q8(canonical, tokens),
                                "GGUF packet selection ignored the prepared weight storage");
                        const auto host = cuda::empty({1, tokens, width}, cpu);
                        for (std::int64_t i = 0; i < host.numel(); ++i)
                            host.data_ptr<float>()[i] = .3f * std::sin(float(i) * .173f);
                        auto input = host.to(device, dtype);
                        const auto packed = input.options().dtype(tyloi::tensor::kUInt8);
                        auto native = cuda::empty({std::int64_t(tokens * gg::q8_row_bytes(width))}, packed);
                        auto interleaved =
                            cuda::empty({std::int64_t(gg::interleaved_activation_bytes(tokens, width))}, packed);
                        gg::quantize_input_interleaved(input.data_ptr(), dtype == tyloi::tensor::kFloat16, tokens,
                                                       width, interleaved.data_ptr(), native.data_ptr(), stream);
                        const auto quad_reference = gg::project_q8(quad, native, tokens, dtype, false);
                        exact(gg::project_q8(quad, interleaved, tokens, dtype, true), quad_reference,
                              "IQ3 quad projection changed bits between activation layouts");
                        const auto canonical_reference = gg::project_q8(canonical, interleaved, tokens, dtype, true);
                        for (bool mixed : {false, true}) {
                            const std::vector weights{quad, mixed ? canonical : quad};
                            const auto prepared = gg::prepare_input(weights, input);
                            require(prepared.native.defined() && prepared.interleaved.defined() == mixed,
                                    "IQ3 group allocated the wrong packet layouts");
                            const auto output = gg::project_input(prepared, weights);
                            require(output.size() == 2, "IQ3 packet group lost a projection");
                            exact(output[0].reshape({tokens, rows}), quad_reference,
                                  "IQ3 group changed quad output bits");
                            exact(output[1].reshape({tokens, rows}), mixed ? canonical_reference : quad_reference,
                                  "IQ3 group changed second projection bits");

                            tyloi::tensor::DenseTensor normalized;
                            const auto fused = gg::prepare_rms_input(weights, input, norm, 1e-5, 0.0, normalized);
                            require(fused.shape == input.sizes().vec() && fused.native.defined() &&
                                        fused.interleaved.defined() == mixed && normalized.defined(),
                                    "IQ3 RMS group allocated the wrong packet layouts");
                            const auto fused_output = gg::project_input(fused, weights);
                            const auto reference = gg::project_input(gg::prepare_input(weights, normalized), weights);
                            for (std::size_t i = 0; i < weights.size(); ++i)
                                exact(fused_output.at(i), reference.at(i), "IQ3 fused RMS changed projection bits");

                            if (type != GGML_TYPE_IQ3_XXS || width != 768 || rows != 24 || tokens != 3 ||
                                dtype != tyloi::tensor::kFloat32 || !mixed)
                                continue;
                            std::vector<tyloi::tensor::Tensor> group;
                            for (const auto& weight : weights)
                                group.emplace_back(std::make_shared<tyloi::encoding::GgmlQuantizedTensor>(weight));
                            std::vector<tyloi::tensor::Tensor> captured;
                            cuda::DecodeWindow window(stream);
                            capture_window(
                                window,
                                [&] {
                                    tyloi::tensor::Tensor norm_output;
                                    captured = ops::project_group_rms(input, norm, group, 1e-5, 0.0, norm_output);
                                    require(captured.size() == 2 && norm_output.defined(),
                                            "mixed IQ3 RMS did not reach the production dispatch");
                                },
                                [&] { captured.clear(); });
                            for (int step = 0; step < 3; ++step) {
                                input.copy_(input * -.9f);
                                window.run();
                                tyloi::tensor::DenseTensor normal_reference;
                                (void)gg::prepare_rms_input(weights, input, norm, 1e-5, 0.0, normal_reference);
                                const auto fresh =
                                    gg::project_input(gg::prepare_input(weights, normal_reference), weights);
                                for (std::size_t i = 0; i < weights.size(); ++i)
                                    exact(captured.at(i).dense(), fresh.at(i),
                                          "mixed IQ3 RMS Graph used stale activation packets");
                            }
                        }
                    }
            }
}

void verify_gguf_corrected_normalized_input() {
    using namespace tyloi;
    using normalized_projection_detail::exact;
    namespace gg = tyloi::cuda::gguf;
    const Execution execution;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    const auto cpu = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    for (auto type : {GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS})
        for (int width : {256, 768}) {
            Source source;
            source.add("a", {16, width}, type);
            source.add("b", {7, width}, type);
            const std::vector base{load_quad(source, "a", device.index), load_quad(source, "b", device.index)};
            auto corrected = base;
            for (auto& weight : corrected)
                weight.correction = correction(int(weight.out), width, device);
            auto norm_host = cuda::empty({width}, cpu);
            for (int i = 0; i < width; ++i)
                norm_host.data_ptr<float>()[i] = .7f * std::cos(i * .23f);
            const auto norm = norm_host.to(device);
            for (int tokens : {1, 3})
                for (int mode : {0, 1, 2, 3}) {
                    auto host = cuda::empty({tokens, width}, cpu);
                    auto projection_host = cuda::empty_like(host);
                    for (std::int64_t i = 0; i < host.numel(); ++i) {
                        host.data_ptr<float>()[i] = .2f * std::sin(i * .173f);
                        projection_host.data_ptr<float>()[i] = .1f * std::cos(i * .31f);
                    }
                    const std::vector<std::int64_t> shape = mode % 2 ? std::vector<std::int64_t>{tokens, 1, width}
                                                                     : std::vector<std::int64_t>{1, tokens, width};
                    auto input =
                        host.to(device, mode == 0 ? tyloi::tensor::kFloat32 : tyloi::tensor::kFloat16).reshape(shape);
                    const auto projection =
                        projection_host.to(device, mode == 3 ? tyloi::tensor::kFloat32 : tyloi::tensor::kFloat16)
                            .reshape(shape);
                    tyloi::tensor::DenseTensor rejected;
                    const auto unsupported =
                        mode < 2 ? gg::prepare_rms_input(corrected, input, norm, 1e-5, 0.0, rejected)
                                 : gg::prepare_acc_rms_input(corrected, input, projection, norm, 1e-5, 0.0, rejected);
                    require(unsupported.shape.empty() && !rejected.defined(),
                            "GGUF correction lost its original activation in fused Q8 preparation");

                    const auto normalize = [&]() -> tyloi::tensor::DenseTensor {
                        if (mode < 2)
                            return ops::rms_norm(input, norm, 1e-5, 0.0).dense();
                        return acc_rms_norm_f16_cuda(input.reshape({tokens, width}),
                                                     projection.reshape({tokens, width}), norm, 1e-5, 0.0)[1]
                            .reshape(shape);
                    };
                    const auto run = [&](const tyloi::tensor::DenseTensor& normalized) {
                        const auto prepared = gg::prepare_input(corrected, normalized);
                        require(prepared.shape == shape && prepared.original.defined() && !prepared.native.defined() &&
                                    !prepared.interleaved.defined() &&
                                    prepared.original.data_ptr() == normalized.data_ptr() &&
                                    prepared.original.scalar_type() ==
                                        (mode < 2 ? tyloi::tensor::kFloat32 : tyloi::tensor::kFloat16) &&
                                    prepared.original.sizes().vec() == std::vector<std::int64_t>{tokens, width},
                                "GGUF prepared projection changed the normalized original activation view");
                        return gg::project_input(prepared, corrected);
                    };
                    const auto check = [&](const std::vector<tyloi::tensor::DenseTensor>& output,
                                           const tyloi::tensor::DenseTensor& normalized) {
                        require(output.size() == base.size(), "GGUF correction group lost a projection");
                        for (std::size_t i = 0; i < base.size(); ++i) {
                            auto baseline = gg::project(base[i], normalized);
                            const auto once =
                                gg::add_correction(*corrected[i].correction, normalized, std::move(baseline));
                            exact(output[i], once,
                                  "GGUF normalization did not apply one correction to the original input");
                        }
                    };
                    const auto normalized = normalize();
                    check(run(normalized), normalized);
                    if (tokens != 1 || width != 768 || mode != 3)
                        continue;
                    std::vector<tyloi::tensor::DenseTensor> captured;
                    cuda::DecodeWindow window(mfq_current_cuda_stream());
                    capture_window(window, [&] { captured = run(normalize()); }, [&] { captured.clear(); });
                    for (int step = 0; step < 3; ++step) {
                        input.copy_(input * -.9f);
                        window.run();
                        check(captured, normalize());
                    }
                }
        }
}

} // namespace gguf_storage_test
