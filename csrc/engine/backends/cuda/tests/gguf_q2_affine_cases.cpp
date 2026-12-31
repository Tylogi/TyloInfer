#include "gguf_storage_cases.h"
#include "gguf_storage_fixture.h"
#include <iostream>

namespace gguf_storage_test {

void run_q2_packed_affine() {
    progress("q2_packed_affine");
    const Execution execution;
    namespace gg = tyloi::cuda::gguf;
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    const auto cpu = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    const auto exact = [](const tyloi::tensor::DenseTensor& actual, const tyloi::tensor::DenseTensor& reference) {
        const auto a = actual.cpu(), b = reference.cpu();
        require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
                    std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0,
                "Q2 packed affine projection changed the native Q8 result");
    };
    int cases = 0, graphs = 0;
    for (int columns : {256, 768, 4096})
        for (int rows : {4, 20}) {
            Source source;
            source.add("w", {rows, columns}, GGML_TYPE_Q2_K);
            source.full_q2_codes("w");
            auto weight = load_quad(source, "w", mfq_current_cuda_device());
            require(complete_quad_rows(weight) && gg::position_major_q8(weight, 8),
                    "Q2 affine fixture omitted its compressed rows or selected split packet");
            for (auto input_type : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
                for (int pattern = 0; pattern < 8; ++pattern) {
                    auto host = tyloi::cuda::empty({8, columns}, cpu);
                    for (int64_t i = 0; i < host.numel(); ++i) {
                        const int lane = int(i % 32);
                        float value = 0.f;
                        if (pattern == 1)
                            value = 1.f;
                        else if (pattern == 2)
                            value = -1.f;
                        else if (pattern == 3)
                            value = lane < 16 ? 1.f : -1.f;
                        else if (pattern == 4)
                            value = lane < 16 ? -1.f : 1.f;
                        else if (pattern == 5)
                            value = .3f * std::sin(float(i) * .173f);
                        else if (pattern == 6)
                            value = lane == 0 ? 100.f : 0.f;
                        else if (pattern == 7)
                            value = (lane < 16 ? 1.f : -1.f) / 4096;
                        host.data_ptr<float>()[i] = value;
                    }
                    auto x = host.to(tyloi::tensor::kCUDA, input_type);
                    auto native = tyloi::cuda::empty({int64_t(8 * gg::q8_row_bytes(columns))},
                                                     x.options().dtype(tyloi::tensor::kUInt8));
                    auto packet =
                        tyloi::cuda::empty({int64_t(gg::interleaved_activation_bytes(8, columns))}, native.options());
                    const auto quantize = [&] {
                        if (input_type == tyloi::tensor::kFloat16)
                            gg::quantize_input_f16(x.data_ptr(), 8, columns, native.data_ptr(), stream);
                        else
                            gg::quantize_input(x.data_ptr<float>(), 8, columns, native.data_ptr(), stream);
                        gg::quantize_input_interleaved(x.data_ptr(), input_type == tyloi::tensor::kFloat16, 8, columns,
                                                       packet.data_ptr(), nullptr, stream);
                    };
                    quantize();
                    const auto prepared = gg::prepare_input({weight}, x);
                    require(prepared.interleaved.defined(), "Prepared Q2 omitted the selected packed affine input");
                    exact(gg::project_input(prepared, {weight}).front(),
                          gg::project_q8(weight, native, 8, input_type, false));
                    for (auto output_type : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
                        auto expected = gg::project_q8(weight, native, 8, output_type, false);
                        auto actual = gg::project_q8(weight, packet, 8, output_type, true);
                        exact(actual, expected);
                        ++cases;
                        if (columns == 768 && rows == 20 && pattern == 5 && input_type == tyloi::tensor::kFloat32 &&
                            output_type == tyloi::tensor::kFloat32) {
                            tyloi::cuda::DecodeWindow graph(stream);
                            capture_window(
                                graph,
                                [&] {
                                    quantize();
                                    expected = gg::project_q8(weight, native, 8, output_type, false);
                                    actual = gg::project_q8(weight, packet, 8, output_type, true);
                                },
                                [&] {
                                    expected = {};
                                    actual = {};
                                });
                            const auto original = x.clone();
                            for (float scale : {0.f, -.3f, 1.2f}) {
                                x.copy_(original * scale);
                                graph.run();
                                exact(actual, expected);
                                ++graphs;
                            }
                        }
                    }
                }
        }
    std::cout << "Q2 packed affine all minima, signed/zero scales, extreme sums, F16/F32 cases=" << cases
              << " changing_graphs=" << graphs << " PASS\n";
}
} // namespace gguf_storage_test
