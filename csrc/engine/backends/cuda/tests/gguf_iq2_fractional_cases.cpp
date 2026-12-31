#include "gguf_storage_cases.h"
#include "gguf_storage_fixture.h"
#include <iostream>

namespace gguf_storage_test {
int run_iq2_fractional_cpu_reference() {
    progress("iq2_fractional_cpu_reference");
    const Execution execution;
    namespace gg = tyloi::cuda::gguf;
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    const auto stream = mfq_current_cuda_stream();
    const auto cpu = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    int cases = 0, sparse_cases = 0;
    for (auto type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S})
        for (int columns : {256, 768, 4096})
            for (int rows : {4, 7, 16}) {
                Source source;
                source.add("w", {rows, columns}, type);
                auto canonical = load_canonical(source, "w", mfq_current_cuda_device());
                auto quad = load_quad(source, "w", mfq_current_cuda_device());
                const auto encoded = canonical.packed.cpu();
                std::vector<float> decoded(rows * columns);
                const auto codec = ggml_get_type_traits(type)->to_float;
                require(codec != nullptr, "IQ2 CPU reference has no decoded-weight trait");
                for (int r = 0; r < rows; ++r)
                    codec(static_cast<const uint8_t*>(encoded.data_ptr()) + uint64_t(r) * canonical.row_bytes,
                          decoded.data() + r * columns, columns);
                for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 32}) {
                    for (int sparse = 0; sparse < (columns == 256 && rows == 4 ? 2 : 1); ++sparse) {
                        auto host = tyloi::cuda::empty({tokens, columns}, cpu);
                        for (int m = 0; m < tokens; ++m)
                            for (int k = 0; k < columns; ++k)
                                host.data_ptr<float>()[m * columns + k] =
                                    sparse ? (k == (m * 13) % columns ? 1.f : 0.f)
                                           : .13f * std::sin(float(m * columns + k) * .173f);
                        auto x = host.to(tyloi::tensor::kCUDA);
                        auto q8 = tyloi::cuda::empty({int64_t(tokens * gg::q8_row_bytes(columns))},
                                                     x.options().dtype(tyloi::tensor::kUInt8));
                        gg::quantize_input(x.data_ptr<float>(), tokens, columns, q8.data_ptr(), stream);
                        const auto packed = q8.cpu();
                        const auto* activations = static_cast<const block_q8_1*>(packed.data_ptr());
                        for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
                            auto a =
                                gg::project_q8(canonical, q8, tokens, dtype, false).cpu().to(tyloi::tensor::kFloat32);
                            auto b = gg::project_q8(quad, q8, tokens, dtype, false).cpu().to(tyloi::tensor::kFloat32);
                            tyloi::tensor::DenseTensor prepared_output;
                            if (tokens <= 8) {
                                const auto prepared = gg::prepare_input({quad, canonical}, x);
                                prepared_output =
                                    gg::project_input(prepared, {quad}).front().cpu().to(tyloi::tensor::kFloat32);
                            }
                            for (int m = 0; m < tokens; ++m)
                                for (int r = 0; r < rows; ++r) {
                                    double reference = 0, magnitude = 0;
                                    for (int k = 0; k < columns; ++k) {
                                        const auto& activation = activations[m * (columns / 32) + k / 32];
                                        const double term = double(decoded[r * columns + k]) *
                                                            ggml_fp16_to_fp32(activation.d) * activation.qs[k % 32];
                                        reference += term;
                                        magnitude += std::abs(term);
                                    }
                                    const double limit =
                                        3e-6 * magnitude + 1e-7 +
                                        (dtype == tyloi::tensor::kFloat16 ? .00051 * std::abs(reference) + 1e-6 : 0);
                                    const double actual[] = {a.data_ptr<float>()[m * rows + r],
                                                             b.data_ptr<float>()[m * rows + r]};
                                    for (double value : actual)
                                        require(std::isfinite(value) && std::abs(value - reference) <= limit,
                                                "IQ2 fractional canonical/quad projection differs from independent "
                                                "decoded-weight FP64 dot");
                                    if (prepared_output.defined()) {
                                        const double value = prepared_output.data_ptr<float>()[m * rows + r];
                                        require(std::isfinite(value) &&
                                                    std::abs(value - reference) <= 3e-6 * magnitude + 1e-7,
                                                "Prepared IQ2 split/native group differs from independent FP64 dot");
                                    }
                                }
                            ++cases;
                            sparse_cases += sparse;
                        }
                    }
                }
            }
    std::cout << "IQ2 canonical-fractional CPU FP64 reference cases=" << cases << " sparse-basis=" << sparse_cases
              << " M1..9/32, K256/768/4096, rows4/7/16, F16/F32, canonical/quad/prepared PASS\n";
    return cases;
}
} // namespace gguf_storage_test
