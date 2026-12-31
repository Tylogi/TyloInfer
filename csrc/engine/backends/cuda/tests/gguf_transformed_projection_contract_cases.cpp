#include "gguf_runtime_cases.h"
#include "gguf_runtime_contract_fixture.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/ops/gguf/residual.h"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/weights/tables/rows.h"
#include <iostream>

namespace tyloi::cuda::test::gguf_runtime_contract {
using gguf_storage_test::require;
namespace gg = tyloi::cuda::gguf;
void verify_compact_projection() {
    int cases = 0;
    for (int format = GGML_TYPE_TQ2_T; format <= GGML_TYPE_TQK4; ++format)
        for (int columns : {128, 640}) {
            const auto type = ggml_type(format);
            Source source;
            source.add("compact", {7, columns}, type);
            source.full_compact_codes("compact", type);
            const auto bytes = source.read("compact");
            std::vector<float> decoded(7 * columns);
            ggml_get_type_traits(type)->to_float(bytes.data(), decoded.data(), decoded.size());
            auto weight = load(source, "compact");
            for (int rows : {1, 2, 4})
                for (auto dtype : {tensor::kFloat16, tensor::kFloat32, tensor::kBFloat16}) {
                    auto host = ::tyloi::cuda::empty(
                        {1, rows, columns}, tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kFloat32));
                    for (int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = .7f * std::sin(float(i) * .173f + .41f);
                    auto x = host.to(dtype).to(tensor::kCUDA);
                    tensor::DenseTensor actual;
                    const auto verify = [&] {
                        const auto values = x.to(tensor::kCPU, tensor::kFloat32).contiguous();
                        const auto result = actual.to(tensor::kCPU, tensor::kFloat32).contiguous();
                        require(actual.sizes().vec() == std::vector<int64_t>({1, rows, 7}),
                                "Gyro projection changed leading dimensions");
                        for (int row = 0; row < rows; ++row)
                            for (int out = 0; out < 7; ++out) {
                                double expected = 0, magnitude = 0;
                                for (int k = 0; k < columns; ++k) {
                                    const double product = double(values.data_ptr<float>()[row * columns + k]) *
                                                           decoded[out * columns + k];
                                    expected += product;
                                    magnitude += std::abs(product);
                                }
                                const double value = result.data_ptr<float>()[row * 7 + out];
                                const double round = dtype == tensor::kFloat32 ? 0 : .0005 * std::abs(expected) + 1e-6;
                                require(std::isfinite(value) &&
                                            std::abs(value - expected) <= 2e-6 * magnitude + 1e-6 + round,
                                        "Gyro runtime changed direct FP16/FP32/BF16 activations or missed compact "
                                        "dispatch");
                            }
                        ++cases;
                    };
                    actual = gg::project(weight, x);
                    verify();
                    if (rows == 4 && dtype == tensor::kFloat16) {
                        tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
                        gguf_storage_test::capture_window(
                            graph, [&] { actual = gg::project(weight, x); }, [&] { actual = {}; });
                        for (int replay = 0; replay < 3; ++replay) {
                            x.copy_(x * -.5f);
                            graph.run();
                            verify();
                        }
                    }
                }
        }
    std::cout << "Gyro runtime direct-input/loading/leading-shape/FP16-FP32-BF16/changing-graph cases=" << cases
              << " PASS\n";
}

void verify_hadamard_projection() {
    int cases = 0;
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_IQ3_S, GGML_TYPE_PTQ1_0, GGML_TYPE_TQK6, GGML_TYPE_TQP6}) {
        constexpr int columns = 256, outputs = 7, block = 128;
        Source source;
        source.add("rotated", {outputs, columns}, type);
        source.add("table", {outputs, columns}, GGML_TYPE_Q4_0);
        if (type >= GGML_TYPE_PTQ1_0)
            source.full_compact_codes("rotated", type);
        else if (type == GGML_TYPE_IQ3_S)
            source.full_iq3_codes("rotated");
        source.add_hadamard("rotated", block);
        auto weight = load(source, "rotated");
        require(bool(weight.rotation), "Hadamard weight lost its activation basis");
        auto plain = weight;
        plain.rotation = {};
        const auto raw = source.decoded("rotated").contiguous();
        const auto original = gg::dequantize(weight).cpu().contiguous();
        // Explicit Walsh matrix, independent of the butterfly implementation.
        for (int row = 0; row < outputs; ++row)
            for (int k = 0; k < columns; ++k) {
                double expected = 0, magnitude = 0;
                for (int j = 0; j < block; ++j) {
                    const double value = raw.data_ptr<float>()[row * columns + (k / block) * block + j];
                    expected += (std::popcount(unsigned((k % block) & j)) & 1) ? -value : value;
                    magnitude += std::abs(value);
                }
                const double sign = weight.rotation->signs_cpu.empty() ? 1 : weight.rotation->signs_cpu[k];
                expected *= sign / std::sqrt(double(block));
                magnitude /= std::sqrt(double(block));
                require(std::abs(double(original.data_ptr<float>()[row * columns + k]) - expected) <=
                            2e-6 * magnitude + 1e-6,
                        "Hadamard public dequantization did not undo the stored weight basis");
            }
        const auto table = std::make_shared<weights::GgufRows>(source, "table");
        require(table->width() == columns, "Unrotated row table was rejected by another weight's transform");
        auto lookup_ids =
            ::tyloi::cuda::arange(2, tensor::TensorOptions().dtype(tensor::kInt64).device(tensor::kCUDA)) * 6;
        const auto embeddings = gg::embedding(weight, lookup_ids).cpu().contiguous();
        for (int row = 0; row < 2; ++row)
            for (int k = 0; k < columns; ++k)
                require(embeddings.data_ptr<float>()[row * columns + k] ==
                            original.data_ptr<float>()[row * 6 * columns + k],
                        "Hadamard embedding did not restore the original row basis");
        const auto row_slice = load(source, "rotated", true, 2, 5);
        const auto row_values = gg::dequantize(row_slice).cpu();
        require(std::memcmp(row_values.data_ptr(), original.data_ptr<float>() + 2 * columns,
                            3 * columns * sizeof(float)) == 0,
                "Hadamard row slice changed the input basis");
        ++cases;
        if (ggml_blck_size(type) <= block) {
            const auto column_slice = load(source, "rotated", true, 0, outputs, block, columns);
            const auto column_values = gg::dequantize(column_slice).cpu();
            for (int row = 0; row < outputs; ++row)
                for (int k = 0; k < block; ++k)
                    require(column_values.data_ptr<float>()[row * block + k] ==
                                original.data_ptr<float>()[row * columns + block + k],
                            "Hadamard column slice did not crop its sign vector at a transform boundary");
            ++cases;
        }
        const auto cpu_weight = load(source, "rotated", false);
        const auto cpu_input = input(2, 1, false).cpu();
        const auto cpu_rotated = gg::apply_rotation(*cpu_weight.rotation, cpu_input);
        const auto cpu_original = gg::dequantize(cpu_weight).contiguous();
        for (int i = 0; i < outputs * columns; ++i)
            require(std::abs(cpu_original.data_ptr<float>()[i] - original.data_ptr<float>()[i]) <=
                        2e-6f * std::max(1.f, std::abs(original.data_ptr<float>()[i])),
                    "CPU inverse Hadamard changed the weight basis");
        std::vector<double> walsh(2 * columns);
        for (int row = 0; row < 2; ++row)
            for (int k = 0; k < columns; ++k) {
                double value = 0;
                for (int j = 0; j < block; ++j) {
                    const int at = (k / block) * block + j;
                    const double term =
                        cpu_input.data_ptr<float>()[row * columns + at] * cpu_weight.rotation->signs_cpu[at];
                    value += (std::popcount(unsigned((k % block) & j)) & 1) ? -term : term;
                }
                walsh[row * columns + k] = value / std::sqrt(double(block));
                require(std::abs(cpu_rotated.data_ptr<float>()[row * columns + k] - walsh[row * columns + k]) <=
                            3e-6 * std::max(1., std::abs(walsh[row * columns + k])),
                        "CPU Hadamard activation differs from the explicit Walsh matrix");
            }
        ++cases;
        for (int rows : {1, 2, 4})
            for (auto dtype : {tensor::kFloat16, tensor::kFloat32, tensor::kBFloat16}) {
                auto x = input(rows, 1, false).to(dtype).reshape({1, rows, columns});
                const auto rotated = gg::apply_rotation(*weight.rotation, x);
                auto actual = gg::project(weight, x), expected = gg::project(plain, rotated).to(actual.scalar_type());
                const float bound = (actual.scalar_type() == tensor::kFloat16 ? .0015f : 2e-6f) *
                                        expected.to(tensor::kFloat32).abs().max().item<float>() +
                                    1e-6f;
                require((actual.to(tensor::kFloat32) - expected.to(tensor::kFloat32)).abs().max().item<float>() <=
                            bound,
                        "Hadamard dense projection rotated after quantization or changed its input basis");
                const auto grouped = gg::project_group({weight, plain}, x);
                require((grouped[0].to(tensor::kFloat32) - actual.to(tensor::kFloat32)).abs().max().item<float>() ==
                                0 &&
                            (grouped[1].to(tensor::kFloat32) - gg::project(plain, x).to(tensor::kFloat32))
                                    .abs()
                                    .max()
                                    .item<float>() == 0,
                        "Mixed Hadamard/plain projection group shared incompatible activation bases");
                ++cases;
            }
        auto duplicate = weight;
        require(gg::same_input_basis(weight, duplicate), "Identical Hadamard basis did not compare equal");
        auto x = input(2, 1, false).to(tensor::kFloat16);
        const std::array<tensor::Tensor, 2> duplicate_weights{
            std::make_shared<encoding::GgmlQuantizedTensor>(weight),
            std::make_shared<encoding::GgmlQuantizedTensor>(duplicate)};
        const auto grouped_outputs =
            Executor::current().projector(Executor::current_ffn()).run(duplicate_weights, x, 2);
        const auto expected = cuda::cat({gg::project(weight, x), gg::project(duplicate, x)}, -1);
        require(grouped_outputs.size() == 1 && grouped_outputs.front().equal(expected),
                "Joined projection rows lost their Hadamard basis");
        require(!gg::same_input_basis(weight, plain), "Rotation metadata incorrectly matched the plain input basis");
        bool rejected = false;
        auto q = ::tyloi::cuda::empty({int64_t(tyloi::cuda::gguf::q8_row_bytes(columns))}, weight.packed.options());
        rejected = false;
        try {
            (void)gg::project_q8(weight, q, 1, tensor::kFloat16, false);
        } catch (const std::exception&) {
            rejected = true;
        }
        require(rejected, "Rotated weight accepted an activation that was already quantized");
        const auto stream = mfq_current_cuda_stream();
        {
            tensor::DenseTensor graph_output;
            tyloi::cuda::DecodeWindow graph(stream);
            gguf_storage_test::capture_window(
                graph, [&] { graph_output = gg::project(weight, x); }, [&] { graph_output = {}; });
            for (int replay = 0; replay < 3; ++replay) {
                x.copy_(x * -.5f);
                graph.run();
                require((graph_output - gg::project(weight, x)).abs().max().item<float>() == 0,
                        "Hadamard graph reused a previous activation's transform");
                ++cases;
            }
        }

        source.add_hadamard("rotated", 1, true);
        const auto identity = load(source, "rotated");
        require(!identity.rotation && weight.rotation, "Identity basis was not simplified or mutated a loaded basis");
    }
    std::cout << "Hadamard dense/CPU-GPU basis/dequant/embedding/slicing/grouping/immutable-signs/changing-graph cases="
              << cases << " PASS\n";
}

void verify_residual_mix() {
    int cases = 0, graphs = 0, fallbacks = 0;
    const auto check_format = [&](ggml_type type) {
        for (int streams : {1, 2, 3, 4, 5, 8, 9}) {
            const int columns = 3 * ggml_blck_size(type), hidden = 7;
            Source source;
            source.add("up", {hidden * streams, columns}, type);
            if (type >= GGML_TYPE_PTQ1_0 && type <= GGML_TYPE_TQK4)
                source.full_compact_codes("up", type);
            const auto weight = load(source, "up");
            const tensor::Tensor tensor = std::make_shared<encoding::GgmlQuantizedTensor>(weight);
            const auto project = Executor::current().projector(Executor::current_ffn());
            const auto unfused = [&](const tensor::DenseTensor& x, const tensor::DenseTensor& normalized) {
                return mfq_qwen4_exp::gated_residual_mix(project.run(tensor, x), normalized, streams);
            };
            const auto mixed = [&](const tensor::DenseTensor& x, const tensor::DenseTensor& normalized) {
                auto output = gg::residual_mix(weight, x, normalized, streams);
                return output.defined() ? output : unfused(x, normalized);
            };
            const bool supported = tyloi::cuda::gguf::residual_mix_supported(type);
            for (int rows : {1, 2, 3, 4}) {
                auto host = ::tyloi::cuda::empty({1, columns, rows},
                                                 tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kFloat32));
                auto norm = ::tyloi::cuda::empty({1, hidden * streams, rows}, host.options());
                for (int64_t i = 0; i < host.numel(); ++i)
                    host.data_ptr<float>()[i] = .31f * std::sin(float(i) * .37f + .23f);
                for (int64_t i = 0; i < norm.numel(); ++i)
                    norm.data_ptr<float>()[i] = .23f * std::cos(float(i) * .71f + .51f);
                // Noncontiguous inputs also cover the wrapper's staging and
                // leading dimensions; all stream counts include odd tails.
                auto x = host.to(tensor::kCUDA).transpose(1, 2), normalized = norm.to(tensor::kCUDA).transpose(1, 2);
                const auto verify = [&](const tensor::DenseTensor& actual) {
                    tensor::DenseTensor expected;
                    expected = unfused(x, normalized);
                    require(actual.sizes() == expected.sizes() && actual.scalar_type() == expected.scalar_type(),
                            "GGUF residual fusion changed shape/dtype");
                    const auto a = actual.to(tensor::kCPU, tensor::kFloat32).contiguous(),
                               b = expected.to(tensor::kCPU, tensor::kFloat32).contiguous();
                    for (int64_t i = 0; i < a.numel(); ++i)
                        require(std::isfinite(a.data_ptr<float>()[i]) &&
                                    std::abs(a.data_ptr<float>()[i] - b.data_ptr<float>()[i]) <=
                                        3e-6f * (1.f + std::abs(b.data_ptr<float>()[i])),
                                "GGUF residual fusion exceeds FP32 reduction allowance");
                };
                const auto direct = gg::residual_mix(weight, x, normalized, streams);
                require(direct.defined() == supported, "GGUF residual fusion capability disagrees");
                verify(mixed(x, normalized));
                ++cases;
                if (type == GGML_TYPE_Q8_0 && streams >= 3 && rows == 3) {
                    tensor::DenseTensor actual;
                    tyloi::cuda::DecodeWindow graph(mfq_current_cuda_stream());
                    gguf_storage_test::capture_window(
                        graph, [&] { actual = mixed(x, normalized); }, [&] { actual = {}; });
                    for (float factor : {0.f, .3f, 1.f}) {
                        x.copy_(host.transpose(1, 2).contiguous().to(tensor::kCUDA) * factor);
                        normalized.copy_(norm.transpose(1, 2).contiguous().to(tensor::kCUDA) * (factor + .1f));
                        graph.run();
                        verify(actual);
                        ++graphs;
                    }
                }
                if (rows == 2 && streams == 3) {
                    x = x.to(tensor::kFloat16);
                    normalized = normalized.to(tensor::kFloat16);
                    require(!gg::residual_mix(weight, x, normalized, streams).defined(),
                            "FP16 residual must preserve its projection/sigmoid rounding through the general path");
                    verify(mixed(x, normalized));
                    ++fallbacks;
                }
            }
        }
    };
#define CHECK_GGUF_RESIDUAL(name) check_format(GGML_TYPE_##name);
    TYLOINFER_GGUF_FORMATS(CHECK_GGUF_RESIDUAL)
#undef CHECK_GGUF_RESIDUAL
    std::cout << "GGUF residual mix all28formats M1..4 streams1,2,3,4,5,8,9 strided/shared-activation/fallback cases="
              << cases << " changing_graph=" << graphs << " FP16_fallback=" << fallbacks << " PASS\n";
}
} // namespace tyloi::cuda::test::gguf_runtime_contract
