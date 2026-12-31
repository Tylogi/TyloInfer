#include "gguf_projection_cases.h"
#include "execution_fixture.h"
#include "memory_tensor_source.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/ops/ops.h"
#include "engine/weights/loader.h"
#include "engine/backends/cuda/executor/residency/prepare/load.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace tyloi::cuda::test {
namespace gguf_loader_contract_detail {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct QuantizedTable {
    static constexpr std::int64_t rows = 11, columns = 256;
    MemoryTensorSource source;
    std::vector<float> decoded;

    QuantizedTable() : decoded(rows * columns) {
        const auto stride = ggml_row_size(GGML_TYPE_Q4_0, columns);
        source.bytes.resize(rows * stride);
        source.records[0] = {"weight", "GGUF_Q4_0", "GGUF_Q4_0", std::vector<std::int64_t>{rows, columns},
                             source.bytes.size()};
        std::array<float, columns> values;
        for (std::int64_t row = 0; row < rows; ++row) {
            for (std::int64_t column = 0; column < columns; ++column)
                values[column] = float((row * 13 + column * 7) % 43 - 21) * float(row + 1) / 128.f;
            auto* output = reinterpret_cast<block_q4_0*>(source.bytes.data() + row * stride);
            quantize_row_q4_0_ref(values.data(), output, columns);
            dequantize_row_q4_0(output, decoded.data() + row * columns, columns);
        }
    }
};

tensor::DenseTensor input(std::int64_t tokens, tensor::Device device) {
    auto host = cuda::empty({1, tokens, QuantizedTable::columns},
                            tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32));
    for (std::int64_t row = 0; row < tokens; ++row)
        for (std::int64_t column = 0; column < QuantizedTable::columns; ++column)
            host.data_ptr<float>()[row * QuantizedTable::columns + column] = float(row + 1) / 1024.f;
    return host.to(device);
}

MemoryTensorSource auxiliary() {
    constexpr std::int64_t rows = 7, columns = QuantizedTable::columns;
    const auto data =
        cuda::empty({rows, columns}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kBFloat16));
    for (std::int64_t row = 0; row < rows; ++row)
        data.narrow(0, row, 1).fill_(std::ldexp(1., int(row) - 6));
    const std::uint32_t rank = 2;
    const std::array<std::int64_t, 2> shape{rows, columns};
    constexpr auto prefix = sizeof(rank) + sizeof(shape);
    MemoryTensorSource source;
    source.records[0] = {"weight", "BF16", "BF16", std::nullopt, prefix + data.nbytes()};
    source.bytes.resize(prefix + data.nbytes());
    std::memcpy(source.bytes.data(), &rank, sizeof(rank));
    std::memcpy(source.bytes.data() + sizeof(rank), shape.data(), sizeof(shape));
    std::memcpy(source.bytes.data() + prefix, data.data_ptr(), data.nbytes());
    return source;
}

void sliced(const QuantizedTable& table, tensor::Device device) {
    // This is the same bounded loader used by Loader's tensor-parallel slices.
    // Calling it directly exercises both axes without requiring a second GPU.
    for (const auto target : {tensor::Device(tensor::kCPU), device}) {
        const auto weight = weights::load_gguf(table.source, "weight", target, 2, 5, 32, 128);
        require(weight.type == GGML_TYPE_Q4_0 && weight.out == 3 && weight.neuron_len == 96 &&
                    weight.packed.device() == target,
                "GGUF block slice changed its layout or placement");
        const auto actual = gguf::dequantize(weight).to(tensor::kCPU).contiguous();
        require(actual.sizes().vec() == std::vector<std::int64_t>{3, 96} && actual.scalar_type() == tensor::kFloat32,
                "GGUF block slice changed shape or decoded precision");
        for (std::int64_t row = 0; row < 3; ++row)
            for (std::int64_t column = 0; column < 96; ++column)
                require(actual.data_ptr<float>()[row * 96 + column] ==
                            table.decoded[(row + 2) * QuantizedTable::columns + column + 32],
                        "GGUF block slice changed exact decoded values");
    }
}

void projections(TestExecution& execution, const QuantizedTable& table) {
    const auto loader = tyloi::weights::Loader(table.source, execution.weights, {}, {.target = execution.device});
    const auto head = loader.weight("weight");
    require(head.representation<encoding::GgmlQuantizedTensor>() && head.dim() == 2 &&
                head.size(0) == QuantizedTable::rows && head.size(1) == QuantizedTable::columns,
            "public Loader did not retain the GGUF output-head representation");
    const auto dense_source = auxiliary();
    const auto auxiliary_weight =
        tyloi::weights::Loader(dense_source, execution.weights, {}, {.target = execution.device}).weight("weight");
    require(auxiliary_weight.scalar_type() == tensor::kBFloat16 && auxiliary_weight.device() == execution.device,
            "public Loader changed native BF16 auxiliary precision or placement");
    FfnMode mode;
    const auto project = execution.executor.projector(mode);
    for (const int tokens : {1, 2, 4, 5, 8, 64}) {
        const auto x = input(tokens, execution.device);
        const auto output = project.run(head, x.to(tensor::kBFloat16));
        require(output.scalar_type() == tensor::kFloat16 &&
                    output.sizes().vec() == std::vector<std::int64_t>{1, tokens, QuantizedTable::rows},
                "GGUF BF16 input produced logits unsupported by CUDA sampling");
        const auto head_values = output.to(tensor::kCPU, tensor::kFloat32).contiguous();
        for (std::int64_t i = 0; i < head_values.numel(); ++i)
            require(std::isfinite(head_values.data_ptr<float>()[i]), "GGUF BF16 output head produced nonfinite logits");

        const auto logits = project.run(auxiliary_weight, x).contiguous();
        require(logits.scalar_type() == tensor::kFloat32 &&
                    logits.sizes().vec() == std::vector<std::int64_t>{1, tokens, 7},
                "BF16 auxiliary changed native FP32 activation precision or shape");
        const auto actual = logits.to(tensor::kCPU);
        const auto host_input = x.to(tensor::kCPU);
        for (int row = 0; row < tokens; ++row) {
            // Operands and results are exact in BF16 as well as FP32, including
            // the large-M GEMM's documented BF16 input/output rounding.
            double sum = 0;
            for (std::int64_t column = 0; column < QuantizedTable::columns; ++column)
                sum += host_input.data_ptr<float>()[row * QuantizedTable::columns + column];
            for (int expert = 0; expert < 7; ++expert)
                require(actual.data_ptr<float>()[row * 7 + expert] == float(std::ldexp(sum, expert - 6)),
                        "BF16 auxiliary changed exact FP32 projection values");
        }
        const auto selected =
            tyloi::ops::topk(tensor::Tensor(logits.reshape({tokens, 7})), 2, tyloi::ops::MoeRouting{});
        require(selected.ids.numel() == tokens * 2 && selected.weights.numel() == tokens * 2,
                "BF16 auxiliary could not feed the public CUDA router");
        const auto ids = selected.ids.dense().to(tensor::kCPU, tensor::kInt64).contiguous();
        const auto probabilities = selected.weights.dense().to(tensor::kCPU, tensor::kFloat32).contiguous();
        for (int row = 0; row < tokens; ++row) {
            require(ids.data_ptr<std::int64_t>()[row * 2] == 6 && ids.data_ptr<std::int64_t>()[row * 2 + 1] == 5,
                    "public router changed the BF16 auxiliary's expert order");
            for (int slot = 0; slot < 2; ++slot)
                require(std::isfinite(probabilities.data_ptr<float>()[row * 2 + slot]) &&
                            probabilities.data_ptr<float>()[row * 2 + slot] > 0,
                        "public router returned invalid BF16 auxiliary probabilities");
        }
    }
}

} // namespace gguf_loader_contract_detail

void verify_gguf_loader_contract() {
    TestExecution execution;
    const gguf_loader_contract_detail::QuantizedTable table;
    gguf_loader_contract_detail::sliced(table, execution.device);
    gguf_loader_contract_detail::projections(execution, table);
    std::cout
        << "Public Loader Q4_0 exact two-axis slice, BF16 head logits and FP32 auxiliary router M1/2/4/5/8/64 PASS\n";
}
} // namespace tyloi::cuda::test
