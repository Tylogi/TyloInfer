#include "mfq_native_tensor_cases.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/graph.h"
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda::test::native_tensor {
void check_contiguous_convert() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    int checks = 0, graphs = 0;
    const auto exact = [](const tensor::DenseTensor& actual, const tensor::DenseTensor& expected) {
        auto a = actual.contiguous().to(tensor::kCPU), b = expected.contiguous().to(tensor::kCPU);
        require(a.scalar_type() == b.scalar_type() && a.sizes() == b.sizes() &&
                    (!a.numel() || std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0),
                "contiguous conversion changed reference bytes");
    };
    const std::vector<tensor::ScalarType> types = {
        tensor::kBool,  tensor::kUInt8,   tensor::kInt8,     tensor::kInt16,   tensor::kInt32,
        tensor::kInt64, tensor::kFloat16, tensor::kBFloat16, tensor::kFloat32, tensor::kFloat64};
    // Exhaustive 16-bit floating encodings include signed zero, subnormals,
    // both infinities and every NaN payload. Integer/raw FP encodings also
    // exercise values that a small range of generated decimals would miss.
    for (const auto source : types) {
        auto host = empty({65538}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(source));
        auto* bytes = static_cast<uint8_t*>(host.data_ptr());
        for (std::size_t i = 0; i < host.nbytes(); ++i)
            bytes[i] = uint8_t(i * 37 + i / 13);
        if (source == tensor::kFloat16 || source == tensor::kBFloat16) {
            auto* words = static_cast<uint16_t*>(host.data_ptr());
            for (int i = 0; i < 65538; ++i)
                words[i] = uint16_t(i);
        }
        if (source == tensor::kBool)
            for (std::size_t i = 0; i < host.nbytes(); ++i)
                bytes[i] &= 1;
        auto base = host.to(tensor::kCUDA);
        const auto square = base.narrow(0, 0, 65536).reshape({256, 256});
        const auto transposed = square.transpose(0, 1).contiguous();
        exact(transposed.transpose(0, 1), square);
        for (const auto destination : types)
            if (source != destination) {
                for (int count : {0, 1, 257, 65536}) {
                    const auto input = base.narrow(0, 1, count);
                    // Broadcasting forces the general strided conversion kernel.
                    auto expected = input.unsqueeze(0).expand({2, count}).to(destination).select(0, 0);
                    exact(input.to(destination), expected);
                    ++checks;
                }
                auto input = base.narrow(0, 0, 65536).reshape({256, 256}).transpose(0, 1);
                exact(input.to(destination), input.contiguous().to(destination));
                ++checks;
                auto strided_destination = empty({256, 257}, base.options().dtype(destination)).narrow(1, 0, 256);
                strided_destination.copy_(input);
                exact(strided_destination, input.to(destination));
                ++checks;
            }
    }
    for (const auto pair :
         std::vector<std::pair<tensor::ScalarType, tensor::ScalarType>>{{tensor::kFloat16, tensor::kFloat32},
                                                                        {tensor::kFloat32, tensor::kFloat16},
                                                                        {tensor::kBFloat16, tensor::kFloat32},
                                                                        {tensor::kFloat32, tensor::kBFloat16}}) {
        auto input = empty({65536}, tensor::TensorOptions{}.device(tensor::kCUDA).dtype(pair.first));
        auto output = empty({65536}, input.options().dtype(pair.second));
        Graph graph;
        graph.prepare_memory();
        output.copy_(input);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(current_stream().stream()));
        graph.capture_begin();
        output.copy_(input);
        graph.capture_end();
        for (int step = 0; step < 3; ++step) {
            input.copy_(
                arange(65536, tensor::TensorOptions{}.device(tensor::kCUDA).dtype(tensor::kFloat32)).remainder(4093) /
                (step + 1));
            graph.replay();
            exact(output, input.reshape({256, 256}).transpose(0, 1).to(pair.second).transpose(0, 1).reshape({65536}));
            ++graphs;
        }
    }
    // Exercise production-sized input conversions with preallocated output.
    for (const auto pair : std::vector<std::pair<tensor::ScalarType, tensor::ScalarType>>{
             {tensor::kFloat16, tensor::kFloat32}, {tensor::kFloat32, tensor::kFloat16}}) {
        auto input = full({4048, 10240}, .37, tensor::TensorOptions{}.device(tensor::kCUDA).dtype(pair.first));
        auto output = empty(input.sizes(), input.options().dtype(pair.second));
        output.copy_(input);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(current_stream().stream()));
        exact(output, input.to(pair.second));
    }
    std::cout << "contiguous_convert exact=" << checks << " changing_graph=" << graphs
              << " exhaustive_half_bf16=1 PASS\n";
}
} // namespace tyloi::cuda::test::native_tensor
