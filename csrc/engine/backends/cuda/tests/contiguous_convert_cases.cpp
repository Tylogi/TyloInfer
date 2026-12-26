#include "mfq_native_tensor_cases.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/env.h"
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
    const auto exact = [](const DenseTensor& actual, const DenseTensor& expected) {
        auto a = actual.contiguous().to(kCPU), b = expected.contiguous().to(kCPU);
        require(a.scalar_type() == b.scalar_type() && a.sizes() == b.sizes() &&
                    (!a.numel() || std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0),
                "contiguous conversion changed reference bytes");
    };
    const auto run = [](const DenseTensor& input, ScalarType destination, bool old) {
        env_set("TYLOINFER_DISABLE_NATIVE_CONTIGUOUS_CONVERT", old ? "1" : "0");
        return input.to(destination);
    };
    const std::vector<ScalarType> types = {kBool,  kUInt8,   kInt8,     kInt16,   kInt32,
                                           kInt64, kFloat16, kBFloat16, kFloat32, kFloat64};
    // Exhaustive 16-bit floating encodings include signed zero, subnormals,
    // both infinities and every NaN payload. Integer/raw FP encodings also
    // exercise values that a small range of generated decimals would miss.
    for (const auto source : types) {
        auto host = empty({65538}, TensorOptions{}.device(kCPU).dtype(source));
        auto* bytes = static_cast<uint8_t*>(host.data_ptr());
        for (std::size_t i = 0; i < host.nbytes(); ++i)
            bytes[i] = uint8_t(i * 37 + i / 13);
        if (source == kFloat16 || source == kBFloat16) {
            auto* words = static_cast<uint16_t*>(host.data_ptr());
            for (int i = 0; i < 65538; ++i)
                words[i] = uint16_t(i);
        }
        if (source == kBool)
            for (std::size_t i = 0; i < host.nbytes(); ++i)
                bytes[i] &= 1;
        auto base = host.to(kCUDA);
        for (const auto destination : types)
            if (source != destination) {
                for (int count : {0, 1, 257, 65536}) {
                    const auto input = base.narrow(0, 1, count);
                    auto expected = run(input, destination, true), actual = run(input, destination, false);
                    exact(actual, expected);
                    ++checks;
                }
                auto input = base.narrow(0, 0, 65536).reshape({256, 256}).transpose(0, 1);
                exact(run(input, destination, false), run(input, destination, true));
                ++checks;
                auto strided_destination = empty({256, 257}, base.options().dtype(destination)).narrow(1, 0, 256);
                env_set("TYLOINFER_DISABLE_NATIVE_CONTIGUOUS_CONVERT", "0");
                strided_destination.copy_(input);
                exact(strided_destination, run(input, destination, true));
                ++checks;
            }
    }
    for (const auto pair : std::vector<std::pair<ScalarType, ScalarType>>{
             {kFloat16, kFloat32}, {kFloat32, kFloat16}, {kBFloat16, kFloat32}, {kFloat32, kBFloat16}}) {
        auto input = empty({65536}, TensorOptions{}.device(kCUDA).dtype(pair.first));
        auto output = empty({65536}, input.options().dtype(pair.second));
        env_set("TYLOINFER_DISABLE_NATIVE_CONTIGUOUS_CONVERT", "0");
        Graph graph;
        graph.prepare_memory();
        output.copy_(input);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(current_stream().stream()));
        graph.capture_begin();
        output.copy_(input);
        graph.capture_end();
        for (int step = 0; step < 3; ++step) {
            input.copy_(arange(65536, TensorOptions{}.device(kCUDA).dtype(kFloat32)).remainder(4093) / (step + 1));
            graph.replay();
            exact(output, run(input, pair.second, true));
            ++graphs;
        }
    }
    // Exercise production-sized input conversions with preallocated output.
    for (const auto pair : std::vector<std::pair<ScalarType, ScalarType>>{{kFloat16, kFloat32}, {kFloat32, kFloat16}}) {
        auto input = full({4048, 10240}, .37, TensorOptions{}.device(kCUDA).dtype(pair.first));
        auto output = empty(input.sizes(), input.options().dtype(pair.second));
        for (const char* disabled : {"1", "0"}) {
            env_set("TYLOINFER_DISABLE_NATIVE_CONTIGUOUS_CONVERT", disabled);
            output.copy_(input);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(current_stream().stream()));
        }
    }
    env_set("TYLOINFER_DISABLE_NATIVE_CONTIGUOUS_CONVERT", "0");
    std::cout << "contiguous_convert exact=" << checks << " changing_graph=" << graphs
              << " exhaustive_half_bf16=1 PASS\n";
}
} // namespace tyloi::cuda::test::native_tensor
