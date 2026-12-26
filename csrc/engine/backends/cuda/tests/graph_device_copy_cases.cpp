#include "mfq_native_tensor_cases.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/env.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tyloi::cuda::test::native_tensor {

void check_graph_device_copy() {
    const auto check = [](cudaError_t error) {
        if (error != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(error));
    };
    struct Graph {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        ~Graph() {
            if (executable)
                cudaGraphExecDestroy(executable);
            if (graph)
                cudaGraphDestroy(graph);
        }
    };
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8);
    const auto stream = mfq_current_cuda_stream();
    for (std::size_t bytes :
         {std::size_t(1), std::size_t(15), std::size_t(16), std::size_t(17), std::size_t(4095), std::size_t(4096),
          std::size_t(4097), std::size_t(294912), std::size_t(1 << 20), std::size_t(64 << 20)}) {
        for (int offset : {0, 1, 3, 7, 8, 16}) {
            std::vector<std::uint8_t> host(bytes + 40);
            for (std::size_t i = 0; i < host.size(); ++i)
                host[i] = std::uint8_t(i * 13 + offset);
            auto source = tyloi::cuda::tensor(host, options);
            auto destination = tyloi::cuda::empty_like(source);
            destination.fill_(233);
            const auto length = static_cast<std::int64_t>(bytes);
            auto src = source.narrow(0, offset, length);
            auto dst = destination.narrow(0, 17 - offset, length);
            Graph graph;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            dst.copy_(src);
            check(cudaStreamEndCapture(stream, &graph.graph));
            std::size_t count = 0;
            check(cudaGraphGetNodes(graph.graph, nullptr, &count));
            if (!count)
                throw std::runtime_error("Captured device copy has no nodes");
            std::vector<cudaGraphNode_t> nodes(count);
            check(cudaGraphGetNodes(graph.graph, nodes.data(), &count));
            for (auto node : nodes) {
                cudaGraphNodeType type;
                check(cudaGraphNodeGetType(node, &type));
                if (type != cudaGraphNodeTypeKernel)
                    throw std::runtime_error("Captured device copy left the compute graph");
            }
            check(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
            for (int step = 0; step < 2; ++step) {
                if (step) {
                    for (auto& byte : host)
                        byte ^= 91;
                    source.copy_(tyloi::cuda::tensor(host, options));
                }
                check(cudaGraphLaunch(graph.executable, stream));
                check(cudaStreamSynchronize(stream));
                const auto result = destination.to(tyloi::kCPU);
                const auto* data = result.data_ptr<std::uint8_t>();
                const auto start = std::size_t(17 - offset);
                for (std::size_t i = 0; i < host.size(); ++i) {
                    const auto expected = i >= start && i < start + bytes ? host[i - start + offset] : 233;
                    if (data[i] != expected)
                        throw std::runtime_error("Captured device copy changed bytes or surrounding guards");
                }
            }
        }
    }
}
} // namespace tyloi::cuda::test::native_tensor
