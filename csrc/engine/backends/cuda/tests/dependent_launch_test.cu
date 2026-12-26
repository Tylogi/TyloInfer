#include "engine/backends/cuda/kernels/dependent_launch.cuh"
#include <cstdio>
#include <vector>

namespace {
constexpr int count = 1024;
__global__ void stage(const int* input, int* output, int step, bool delay) {
    tyloi::cuda::dependent_release();
    tyloi::cuda::dependent_wait();
    const auto start = clock64();
    if (delay)
        while (clock64() - start < 10000) {
        }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        output[i] = input[(i + 137) % count] + step;
}
void verify(bool enabled, bool graph, bool boundary) {
    cudaStream_t stream{}, other{};
    cudaEvent_t event{};
    cudaGraph_t captured{};
    cudaGraphExec_t executable{};
    int *a = nullptr, *b = nullptr;
    const auto check = tyloi::cuda::dependent_check;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    check(cudaMalloc(&a, count * sizeof(int)));
    check(cudaMalloc(&b, count * sizeof(int)));
    std::vector<int> input(count), output(count);
    for (int i = 0; i < count; ++i)
        input[i] = i * 3;
    const auto chain = [&] {
        tyloi::cuda::launch_dependent(enabled, stage, 4, 256, 0, stream, a, b, 1, true);
        if (boundary) {
            check(cudaEventRecord(event, stream));
            check(cudaStreamWaitEvent(other, event, 0));
            tyloi::cuda::launch_dependent(enabled, stage, 8, 128, 0, other, b, a, 2, true);
            check(cudaEventRecord(event, other));
            check(cudaStreamWaitEvent(stream, event, 0));
        } else
            tyloi::cuda::launch_dependent(enabled, stage, 8, 128, 0, stream, b, a, 2, true);
        tyloi::cuda::launch_dependent(enabled, stage, 4, 256, 0, stream, a, b, 3, false);
        check(cudaMemcpyAsync(a, b, count * sizeof(int), cudaMemcpyDeviceToDevice, stream));
        tyloi::cuda::launch_dependent(enabled, stage, 8, 128, 0, stream, a, b, 4, false);
    };
    if (graph) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        chain();
        check(cudaStreamEndCapture(stream, &captured));
#if CUDART_VERSION >= 13000
        std::size_t count_edges = 0;
        check(cudaGraphGetEdges(captured, nullptr, nullptr, nullptr, &count_edges));
        std::vector<cudaGraphNode_t> from(count_edges), to(count_edges);
        std::vector<cudaGraphEdgeData> edges(count_edges);
        check(cudaGraphGetEdges(captured, from.data(), to.data(), edges.data(), &count_edges));
        int programmatic = 0;
        for (const auto& edge : edges)
            programmatic += edge.type == cudaGraphDependencyTypeProgrammatic;
        const bool wanted = enabled && tyloi::cuda::dependent_kernel_supported((const void*)stage);
        if ((programmatic != 0) != wanted)
            throw std::runtime_error("captured dependency type differs from guarded launch selection");
        std::printf("graph enabled=%d boundary=%d programmatic_edges=%d\n", enabled, boundary, programmatic);
#endif
        check(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
    }
    for (int iteration = 0; iteration < 20; ++iteration) {
        check(cudaMemcpyAsync(a, input.data(), count * sizeof(int), cudaMemcpyHostToDevice, stream));
        if (graph)
            check(cudaGraphLaunch(executable, stream));
        else
            chain();
        check(cudaMemcpyAsync(output.data(), b, count * sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < count; ++i)
            if (output[i] != input[(i + 4 * 137) % count] + 10)
                throw std::runtime_error("dependent launch read an unfinished producer");
    }
    if (graph) {
        check(cudaGraphExecDestroy(executable));
        check(cudaGraphDestroy(captured));
    }
    check(cudaFree(a));
    check(cudaFree(b));
    check(cudaEventDestroy(event));
    check(cudaStreamDestroy(other));
    check(cudaStreamDestroy(stream));
}
} // namespace
int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    try {
        std::printf("dependent_kernel_supported=%d\n", tyloi::cuda::dependent_kernel_supported((const void*)stage));
        for (bool enabled : {false, true})
            for (bool graph : {false, true})
                for (bool boundary : {false, true})
                    verify(enabled, graph, boundary);
        std::puts("PASS: 160 delayed-producer chains; plain/dependent, eager/graph, event/copy boundaries");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
