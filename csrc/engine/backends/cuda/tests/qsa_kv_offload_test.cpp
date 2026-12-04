#include "qsa_kv_offload_test.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"

#include <exception>
#include <iostream>

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    TestExecution execution;
    const auto stream = mfq_current_cuda_stream();
    auto graph_pool = tyloi::cuda::GraphPoolLease::acquire(
        tyloi::cuda::default_context(mfq_current_cuda_device()), stream);
    tyloi::cuda::test::qsa_offload::qsa_kv_offload_case();
    tyloi::cuda::test::qsa_offload::qsa_reserved_staging_case();
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::cout.flush();
    graph_pool.reset();
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
