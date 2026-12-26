#include "deepseek_v41_ced_cases.h"
#include <cuda_runtime_api.h>
#include <exception>
#include <iostream>

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    using namespace tyloi::cuda::test::deepseek_v41_ced;
    check_ordinary_prefill_workspace_loan();
    check_modality_routing();
    check_tail_rope();
    check_exact_short();
    check_short_prefill_tiles();
    check_short_prefill_tiles(4);
    check_long_and_cancel();
    check_retained_prefix();
    check_session_snapshots();
    check_paged_sessions();
    check_prefix_tail_retention();
    run_dspark_self_check();
    std::cout << "DeepSeek-V4.1 CED numerical/cache tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
