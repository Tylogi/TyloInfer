#include "qsa_tq_cache_cases.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/native/context.h"
#include "nlohmann/json.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>

int main(int argc, char** argv) try {
    using namespace qsa_tq_cache_runtime;
    const auto layout = tyloi::cuda::qsa_cache_layout();
    if (layout.at("tokens_per_block") != 4 || layout.at("gpu_view_bytes").get<std::size_t>() == 0 ||
        layout.at("host_block_metadata_bytes").get<std::size_t>() == 0)
        throw std::runtime_error("invalid QSA layout for model inspection");
    check_attention_capability_errors();
    int devices = 0;
    const auto available = cudaGetDeviceCount(&devices);
    if (available != cudaSuccess || !devices) {
        std::cerr << "adaptive QSA cache test SKIP: " << cudaGetErrorString(available) << " devices=" << devices
                  << '\n';
        return 77;
    }
    set_directory(argc > 1 ? argv[1] : (std::filesystem::current_path() / "qsa-tq-test-cache").string());
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    auto graph_pool = tyloi::cuda::GraphPoolLease::acquire(context, mfq_current_cuda_stream());
    if (argc > 2 && std::string(argv[2]) == "--rollback-only") {
        for (int bits : {8, 4, 16})
            check_accepted_prefix_rollback(bits);
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "--causal-views-only") {
        check_causal_pending_views();
        return 0;
    }
    if (argc <= 2)
        check_canonical_parity();
    check_pending_commit();
    check_shared_ram_kv_growth();
    check_staged_ram_kv_graph();
    check_graph_signal_completion();
    check_latent_query_storage();
    check_latent_windows();
    check_attention_partitions();
    check_mass_observation();
    check_selected_blocks();
    check_packed_decode_windows();
    check_causal_pending_views();
    for (int bits : {8, 4, 16}) {
        check_eager_causality(bits, 6, 7);
        check_eager_causality(bits, 16, 8);
        check_eager_causality(bits, 16, 64);
    }
    check_async_history();
    for (int bits : {16, 8, 4})
        check_async_history(bits);
    check(6, 17);
    check(10, 257);
    check(10, 257, true, true);
    check(24, 256, true, true);
    check_pending_graph(6, 17);
    check_pending_graph(10, 257);
    check_pending_graph(24, 256);
    check_pending_graph(24, 257);
    check(10, 257, true, true, false);
    check_pending_graph(24, 256, false);
    check_pending_graph(6, 17, false, true);
    check_pending_graph(24, 257, false, false, true);
    check_batch_graph(6, 17, 16);
    check_batch_graph(24, 256, 16);
    check_batch_graph(10, 257, 8);
    check_batch_graph(6, 17, 4);
    check_batch_graph(20, 257, 8);
    check_batch_graph(48, 256, 4);
    check_batch_graph(24, 1024, 16);
    for (int bits : {8, 4, 16})
        check_accepted_prefix_rollback(bits);
    check_nonzero_attention_geometries();
    std::cerr << "adaptive QSA cache checks PASS\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
