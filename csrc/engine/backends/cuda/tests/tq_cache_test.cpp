#include "engine/backends/cuda/executor/executor.h"
#include "engine/weights/moe/profile.h"
#include "tq_projection_cases.h"
#include "routed_expert_cases.h"
#include "routed_loader_integration_cases.h"
#include "routed_graph_route_dtype_cases.h"
#include "session_capture_placement_cases.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/weights/tables/tq.h"

#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "tq_cache_cases.h"

using namespace tyloi::cuda::test::tq_cache_cases;

int main(int argc, char** argv) {
    try {
        tyloi::cuda::test::verify_tq_projection_scratch();
        verify_prompt_routes();
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
            return 77;
        std::vector<std::shared_ptr<tyloi::encoding::TqRows>> rows;
        std::vector<Bytes> expected;
        std::size_t payload = 0;
        for (unsigned i = 0; i < 8; ++i) {
            auto wire = std::make_shared<Bytes>(expert(i));
            payload += wire->size();
            expected.push_back(tyloi::weights::tq_image(*wire, tyloi::encoding::TqLayout(wire->data(), wire->size())));
            rows.push_back(std::make_shared<tyloi::encoding::TqRows>(
                wire->size(), [wire](std::uint64_t offset, std::byte* target, std::size_t size) {
                    if (offset > wire->size() || size > wire->size() - offset)
                        throw std::out_of_range("fixture read");
                    std::memcpy(target, wire->data() + offset, size);
                }));
        }
        auto table = std::make_shared<tyloi::encoding::TqTable>(std::move(rows), 256, 8 * 256, payload);
        tyloi::cuda::Executor executor({}, 0);
        auto scope = executor.enter();
        if (argc == 2 && std::string_view(argv[1]) == "--backup-host-copy-check") {
            tyloi::cuda::test::verify_routed_backup_host_copy(
                tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()));
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--tq-host-graph-check") {
            tyloi::cuda::test::verify_tq_host_projection(executor);
            return routed_host_tq(table, executor) ? 0 : 77;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--session-capture-placement") {
            tyloi::cuda::test::verify_session_capture_placement();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--host-execution-check") {
            tyloi::cuda::test::verify_routed_host_execution(mfq_current_cuda_device());
            tyloi::cuda::test::host_expert_math::verify_gguf(
                tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()));
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--shared-stream-check") {
            tyloi::cuda::test::verify_routed_shared_stream(table);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--decode-budget-check") {
            tyloi::cuda::test::verify_routed_decode_budget(executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--event-retirement-check") {
            tyloi::cuda::test::verify_routed_event_retirement(executor);
            tyloi::cuda::test::verify_routed_failure_lifetimes(executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--target-mlp-loan") {
            tyloi::cuda::test::verify_target_mlp_loan();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--weight-rebinding-check") {
            tyloi::cuda::test::verify_tq_weight_rebinding(*table, executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--routed-storage-contract") {
            tyloi::cuda::test::verify_gguf_routed_projection_contract(executor);
            tyloi::cuda::test::verify_routed_host_interval_contract(
                tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()));
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--routed-image-integration-check") {
            tyloi::cuda::test::verify_routed_image_integration_contract(executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--projection-input-scope-check") {
            tyloi::cuda::test::verify_projection_input_scope(table, executor);
            return 0;
        }
        tyloi::cuda::test::verify_routed_host_execution(mfq_current_cuda_device());
        tyloi::cuda::test::host_expert_math::verify_gguf(
            tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()));
        tyloi::cuda::test::verify_routed_event_retirement(executor);
        tyloi::cuda::test::verify_tq_host_projection(executor);
        routed_host_tq(table, executor);
        tyloi::cuda::test::verify_tq_native_route_ids(table, executor);
        tyloi::cuda::test::verify_tq_compact_tail();
        tyloi::cuda::test::verify_routed_failure_lifetimes(executor);
        tyloi::cuda::test::verify_routed_pinned_reuse(
            tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()));
        tyloi::cuda::test::verify_routed_transfer_chain(table, executor);
        tyloi::cuda::test::verify_routed_shared_stream(table);
        tyloi::cuda::test::verify_routed_full_resident(table, executor);
        indexed_job_descriptors(table, executor);
        routed_graph(table, executor, true, 0, true);
        tyloi::cuda::test::verify_routed_graph_route_dtypes(table, executor);
        tyloi::cuda::test::verify_routed_readback(executor);
        tyloi::cuda::test::verify_routed_host_leases(
            tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()));
        tyloi::cuda::test::verify_routed_prefill_admission(tyloi::tensor::Device(tyloi::tensor::kCUDA, 0));
        tyloi::cuda::test::verify_accepted_prompt_exchange(tyloi::tensor::Device(tyloi::tensor::kCUDA, 0));
        resident_upload_contiguous_ranges();
        compact_pinned_sources();
        TqCache cache(128 << 10, 320 << 10, 0, false, executor.tq());
        const auto id = cache.add(table, 256);
        cache.prime_sources(tyloi::tensor::Device(tyloi::tensor::kCUDA, 0), 0, {});
        cache.restore_decode(tyloi::tensor::Device(tyloi::tensor::kCUDA, 0), 0);
        const auto reads = metric(cache, "ssd_expert_read_count");
        const auto verify = [&](std::int64_t index) {
            auto value = cache.get(id, &index, 1, 0).front().image().cpu();
            check(value.nbytes() == expected[index].size(), "image size changed");
            check(!std::memcmp(value.data_ptr(), expected[index].data(), value.nbytes()), "image bytes changed");
            check(metric(cache, "ssd_expert_read_count") == reads, "resident expert was reread from SSD");
            check(metric(cache, "ssd_expert_payload_bytes") == 0, "exclusive tiers lost an expert");
            check(metric(cache, "resident_expert_cache_bytes") <= cache.budget(), "GPU budget exceeded");
            check(metric(cache, "ram_expert_payload_bytes") <= (320 << 10), "RAM budget exceeded");
        };
        for (int index : {0, 7, 2, 6, 1, 5, 3, 4, 0, 7})
            verify(index);
        const std::int64_t first = 0;
        residual_epilogues(cache.get(id, &first, 1, 0).front());
        long_residual_projection(executor);
        cache.resize(0);
        check(metric(cache, "resident_expert_cache_bytes") == 0, "GPU shrink retained images");
        for (int index : {0, 7, 2})
            verify(index);
        cache.resize(128 << 10);
        cache.restore_decode(tyloi::tensor::Device(tyloi::tensor::kCUDA, 0), 0);
        for (int index : {6, 1, 5})
            verify(index);
        check(metric(cache, "expert_cache_evictions") > 0, "test did not exercise eviction");
        workspace_budget(table, expected, executor);
        warm_refill_replacements();
        warm_refill_variable_roles();
        return_workspace_variable_roles(executor);
        live_route_selection();
        role_slot_graph(executor);
        resident_upload_signal_reuse();
        tyloi::cuda::test::verify_routed_backup_host_copy(
            tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()));
        resident_upload_orders_graph();
        batched_host_sources(table, expected, executor);
        live_admission(table, expected, executor);
        restore_displaced_routes(table, executor);
        restore_displaced_from_checkpoint(table, executor);
        permanent_expert_storage(table, executor, devices);
        image_lease_outlives_cache(table, expected, executor);
        routed_prefill(table, executor);
        asymmetric_prefill_oracle(executor);
        batch_route_observation(table, executor);
        tyloi::cuda::test::verify_routed_mixed_representations(table, executor);
        tyloi::cuda::test::verify_routed_loader_integration(table, executor);
        tyloi::cuda::test::verify_glm5_next_routed_ffn(table, executor);
        geglu_route_observation(table, executor);
        two_projection_graph(table, executor);
        routed_graph(table, executor);
        routed_graph(table, executor, true);
        for (const auto permanent_roles : {1u, 2u, 4u, 5u})
            routed_graph(table, executor, false, permanent_roles);
        executor.drain();
        std::cout << "TQ exclusive GPU/RAM residency, resize and packed-byte preservation passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
