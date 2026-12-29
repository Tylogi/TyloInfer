add_library(mfq-cuda-test-cases STATIC
    batch_plan_reuse_cases.cpp
    contiguous_convert_cases.cpp
    decode_window_gdn_cases.cpp
    decode_window_ple_cases.cpp
    decode_window_qsa_cases.cpp
    deepseek_v41_ced_numeric_cases.cpp
    deepseek_v41_ced_runtime_cases.cpp
    deepseek_v41_ced_support_cases.cpp
    dense_projection_contract_cases.cpp
    dflash2_graph_cases.cpp
    dflash2_input_cases.cpp
    dflash2_kernel_cases.cpp
    dflash2_selector_cases.cpp
    floating_expert_graph_cases.cpp
    gdn_core_q8_cases.cpp
    gguf_aggregate_edge_contract_cases.cpp
    gguf_combined_contract_cases.cpp
    gguf_cpu_expert_contract_cases.cpp
    gguf_dense_pairs_cases.cpp
    gguf_gated_input_cases.cpp
    gguf_input_cases.cpp
    gguf_iq2_fractional_cases.cpp
    gguf_loader_contract_cases.cpp
    gguf_mmq_contract_cases.cpp
    gguf_mmq_schedule_contract_cases.cpp
    gguf_mmq_swiglu_cases.cpp
    gguf_native_activation_contract_cases.cpp
    gguf_normalized_projection_contract_cases.cpp
    gguf_prefill_fusion_mmq_cases.cpp
    gguf_prefill_fusion_projection_cases.cpp
    gguf_prefill_fusion_residency_cases.cpp
    gguf_prefill_fusion_residual_cases.cpp
    gguf_prefill_fusion_upload_cases.cpp
    gguf_projection_precision_cases.cpp
    gguf_q2_affine_cases.cpp
    gguf_quad_storage_cases.cpp
    gguf_resident_prepare_cases.cpp
    gguf_residual_prepare_cases.cpp
    gguf_rotation_cases.cpp
    gguf_routed_projection_contract_cases.cpp
    gguf_routed_reduce_cases.cpp
    gguf_runtime_contract_fixture_cases.cpp
    gguf_shared_projection_contract_cases.cpp
    gguf_small_window_rms_cases.cpp
    gguf_split_activation_cases.cpp
    gguf_storage_fixture_cases.cpp
    gguf_token_vector_cases.cpp
    gguf_transformed_moe_contract_cases.cpp
    gguf_transformed_projection_contract_cases.cpp
    glm5_next_ffn_cases.cpp
    graph_device_copy_cases.cpp
    host_expert_math_cases.cpp
    inline_tensor_cases.cpp
    kv_quantization_cases.cpp
    mapped_copy_cases.cpp
    memory_tensor_source_cases.cpp
    model_optimization_core_cases.cpp
    model_optimization_projection_cases.cpp
    model_optimization_residual_cases.cpp
    model_optimization_support_cases.cpp
    model_optimization_tq_indexed_cases.cpp
    model_optimization_tq_prefill_cases.cpp
    paged_quantized_attention_rows_cases.cpp
    prefix_dense_loan_cases.cpp
    projection_input_scope_cases.cpp
    qk_prepare_cases.cpp
    qsa_compact_pool_cases.cpp
    qsa_kv_graph_cases.cpp
    qsa_kv_offload_cases.cpp
    qsa_prefill_cases.cpp
    qsa_prefill_scores_cases.cpp
    qsa_publication_batch_cases.cpp
    qsa_ram_runtime_cache_cases.cpp
    qsa_ram_runtime_core_cases.cpp
    qsa_ram_runtime_graph_cases.cpp
    qsa_ram_runtime_long_prefill_cases.cpp
    qsa_ram_runtime_prefill_cases.cpp
    qsa_ram_runtime_pressure_cases.cpp
    qsa_ram_runtime_stage_cases.cpp
    qsa_ram_runtime_storage_cases.cpp
    qsa_tq_cache_basic_cases.cpp
    qsa_tq_cache_core_cases.cpp
    qsa_tq_cache_latent_cases.cpp
    qsa_tq_cache_pending_cases.cpp
    routed_activation_contract_cases.cpp
    routed_backup_host_copy_cases.cpp
    routed_backup_packets_cases.cpp
    routed_backup_residency_cases.cpp
    routed_decode_budget_cases.cpp
    routed_event_retirement_cases.cpp
    routed_failure_lifetime_cases.cpp
    routed_full_resident_cases.cpp
    routed_graph_route_dtype_cases.cpp
    routed_host_evacuation_cases.cpp
    routed_host_execution_cases.cpp
    routed_host_interval_contract_cases.cpp
    routed_host_lease_cases.cpp
    routed_image_integration_contract_cases.cpp
    routed_loader_integration_cases.cpp
    routed_mixed_representation_cases.cpp
    routed_pinned_reuse_cases.cpp
    routed_prefill_admission_cases.cpp
    routed_prefill_sources_cases.cpp
    routed_prompt_exchange_cases.cpp
    routed_readback_cases.cpp
    routed_resident_overlap_cases.cpp
    routed_shared_stream_cases.cpp
    routed_speculative_contract_cases.cpp
    routed_ssd_policy_cases.cpp
    routed_startup_profile_cases.cpp
    routed_transfer_chain_cases.cpp
    routed_transfer_phase_cases.cpp
    routed_unique_coverage_cases.cpp
    row_prefetch_contract_cases.cpp
    runtime_state_kv_core_cases.cpp
    runtime_state_kv_loan_cases.cpp
    runtime_state_sampling_cases.cpp
    runtime_state_workspace_cases.cpp
    sampling_cases.cpp
    session_capture_placement_cases.cpp
    session_qwen4_cases.cpp
    strided_copy_cases.cpp
    target_mlp_loan_cases.cpp
    tq_cache_admission_cases.cpp
    tq_cache_graph_cases.cpp
    tq_cache_prefill_cases.cpp
    tq_cache_resident_cases.cpp
    tq_cache_route_selection_cases.cpp
    tq_cache_support_cases.cpp
    tq_cache_warm_cases.cpp
    tq_compact_tail_cases.cpp
    tq_host_projection_cases.cpp
    tq_native_route_ids_cases.cpp
    tq_projection_scratch_cases.cpp
    tq_weight_rebinding_cases.cpp
    transfer_copy_cases.cpp
    transfer_primitives_contract_cases.cpp
)
mfq_configure_cuda_engine_target(mfq-cuda-test-cases)
target_link_libraries(mfq-cuda-test-cases PRIVATE mfq-cuda-engine)
target_compile_definitions(mfq-cuda-test-cases PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
if(MSVC)
    target_compile_options(mfq-cuda-test-cases PRIVATE /EHsc /utf-8)
endif()

function(mfq_add_cuda_test label target source)
    add_executable(${target} ${source})
    mfq_configure_cuda_backend_target(${target})
    target_link_libraries(${target} PRIVATE mfq-cuda-core ${ARGN})
    target_include_directories(${target} PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${TYLOINFER_CUDA_KERNEL_ROOT}
        ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native
        ${CMAKE_CURRENT_SOURCE_DIR})
    set_target_properties(${target} PROPERTIES
        CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
        CUDA_RUNTIME_LIBRARY Shared
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
    )
    if(MSVC)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
    endif()
    tyloinfer_test(${label} ${target})
endfunction()

mfq_add_cuda_test(gpu-fast tyloinfer-cuda-dependent-launch-test
    dependent_launch_test.cu)

mfq_add_cuda_test(gpu-fast tyloinfer-cuda-build-smoke-test
    ${PROJECT_SOURCE_DIR}/tests/cuda_build_smoke_test.cpp mfq-cuda-engine mfq-engine)

foreach(suite attention prepare)
    mfq_add_cuda_test(gpu-fast tyloinfer-cuda-vision-${suite}-test
        vision_${suite}_test.cpp mfq-cuda-engine mfq-engine)
endforeach()

mfq_add_cuda_test(gpu-fast tyloinfer-bidirectional-attention-test
    ${PROJECT_SOURCE_DIR}/tests/bidirectional_attention_test.cpp mfq-cuda-engine mfq-engine)

mfq_add_cuda_test(gpu-fast tyloinfer-model-optimization-test
    model_optimization_test.cpp mfq-cuda-test-cases mfq-cuda-engine mfq-engine)
mfq_add_cuda_test(gpu-fast tyloinfer-hc-gdn-projection-test
    hc_gdn_projection_test.cpp mfq-cuda-engine mfq-engine)
add_subdirectory("${PROJECT_SOURCE_DIR}/plugins/tests" plugins/tests)
set_tests_properties(tyloinfer-model-optimization-test PROPERTIES
    ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins")
tyloinfer_test(gpu-fast tyloinfer-model-optimization-absent-test tyloinfer-model-optimization-test --absent)
set_tests_properties(tyloinfer-model-optimization-absent-test PROPERTIES ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/no-plugins")
if(TARGET tyloinfer-opt-qwen4)
    tyloinfer_test(gpu-fast tyloinfer-model-optimization-present-test tyloinfer-model-optimization-test --present)
    set_tests_properties(tyloinfer-model-optimization-present-test PROPERTIES ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins")
    tyloinfer_test(gpu-fast tyloinfer-model-moe-hc-test tyloinfer-model-optimization-test --present)
    set_tests_properties(tyloinfer-model-moe-hc-test PROPERTIES
        ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins;TYLOINFER_TEST_MOE_HC_ONLY=1")
    tyloinfer_test(gpu-fast tyloinfer-model-router-test tyloinfer-model-optimization-test --present)
    set_tests_properties(tyloinfer-model-router-test PROPERTIES
        ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins;TYLOINFER_TEST_ROUTER_ONLY=1")
endif()



mfq_add_cuda_test(gpu-fast tyloinfer-cuda-pp-host-lifecycle-test
    pp_host_lifecycle_test.cpp mfq-cuda-engine mfq-engine)
set_tests_properties(tyloinfer-cuda-pp-host-lifecycle-test PROPERTIES TIMEOUT 60)

mfq_add_cuda_test(gpu-fast tyloinfer-cuda-qsa-archive-view-test
    qsa_ram_prefill_pin_test.cpp mfq-cuda-engine mfq-engine)
set_tests_properties(tyloinfer-cuda-qsa-archive-view-test PROPERTIES TIMEOUT 60)

mfq_add_cuda_test(gpu-fast mfq-cuda-context-test
    mfq_cuda_context_test.cu)
tyloinfer_test(cpu tyloinfer-cuda-pinned-recovery-test mfq-cuda-context-test --pinned-recovery-contract)
set_tests_properties(tyloinfer-cuda-pinned-recovery-test PROPERTIES SKIP_RETURN_CODE 77)
add_executable(mfq-cuda-env-test native/env_test.cpp)
target_include_directories(mfq-cuda-env-test PRIVATE ${TYLOINFER_CUDA_ROOT})
target_link_libraries(mfq-cuda-env-test PRIVATE mfq-cuda-core)
target_compile_features(mfq-cuda-env-test PRIVATE cxx_std_20)
tyloinfer_test(cpu mfq-cuda-env-test)
mfq_add_cuda_test(gpu-fast tyloinfer-cuda-hadamard-test
    hadamard_test.cu
    mfq-cuda-native-kernels)
mfq_add_cuda_test(gpu-heavy tyloinfer-cuda-gguf-compact-test
    gguf_compact_test.cpp
    mfq-cuda-native-kernels mfq-ggml)
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-compact-async-test tyloinfer-cuda-gguf-compact-test --async-only)
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-compact-staged-book-test tyloinfer-cuda-gguf-compact-test --staged-book)

mfq_add_cuda_test(gpu-fast tyloinfer-cuda-gguf-affine-groups-test
    gguf_affine_groups_test.cpp
    mfq-cuda-native-kernels mfq-ggml)
mfq_add_cuda_test(gpu-heavy tyloinfer-cuda-gguf-stream-plan-test
    gguf_stream_plan_test.cpp
    mfq-cuda-native-kernels mfq-ggml)
mfq_add_cuda_test(gpu-heavy tyloinfer-cuda-gguf-quant-test
    gguf_quant_test.cpp
    mfq-cuda-native-kernels mfq-ggml mfq-ggml-device-headers mfq-core)
target_sources(tyloinfer-cuda-gguf-quant-test PRIVATE
    gguf_iq_codebook_test.cu)
mfq_add_cuda_test(gpu-fast mfq-cuda-activation-test
    mfq_cuda_activation_test.cu
    mfq-cuda-native-kernels mfq-cuda-engine)
mfq_add_cuda_test(gpu-fast mfq-recurrent-mixer-ops-test
    recurrent_mixer_ops_test.cpp
    mfq-cuda-native-kernels mfq-cuda-engine)
target_compile_definitions(mfq-recurrent-mixer-ops-test PRIVATE
    TYLOINFER_NATIVE_CUDA_RUNTIME=1)
if(MSVC)
    target_compile_options(mfq-recurrent-mixer-ops-test PRIVATE /EHsc)
endif()
mfq_add_cuda_test(gpu-fast mfq-paged-kv-test
    mfq_paged_kv_test.cu
    mfq-cuda-native-kernels mfq-cuda-engine)
target_compile_definitions(mfq-paged-kv-test PRIVATE
    TYLOINFER_NATIVE_CUDA_RUNTIME=1)
mfq_add_cuda_test(gpu-fast mfq-deepseek-v41-hc-test
    mfq_deepseek_v41_hc_test.cu
    mfq-cuda-native-kernels mfq-cuda-engine)
target_compile_definitions(mfq-deepseek-v41-hc-test PRIVATE
    TYLOINFER_NATIVE_CUDA_RUNTIME=1)
target_include_directories(mfq-deepseek-v41-hc-test PRIVATE
    ${TYLOINFER_REPOSITORY_ROOT})
mfq_add_cuda_test(gpu-heavy mfq-native-tensor-cuda-test
    mfq_native_tensor_cuda_test.cu
    mfq-cuda-test-cases mfq-cuda-engine)
tyloinfer_test(gpu-fast mfq-contiguous-convert-test mfq-native-tensor-cuda-test --contiguous-convert-check)
tyloinfer_test(gpu-fast mfq-strided-copy-test mfq-native-tensor-cuda-test --strided-copy-check)
mfq_add_cuda_test(gpu-fast mfq-cuda-storage-offset-test
    mfq_cuda_storage_offset_test.cu
    mfq-cuda-engine)
target_compile_definitions(mfq-cuda-storage-offset-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1)
mfq_add_cuda_test(gpu-fast mfq-flash-next-test
    mfq_flash_next_test.cu
    mfq-cuda-native-kernels)
target_compile_definitions(mfq-flash-next-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1)
target_include_directories(mfq-flash-next-test PRIVATE
    ${TYLOINFER_CUDA_ROOT}
    ${PROJECT_SOURCE_DIR}
    ${TYLOINFER_REPOSITORY_ROOT})

add_executable(mfq-mxfp8-layout-test mxfp8_layout_test.cpp)
mfq_configure_cuda_engine_target(mfq-mxfp8-layout-test)
target_compile_definitions(mfq-mxfp8-layout-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(mfq-mxfp8-layout-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-fast mfq-mxfp8-layout-test)
add_executable(mfq-nope-latent-moe-test nope_latent_moe_test.cpp)
mfq_configure_cuda_engine_target(mfq-nope-latent-moe-test)
target_compile_definitions(mfq-nope-latent-moe-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(mfq-nope-latent-moe-test PRIVATE
    mfq-cuda-engine mfq-cuda-native-kernels mfq-ggml)
tyloinfer_test(gpu-fast mfq-nope-latent-moe-test)
add_executable(mfq-cuda-dma-batch-test dma_copy_batch_test.cpp)
mfq_configure_cuda_engine_target(mfq-cuda-dma-batch-test)
target_compile_definitions(mfq-cuda-dma-batch-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(mfq-cuda-dma-batch-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
tyloinfer_test(gpu-heavy mfq-cuda-dma-batch-test)
tyloinfer_test(gpu-heavy tyloinfer-transfer-primitives-contract-test mfq-cuda-dma-batch-test --transfer-primitives)
set_tests_properties(tyloinfer-transfer-primitives-contract-test PROPERTIES TIMEOUT 30)
tyloinfer_test(gpu-heavy tyloinfer-copy-primitives-contract-test mfq-cuda-dma-batch-test --copy-primitives)
set_tests_properties(tyloinfer-copy-primitives-contract-test PROPERTIES TIMEOUT 30)
add_executable(mfq-cuda-warp-multi-sum-test warp_multi_sum_test.cu)
target_include_directories(mfq-cuda-warp-multi-sum-test PRIVATE ${PROJECT_SOURCE_DIR} ${TYLOINFER_CUDA_KERNEL_ROOT})
target_link_libraries(mfq-cuda-warp-multi-sum-test PRIVATE CUDA::cudart)
set_target_properties(mfq-cuda-warp-multi-sum-test PROPERTIES
    CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Shared)
tyloinfer_test(gpu-fast mfq-cuda-warp-multi-sum-test)
add_executable(tyloinfer-cuda-q8-quantize-test q8_quantize_test.cu)
target_include_directories(tyloinfer-cuda-q8-quantize-test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(tyloinfer-cuda-q8-quantize-test PRIVATE CUDA::cudart mfq-ggml-device-headers)
set_target_properties(tyloinfer-cuda-q8-quantize-test PROPERTIES
    CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_RUNTIME_LIBRARY Shared)
tyloinfer_test(gpu-fast tyloinfer-cuda-q8-quantize-test)
add_executable(mfq-gdn-decode-window-test gdn_decode_window_test.cpp)
mfq_configure_cuda_engine_target(mfq-gdn-decode-window-test)
target_compile_definitions(mfq-gdn-decode-window-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(mfq-gdn-decode-window-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy mfq-gdn-decode-window-test)
add_executable(tyloinfer-cuda-qsa-kv-offload-test qsa_kv_offload_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-kv-offload-test)
target_compile_definitions(tyloinfer-cuda-qsa-kv-offload-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-qsa-kv-offload-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
tyloinfer_test(gpu-fast mfq-cuda-qsa-kv-offload-test tyloinfer-cuda-qsa-kv-offload-test)
# Other QSA/turboquant variants retain their legacy fixture and opt-in gate.
if(MSVC)
    # Cancellation checks must unwind CUDA stream guards before recovery.
# This fixture calls legacy NINT operators excluded by the compatibility switch.
endif()

add_executable(mfq-deepseek-v41-ced-test deepseek_v41_ced_test.cpp)
mfq_add_cuda_test(gpu-fast tyloinfer-cuda-paired-ple-test
    paired_ple_test.cpp mfq-cuda-engine mfq-ggml)
mfq_configure_cuda_engine_target(tyloinfer-cuda-paired-ple-test)
target_compile_definitions(tyloinfer-cuda-paired-ple-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
mfq_add_cuda_test(gpu-fast tyloinfer-cuda-row-residual-test
    gguf_row_residual_test.cpp mfq-core mfq-ggml mfq-cuda-native-kernels)
mfq_add_cuda_test(gpu-heavy tyloinfer-cuda-qsa-tq-encode-test
    qsa_tq_encode_test.cpp mfq-qsa-kv-store mfq-cuda-native-kernels)
mfq_add_cuda_test(gpu-fast tyloinfer-cuda-qsa-indexer-test
    qsa_tq_indexer_test.cpp mfq-cuda-native-kernels)
add_executable(tyloinfer-cuda-qsa-topk-test qsa_topk_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-topk-test)
target_link_libraries(tyloinfer-cuda-qsa-topk-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-fast tyloinfer-cuda-qsa-topk-test)
if(UNIX AND NOT APPLE)
    add_executable(tyloinfer-cuda-qsa-state-test qsa_state_test.cpp)
    target_link_options(tyloinfer-cuda-qsa-state-test PRIVATE "-Wl,--wrap=cudaHostAlloc")
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-state-test)
    target_compile_definitions(tyloinfer-cuda-qsa-state-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qsa-state-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    tyloinfer_test(gpu-heavy tyloinfer-cuda-qsa-state-test tyloinfer-cuda-qsa-state-test
        ${CMAKE_CURRENT_BINARY_DIR}/qsa-state-test-data)
    set_tests_properties(tyloinfer-cuda-qsa-state-test PROPERTIES TIMEOUT 120)
endif()
add_executable(tyloinfer-cuda-qsa-archive-test qsa_archive_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-archive-test)
target_compile_definitions(tyloinfer-cuda-qsa-archive-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-qsa-archive-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-fast tyloinfer-cuda-qsa-archive-test)
mfq_add_cuda_test(gpu-heavy tyloinfer-cuda-moe-publication-test
    moe_publication_test.cpp mfq-cuda-native-kernels Threads::Threads)
add_executable(tyloinfer-cuda-qsa-indexer-cache-test qsa_indexer_cache_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-indexer-cache-test)
target_compile_definitions(tyloinfer-cuda-qsa-indexer-cache-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-qsa-indexer-cache-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-qsa-indexer-cache-test)
add_executable(tyloinfer-cuda-attention-mma-gqa-test attention_mma_gqa_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-attention-mma-gqa-test)
target_compile_definitions(tyloinfer-cuda-attention-mma-gqa-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-attention-mma-gqa-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-attention-mma-gqa-test)
add_executable(tyloinfer-cuda-quantized-kv-graph-test quantized_kv_graph_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-quantized-kv-graph-test)
target_compile_definitions(tyloinfer-cuda-quantized-kv-graph-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-quantized-kv-graph-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-quantized-kv-graph-test)
set_tests_properties(tyloinfer-cuda-quantized-kv-graph-test PROPERTIES
    ENVIRONMENT "TYLOINFER_MINICPM_FUSED_ROPE_KV=1")
add_executable(tyloinfer-cuda-gdn-recorded-replay-batch-test gdn_recorded_replay_batch_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-gdn-recorded-replay-batch-test)
target_compile_definitions(tyloinfer-cuda-gdn-recorded-replay-batch-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-gdn-recorded-replay-batch-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-fast tyloinfer-cuda-gdn-recorded-replay-batch-test)
tyloinfer_test(gpu-fast tyloinfer-cuda-gdn-recorded-replay-copy-override-test tyloinfer-cuda-gdn-recorded-replay-batch-test --copy-batch-override-check)
set_tests_properties(tyloinfer-cuda-gdn-recorded-replay-copy-override-test PROPERTIES ENVIRONMENT "TYLOINFER_RECURRENT_COPY_BATCH=0")
mfq_add_cuda_test(gpu-fast tyloinfer-cuda-integrated-batch-readout-test
    integrated_batch_readout_test.cpp mfq-cuda-test-cases mfq-cuda-engine)
mfq_configure_cuda_engine_target(tyloinfer-cuda-integrated-batch-readout-test)
target_compile_definitions(tyloinfer-cuda-integrated-batch-readout-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
if(TYLOINFER_ENABLE_REAL_WEIGHT_TESTS)
    add_executable(tyloinfer-cuda-qwen35-predictor-queue-test qwen35_predictor_queue_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qwen35-predictor-queue-test)
    target_compile_definitions(tyloinfer-cuda-qwen35-predictor-queue-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qwen35-predictor-queue-test PRIVATE mfq-cuda-engine)
    tyloinfer_test(real-weights tyloinfer-cuda-qwen35-predictor-queue-test)
    mfq_add_cuda_test(real-weights tyloinfer-cuda-mtp-batch-graph-test
        mtp_batch_graph_test.cpp mfq-cuda-engine)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-mtp-batch-graph-test)
    target_compile_definitions(tyloinfer-cuda-mtp-batch-graph-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    tyloinfer_test(real-weights tyloinfer-cuda-mtp-batch-graph-int8-test tyloinfer-cuda-mtp-batch-graph-test --int8-kv)
endif()
add_executable(tyloinfer-cuda-attention-mma-prefill-test attention_mma_prefill_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-attention-mma-prefill-test)
target_compile_definitions(tyloinfer-cuda-attention-mma-prefill-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-attention-mma-prefill-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-attention-mma-prefill-test)
mfq_add_cuda_test(gpu-fast tyloinfer-cuda-decode-window-segment-test
    decode_window_segment_test.cpp mfq-cuda-engine)
mfq_add_cuda_test(gpu-fast tyloinfer-cuda-inkling-verification-test
    inkling_verification_test.cpp mfq-cuda-engine)
mfq_add_cuda_test(gpu-heavy tyloinfer-cuda-sampling-topk-test
    sampling_topk_test.cpp mfq-cuda-engine mfq-tokenizer)
add_executable(tyloinfer-cuda-attention-mma-verify-test attention_mma_verify_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-attention-mma-verify-test)
target_compile_definitions(tyloinfer-cuda-attention-mma-verify-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-attention-mma-verify-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-attention-mma-verify-test)
add_executable(tyloinfer-cuda-qsa-tq-prefill-test qsa_tq_prefill_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-tq-prefill-test)
target_compile_definitions(tyloinfer-cuda-qsa-tq-prefill-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-qsa-tq-prefill-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-qsa-tq-prefill-test)

mfq_add_cuda_test(gpu-heavy tyloinfer-cuda-runtime-state-test
    cuda_runtime_state_test.cpp mfq-cuda-test-cases mfq-cuda-engine mfq-engine)
mfq_add_cuda_test(gpu-heavy tyloinfer-cuda-attention-window-test
    decode_window_attention_test.cpp mfq-cuda-test-cases mfq-cuda-engine mfq-engine)
foreach(suite runtime-state attention-window)
    target_compile_definitions(tyloinfer-cuda-${suite}-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    if(MSVC)
        target_compile_options(tyloinfer-cuda-${suite}-test PRIVATE /EHsc)
    endif()
endforeach()
foreach(case conditional-compact-sampling sampling-fallback mapped-copy sampling transfer-copy)
    tyloinfer_test(gpu-heavy tyloinfer-cuda-${case}-test tyloinfer-cuda-runtime-state-test --${case}-check)
endforeach()
foreach(case gdn-independent gdn-short gdn-prefill)
    tyloinfer_test(gpu-heavy tyloinfer-cuda-${case}-test tyloinfer-cuda-attention-window-test --${case}-check)
endforeach()
foreach(case ple-prefix-context ple-hash-lifecycle gdn-prefix-checkpoint qsa-request-projection qsa-live-score qsa-pool-write qsa-history-prime qsa-tail-graph turboquant-kv)
    tyloinfer_test(gpu-fast tyloinfer-cuda-${case}-test tyloinfer-cuda-attention-window-test --${case}-check)
endforeach()
foreach(bits 0 2.5 4)
    tyloinfer_test(gpu-fast tyloinfer-cuda-qsa-stream-graph-${bits}-test tyloinfer-cuda-attention-window-test --qsa-stream-graph-check)
    set_tests_properties(tyloinfer-cuda-qsa-stream-graph-${bits}-test PROPERTIES ENVIRONMENT "TYLOINFER_KV_TURBOQUANT_BITS=${bits};TYLOINFER_KV_STREAM_GRAPHS=1;TYLOINFER_MEMORY_ARCHITECTURE=discrete")
endforeach()

mfq_add_cuda_test(gpu-heavy tyloinfer-cuda-tq-cache-test
    tq_cache_test.cpp mfq-cuda-test-cases mfq-cuda-engine mfq-engine)

add_executable(tyloinfer-cuda-qsa-tq-fa-test qsa_tq_fa_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-tq-fa-test)
target_compile_definitions(tyloinfer-cuda-qsa-tq-fa-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-qsa-tq-fa-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-qsa-tq-fa-test)

add_executable(tyloinfer-cuda-gguf-prefill-fusion-test gguf_prefill_fusion_test.cpp)
add_executable(tyloinfer-cuda-moe-routing-test moe_routing_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-moe-routing-test)
target_compile_definitions(tyloinfer-cuda-moe-routing-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-moe-routing-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-fast tyloinfer-cuda-moe-routing-test)
mfq_configure_cuda_engine_target(tyloinfer-cuda-gguf-prefill-fusion-test)
target_compile_definitions(tyloinfer-cuda-gguf-prefill-fusion-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-gguf-prefill-fusion-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-prefill-fusion-test)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-routed-mmq-test tyloinfer-cuda-gguf-prefill-fusion-test --routed-mmq-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-admitted-decode-test tyloinfer-cuda-gguf-prefill-fusion-test --admitted-decode-check)

add_executable(tyloinfer-cuda-gguf-small-window-fusion-test gguf_small_window_fusion_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-gguf-small-window-fusion-test)
target_compile_definitions(tyloinfer-cuda-gguf-small-window-fusion-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-gguf-small-window-fusion-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-small-window-fusion-test)
tyloinfer_test(gpu-fast tyloinfer-mmq-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --mmq-contract)
tyloinfer_test(gpu-fast tyloinfer-combined-ffn-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --combined-contract)
tyloinfer_test(gpu-fast tyloinfer-cpu-expert-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --cpu-expert-contract)
tyloinfer_test(gpu-fast tyloinfer-cpu-auto-balance-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --cpu-auto-balance-contract)
tyloinfer_test(gpu-heavy tyloinfer-host-evacuation-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --host-evacuation-contract)
tyloinfer_test(gpu-fast tyloinfer-routed-speculative-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --routed-speculative-contract)
tyloinfer_test(gpu-fast tyloinfer-routed-activation-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --routed-activation-contract)
set_tests_properties(tyloinfer-cpu-expert-contract-test tyloinfer-cpu-auto-balance-contract-test
    tyloinfer-host-evacuation-contract-test tyloinfer-routed-speculative-contract-test
    tyloinfer-routed-activation-contract-test PROPERTIES TIMEOUT 60)

add_executable(tyloinfer-cuda-qsa-ram-test qsa_ram_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-ram-test)
target_link_libraries(tyloinfer-cuda-qsa-ram-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-qsa-ram-test)

add_executable(tyloinfer-cuda-qsa-tq-cache-test qsa_tq_cache_test.cpp)
add_executable(tyloinfer-cuda-qsa-ram-runtime-test qsa_ram_runtime_test.cpp)
add_executable(tyloinfer-cuda-qsa-ram-prefix-test qsa_ram_prefix_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-ram-prefix-test)
target_compile_definitions(tyloinfer-cuda-qsa-ram-prefix-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-qsa-ram-prefix-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-qsa-ram-prefix-test)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-ram-runtime-test)
target_compile_definitions(tyloinfer-cuda-qsa-ram-runtime-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-qsa-ram-runtime-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-qsa-ram-runtime-test tyloinfer-cuda-qsa-ram-runtime-test ${CMAKE_CURRENT_BINARY_DIR}/qsa-ram-runtime-ssd-test-data)
tyloinfer_test(gpu-fast mfq-flash-next-rotary-yarn-test tyloinfer-cuda-qsa-ram-runtime-test --rotary-yarn-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-qsa-fixed-ssd-graph-test tyloinfer-cuda-qsa-ram-runtime-test
    ${CMAKE_CURRENT_BINARY_DIR}/qsa-fixed-ssd-graph-test-data --fixed)
tyloinfer_test(gpu-fast tyloinfer-cuda-qsa-cpu-indexer-test tyloinfer-cuda-qsa-ram-runtime-test
    ${CMAKE_CURRENT_BINARY_DIR}/qsa-cpu-indexer-test-data --cpu-indexer)
mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-tq-cache-test)
target_compile_definitions(tyloinfer-cuda-qsa-tq-cache-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(tyloinfer-cuda-qsa-tq-cache-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-qsa-tq-cache-test)
add_executable(tyloinfer-cuda-gguf-runtime-test gguf_runtime_test.cpp)
add_executable(tyloinfer-cuda-dflash2-test dflash2_test.cpp)
add_executable(tyloinfer-cuda-gguf-window-test gguf_window_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-gguf-window-test)
target_link_libraries(tyloinfer-cuda-gguf-window-test PRIVATE mfq-cuda-engine)
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-window-test)
add_executable(tyloinfer-cuda-gr-bf16-test gr_bf16_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-gr-bf16-test)
target_link_libraries(tyloinfer-cuda-gr-bf16-test PRIVATE mfq-cuda-engine)
target_compile_definitions(tyloinfer-cuda-gr-bf16-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
if(MSVC)
    target_compile_options(tyloinfer-cuda-gr-bf16-test PRIVATE /EHsc)
endif()
tyloinfer_test(gpu-fast tyloinfer-cuda-gr-bf16-test)
tyloinfer_test(gpu-fast tyloinfer-cuda-gr-prefill-mix tyloinfer-cuda-gr-bf16-test --prefill-mix-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gr-prefill-read tyloinfer-cuda-gr-bf16-test --prefill-read-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gr-post-mixed tyloinfer-cuda-gr-bf16-test --post-mixed-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-shared-gate-fp32 tyloinfer-cuda-gr-bf16-test --shared-gate-multiply-check)
mfq_configure_cuda_engine_target(tyloinfer-cuda-dflash2-test)
target_link_libraries(tyloinfer-cuda-dflash2-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
target_compile_definitions(tyloinfer-cuda-dflash2-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
if(MSVC)
    target_compile_options(tyloinfer-cuda-dflash2-test PRIVATE /EHsc)
endif()
tyloinfer_test(gpu-fast tyloinfer-cuda-dflash2-test tyloinfer-cuda-dflash2-test ${CMAKE_CURRENT_BINARY_DIR}/dflash2-fixture)
tyloinfer_test(cpu tyloinfer-dflash2-weight-pack-test tyloinfer-cuda-dflash2-test --weight-quant-check)
set_tests_properties(tyloinfer-dflash2-weight-pack-test PROPERTIES SKIP_RETURN_CODE 77)
tyloinfer_test(gpu-fast tyloinfer-dflash2-dense-target-hidden-test tyloinfer-cuda-dflash2-test --dense-target-hidden-check)
set_tests_properties(tyloinfer-cuda-dflash2-test PROPERTIES
    ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/no-plugins")
if(TARGET tyloinfer-opt-dflash2)
    add_dependencies(tyloinfer-cuda-dflash2-test tyloinfer-opt-dflash2)
    foreach(mode IN ITEMS present off)
        set(test_name tyloinfer-dflash2-package-${mode}-test)
        tyloinfer_test(gpu-fast ${test_name} tyloinfer-cuda-dflash2-test
            --package-${mode} ${CMAKE_CURRENT_BINARY_DIR}/dflash2-${mode}-fixture)
        set_tests_properties(${test_name} PROPERTIES
            ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins;TYLOINFER_MODEL_OPTIMIZATIONS=$<IF:$<STREQUAL:${mode},off>,off,auto>")
    endforeach()
endif()
add_executable(tyloinfer-cuda-dflash2-q4-test dflash2_q4_test.cpp)
mfq_configure_cuda_engine_target(tyloinfer-cuda-dflash2-q4-test)
target_link_libraries(tyloinfer-cuda-dflash2-q4-test PRIVATE mfq-cuda-engine)
target_compile_definitions(tyloinfer-cuda-dflash2-q4-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
if(MSVC)
    target_compile_options(tyloinfer-cuda-dflash2-q4-test PRIVATE /EHsc)
endif()
tyloinfer_test(cpu tyloinfer-dflash2-q4-weight-pack-test tyloinfer-cuda-dflash2-q4-test --cpu)
set_tests_properties(tyloinfer-dflash2-q4-weight-pack-test PROPERTIES SKIP_RETURN_CODE 77)
tyloinfer_test(gpu-fast tyloinfer-cuda-dflash2-q4-test)
mfq_configure_cuda_engine_target(tyloinfer-cuda-gguf-runtime-test)
target_link_libraries(tyloinfer-cuda-gguf-runtime-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
target_compile_definitions(tyloinfer-cuda-gguf-runtime-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
if(MSVC)
    target_compile_options(tyloinfer-cuda-gguf-runtime-test PRIVATE /EHsc)
endif()
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-iq-codebooks tyloinfer-cuda-gguf-quant-test --iq-codebook-check)
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-quad-storage tyloinfer-cuda-gguf-small-window-fusion-test --quad-storage-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-quad-decode tyloinfer-cuda-gguf-quant-test --quad-decode-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-m1-residual tyloinfer-cuda-gguf-quant-test --m1-residual-check)
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-runtime-test)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-streamed-q6-test tyloinfer-cuda-gguf-runtime-test --streamed-q6-check)
tyloinfer_test(gpu-heavy tyloinfer-shared-f32-stream-test tyloinfer-cuda-gguf-runtime-test --shared-f32-stream-check)
set_tests_properties(tyloinfer-shared-f32-stream-test PROPERTIES TIMEOUT 180)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-gr-prepare-test tyloinfer-cuda-gguf-small-window-fusion-test --residual-pre-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-mmq-swiglu-test tyloinfer-cuda-gguf-prefill-fusion-test --mmq-swiglu-check)
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-prefill-stream-test tyloinfer-cuda-gguf-small-window-fusion-test --prefill-stream-check)
set_tests_properties(tyloinfer-cuda-gguf-prefill-stream-test PROPERTIES ENVIRONMENT "TYLOINFER_PREFILL_TENSORCORE=auto")
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-prefill-precision-test tyloinfer-cuda-gguf-small-window-fusion-test --prefill-precision-check)
set_tests_properties(tyloinfer-cuda-gguf-prefill-precision-test PROPERTIES ENVIRONMENT "TYLOINFER_GGUF_PREFILL_TENSORCORE=1")
tyloinfer_test(gpu-fast tyloinfer-gguf-speculative-journal-test tyloinfer-cuda-gguf-prefill-fusion-test --speculative-journal-check)
tyloinfer_test(gpu-fast tyloinfer-tq-cpu-expert-graph-test tyloinfer-cuda-tq-cache-test --tq-host-graph-check)
tyloinfer_test(gpu-fast tyloinfer-gguf-expert-image-test tyloinfer-cuda-gguf-runtime-test --expert-image-check)
tyloinfer_test(gpu-fast tyloinfer-gguf-mmq-schedule-test tyloinfer-cuda-gguf-prefill-fusion-test --mmq-schedule-check)
tyloinfer_test(gpu-fast tyloinfer-routed-backup-host-copy-test tyloinfer-cuda-tq-cache-test --backup-host-copy-check)
set_tests_properties(tyloinfer-routed-backup-host-copy-test PROPERTIES TIMEOUT 30)
tyloinfer_test(gpu-heavy tyloinfer-gguf-row-graph-test tyloinfer-cuda-gguf-prefill-fusion-test --row-graph-check)
tyloinfer_test(gpu-fast tyloinfer-gguf-decode-budget-test tyloinfer-cuda-tq-cache-test --decode-budget-check)
tyloinfer_test(gpu-fast tyloinfer-row-prefetch-contract-test tyloinfer-cuda-gguf-prefill-fusion-test --row-prefetch-check)
tyloinfer_test(gpu-fast tyloinfer-prefix-dense-loan-test tyloinfer-cuda-gguf-prefill-fusion-test --prefix-dense-loan-check)
tyloinfer_test(gpu-fast tyloinfer-gguf-loader-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --loader-contract-check)
tyloinfer_test(gpu-fast tyloinfer-dense-f32-projection-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --small-f32-projection-check)
tyloinfer_test(gpu-fast tyloinfer-normalized-projection-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --normalized-projection-contract)
tyloinfer_test(gpu-fast tyloinfer-model-embedding-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --model-embedding-contract)
tyloinfer_test(gpu-fast tyloinfer-native-activation-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --native-activation-contract)
tyloinfer_test(gpu-fast tyloinfer-dense-pairs-contract-test tyloinfer-cuda-gguf-small-window-fusion-test --dense-pairs-contract)
tyloinfer_test(gpu-fast tyloinfer-target-mlp-loan-test tyloinfer-cuda-tq-cache-test --target-mlp-loan)
tyloinfer_test(gpu-fast tyloinfer-tq-weight-rebinding-test tyloinfer-cuda-tq-cache-test --weight-rebinding-check)
tyloinfer_test(gpu-fast tyloinfer-session-capture-placement-test tyloinfer-cuda-tq-cache-test --session-capture-placement)
set_tests_properties(tyloinfer-session-capture-placement-test PROPERTIES TIMEOUT 60)
tyloinfer_test(gpu-fast tyloinfer-routed-storage-contract-test tyloinfer-cuda-tq-cache-test --routed-storage-contract)
tyloinfer_test(gpu-fast tyloinfer-routed-image-integration-test tyloinfer-cuda-tq-cache-test --routed-image-integration-check)
tyloinfer_test(gpu-fast tyloinfer-projection-input-scope-test tyloinfer-cuda-tq-cache-test --projection-input-scope-check)
tyloinfer_test(gpu-heavy tyloinfer-gguf-prefill-phase-test tyloinfer-cuda-gguf-runtime-test --prefill-phase-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-prepared-projection-test tyloinfer-cuda-gguf-small-window-fusion-test --prepared-projection-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-gated-input-test tyloinfer-cuda-gguf-prefill-fusion-test --gated-input-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-interleaved-projection-test tyloinfer-cuda-gguf-small-window-fusion-test --interleaved-projection-check)
tyloinfer_test(gpu-heavy tyloinfer-cuda-gguf-iq4-decode-consistency-test tyloinfer-cuda-gguf-small-window-fusion-test --iq4-decode-consistency-check)
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-parallel-projection-test tyloinfer-cuda-gguf-small-window-fusion-test --parallel-projection-check)
mfq_configure_cuda_engine_target(mfq-deepseek-v41-ced-test)
target_link_libraries(mfq-deepseek-v41-ced-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
target_compile_definitions(mfq-deepseek-v41-ced-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
tyloinfer_test(gpu-heavy mfq-deepseek-v41-ced-test)
add_executable(mfq-deepseek-v41-engram-test deepseek_v41_engram_test.cpp)
target_link_libraries(mfq-deepseek-v41-engram-test PRIVATE mfq-cuda-engine)
mfq_configure_cuda_engine_target(mfq-deepseek-v41-engram-test)
target_compile_definitions(mfq-deepseek-v41-engram-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
tyloinfer_test(gpu-fast mfq-deepseek-v41-engram-test)
add_executable(mfq-deepseek-v41-vision-test deepseek_v41_vision_test.cpp)
mfq_configure_cuda_engine_target(mfq-deepseek-v41-vision-test)
target_link_libraries(mfq-deepseek-v41-vision-test PRIVATE mfq-cuda-engine)
target_compile_definitions(mfq-deepseek-v41-vision-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
tyloinfer_test(gpu-fast mfq-deepseek-v41-vision-test)
if(MSVC)
    target_compile_options(mfq-deepseek-v41-vision-test PRIVATE /EHsc)
    target_compile_options(mfq-deepseek-v41-ced-test PRIVATE /EHsc)
endif()
add_executable(mfq-cuda-deepseek-v41-axial-vision-test
    deepseek_v41_axial_vision_gpu_test.cpp)
mfq_configure_cuda_engine_target(mfq-cuda-deepseek-v41-axial-vision-test)
target_compile_definitions(mfq-cuda-deepseek-v41-axial-vision-test PRIVATE
    TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(mfq-cuda-deepseek-v41-axial-vision-test PRIVATE mfq-cuda-engine)
target_compile_features(mfq-cuda-deepseek-v41-axial-vision-test PRIVATE cxx_std_20)
tyloinfer_test(gpu-fast mfq-cuda-deepseek-v41-axial-vision-test)

mfq_add_cuda_test(gpu-fast mfq-cuda-weight-loader-test
    weight_loader_test.cpp mfq-cuda-test-cases mfq-cuda-engine mfq-engine)
target_sources(mfq-cuda-weight-loader-test PRIVATE
    native_expert_source_test.cpp
    gguf_row_correction_test.cpp)
target_compile_definitions(mfq-cuda-weight-loader-test PRIVATE
    TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
if(MSVC)
    target_compile_options(mfq-cuda-weight-loader-test PRIVATE /EHsc)
endif()
tyloinfer_test(gpu-fast tyloinfer-cuda-gguf-row-correction-test mfq-cuda-weight-loader-test --row-correction-check)
# This fixture contains only host calls to public CUDA operators and models.
set_source_files_properties(mfq_flash_next_test.cu
    PROPERTIES LANGUAGE CXX)
mfq_configure_cuda_engine_target(mfq-flash-next-test)
target_link_libraries(mfq-flash-next-test PRIVATE
    mfq-cuda-engine)
add_executable(mfq-cuda-execution-scope-test
    cuda_execution_scope_test.cpp)
mfq_configure_cuda_engine_target(mfq-cuda-execution-scope-test)
target_compile_definitions(mfq-cuda-execution-scope-test PRIVATE
    TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
target_link_libraries(mfq-cuda-execution-scope-test PRIVATE
    mfq-cuda-engine)
tyloinfer_test(gpu-fast mfq-cuda-execution-scope-test)
if(MSVC)
    target_compile_options(mfq-cuda-execution-scope-test PRIVATE /EHsc)
endif()
# All engine fixtures share the same cyclic static archive dependencies.
get_property(cuda_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(target IN LISTS cuda_targets)
    get_target_property(kind ${target} TYPE)
    get_target_property(libraries ${target} LINK_LIBRARIES)
    if(kind STREQUAL "EXECUTABLE" AND "mfq-cuda-engine" IN_LIST libraries)
        tyloinfer_rescan_cuda_engine(${target})
    endif()
endforeach()

if(TARGET tyloi-engine)
    tyloinfer_test(cpu tyloi-engine-cli-options tyloi-host --transport stdio --continuous-batching 2 --ctx-size 4096 --jev-model jev.tq
                --jev-ctx-size 262144 --jev-yarn-context-extension --help)
    tyloinfer_test(cpu tyloi-engine-rejects-bad-jev-context tyloi-host --jev-ctx-size 0 --help)
    tyloinfer_test(cpu tyloi-engine-rejects-check tyloi-host --check-mfq-container)
    tyloinfer_test(cpu tyloi-engine-rejects-kl tyloi-host --kl-base reference.bin)
    tyloinfer_test(cpu tyloi-engine-rejects-bad-number tyloi-host --port 3x --help)
    tyloinfer_test(cpu tyloi-engine-rejects-missing-value tyloi-host --model --help)
    tyloinfer_test(cpu tyloi-engine-rejects-token-input tyloi-host --ids 1,2 --help)
    set(rejected_cli_tests
        tyloi-engine-rejects-check tyloi-engine-rejects-kl
        tyloi-engine-rejects-bad-number tyloi-engine-rejects-missing-value
        tyloi-engine-rejects-token-input tyloi-engine-rejects-bad-jev-context)
    set_tests_properties(${rejected_cli_tests} PROPERTIES WILL_FAIL TRUE)
    set_property(TEST tyloi-engine-cli-options
        ${rejected_cli_tests} APPEND PROPERTY LABELS tyloi-host)
endif()
if(TARGET mfq-diagnostics)
    tyloinfer_test(gpu-fast mfq-deepseek-v41-runtime-check mfq-diagnostics --check-deepseek-v41)
    tyloinfer_test(cpu mfq-diagnostics-cli-options mfq-diagnostics --ids 1,2 --gen 3 --help)
    tyloinfer_test(cpu mfq-diagnostics-rejects-bad-ids mfq-diagnostics --ids 1,x --help)
    tyloinfer_test(cpu mfq-diagnostics-rejects-kl mfq-diagnostics --kl-base reference.bin)
    tyloinfer_test(cpu mfq-diagnostics-rejects-missing-value mfq-diagnostics --check-linear --check-backend-argmax)
    set_tests_properties(
        mfq-diagnostics-rejects-bad-ids mfq-diagnostics-rejects-kl mfq-diagnostics-rejects-missing-value
        PROPERTIES WILL_FAIL TRUE)
endif()
