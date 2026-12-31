# Native HIP backend (AMD ROCm).
#
# Native kernels and tensor/storage/model code live in this backend tree.
# Kernel sources were produced by hipify and are fixed up incrementally;
# tensor-core tile paths that rely on NVIDIA-only MMA intrinsics are
# excluded from the source lists until they gain MFMA or direct-path
# implementations.

enable_language(HIP)

set(TYLOINFER_HIP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(TYLOINFER_HIP_KERNEL_ROOT "${TYLOINFER_HIP_ROOT}/kernels")

set(TYLOINFER_HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}" CACHE STRING
    "HIP architectures compiled into MFQ HIP targets")

find_package(hip REQUIRED CONFIG
    HINTS "${ROCM_PATH}" "$ENV{ROCM_PATH}" /opt/rocm)
find_package(hipblas REQUIRED CONFIG
    HINTS "${ROCM_PATH}" "$ENV{ROCM_PATH}" /opt/rocm)
find_package(Threads REQUIRED)

add_library(mfq-hip-core STATIC
    ${TYLOINFER_HIP_ROOT}/src/mfq_cuda_context.hip
    ${TYLOINFER_HIP_ROOT}/src/mfq_native_tensor.cpp
    ${TYLOINFER_HIP_ROOT}/src/mfq_native_tensor.hip
    ${TYLOINFER_HIP_ROOT}/src/mfq_f32_matmul_lt.hip
    ${TYLOINFER_HIP_ROOT}/src/mfq_native_tensor_blas.hip
    ${TYLOINFER_HIP_ROOT}/src/mfq_native_tensor_creation.hip
    ${TYLOINFER_HIP_ROOT}/src/mfq_native_tensor_indexing.hip
    ${TYLOINFER_HIP_ROOT}/src/mfq_native_tensor_ops.hip
    ${TYLOINFER_HIP_ROOT}/src/mfq_native_tensor_reduction.hip
    ${TYLOINFER_HIP_ROOT}/src/mfq_native_tensor_signal.hip
    ${TYLOINFER_HIP_ROOT}/src/mfq_native_tensor_sort.hip
)
add_library(mfq::hip-core ALIAS mfq-hip-core)
target_include_directories(mfq-hip-core PUBLIC
    ${TYLOINFER_REPOSITORY_ROOT}/csrc
    ${TYLOINFER_HIP_ROOT}/include
    ${TYLOINFER_HIP_KERNEL_ROOT}
)
target_link_libraries(mfq-hip-core PUBLIC hip::host hipblas mfq-host-parallel)
find_package(hipblaslt QUIET CONFIG HINTS "${ROCM_PATH}" "$ENV{ROCM_PATH}" /opt/rocm)
if(TARGET roc::hipblaslt)
    target_link_libraries(mfq-hip-core PRIVATE roc::hipblaslt)
    target_compile_definitions(mfq-hip-core PRIVATE TYLOINFER_HAVE_HIPBLASLT=1)
    # ROCm wheels copy development libraries without their kernel data. Load
    # the runtime copy so hipBLASLt can find its adjacent Tensile kernels.
    get_filename_component(TYLOINFER_ROCM_WHEEL_BASE "${hipblaslt_DIR}/../../../.." ABSOLUTE)
    set(TYLOINFER_ROCM_WHEEL_LIB "${TYLOINFER_ROCM_WHEEL_BASE}/_rocm_sdk_libraries/lib")
    if(EXISTS "${TYLOINFER_ROCM_WHEEL_LIB}/hipblaslt/library")
        # The wheel's LD_LIBRARY_PATH also contains the incomplete devel copy.
        target_link_options(mfq-hip-core INTERFACE
            "LINKER:--disable-new-dtags,-rpath,${TYLOINFER_ROCM_WHEEL_LIB}")
    endif()
endif()
target_compile_features(mfq-hip-core PUBLIC cxx_std_20)
set_target_properties(mfq-hip-core PROPERTIES
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED ON
    HIP_ARCHITECTURES "${TYLOINFER_HIP_ARCHITECTURES}"
    POSITION_INDEPENDENT_CODE ON
)

set(TYLOINFER_HIP_KERNEL_SOURCES
    ${TYLOINFER_HIP_KERNEL_ROOT}/tq_gr.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/tq_gr_dense.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/tq_shared.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/tq_moe.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/tq_projection.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/tq_prefill.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/tq_input_gate.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/acc.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/activation.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/attention.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/attention_mma.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/embedding.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/selected_attention.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/qwen4_exp.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/glm5_next.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/gated_delta_net.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/gdn_stateful_decode.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/gdn_decode_window.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/kv_cache.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/paged_kv.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/moe.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/moe_route.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/mx_matmul.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/mxfp8_grouped.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/norm.hip
    # The signed Hadamard transform is also used by the sparse indexer.
    ${TYLOINFER_HIP_KERNEL_ROOT}/nepq.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/rope.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/sampling.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/ssm_conv.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/selective_state_scan.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/deepseek_v41.hip
    ${TYLOINFER_HIP_ROOT}/kernels/kv_quantization.hip
    ${TYLOINFER_HIP_ROOT}/kernels/kv_hot_cache.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/deepseek_v4_hc.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/deepseek_v4_attention.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/deepseek_v4_fp4.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/deepseek_v41_index.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/deepseek_v41_block_sort.hip
    ${TYLOINFER_HIP_KERNEL_ROOT}/glm_dsa.hip
)


add_library(mfq-hip-native-kernels STATIC
    ${TYLOINFER_HIP_KERNEL_SOURCES}
    ${TYLOINFER_HIP_ROOT}/runtime/moe_pipeline.hip
    ${TYLOINFER_HIP_ROOT}/apps/ggml_cuda_compat.hip
)
add_library(mfq::hip-native-kernels ALIAS mfq-hip-native-kernels)
target_compile_definitions(mfq-hip-native-kernels PRIVATE

    TYLOINFER_NATIVE_CUDA_RUNTIME=1
)
target_include_directories(mfq-hip-native-kernels PRIVATE
    ${TYLOINFER_REPOSITORY_ROOT}
    ${PROJECT_SOURCE_DIR}
    ${TYLOINFER_HIP_ROOT}/include
    ${TYLOINFER_HIP_KERNEL_ROOT}
)
target_link_libraries(mfq-hip-native-kernels
    PUBLIC mfq-hip-core
    PRIVATE mfq-core mfq-ggml-device-headers
)
set_target_properties(mfq-hip-native-kernels PROPERTIES
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED ON
    HIP_ARCHITECTURES "${TYLOINFER_HIP_ARCHITECTURES}"
    POSITION_INDEPENDENT_CODE ON
)

if(BUILD_TESTING)
    # The CUDA backend's test sources compile directly as HIP translation
    # units: hipcc accepts <<<>>> launches, and tests/cuda_compat maps the
    # cuda_* runtime API names onto hip.
    set(TYLOINFER_HIP_TEST_INCLUDES
        ${TYLOINFER_HIP_ROOT}/tests/cuda_compat
        ${TYLOINFER_REPOSITORY_ROOT}
        ${PROJECT_SOURCE_DIR}
        ${TYLOINFER_HIP_ROOT}
        ${TYLOINFER_HIP_ROOT}/include
        ${TYLOINFER_HIP_ROOT}/ops/common/include
        ${TYLOINFER_HIP_ROOT}/ops/tq/include
        ${TYLOINFER_HIP_ROOT}/ops/mfq/include
        ${TYLOINFER_HIP_KERNEL_ROOT}
    )
    function(mfq_add_hip_test target source)
        add_executable(${target} ${source})
        set_source_files_properties(${source} PROPERTIES LANGUAGE HIP)
        target_include_directories(${target} PRIVATE ${TYLOINFER_HIP_TEST_INCLUDES})
        target_compile_definitions(${target} PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1)
        target_compile_features(${target} PRIVATE cxx_std_20)
        set_target_properties(${target} PROPERTIES
            HIP_STANDARD 20
            HIP_STANDARD_REQUIRED ON
            HIP_ARCHITECTURES "${TYLOINFER_HIP_ARCHITECTURES}"
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/hip-tests"
        )
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77)
    endfunction()

    mfq_add_hip_test(mfq-hip-context-test
        ${TYLOINFER_HIP_ROOT}/tests/mfq_cuda_context_test.cu)
    target_link_libraries(mfq-hip-context-test PRIVATE mfq-hip-core)
    target_compile_options(mfq-hip-context-test PRIVATE -UNDEBUG)
    add_test(NAME mfq-hip-context-memory-limit-test COMMAND mfq-hip-context-test --memory-limit)
    set_tests_properties(mfq-hip-context-memory-limit-test PROPERTIES SKIP_RETURN_CODE 77)

    mfq_add_hip_test(mfq-hip-wave-test
        ${TYLOINFER_HIP_ROOT}/tests/mfq_hip_wave_test.hip)
    target_link_libraries(mfq-hip-wave-test PRIVATE hip::host)

    mfq_add_hip_test(mfq-hip-activation-test
        ${TYLOINFER_HIP_ROOT}/tests/mfq_cuda_activation_test.cu)
    target_link_libraries(mfq-hip-activation-test PRIVATE
        mfq-hip-core mfq-hip-native-kernels)

    mfq_add_hip_test(mfq-hip-attention-mma-test
        ${TYLOINFER_HIP_ROOT}/tests/attention_mma_test.cu)
    target_link_libraries(mfq-hip-attention-mma-test PRIVATE
        mfq-hip-core mfq-hip-native-kernels mfq-core mfq-ggml)

    mfq_add_hip_test(mfq-hip-attention-decode-test
        ${TYLOINFER_HIP_ROOT}/tests/attention_decode_test.cu)
    target_link_libraries(mfq-hip-attention-decode-test PRIVATE
        mfq-hip-core mfq-hip-native-kernels)

    mfq_add_hip_test(mfq-hip-native-tensor-test
        ${TYLOINFER_HIP_ROOT}/tests/mfq_native_tensor_cuda_test.cu)
    target_link_libraries(mfq-hip-native-tensor-test PRIVATE mfq-hip-core)

    mfq_add_hip_test(mfq-hip-paged-kv-test
        ${TYLOINFER_HIP_ROOT}/tests/mfq_paged_kv_test.cu)
    target_link_libraries(mfq-hip-paged-kv-test PRIVATE
        mfq-hip-core mfq-hip-native-kernels)

    mfq_add_hip_test(mfq-hip-recurrent-mixer-test ${TYLOINFER_HIP_ROOT}/tests/recurrent_mixer_ops_test.hip)
    target_link_libraries(mfq-hip-recurrent-mixer-test PRIVATE mfq-hip-core mfq-hip-native-kernels)
endif()

