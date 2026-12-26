# Native CUDA backend. Compute, execution and loading targets do not require
# the optional service transport; only the runtime service below does.

set(TYLOINFER_CUDA_ROOT "${PROJECT_SOURCE_DIR}/engine/backends/cuda")
# Shared CUDA kernel sources are owned by the native inference backend.
set(TYLOINFER_CUDA_KERNEL_ROOT "${PROJECT_SOURCE_DIR}/engine/backends/cuda/kernels")

set(TYLOINFER_CUDA_ARCHITECTURES "" CACHE STRING
    "Optional CUDA architecture override; otherwise use CMAKE_CUDA_ARCHITECTURES, CUDAARCHS or native")
if(NOT "${TYLOINFER_CUDA_ARCHITECTURES}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}")
elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_mfq_cuda_architectures native)
    if(NOT "$ENV{CUDAARCHS}" STREQUAL "")
        set(_mfq_cuda_architectures "$ENV{CUDAARCHS}")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${_mfq_cuda_architectures}" CACHE STRING
        "CUDA architectures compiled into MFQ CUDA targets")
    unset(_mfq_cuda_architectures)
endif()

enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# Keep the override cache empty unless explicitly set, so later changes to the
# standard CMake option are honored on reconfigure.
set(TYLOINFER_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_subdirectory("${PROJECT_SOURCE_DIR}/engine/models/lfm3" d1)

add_library(mfq-cuda-core STATIC
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/env.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/device.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/stream.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/memory.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/graph.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/context.cu
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/vmm.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/tensor.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/host_math.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/host_blas.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/host_index.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/tensor.cu
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/blas.cu
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/creation.cu
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/indexing.cu
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/ops.cu
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/reduction.cu
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/signal.cu
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor/sort.cu
)
add_library(mfq::cuda-core ALIAS mfq-cuda-core)
# The native context/tensor units only need their own headers plus the CUDA SDK;
# the kernel declarations stay out of the interface.
target_include_directories(mfq-cuda-core PRIVATE
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_include_directories(mfq-cuda-core PRIVATE
    ${PROJECT_SOURCE_DIR}
)
target_link_libraries(mfq-cuda-core PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cuda_driver mfq-host-parallel mfq-host-memory)
target_link_libraries(mfq-cuda-core PUBLIC mfq-tensor)
if(WIN32)
    target_link_libraries(mfq-cuda-core PRIVATE dxgi)
endif()
target_compile_features(mfq-cuda-core PUBLIC cxx_std_20)
target_compile_options(mfq-cuda-core PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
)
set_target_properties(mfq-cuda-core PROPERTIES
    CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

set(TYLOINFER_CUDA_KERNEL_SOURCES
    ${TYLOINFER_CUDA_ROOT}/kernels/hy4_flash/attention.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/hy4_flash/index_pool.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/attention/relative.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/low_rank_blend.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/inkling2/attention.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/inkling2/loop_mixing.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/channel_fp8.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/sq/fp8.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/attention/qsa/ram.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/attention/qsa/tq.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/attention/qsa/tq_fa.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/attention/qsa/tq_encode.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/attention/qsa/tq_fit.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/linear.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/moe/routed_snapshot.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/activation.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/dense/m1_aligned.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/residual/m1_residual.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/quad/storage.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/quad/matvec.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/quad/small_m.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/quad/decode.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/norm/qk.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/input.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/compact/compact.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/compact/async.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/residual/row_residual.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/residual/residual.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/residual/residual_prepare.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/q6_group.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/gemm.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/tensorcore.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/prefill/scale.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/mmq/mmq.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/window.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/attention/dflash2/attention.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/attention/dflash2/gemm.cu
    ${TYLOINFER_CUDA_ROOT}/kernels/attention/dflash2/q4.cu
    # DeepSeek indexers use this signed Hadamard transform in native TQ/GGUF too.
    ${TYLOINFER_CUDA_KERNEL_ROOT}/hadamard/transform.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/elementwise/acc.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/elementwise/activation.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/attention/dense.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/attention/mma.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/attention/deepseek_v4.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/ffn/hyperconnection.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/ffn/independent_hc.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/attention/deepseek_v41.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/embedding/lookup.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/attention/selected.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/attention/sparse_mma_raw.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/qwen4_exp.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/embedding/ple.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/recurrent/gdn/delta.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/recurrent/gdn/replay.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/recurrent/gdn/replay_updates.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/recurrent/gdn/decode_window.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/attention/dsa.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/kv/cache.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/kv/paged.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/moe/routing.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/projection/mx/matmul.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/projection/tq/ops.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/projection/tq/indexed_images.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/norm/norm.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/rope/rotary.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/sampling/sample.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/recurrent/scan.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/recurrent/convolution.cu
)

add_library(mfq-cuda-native-kernels STATIC
    ${TYLOINFER_CUDA_KERNEL_SOURCES}
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/acc.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/norm/rms.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/activation.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/qwen4_exp.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/selected_attention.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/embedding.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/kv_cache.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ssm_conv.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/gdn/recurrence.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/rope/rotary.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/sampling/launch.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/glm5_next.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/dense.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/experts/launch.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/mx/launch.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/fp8_sq/launch.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/hadamard.cpp
    ${TYLOINFER_CUDA_KERNEL_ROOT}/projection/dense.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/kv/quantization.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/kv/hot_cache.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/ffn/shared_gate.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/moe/pipeline.cu
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/ggml.cu
)
add_library(mfq::cuda-native-kernels ALIAS mfq-cuda-native-kernels)
set(_tyloinfer_ggml_cuda ${PROJECT_SOURCE_DIR}/components/ggml/src/ggml-cuda)
target_sources(mfq-cuda-native-kernels PRIVATE ${_tyloinfer_ggml_cuda}/quantize.cu)
# One format list keeps contiguous and pointer-table MMQ instantiations aligned.
set(_tyloinfer_mmq_types Q2_0 Q2_K IQ1_S IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS Q8_0 Q4_K Q5_K Q6_K Q5_1)
foreach(_type IN LISTS _tyloinfer_mmq_types)
    set(_tyloinfer_mmq_hook "")
    if(_type STREQUAL "Q2_K")
        set(_tyloinfer_mmq_hook "#include \"${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/mmq/q2_k.cuh\"")
    endif()
    set(_mmq_instance ${CMAKE_CURRENT_BINARY_DIR}/gguf-mmq-${_type}.cu)
    configure_file(${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/mmq/instance.cu.in ${_mmq_instance} @ONLY)
    target_sources(mfq-cuda-native-kernels PRIVATE ${_mmq_instance})
endforeach()
# llama.cpp 51fe42c5d14bfb9adf0612ff98a9ab79e0e7275c (MIT).
# The table scheduler mirrors this vendored MMQ scheduler. Changes to its tile
# traversal require re-syncing and bitwise parity checks, on every architecture.
file(READ ${_tyloinfer_ggml_cuda}/mmq.cuh _tyloinfer_mmq_source)
string(REPLACE "\r\n" "\n" _tyloinfer_mmq_source "${_tyloinfer_mmq_source}")
string(SHA256 _tyloinfer_mmq_hash "${_tyloinfer_mmq_source}")
if(NOT _tyloinfer_mmq_hash STREQUAL "724a24512bace8b23924ed76a667c4259199cbb5d144a9494dd7aded376cf74f")
    message(FATAL_ERROR "Vendored MMQ changed: synchronize kernels/projection/gguf/mmq/tab.cuh and run the direct-MMQ parity tests")
endif()
set(_tyloinfer_tab_header ${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/mmq/tab.cuh)
foreach(_type IN LISTS _tyloinfer_mmq_types)
    set(_tyloinfer_mmq_hook "")
    if(_type STREQUAL "Q2_K")
        set(_tyloinfer_mmq_hook "#include \"${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/mmq/q2_k.cuh\"")
    endif()
    set(_tab_instance ${CMAKE_CURRENT_BINARY_DIR}/gguf-mmq-tab-${_type}.cu)
    configure_file(${TYLOINFER_CUDA_ROOT}/kernels/projection/gguf/mmq/tab_instance.cu.in ${_tab_instance} @ONLY)
    target_sources(mfq-cuda-native-kernels PRIVATE ${_tab_instance})
endforeach()

# Keep the shared packed math in incremental builds even when nvcc's depfile
# omits headers from a heavily inlined translation unit on Windows.
set_property(SOURCE
    ${TYLOINFER_CUDA_KERNEL_ROOT}/moe/pipeline.cu
    APPEND PROPERTY OBJECT_DEPENDS "${TYLOINFER_CUDA_KERNEL_ROOT}/shared_storage.cuh")
set_source_files_properties(${TYLOINFER_CUDA_KERNEL_ROOT}/ffn/residual/fused.cu PROPERTIES
    COMPILE_OPTIONS "--maxrregcount=80")
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
    set_property(SOURCE ${TYLOINFER_CUDA_KERNEL_ROOT}/ffn/residual/fused.cu APPEND
        PROPERTY COMPILE_OPTIONS "--split-compile=0")
endif()
target_include_directories(mfq-cuda-native-kernels PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${TYLOINFER_REPOSITORY_ROOT}
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor
    # GGML public headers precede backend-private kernel headers.
    ${PROJECT_SOURCE_DIR}/components/ggml/include
    ${TYLOINFER_CUDA_KERNEL_ROOT}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(mfq-cuda-native-kernels
    PRIVATE mfq-cuda-core CUDA::cuda_driver mfq-formats mfq-ggml-internal-headers mfq-ggml
)
target_compile_options(mfq-cuda-native-kernels PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>"
)
set_target_properties(mfq-cuda-native-kernels PROPERTIES
    CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
    foreach(mfq_cuda_target mfq-cuda-core mfq-cuda-native-kernels)
        target_compile_options(${mfq_cuda_target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
        )
    endforeach()
endif()

set(TYLOINFER_NCCL_ROOT "" CACHE PATH
    "Optional NCCL installation root for tensor-parallel inference")
if(UNIX)
    find_library(TYLOINFER_NCCL_LIBRARY
        NAMES nccl libnccl.so.2
        HINTS
            "${TYLOINFER_NCCL_ROOT}/lib"
            "${TYLOINFER_NCCL_ROOT}/lib64"
            "$ENV{NCCL_ROOT}/lib"
            "$ENV{NCCL_ROOT}/lib64")
    find_path(TYLOINFER_NCCL_INCLUDE_DIR
        NAMES nccl.h
        HINTS
            "${TYLOINFER_NCCL_ROOT}/include"
            "$ENV{NCCL_ROOT}/include")
endif()

find_package(OpenMP QUIET)

function(mfq_configure_cuda_backend_target target)
        target_include_directories(${target} PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${TYLOINFER_REPOSITORY_ROOT}
        ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native
        ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor
        ${TYLOINFER_CUDA_KERNEL_ROOT}
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_link_libraries(${target} PRIVATE
        mfq-formats
        mfq-cpu-ops
        mfq-json
        mfq-ggml-internal-headers
    )
    target_compile_features(${target} PRIVATE cxx_std_20)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(TYLOINFER_NCCL_LIBRARY AND TYLOINFER_NCCL_INCLUDE_DIR)
        target_include_directories(${target} PRIVATE "${TYLOINFER_NCCL_INCLUDE_DIR}")
        target_link_libraries(${target} PRIVATE "${TYLOINFER_NCCL_LIBRARY}")
        target_compile_definitions(${target} PRIVATE TYLOINFER_HAVE_NCCL=1)
    endif()
endfunction()

set(TYLOINFER_CUDA_OP_SOURCES
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/dispatch.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/loop.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/latent.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/independent_hc.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/tensor.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/profile.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/compact.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/mhc.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/engram.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/ffn.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/experts/host.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/mlp.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/dense.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/experts/routed.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/experts/prefill.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/residual.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/profile.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/collectives.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/attention.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/kv/cache.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/kv/storage.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/kv/gather.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/gdn/attention.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/qsa.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/ple.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/csa.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/rope/positions.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/norm/dispatch.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/rope/rope.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/experts/routes.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/experts/shared.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/gated_residual.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/tq/tensor.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/tq/rows.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/tq/routed.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/tq/prefill.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/ffn/tq/banks.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/mx/tensor.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/quant_linear.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/gguf/projection.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/gguf/rows.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/gguf/rotation.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/gguf/row_correction.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/gguf/residual.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/projection.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/host_experts.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/expert_projection.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/mmq.cpp
)

list(APPEND TYLOINFER_CUDA_OP_SOURCES
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/projection/fp8_sq/tensor.cpp)
add_library(mfq-cuda-ops OBJECT ${TYLOINFER_CUDA_OP_SOURCES})
mfq_configure_cuda_backend_target(mfq-cuda-ops)
target_link_libraries(mfq-cuda-ops PRIVATE mfq-quant-readers mfq-host-memory)
target_compile_definitions(mfq-cuda-ops PRIVATE NOMINMAX)
set_target_properties(mfq-cuda-ops PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(TYLOINFER_CUDA_EXECUTION_SOURCES
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/options.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/config.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/executor.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/route_readback.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/route_stats.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/kv/memory.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/kv/read_ahead.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/kv/allocation.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/qsa/ram_cache.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/qsa/tq_cache.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/working_set.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/graph/decode.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/tq/resources.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/graph/window.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/graph/registry.cpp
)
add_library(mfq-cuda-execution OBJECT ${TYLOINFER_CUDA_EXECUTION_SOURCES})
mfq_configure_cuda_backend_target(mfq-cuda-execution)
target_link_libraries(mfq-cuda-execution PRIVATE mfq-cpu-execution mfq-engine)
target_compile_definitions(mfq-cuda-execution PRIVATE NOMINMAX)
set_target_properties(mfq-cuda-execution PROPERTIES POSITION_INDEPENDENT_CODE ON)

set_source_files_properties(
    ${TYLOINFER_CUDA_KERNEL_ROOT}/attention/mma.cu
    ${TYLOINFER_CUDA_KERNEL_ROOT}/attention/deepseek_v4.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math;--extended-lambda"
)
set_source_files_properties(
    ${TYLOINFER_CUDA_KERNEL_ROOT}/ffn/hyperconnection.cu
    PROPERTIES COMPILE_OPTIONS "--extended-lambda"
)



include(${PROJECT_SOURCE_DIR}/engine/cuda.cmake)

if(BUILD_TESTING)
    get_property(runtime_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    add_library(mfq-cuda-test-cases STATIC
        tests/batch_plan_reuse_cases.cpp
        tests/contiguous_convert_cases.cpp
        tests/decode_window_gdn_cases.cpp
        tests/decode_window_ple_cases.cpp
        tests/decode_window_qsa_cases.cpp
        tests/deepseek_v41_ced_dspark_cases.cpp
        tests/deepseek_v41_ced_fusion_cases.cpp
        tests/deepseek_v41_ced_prefill_cases.cpp
        tests/deepseek_v41_ced_session_cases.cpp
        tests/deepseek_v41_ced_support_cases.cpp
        tests/dense_projection_contract_cases.cpp
        tests/dflash2_graph_cases.cpp
        tests/dflash2_input_cases.cpp
        tests/dflash2_kernel_cases.cpp
        tests/dflash2_selector_cases.cpp
        tests/floating_expert_graph_cases.cpp
        tests/gdn_core_q8_cases.cpp
        tests/gguf_aggregate_edge_contract_cases.cpp
        tests/gguf_combined_contract_cases.cpp
        tests/gguf_cpu_expert_contract_cases.cpp
        tests/gguf_dense_pairs_cases.cpp
        tests/gguf_gated_input_cases.cpp
        tests/gguf_input_cases.cpp
        tests/gguf_iq2_fractional_cases.cpp
        tests/gguf_loader_contract_cases.cpp
        tests/gguf_mmq_contract_cases.cpp
        tests/gguf_mmq_schedule_contract_cases.cpp
        tests/gguf_mmq_swiglu_cases.cpp
        tests/gguf_native_activation_contract_cases.cpp
        tests/gguf_normalized_projection_contract_cases.cpp
        tests/gguf_prefill_fusion_mmq_cases.cpp
        tests/gguf_prefill_fusion_projection_cases.cpp
        tests/gguf_prefill_fusion_residency_cases.cpp
        tests/gguf_prefill_fusion_residual_cases.cpp
        tests/gguf_prefill_fusion_upload_cases.cpp
        tests/gguf_projection_precision_cases.cpp
        tests/gguf_q2_affine_cases.cpp
        tests/gguf_quad_storage_cases.cpp
        tests/gguf_resident_prepare_cases.cpp
        tests/gguf_residual_prepare_cases.cpp
        tests/gguf_rotation_cases.cpp
        tests/gguf_routed_projection_contract_cases.cpp
        tests/gguf_routed_reduce_cases.cpp
        tests/gguf_row_correction_cases.cpp
        tests/gguf_runtime_contract_fixture_cases.cpp
        tests/gguf_shared_projection_contract_cases.cpp
        tests/gguf_small_window_rms_cases.cpp
        tests/gguf_split_activation_cases.cpp
        tests/gguf_storage_fixture_cases.cpp
        tests/gguf_token_vector_cases.cpp
        tests/gguf_transformed_moe_contract_cases.cpp
        tests/gguf_transformed_projection_contract_cases.cpp
        tests/glm5_next_ffn_cases.cpp
        tests/graph_device_copy_cases.cpp
        tests/host_expert_math_cases.cpp
        tests/inline_tensor_cases.cpp
        tests/kv_quantization_cases.cpp
        tests/mapped_copy_cases.cpp
        tests/memory_tensor_source_cases.cpp
        tests/model_optimization_core_cases.cpp
        tests/model_optimization_projection_cases.cpp
        tests/model_optimization_residual_cases.cpp
        tests/model_optimization_support_cases.cpp
        tests/model_optimization_tq_indexed_cases.cpp
        tests/model_optimization_tq_prefill_cases.cpp
        tests/paged_quantized_attention_rows_cases.cpp
        tests/prefix_dense_loan_cases.cpp
        tests/projection_input_scope_cases.cpp
        tests/qk_prepare_cases.cpp
        tests/qsa_compact_pool_cases.cpp
        tests/qsa_kv_graph_cases.cpp
        tests/qsa_kv_offload_cases.cpp
        tests/qsa_prefill_cases.cpp
        tests/qsa_prefill_scores_cases.cpp
        tests/qsa_publication_batch_cases.cpp
        tests/qsa_ram_runtime_cache_cases.cpp
        tests/qsa_ram_runtime_core_cases.cpp
        tests/qsa_ram_runtime_graph_cases.cpp
        tests/qsa_ram_runtime_long_prefill_cases.cpp
        tests/qsa_ram_runtime_prefill_cases.cpp
        tests/qsa_ram_runtime_pressure_cases.cpp
        tests/qsa_ram_runtime_stage_cases.cpp
        tests/qsa_ram_runtime_storage_cases.cpp
        tests/qsa_tq_cache_basic_cases.cpp
        tests/qsa_tq_cache_core_cases.cpp
        tests/qsa_tq_cache_latent_cases.cpp
        tests/qsa_tq_cache_pending_cases.cpp
        tests/routed_activation_contract_cases.cpp
        tests/routed_backup_admission_cases.cpp
        tests/routed_backup_capacity_cases.cpp
        tests/routed_backup_exchange_cases.cpp
        tests/routed_backup_host_copy_cases.cpp
        tests/routed_backup_idle_packets_cases.cpp
        tests/routed_backup_slots_cases.cpp
        tests/routed_backup_visibility_cases.cpp
        tests/routed_decode_budget_cases.cpp
        tests/routed_event_retirement_cases.cpp
        tests/routed_failure_lifetime_cases.cpp
        tests/routed_full_resident_cases.cpp
        tests/routed_graph_route_dtype_cases.cpp
        tests/routed_host_evacuation_cases.cpp
        tests/routed_host_execution_cases.cpp
        tests/routed_host_interval_contract_cases.cpp
        tests/routed_host_lease_cases.cpp
        tests/routed_image_integration_contract_cases.cpp
        tests/routed_loader_integration_cases.cpp
        tests/routed_mixed_representation_cases.cpp
        tests/routed_pinned_reuse_cases.cpp
        tests/routed_prefill_admission_cases.cpp
        tests/routed_prefill_sources_cases.cpp
        tests/routed_prompt_exchange_cases.cpp
        tests/routed_readback_cases.cpp
        tests/routed_resident_overlap_cases.cpp
        tests/routed_shared_stream_cases.cpp
        tests/routed_speculative_contract_cases.cpp
        tests/routed_ssd_policy_cases.cpp
        tests/routed_startup_profile_cases.cpp
        tests/routed_transfer_chain_cases.cpp
        tests/routed_transfer_phase_cases.cpp
        tests/routed_unique_coverage_cases.cpp
        tests/row_prefetch_contract_cases.cpp
        tests/runtime_state_kv_core_cases.cpp
        tests/runtime_state_kv_loan_cases.cpp
        tests/runtime_state_sampling_cases.cpp
        tests/runtime_state_workspace_cases.cpp
        tests/sampling_cases.cpp
        tests/session_capture_placement_cases.cpp
        tests/session_qwen4_cases.cpp
        tests/strided_copy_cases.cpp
        tests/target_mlp_loan_cases.cpp
        tests/tq_cache_admission_cases.cpp
        tests/tq_cache_graph_cases.cpp
        tests/tq_cache_prefill_cases.cpp
        tests/tq_cache_resident_cases.cpp
        tests/tq_cache_route_selection_cases.cpp
        tests/tq_cache_support_cases.cpp
        tests/tq_cache_warm_cases.cpp
        tests/tq_compact_tail_cases.cpp
        tests/tq_host_projection_cases.cpp
        tests/tq_native_route_ids_cases.cpp
        tests/tq_projection_scratch_cases.cpp
        tests/tq_weight_rebinding_cases.cpp
        tests/transfer_copy_cases.cpp
        tests/transfer_primitives_contract_cases.cpp
        tests/weight_loader_cases.cpp
    )
    mfq_configure_cuda_engine_target(mfq-cuda-test-cases)
    target_link_libraries(mfq-cuda-test-cases PRIVATE mfq-cuda-engine)
    target_compile_definitions(mfq-cuda-test-cases PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_compile_options(mfq-cuda-test-cases PRIVATE
        "$<IF:$<CXX_COMPILER_ID:MSVC>,/FI${PROJECT_SOURCE_DIR}/tests/assertions.h,-UNDEBUG>")
    if(MSVC)
        target_compile_options(mfq-cuda-test-cases PRIVATE /EHsc /utf-8)
    endif()

    function(mfq_add_cuda_test target source)
        add_executable(${target} ${source})
        mfq_configure_cuda_backend_target(${target})
        target_link_libraries(${target} PRIVATE mfq-cuda-core ${ARGN})
        target_include_directories(${target} PRIVATE
            ${PROJECT_SOURCE_DIR}
            ${TYLOINFER_CUDA_KERNEL_ROOT}
            ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native
            ${TYLOINFER_CUDA_ROOT}/tests)
        set_target_properties(${target} PROPERTIES
            CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
            CUDA_RUNTIME_LIBRARY Shared
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
        )
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:-UNDEBUG>"
            "$<$<COMPILE_LANGUAGE:CXX>:$<IF:$<CXX_COMPILER_ID:MSVC>,/FI${PROJECT_SOURCE_DIR}/tests/assertions.h,-UNDEBUG>>")
        if(MSVC)
            target_compile_options(${target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
                "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
        endif()
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77)
    endfunction()

    function(tyloinfer_rescan_cuda_test target)
        if(CMAKE_LINK_GROUP_USING_RESCAN_SUPPORTED)
            target_link_libraries(${target} PRIVATE
                "$<LINK_GROUP:RESCAN,mfq-cuda-engine,mfq-engine,mfq-cuda-native-kernels,mfq-cuda-core,mfq-tensor,tyloinfer-d1-serving,tyloinfer-d1-kernels>")
        endif()
    endfunction()

    mfq_add_cuda_test(tyloinfer-cuda-dependent-launch-test
        ${TYLOINFER_CUDA_ROOT}/tests/dependent_launch_test.cu)

    mfq_add_cuda_test(tyloinfer-cuda-build-smoke-test
        ${PROJECT_SOURCE_DIR}/tests/cuda_build_smoke_test.cpp mfq-cuda-engine mfq-engine)

    if(TARGET mfq-protocol)
        mfq_add_cuda_test(tyloinfer-d1-serving-test
            ${TYLOINFER_CUDA_ROOT}/tests/d1_serving_test.cpp tyloinfer-d1-serving mfq-protocol mfq-cuda-engine)
    endif()

    foreach(suite attention prepare)
        mfq_add_cuda_test(tyloinfer-cuda-vision-${suite}-test
            ${TYLOINFER_CUDA_ROOT}/tests/vision_${suite}_test.cpp mfq-cuda-engine mfq-engine)
    endforeach()

    mfq_add_cuda_test(tyloinfer-bidirectional-attention-test
        ${PROJECT_SOURCE_DIR}/tests/bidirectional_attention_test.cpp mfq-cuda-engine mfq-engine)

    mfq_add_cuda_test(tyloinfer-model-optimization-test
        ${TYLOINFER_CUDA_ROOT}/tests/model_optimization_test.cpp mfq-cuda-test-cases mfq-cuda-engine mfq-engine)
    mfq_add_cuda_test(tyloinfer-hc-gdn-projection-test
        ${TYLOINFER_CUDA_ROOT}/tests/hc_gdn_projection_test.cpp mfq-cuda-engine mfq-engine)
    add_subdirectory("${PROJECT_SOURCE_DIR}/plugins/tests" plugins/tests)
    set_tests_properties(tyloinfer-model-optimization-test PROPERTIES
        ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins")
    add_test(NAME tyloinfer-model-optimization-absent-test
        COMMAND tyloinfer-model-optimization-test --absent)
    set_tests_properties(tyloinfer-model-optimization-absent-test PROPERTIES
        SKIP_RETURN_CODE 77 ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/no-plugins")
    if(TARGET tyloinfer-opt-qwen4)
        add_test(NAME tyloinfer-model-optimization-present-test
            COMMAND tyloinfer-model-optimization-test --present)
        set_tests_properties(tyloinfer-model-optimization-present-test PROPERTIES
            SKIP_RETURN_CODE 77 ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins")
        add_test(NAME tyloinfer-model-moe-hc-test COMMAND tyloinfer-model-optimization-test --present)
        set_tests_properties(tyloinfer-model-moe-hc-test PROPERTIES SKIP_RETURN_CODE 77
            ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins;TYLOINFER_TEST_MOE_HC_ONLY=1")
        add_test(NAME tyloinfer-model-router-test COMMAND tyloinfer-model-optimization-test --present)
        set_tests_properties(tyloinfer-model-router-test PROPERTIES SKIP_RETURN_CODE 77
            ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins;TYLOINFER_TEST_ROUTER_ONLY=1")
    endif()



    mfq_add_cuda_test(tyloinfer-cuda-pp-host-lifecycle-test
        ${TYLOINFER_CUDA_ROOT}/tests/pp_host_lifecycle_test.cpp mfq-cuda-engine mfq-engine)
    set_tests_properties(tyloinfer-cuda-pp-host-lifecycle-test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

    mfq_add_cuda_test(tyloinfer-cuda-qsa-archive-view-test
        ${TYLOINFER_CUDA_ROOT}/tests/qsa_ram_prefill_pin_test.cpp mfq-cuda-engine mfq-engine)
    set_tests_properties(tyloinfer-cuda-qsa-archive-view-test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

    mfq_add_cuda_test(mfq-cuda-context-test
        ${TYLOINFER_CUDA_ROOT}/tests/mfq_cuda_context_test.cu)
    add_test(NAME tyloinfer-cuda-pinned-recovery-test COMMAND mfq-cuda-context-test --pinned-recovery-contract)
    add_executable(mfq-cuda-env-test ${TYLOINFER_CUDA_ROOT}/tests/native/env_test.cpp)
    target_include_directories(mfq-cuda-env-test PRIVATE ${TYLOINFER_CUDA_ROOT})
    target_link_libraries(mfq-cuda-env-test PRIVATE mfq-cuda-core)
    target_compile_features(mfq-cuda-env-test PRIVATE cxx_std_20)
    add_test(NAME mfq-cuda-env-test COMMAND mfq-cuda-env-test)
    mfq_add_cuda_test(tyloinfer-cuda-hadamard-test
        ${TYLOINFER_CUDA_ROOT}/tests/hadamard_test.cu
        mfq-cuda-native-kernels)
    mfq_add_cuda_test(tyloinfer-cuda-gguf-compact-test
        ${TYLOINFER_CUDA_ROOT}/tests/gguf_compact_test.cpp
        mfq-cuda-native-kernels mfq-ggml)
    add_test(NAME tyloinfer-cuda-gguf-compact-async-test
        COMMAND tyloinfer-cuda-gguf-compact-test --async-only)
    set_tests_properties(tyloinfer-cuda-gguf-compact-async-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-compact-staged-book-test
        COMMAND tyloinfer-cuda-gguf-compact-test --staged-book)
    set_tests_properties(tyloinfer-cuda-gguf-compact-staged-book-test PROPERTIES SKIP_RETURN_CODE 77)

    mfq_add_cuda_test(tyloinfer-cuda-gguf-affine-groups-test
        ${TYLOINFER_CUDA_ROOT}/tests/gguf_affine_groups_test.cpp
        mfq-cuda-native-kernels mfq-ggml)
    mfq_add_cuda_test(tyloinfer-cuda-gguf-stream-plan-test
        ${TYLOINFER_CUDA_ROOT}/tests/gguf_stream_plan_test.cpp
        mfq-cuda-native-kernels mfq-ggml)
    mfq_add_cuda_test(tyloinfer-cuda-gguf-quant-test
        ${TYLOINFER_CUDA_ROOT}/tests/gguf_quant_test.cpp
        mfq-cuda-native-kernels mfq-ggml mfq-ggml-internal-headers mfq-core)
    target_sources(tyloinfer-cuda-gguf-quant-test PRIVATE
        ${TYLOINFER_CUDA_ROOT}/tests/gguf_iq_codebook_test.cu)
    mfq_add_cuda_test(mfq-cuda-activation-test
        ${TYLOINFER_CUDA_ROOT}/tests/mfq_cuda_activation_test.cu
        mfq-cuda-native-kernels mfq-cuda-engine)
    mfq_add_cuda_test(mfq-recurrent-mixer-ops-test
        ${TYLOINFER_CUDA_ROOT}/tests/recurrent_mixer_ops_test.cpp
        mfq-cuda-native-kernels mfq-cuda-engine)
    target_compile_definitions(mfq-recurrent-mixer-ops-test PRIVATE
        TYLOINFER_NATIVE_CUDA_RUNTIME=1)
    if(MSVC)
        target_compile_options(mfq-recurrent-mixer-ops-test PRIVATE /EHsc)
    endif()
    mfq_add_cuda_test(mfq-paged-kv-test
        ${TYLOINFER_CUDA_ROOT}/tests/mfq_paged_kv_test.cu
        mfq-cuda-native-kernels mfq-cuda-engine)
    target_compile_definitions(mfq-paged-kv-test PRIVATE
        TYLOINFER_NATIVE_CUDA_RUNTIME=1)
    mfq_add_cuda_test(mfq-deepseek-v41-hc-test
        ${TYLOINFER_CUDA_ROOT}/tests/mfq_deepseek_v41_hc_test.cu
        mfq-cuda-native-kernels mfq-cuda-engine)
    target_compile_definitions(mfq-deepseek-v41-hc-test PRIVATE
        TYLOINFER_NATIVE_CUDA_RUNTIME=1)
    target_include_directories(mfq-deepseek-v41-hc-test PRIVATE
        ${TYLOINFER_REPOSITORY_ROOT})
    mfq_add_cuda_test(mfq-native-tensor-cuda-test
        ${TYLOINFER_CUDA_ROOT}/tests/mfq_native_tensor_cuda_test.cu
        mfq-cuda-test-cases mfq-cuda-engine)
    add_test(NAME mfq-contiguous-convert-test
        COMMAND mfq-native-tensor-cuda-test --contiguous-convert-check)
    set_tests_properties(mfq-contiguous-convert-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME mfq-strided-copy-test COMMAND mfq-native-tensor-cuda-test --strided-copy-check)
    set_tests_properties(mfq-strided-copy-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_add_cuda_test(mfq-cuda-storage-offset-test
        ${TYLOINFER_CUDA_ROOT}/tests/mfq_cuda_storage_offset_test.cu
        mfq-cuda-engine)
    target_compile_definitions(mfq-cuda-storage-offset-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1)
    mfq_add_cuda_test(mfq-flash-next-test
        ${TYLOINFER_CUDA_ROOT}/tests/mfq_flash_next_test.cu
        mfq-cuda-native-kernels)
    target_compile_definitions(mfq-flash-next-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1)
    target_include_directories(mfq-flash-next-test PRIVATE
        ${TYLOINFER_CUDA_ROOT}
        ${PROJECT_SOURCE_DIR}
        ${TYLOINFER_REPOSITORY_ROOT}
        ${TYLOINFER_CUDA_ROOT}/models
        ${TYLOINFER_CUDA_ROOT}/ops/common/include
        ${TYLOINFER_CUDA_ROOT}/ops/tq/include
        ${TYLOINFER_CUDA_ROOT}/ops/mfq/include
        ${TYLOINFER_CUDA_ROOT}/../../core)
endif()

if(BUILD_TESTING)
    add_executable(mfq-mxfp8-layout-test ${TYLOINFER_CUDA_ROOT}/tests/mxfp8_layout_test.cpp)
    mfq_configure_cuda_engine_target(mfq-mxfp8-layout-test)
    target_compile_definitions(mfq-mxfp8-layout-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(mfq-mxfp8-layout-test PRIVATE mfq-cuda-engine)
    add_test(NAME mfq-mxfp8-layout-test COMMAND mfq-mxfp8-layout-test)
    add_executable(mfq-nope-latent-moe-test ${TYLOINFER_CUDA_ROOT}/tests/nope_latent_moe_test.cpp)
    mfq_configure_cuda_engine_target(mfq-nope-latent-moe-test)
    target_compile_definitions(mfq-nope-latent-moe-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(mfq-nope-latent-moe-test PRIVATE
        mfq-cuda-engine mfq-cuda-native-kernels mfq-ggml)
    add_test(NAME mfq-nope-latent-moe-test COMMAND mfq-nope-latent-moe-test)
    set_tests_properties(mfq-nope-latent-moe-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(mfq-cuda-dma-batch-test ${TYLOINFER_CUDA_ROOT}/tests/dma_copy_batch_test.cpp)
    mfq_configure_cuda_engine_target(mfq-cuda-dma-batch-test)
    target_compile_definitions(mfq-cuda-dma-batch-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(mfq-cuda-dma-batch-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    add_test(NAME mfq-cuda-dma-batch-test COMMAND mfq-cuda-dma-batch-test)
    add_test(NAME tyloinfer-transfer-primitives-contract-test
        COMMAND mfq-cuda-dma-batch-test --transfer-primitives)
    set_tests_properties(tyloinfer-transfer-primitives-contract-test PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-copy-primitives-contract-test
        COMMAND mfq-cuda-dma-batch-test --copy-primitives)
    set_tests_properties(tyloinfer-copy-primitives-contract-test PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
    add_executable(mfq-cuda-warp-multi-sum-test ${TYLOINFER_CUDA_ROOT}/tests/warp_multi_sum_test.cu)
    target_include_directories(mfq-cuda-warp-multi-sum-test PRIVATE ${PROJECT_SOURCE_DIR} ${TYLOINFER_CUDA_KERNEL_ROOT})
    target_link_libraries(mfq-cuda-warp-multi-sum-test PRIVATE CUDA::cudart)
    set_target_properties(mfq-cuda-warp-multi-sum-test PROPERTIES
        CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
        CUDA_RUNTIME_LIBRARY Shared)
    add_test(NAME mfq-cuda-warp-multi-sum-test COMMAND mfq-cuda-warp-multi-sum-test)
    add_executable(tyloinfer-cuda-q8-quantize-test ${TYLOINFER_CUDA_ROOT}/tests/q8_quantize_test.cu)
    target_include_directories(tyloinfer-cuda-q8-quantize-test PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(tyloinfer-cuda-q8-quantize-test PRIVATE CUDA::cudart mfq-ggml-internal-headers)
    set_target_properties(tyloinfer-cuda-q8-quantize-test PROPERTIES
        CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_RUNTIME_LIBRARY Shared)
    add_test(NAME tyloinfer-cuda-q8-quantize-test COMMAND tyloinfer-cuda-q8-quantize-test)
    set_tests_properties(tyloinfer-cuda-q8-quantize-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(mfq-gdn-decode-window-test ${TYLOINFER_CUDA_ROOT}/tests/gdn_decode_window_test.cpp)
    mfq_configure_cuda_engine_target(mfq-gdn-decode-window-test)
    target_compile_definitions(mfq-gdn-decode-window-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(mfq-gdn-decode-window-test PRIVATE mfq-cuda-engine)
    add_test(NAME mfq-gdn-decode-window-test COMMAND mfq-gdn-decode-window-test)
    set_tests_properties(mfq-gdn-decode-window-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(tyloinfer-cuda-qsa-kv-offload-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_kv_offload_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-kv-offload-test)
    target_compile_definitions(tyloinfer-cuda-qsa-kv-offload-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qsa-kv-offload-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    add_test(NAME mfq-cuda-qsa-kv-offload-test COMMAND tyloinfer-cuda-qsa-kv-offload-test)
    set_tests_properties(mfq-cuda-qsa-kv-offload-test PROPERTIES SKIP_RETURN_CODE 77)
    # Other QSA/turboquant variants retain their legacy fixture and opt-in gate.
    if(MSVC)
        # Cancellation checks must unwind CUDA stream guards before recovery.
    # This fixture calls legacy NINT operators excluded by the compatibility switch.
    endif()

    add_executable(mfq-deepseek-v41-ced-test ${TYLOINFER_CUDA_ROOT}/tests/deepseek_v41_ced_test.cpp)
    mfq_add_cuda_test(tyloinfer-cuda-paired-ple-test
        ${TYLOINFER_CUDA_ROOT}/tests/paired_ple_test.cpp mfq-cuda-engine mfq-ggml)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-paired-ple-test)
    target_compile_definitions(tyloinfer-cuda-paired-ple-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    mfq_add_cuda_test(tyloinfer-cuda-row-residual-test
        ${TYLOINFER_CUDA_ROOT}/tests/gguf_row_residual_test.cpp mfq-core mfq-ggml mfq-cuda-native-kernels)
    mfq_add_cuda_test(tyloinfer-cuda-qsa-tq-encode-test
        ${TYLOINFER_CUDA_ROOT}/tests/qsa_tq_encode_test.cpp mfq-qsa-kv-store mfq-cuda-native-kernels)
    mfq_add_cuda_test(tyloinfer-cuda-qsa-indexer-test
        ${TYLOINFER_CUDA_ROOT}/tests/qsa_tq_indexer_test.cpp mfq-cuda-native-kernels)
    add_executable(tyloinfer-cuda-qsa-topk-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_topk_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-topk-test)
    target_link_libraries(tyloinfer-cuda-qsa-topk-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qsa-topk-test COMMAND tyloinfer-cuda-qsa-topk-test)
    set_tests_properties(tyloinfer-cuda-qsa-topk-test PROPERTIES SKIP_RETURN_CODE 77)
    if(UNIX AND NOT APPLE)
        add_executable(tyloinfer-cuda-qsa-state-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_state_test.cpp)
        target_link_options(tyloinfer-cuda-qsa-state-test PRIVATE "-Wl,--wrap=cudaHostAlloc")
        mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-state-test)
        target_compile_definitions(tyloinfer-cuda-qsa-state-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
        target_link_libraries(tyloinfer-cuda-qsa-state-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
        add_test(NAME tyloinfer-cuda-qsa-state-test COMMAND tyloinfer-cuda-qsa-state-test
            ${CMAKE_CURRENT_BINARY_DIR}/qsa-state-test-data)
        set_tests_properties(tyloinfer-cuda-qsa-state-test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    endif()
    add_executable(tyloinfer-cuda-qsa-archive-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_archive_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-archive-test)
    target_compile_definitions(tyloinfer-cuda-qsa-archive-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qsa-archive-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qsa-archive-test COMMAND tyloinfer-cuda-qsa-archive-test)
    set_tests_properties(tyloinfer-cuda-qsa-archive-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_add_cuda_test(tyloinfer-cuda-moe-publication-test
        ${TYLOINFER_CUDA_ROOT}/tests/moe_publication_test.cpp mfq-cuda-native-kernels Threads::Threads)
    add_executable(tyloinfer-cuda-qsa-indexer-cache-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_indexer_cache_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-indexer-cache-test)
    target_compile_definitions(tyloinfer-cuda-qsa-indexer-cache-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qsa-indexer-cache-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qsa-indexer-cache-test COMMAND tyloinfer-cuda-qsa-indexer-cache-test)
    set_tests_properties(tyloinfer-cuda-qsa-indexer-cache-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(tyloinfer-cuda-attention-mma-gqa-test ${TYLOINFER_CUDA_ROOT}/tests/attention_mma_gqa_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-attention-mma-gqa-test)
    target_compile_definitions(tyloinfer-cuda-attention-mma-gqa-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-attention-mma-gqa-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-attention-mma-gqa-test COMMAND tyloinfer-cuda-attention-mma-gqa-test)
    set_tests_properties(tyloinfer-cuda-attention-mma-gqa-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(tyloinfer-cuda-quantized-kv-graph-test ${TYLOINFER_CUDA_ROOT}/tests/quantized_kv_graph_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-quantized-kv-graph-test)
    target_compile_definitions(tyloinfer-cuda-quantized-kv-graph-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-quantized-kv-graph-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-quantized-kv-graph-test COMMAND tyloinfer-cuda-quantized-kv-graph-test)
    set_tests_properties(tyloinfer-cuda-quantized-kv-graph-test PROPERTIES SKIP_RETURN_CODE 77
        ENVIRONMENT "TYLOINFER_MINICPM_FUSED_ROPE_KV=1")
    add_executable(tyloinfer-cuda-gdn-recorded-replay-batch-test ${TYLOINFER_CUDA_ROOT}/tests/gdn_recorded_replay_batch_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-gdn-recorded-replay-batch-test)
    target_compile_definitions(tyloinfer-cuda-gdn-recorded-replay-batch-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-gdn-recorded-replay-batch-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-gdn-recorded-replay-batch-test COMMAND tyloinfer-cuda-gdn-recorded-replay-batch-test)
    set_tests_properties(tyloinfer-cuda-gdn-recorded-replay-batch-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gdn-recorded-replay-copy-override-test COMMAND tyloinfer-cuda-gdn-recorded-replay-batch-test --copy-batch-override-check)
    set_tests_properties(tyloinfer-cuda-gdn-recorded-replay-copy-override-test PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "TYLOINFER_RECURRENT_COPY_BATCH=0")
    add_executable(tyloinfer-cuda-qwen35-predictor-queue-test ${TYLOINFER_CUDA_ROOT}/tests/qwen35_predictor_queue_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qwen35-predictor-queue-test)
    target_compile_definitions(tyloinfer-cuda-qwen35-predictor-queue-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qwen35-predictor-queue-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qwen35-predictor-queue-test COMMAND tyloinfer-cuda-qwen35-predictor-queue-test)
    set_tests_properties(tyloinfer-cuda-qwen35-predictor-queue-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_add_cuda_test(tyloinfer-cuda-integrated-batch-readout-test
        ${TYLOINFER_CUDA_ROOT}/tests/integrated_batch_readout_test.cpp mfq-cuda-test-cases mfq-cuda-engine)
    mfq_add_cuda_test(tyloinfer-cuda-mtp-batch-graph-test
        ${TYLOINFER_CUDA_ROOT}/tests/mtp_batch_graph_test.cpp mfq-cuda-engine)
    foreach(suite integrated-batch-readout mtp-batch-graph)
        mfq_configure_cuda_engine_target(tyloinfer-cuda-${suite}-test)
        target_compile_definitions(tyloinfer-cuda-${suite}-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    endforeach()
    add_test(NAME tyloinfer-cuda-mtp-batch-graph-int8-test
        COMMAND tyloinfer-cuda-mtp-batch-graph-test --int8-kv)
    set_tests_properties(tyloinfer-cuda-mtp-batch-graph-test
        tyloinfer-cuda-mtp-batch-graph-int8-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(tyloinfer-cuda-attention-mma-prefill-test ${TYLOINFER_CUDA_ROOT}/tests/attention_mma_prefill_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-attention-mma-prefill-test)
    target_compile_definitions(tyloinfer-cuda-attention-mma-prefill-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-attention-mma-prefill-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-attention-mma-prefill-test COMMAND tyloinfer-cuda-attention-mma-prefill-test)
    set_tests_properties(tyloinfer-cuda-attention-mma-prefill-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_add_cuda_test(tyloinfer-cuda-decode-window-segment-test
        ${TYLOINFER_CUDA_ROOT}/tests/decode_window_segment_test.cpp mfq-cuda-engine)
    set_tests_properties(tyloinfer-cuda-decode-window-segment-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_add_cuda_test(tyloinfer-cuda-inkling-verification-test
        ${TYLOINFER_CUDA_ROOT}/tests/inkling_verification_test.cpp mfq-cuda-engine)
    set_tests_properties(tyloinfer-cuda-inkling-verification-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_add_cuda_test(tyloinfer-cuda-sampling-topk-test
        ${TYLOINFER_CUDA_ROOT}/tests/sampling_topk_test.cpp mfq-cuda-engine mfq-tokenizer)
    set_tests_properties(tyloinfer-cuda-sampling-topk-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(tyloinfer-cuda-attention-mma-verify-test ${TYLOINFER_CUDA_ROOT}/tests/attention_mma_verify_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-attention-mma-verify-test)
    target_compile_definitions(tyloinfer-cuda-attention-mma-verify-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-attention-mma-verify-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-attention-mma-verify-test COMMAND tyloinfer-cuda-attention-mma-verify-test)
    set_tests_properties(tyloinfer-cuda-attention-mma-verify-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(tyloinfer-cuda-qsa-tq-prefill-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_tq_prefill_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-tq-prefill-test)
    target_compile_definitions(tyloinfer-cuda-qsa-tq-prefill-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qsa-tq-prefill-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qsa-tq-prefill-test COMMAND tyloinfer-cuda-qsa-tq-prefill-test)
    set_tests_properties(tyloinfer-cuda-qsa-tq-prefill-test PROPERTIES SKIP_RETURN_CODE 77)

    mfq_add_cuda_test(tyloinfer-cuda-runtime-state-test
        ${TYLOINFER_CUDA_ROOT}/tests/cuda_runtime_state_test.cpp mfq-cuda-test-cases mfq-cuda-engine mfq-engine)
    mfq_add_cuda_test(tyloinfer-cuda-attention-window-test
        ${TYLOINFER_CUDA_ROOT}/tests/decode_window_attention_test.cpp mfq-cuda-test-cases mfq-cuda-engine mfq-engine)
    foreach(suite runtime-state attention-window)
        target_compile_definitions(tyloinfer-cuda-${suite}-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
        if(MSVC)
            target_compile_options(tyloinfer-cuda-${suite}-test PRIVATE /EHsc)
        endif()
    endforeach()
    foreach(case attention-prefix tq-tp kv-expert-loan kv-append workspace-loan conditional-compact-sampling sampling-fallback mapped-copy sampling transfer-copy)
        add_test(NAME tyloinfer-cuda-${case}-test COMMAND tyloinfer-cuda-runtime-state-test --${case}-check)
        set_tests_properties(tyloinfer-cuda-${case}-test PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    foreach(case ple-prefix-context ple-hash-lifecycle gdn-model-graph gdn-prefix-checkpoint gdn-independent gdn-short gdn-prefill qsa-request-projection qsa-live-score qsa-pool-write qsa-history-prime qsa-tail-graph turboquant-kv)
        add_test(NAME tyloinfer-cuda-${case}-test COMMAND tyloinfer-cuda-attention-window-test --${case}-check)
        set_tests_properties(tyloinfer-cuda-${case}-test PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    foreach(bits 0 2.5 4)
        add_test(NAME tyloinfer-cuda-qsa-stream-graph-${bits}-test COMMAND tyloinfer-cuda-attention-window-test --qsa-stream-graph-check)
        set_tests_properties(tyloinfer-cuda-qsa-stream-graph-${bits}-test PROPERTIES
            SKIP_RETURN_CODE 77 ENVIRONMENT "TYLOINFER_KV_TURBOQUANT_BITS=${bits};TYLOINFER_KV_STREAM_GRAPHS=1;TYLOINFER_MEMORY_ARCHITECTURE=discrete")
    endforeach()

    mfq_add_cuda_test(tyloinfer-cuda-tq-cache-test
        ${TYLOINFER_CUDA_ROOT}/tests/tq_cache_test.cpp mfq-cuda-test-cases mfq-cuda-engine mfq-engine)

    add_executable(tyloinfer-cuda-qsa-tq-fa-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_tq_fa_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-tq-fa-test)
    target_compile_definitions(tyloinfer-cuda-qsa-tq-fa-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qsa-tq-fa-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qsa-tq-fa-test COMMAND tyloinfer-cuda-qsa-tq-fa-test)
    set_tests_properties(tyloinfer-cuda-qsa-tq-fa-test PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(tyloinfer-cuda-gguf-prefill-fusion-test ${TYLOINFER_CUDA_ROOT}/tests/gguf_prefill_fusion_test.cpp)
    add_executable(tyloinfer-cuda-moe-routing-test ${TYLOINFER_CUDA_ROOT}/tests/moe_routing_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-moe-routing-test)
    target_compile_definitions(tyloinfer-cuda-moe-routing-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-moe-routing-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-moe-routing-test COMMAND tyloinfer-cuda-moe-routing-test)
    set_tests_properties(tyloinfer-cuda-moe-routing-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-gguf-prefill-fusion-test)
    target_compile_definitions(tyloinfer-cuda-gguf-prefill-fusion-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-gguf-prefill-fusion-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-gguf-prefill-fusion-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test)
    set_tests_properties(tyloinfer-cuda-gguf-prefill-fusion-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-routed-mmq-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test --routed-mmq-check)
    set_tests_properties(tyloinfer-cuda-gguf-routed-mmq-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-admitted-decode-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test --admitted-decode-check)
    set_tests_properties(tyloinfer-cuda-gguf-admitted-decode-test PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(tyloinfer-cuda-gguf-small-window-fusion-test ${TYLOINFER_CUDA_ROOT}/tests/gguf_small_window_fusion_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-gguf-small-window-fusion-test)
    target_compile_definitions(tyloinfer-cuda-gguf-small-window-fusion-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-gguf-small-window-fusion-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-gguf-small-window-fusion-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test)
    set_tests_properties(tyloinfer-cuda-gguf-small-window-fusion-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-mmq-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --mmq-contract)
    set_tests_properties(tyloinfer-mmq-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-combined-ffn-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --combined-contract)
    set_tests_properties(tyloinfer-combined-ffn-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cpu-expert-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --cpu-expert-contract)
    add_test(NAME tyloinfer-cpu-auto-balance-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --cpu-auto-balance-contract)
    add_test(NAME tyloinfer-host-evacuation-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --host-evacuation-contract)
    add_test(NAME tyloinfer-routed-speculative-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --routed-speculative-contract)
    add_test(NAME tyloinfer-routed-activation-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --routed-activation-contract)
    set_tests_properties(tyloinfer-cpu-expert-contract-test tyloinfer-cpu-auto-balance-contract-test
        tyloinfer-host-evacuation-contract-test tyloinfer-routed-speculative-contract-test
        tyloinfer-routed-activation-contract-test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

    add_executable(tyloinfer-cuda-qsa-ram-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_ram_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-ram-test)
    target_link_libraries(tyloinfer-cuda-qsa-ram-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qsa-ram-test COMMAND tyloinfer-cuda-qsa-ram-test)
    set_tests_properties(tyloinfer-cuda-qsa-ram-test PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(tyloinfer-cuda-qsa-tq-cache-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_tq_cache_test.cpp)
    add_executable(tyloinfer-cuda-qsa-ram-runtime-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_ram_runtime_test.cpp)
    add_executable(tyloinfer-cuda-qsa-ram-prefix-test ${TYLOINFER_CUDA_ROOT}/tests/qsa_ram_prefix_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-ram-prefix-test)
    target_compile_definitions(tyloinfer-cuda-qsa-ram-prefix-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qsa-ram-prefix-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qsa-ram-prefix-test COMMAND tyloinfer-cuda-qsa-ram-prefix-test)
    set_tests_properties(tyloinfer-cuda-qsa-ram-prefix-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-ram-runtime-test)
    target_compile_definitions(tyloinfer-cuda-qsa-ram-runtime-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qsa-ram-runtime-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qsa-ram-runtime-test COMMAND tyloinfer-cuda-qsa-ram-runtime-test ${CMAKE_CURRENT_BINARY_DIR}/qsa-ram-runtime-ssd-test-data)
    set_tests_properties(tyloinfer-cuda-qsa-ram-runtime-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME mfq-flash-next-rotary-yarn-test COMMAND tyloinfer-cuda-qsa-ram-runtime-test --rotary-yarn-check)
    set_tests_properties(mfq-flash-next-rotary-yarn-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-qsa-fixed-ssd-graph-test COMMAND tyloinfer-cuda-qsa-ram-runtime-test
        ${CMAKE_CURRENT_BINARY_DIR}/qsa-ram-runtime-ssd-test-data --fixed)
    set_tests_properties(tyloinfer-cuda-qsa-fixed-ssd-graph-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-qsa-cpu-indexer-test COMMAND tyloinfer-cuda-qsa-ram-runtime-test
        ${CMAKE_CURRENT_BINARY_DIR}/qsa-cpu-indexer-test-data --cpu-indexer)
    set_tests_properties(tyloinfer-cuda-qsa-cpu-indexer-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-qsa-tq-cache-test)
    target_compile_definitions(tyloinfer-cuda-qsa-tq-cache-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(tyloinfer-cuda-qsa-tq-cache-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-qsa-tq-cache-test COMMAND tyloinfer-cuda-qsa-tq-cache-test)
    set_tests_properties(tyloinfer-cuda-qsa-tq-cache-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-qsa-accepted-prefix-rollback-test
        COMMAND tyloinfer-cuda-qsa-tq-cache-test ${CMAKE_CURRENT_BINARY_DIR}/qsa-rollback-test-data --rollback-only)
    set_tests_properties(tyloinfer-cuda-qsa-accepted-prefix-rollback-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-qsa-causal-pending-test
        COMMAND tyloinfer-cuda-qsa-tq-cache-test ${CMAKE_CURRENT_BINARY_DIR}/qsa-causal-test-data --causal-views-only)
    set_tests_properties(tyloinfer-cuda-qsa-causal-pending-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(tyloinfer-cuda-gguf-runtime-test ${TYLOINFER_CUDA_ROOT}/tests/gguf_runtime_test.cpp)
    add_executable(tyloinfer-cuda-dflash2-test ${TYLOINFER_CUDA_ROOT}/tests/dflash2_test.cpp)
    add_executable(tyloinfer-cuda-gguf-window-test ${TYLOINFER_CUDA_ROOT}/tests/gguf_window_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-gguf-window-test)
    target_link_libraries(tyloinfer-cuda-gguf-window-test PRIVATE mfq-cuda-engine)
    add_test(NAME tyloinfer-cuda-gguf-window-test COMMAND tyloinfer-cuda-gguf-window-test)
    set_tests_properties(tyloinfer-cuda-gguf-window-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(tyloinfer-cuda-gr-bf16-test ${TYLOINFER_CUDA_ROOT}/tests/gr_bf16_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-gr-bf16-test)
    target_link_libraries(tyloinfer-cuda-gr-bf16-test PRIVATE mfq-cuda-engine)
    target_compile_definitions(tyloinfer-cuda-gr-bf16-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    if(MSVC)
        target_compile_options(tyloinfer-cuda-gr-bf16-test PRIVATE /EHsc)
    endif()
    add_test(NAME tyloinfer-cuda-gr-bf16-test COMMAND tyloinfer-cuda-gr-bf16-test)
    set_tests_properties(tyloinfer-cuda-gr-bf16-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gr-prefill-mix COMMAND tyloinfer-cuda-gr-bf16-test --prefill-mix-check)
    set_tests_properties(tyloinfer-cuda-gr-prefill-mix PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gr-prefill-read COMMAND tyloinfer-cuda-gr-bf16-test --prefill-read-check)
    set_tests_properties(tyloinfer-cuda-gr-prefill-read PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gr-post-mixed COMMAND tyloinfer-cuda-gr-bf16-test --post-mixed-check)
    set_tests_properties(tyloinfer-cuda-gr-post-mixed PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-shared-gate-fp32 COMMAND tyloinfer-cuda-gr-bf16-test --shared-gate-multiply-check)
    set_tests_properties(tyloinfer-cuda-shared-gate-fp32 PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-shared-stream COMMAND tyloinfer-cuda-tq-cache-test --shared-stream-check)
    set_tests_properties(tyloinfer-cuda-gguf-shared-stream PROPERTIES SKIP_RETURN_CODE 77)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-dflash2-test)
    target_link_libraries(tyloinfer-cuda-dflash2-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    target_compile_definitions(tyloinfer-cuda-dflash2-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    if(MSVC)
        target_compile_options(tyloinfer-cuda-dflash2-test PRIVATE /EHsc)
    endif()
    add_test(NAME tyloinfer-cuda-dflash2-test COMMAND tyloinfer-cuda-dflash2-test ${CMAKE_CURRENT_BINARY_DIR}/dflash2-fixture)
    add_test(NAME tyloinfer-dflash2-weight-pack-test COMMAND tyloinfer-cuda-dflash2-test --weight-quant-check)
    add_test(NAME tyloinfer-dflash2-dense-target-hidden-test COMMAND tyloinfer-cuda-dflash2-test --dense-target-hidden-check)
    set_tests_properties(tyloinfer-dflash2-dense-target-hidden-test PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(tyloinfer-dflash2-weight-pack-test PROPERTIES LABELS cpu)
    set_tests_properties(tyloinfer-cuda-dflash2-test PROPERTIES SKIP_RETURN_CODE 77
        ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/no-plugins")
    if(TARGET tyloinfer-opt-dflash2)
        add_dependencies(tyloinfer-cuda-dflash2-test tyloinfer-opt-dflash2)
        foreach(mode IN ITEMS present off)
            set(test_name tyloinfer-dflash2-package-${mode}-test)
            add_test(NAME ${test_name} COMMAND tyloinfer-cuda-dflash2-test
                --package-${mode} ${CMAKE_CURRENT_BINARY_DIR}/dflash2-${mode}-fixture)
            set_tests_properties(${test_name} PROPERTIES SKIP_RETURN_CODE 77
                ENVIRONMENT "TYLOINFER_PLUGIN_DIR=${CMAKE_BINARY_DIR}/plugins;TYLOINFER_MODEL_OPTIMIZATIONS=$<IF:$<STREQUAL:${mode},off>,off,auto>")
        endforeach()
    endif()
    add_executable(tyloinfer-cuda-dflash2-q4-test ${TYLOINFER_CUDA_ROOT}/tests/dflash2_q4_test.cpp)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-dflash2-q4-test)
    target_link_libraries(tyloinfer-cuda-dflash2-q4-test PRIVATE mfq-cuda-engine)
    target_compile_definitions(tyloinfer-cuda-dflash2-q4-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    if(MSVC)
        target_compile_options(tyloinfer-cuda-dflash2-q4-test PRIVATE /EHsc)
    endif()
    add_test(NAME tyloinfer-dflash2-q4-weight-pack-test COMMAND tyloinfer-cuda-dflash2-q4-test --cpu)
    set_tests_properties(tyloinfer-dflash2-q4-weight-pack-test PROPERTIES LABELS cpu)
    add_test(NAME tyloinfer-cuda-dflash2-q4-test COMMAND tyloinfer-cuda-dflash2-q4-test)
    set_tests_properties(tyloinfer-cuda-dflash2-q4-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_configure_cuda_engine_target(tyloinfer-cuda-gguf-runtime-test)
    target_link_libraries(tyloinfer-cuda-gguf-runtime-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    target_include_directories(tyloinfer-cuda-gguf-runtime-test PRIVATE
        ${PROJECT_SOURCE_DIR}/components/strata/include)
    target_compile_definitions(tyloinfer-cuda-gguf-runtime-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    if(MSVC)
        target_compile_options(tyloinfer-cuda-gguf-runtime-test PRIVATE /EHsc)
    endif()
    add_test(NAME tyloinfer-cuda-gguf-iq-codebooks COMMAND tyloinfer-cuda-gguf-quant-test --iq-codebook-check)
    add_test(NAME tyloinfer-cuda-gguf-quad-storage COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --quad-storage-check)
    set_tests_properties(tyloinfer-cuda-gguf-quad-storage PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-quad-decode COMMAND tyloinfer-cuda-gguf-quant-test --quad-decode-check)
    set_tests_properties(tyloinfer-cuda-gguf-quad-decode PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-m1-residual COMMAND tyloinfer-cuda-gguf-quant-test --m1-residual-check)
    set_tests_properties(tyloinfer-cuda-gguf-iq-codebooks tyloinfer-cuda-gguf-m1-residual PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-runtime-test COMMAND tyloinfer-cuda-gguf-runtime-test)
    add_test(NAME tyloinfer-cuda-gguf-streamed-q6-test COMMAND tyloinfer-cuda-gguf-runtime-test --streamed-q6-check)
    set_tests_properties(tyloinfer-cuda-gguf-streamed-q6-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-shared-f32-stream-test COMMAND tyloinfer-cuda-gguf-runtime-test --shared-f32-stream-check)
    set_tests_properties(tyloinfer-shared-f32-stream-test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
    add_test(NAME tyloinfer-cuda-gguf-gr-prepare-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --residual-pre-check)
    set_tests_properties(tyloinfer-cuda-gguf-gr-prepare-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-mmq-swiglu-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test --mmq-swiglu-check)
    set_tests_properties(tyloinfer-cuda-gguf-mmq-swiglu-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-prefill-stream-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --prefill-stream-check)
    set_tests_properties(tyloinfer-cuda-gguf-prefill-stream-test PROPERTIES
        SKIP_RETURN_CODE 77 ENVIRONMENT "TYLOINFER_PREFILL_TENSORCORE=auto")
    add_test(NAME tyloinfer-cuda-gguf-prefill-precision-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --prefill-precision-check)
    set_tests_properties(tyloinfer-cuda-gguf-prefill-precision-test PROPERTIES
        SKIP_RETURN_CODE 77 ENVIRONMENT "TYLOINFER_GGUF_PREFILL_TENSORCORE=1")
    add_test(NAME tyloinfer-gguf-speculative-journal-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test --speculative-journal-check)
    set_tests_properties(tyloinfer-gguf-speculative-journal-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-gguf-cpu-queue-test COMMAND tyloinfer-cuda-tq-cache-test --host-execution-check)
    set_tests_properties(tyloinfer-gguf-cpu-queue-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-tq-cpu-expert-graph-test COMMAND tyloinfer-cuda-tq-cache-test --tq-host-graph-check)
    set_tests_properties(tyloinfer-tq-cpu-expert-graph-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-gguf-expert-image-test COMMAND tyloinfer-cuda-gguf-runtime-test --expert-image-check)
    set_tests_properties(tyloinfer-gguf-expert-image-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-gguf-mmq-schedule-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test --mmq-schedule-check)
    set_tests_properties(tyloinfer-gguf-mmq-schedule-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-gguf-event-retirement-test COMMAND tyloinfer-cuda-tq-cache-test --event-retirement-check)
    set_tests_properties(tyloinfer-gguf-event-retirement-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-routed-backup-host-copy-test COMMAND tyloinfer-cuda-tq-cache-test --backup-host-copy-check)
    set_tests_properties(tyloinfer-routed-backup-host-copy-test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30)
    add_test(NAME tyloinfer-gguf-row-graph-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test --row-graph-check)
    set_tests_properties(tyloinfer-gguf-row-graph-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-gguf-decode-budget-test COMMAND tyloinfer-cuda-tq-cache-test --decode-budget-check)
    set_tests_properties(tyloinfer-gguf-decode-budget-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-row-prefetch-contract-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test --row-prefetch-check)
    set_tests_properties(tyloinfer-row-prefetch-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-prefix-dense-loan-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test --prefix-dense-loan-check)
    set_tests_properties(tyloinfer-prefix-dense-loan-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-gguf-loader-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --loader-contract-check)
    add_test(NAME tyloinfer-dense-f32-projection-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --small-f32-projection-check)
    set_tests_properties(tyloinfer-dense-f32-projection-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-normalized-projection-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --normalized-projection-contract)
    set_tests_properties(tyloinfer-normalized-projection-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-model-embedding-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --model-embedding-contract)
    set_tests_properties(tyloinfer-model-embedding-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-native-activation-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --native-activation-contract)
    set_tests_properties(tyloinfer-native-activation-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-dense-pairs-contract-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --dense-pairs-contract)
    set_tests_properties(tyloinfer-dense-pairs-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(tyloinfer-gguf-loader-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-target-mlp-loan-test COMMAND tyloinfer-cuda-tq-cache-test --target-mlp-loan)
    add_test(NAME tyloinfer-tq-weight-rebinding-test COMMAND tyloinfer-cuda-tq-cache-test --weight-rebinding-check)
    set_tests_properties(tyloinfer-tq-weight-rebinding-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-session-capture-placement-test COMMAND tyloinfer-cuda-tq-cache-test --session-capture-placement)
    set_tests_properties(tyloinfer-session-capture-placement-test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_test(NAME tyloinfer-routed-storage-contract-test COMMAND tyloinfer-cuda-tq-cache-test --routed-storage-contract)
    set_tests_properties(tyloinfer-target-mlp-loan-test tyloinfer-routed-storage-contract-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-routed-image-integration-test COMMAND tyloinfer-cuda-tq-cache-test --routed-image-integration-check)
    add_test(NAME tyloinfer-projection-input-scope-test COMMAND tyloinfer-cuda-tq-cache-test --projection-input-scope-check)
    set_tests_properties(tyloinfer-routed-image-integration-test tyloinfer-projection-input-scope-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-gguf-prefill-phase-test COMMAND tyloinfer-cuda-gguf-runtime-test --prefill-phase-check)
    set_tests_properties(tyloinfer-gguf-prefill-phase-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-prepared-projection-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --prepared-projection-check)
    set_tests_properties(tyloinfer-cuda-gguf-prepared-projection-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-gated-input-test COMMAND tyloinfer-cuda-gguf-prefill-fusion-test --gated-input-check)
    set_tests_properties(tyloinfer-cuda-gguf-gated-input-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-interleaved-projection-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --interleaved-projection-check)
    add_test(NAME tyloinfer-cuda-gguf-iq4-decode-consistency-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --iq4-decode-consistency-check)
    set_tests_properties(tyloinfer-cuda-gguf-iq4-decode-consistency-test PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(tyloinfer-cuda-gguf-interleaved-projection-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME tyloinfer-cuda-gguf-parallel-projection-test COMMAND tyloinfer-cuda-gguf-small-window-fusion-test --parallel-projection-check)
    set_tests_properties(tyloinfer-cuda-gguf-parallel-projection-test PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(tyloinfer-cuda-gguf-runtime-test PROPERTIES SKIP_RETURN_CODE 77)
    mfq_configure_cuda_engine_target(mfq-deepseek-v41-ced-test)
    target_link_libraries(mfq-deepseek-v41-ced-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    target_compile_definitions(mfq-deepseek-v41-ced-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    add_test(NAME mfq-deepseek-v41-ced-test COMMAND mfq-deepseek-v41-ced-test)
    set_tests_properties(mfq-deepseek-v41-ced-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(mfq-deepseek-v41-engram-test ${TYLOINFER_CUDA_ROOT}/tests/deepseek_v41_engram_test.cpp)
    target_link_libraries(mfq-deepseek-v41-engram-test PRIVATE mfq-cuda-engine)
    mfq_configure_cuda_engine_target(mfq-deepseek-v41-engram-test)
    target_compile_definitions(mfq-deepseek-v41-engram-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    add_test(NAME mfq-deepseek-v41-engram-test COMMAND mfq-deepseek-v41-engram-test)
    set_tests_properties(mfq-deepseek-v41-engram-test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(mfq-deepseek-v41-vision-test ${TYLOINFER_CUDA_ROOT}/tests/deepseek_v41_vision_test.cpp)
    mfq_configure_cuda_engine_target(mfq-deepseek-v41-vision-test)
    target_link_libraries(mfq-deepseek-v41-vision-test PRIVATE mfq-cuda-engine)
    target_compile_definitions(mfq-deepseek-v41-vision-test PRIVATE TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    add_test(NAME mfq-deepseek-v41-vision-test COMMAND mfq-deepseek-v41-vision-test)
    set_tests_properties(mfq-deepseek-v41-vision-test PROPERTIES SKIP_RETURN_CODE 77)
    if(MSVC)
        target_compile_options(mfq-deepseek-v41-vision-test PRIVATE /EHsc)
        target_compile_options(mfq-deepseek-v41-ced-test PRIVATE /EHsc)
    endif()
    add_executable(mfq-cuda-deepseek-v41-axial-vision-test
        ${TYLOINFER_CUDA_ROOT}/tests/deepseek_v41_axial_vision_gpu_test.cpp)
    mfq_configure_cuda_engine_target(mfq-cuda-deepseek-v41-axial-vision-test)
    target_compile_definitions(mfq-cuda-deepseek-v41-axial-vision-test PRIVATE
        TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(mfq-cuda-deepseek-v41-axial-vision-test PRIVATE mfq-cuda-engine)
    target_compile_features(mfq-cuda-deepseek-v41-axial-vision-test PRIVATE cxx_std_20)
    add_test(NAME mfq-cuda-deepseek-v41-axial-vision-test
        COMMAND mfq-cuda-deepseek-v41-axial-vision-test)
    set_tests_properties(mfq-cuda-deepseek-v41-axial-vision-test PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(BUILD_TESTING)
    add_executable(mfq-cuda-weight-loader-test
        ${TYLOINFER_CUDA_ROOT}/tests/weight_loader_test.cpp
        ${TYLOINFER_CUDA_ROOT}/tests/native_expert_source_test.cpp
        ${TYLOINFER_CUDA_ROOT}/tests/gguf_row_correction_test.cpp)
    mfq_configure_cuda_engine_target(mfq-cuda-weight-loader-test)
    target_compile_definitions(mfq-cuda-weight-loader-test PRIVATE
        TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(mfq-cuda-weight-loader-test PRIVATE mfq-cuda-test-cases mfq-cuda-engine)
    if(MSVC)
        target_compile_options(mfq-cuda-weight-loader-test PRIVATE /EHsc)
    endif()
    add_test(NAME mfq-cuda-weight-loader-test COMMAND mfq-cuda-weight-loader-test)
    add_test(NAME tyloinfer-cuda-gguf-row-correction-test
        COMMAND mfq-cuda-weight-loader-test --row-correction-check)
    set_tests_properties(mfq-cuda-weight-loader-test tyloinfer-cuda-gguf-row-correction-test
        PROPERTIES SKIP_RETURN_CODE 77)
    # This fixture contains only host calls to public CUDA operators and models.
    set_source_files_properties(${TYLOINFER_CUDA_ROOT}/tests/mfq_flash_next_test.cu
        PROPERTIES LANGUAGE CXX)
    mfq_configure_cuda_engine_target(mfq-flash-next-test)
    target_link_libraries(mfq-flash-next-test PRIVATE
        mfq-cuda-engine)
    add_executable(mfq-cuda-execution-scope-test
        ${TYLOINFER_CUDA_ROOT}/tests/cuda_execution_scope_test.cpp)
    mfq_configure_cuda_engine_target(mfq-cuda-execution-scope-test)
    target_compile_definitions(mfq-cuda-execution-scope-test PRIVATE
        TYLOINFER_NATIVE_CUDA_RUNTIME=1 NOMINMAX)
    target_link_libraries(mfq-cuda-execution-scope-test PRIVATE
        mfq-cuda-engine)
    add_test(NAME mfq-cuda-execution-scope-test
        COMMAND mfq-cuda-execution-scope-test)
    if(MSVC)
        target_compile_options(mfq-cuda-execution-scope-test PRIVATE /EHsc)
    endif()
    # All engine fixtures share the same cyclic static archive dependencies.
    get_property(cuda_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    list(REMOVE_ITEM cuda_targets ${runtime_targets})
    foreach(target IN LISTS cuda_targets)
        get_target_property(kind ${target} TYPE)
        get_target_property(libraries ${target} LINK_LIBRARIES)
        if(kind STREQUAL "EXECUTABLE" AND "mfq-cuda-engine" IN_LIST libraries)
            tyloinfer_rescan_cuda_test(${target})
        endif()
    endforeach()
endif()

if(BUILD_TESTING AND TARGET tyloi-engine)
    add_test(NAME tyloi-engine-help COMMAND tyloi-host --help)
    add_test(NAME tyloi-engine-cli-options COMMAND tyloi-host --transport stdio --continuous-batching 2 --help)
    add_test(NAME tyloi-engine-jev-options
        COMMAND tyloi-host --transport stdio --ctx-size 4096 --jev-model jev.tq
                --jev-ctx-size 262144 --jev-yarn-context-extension --help)
    add_test(NAME tyloi-engine-rejects-bad-jev-context
        COMMAND tyloi-host --jev-ctx-size 0 --help)
    add_test(NAME tyloi-engine-rejects-check
        COMMAND tyloi-host --check-mfq-container)
    add_test(NAME tyloi-engine-rejects-kl
        COMMAND tyloi-host --kl-base reference.bin)
    add_test(NAME tyloi-engine-rejects-bad-number
        COMMAND tyloi-host --port 3x --help)
    add_test(NAME tyloi-engine-rejects-missing-value
        COMMAND tyloi-host --model --help)
    add_test(NAME tyloi-engine-rejects-token-input
        COMMAND tyloi-host --ids 1,2 --help)
    set(rejected_cli_tests
        tyloi-engine-rejects-check tyloi-engine-rejects-kl
        tyloi-engine-rejects-bad-number tyloi-engine-rejects-missing-value
        tyloi-engine-rejects-token-input tyloi-engine-rejects-bad-jev-context)
    set_tests_properties(${rejected_cli_tests} PROPERTIES WILL_FAIL TRUE)
    set_tests_properties(tyloi-engine-help tyloi-engine-cli-options tyloi-engine-jev-options
        ${rejected_cli_tests} PROPERTIES LABELS tyloi-host)
endif()
if(BUILD_TESTING AND TARGET mfq-diagnostics)
    add_test(NAME mfq-deepseek-v41-runtime-check COMMAND mfq-diagnostics --check-deepseek-v41)
    add_test(NAME mfq-diagnostics-help COMMAND mfq-diagnostics --help)
    add_test(NAME mfq-diagnostics-cli-options COMMAND mfq-diagnostics --ids 1,2 --gen 3 --help)
    add_test(NAME mfq-diagnostics-rejects-bad-ids COMMAND mfq-diagnostics --ids 1,x --help)
    add_test(NAME mfq-diagnostics-rejects-kl COMMAND mfq-diagnostics --kl-base reference.bin)
    add_test(NAME mfq-diagnostics-rejects-missing-value
        COMMAND mfq-diagnostics --check-linear --check-backend-argmax)
    set_tests_properties(
        mfq-diagnostics-rejects-bad-ids mfq-diagnostics-rejects-kl mfq-diagnostics-rejects-missing-value
        PROPERTIES WILL_FAIL TRUE)
endif()
