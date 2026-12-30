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

# Only descriptor sizes and environment options. No device code, driver or CUDA runtime.
add_library(mfq-model-layout STATIC native/env.cpp executor/qsa/layout.cpp)
target_compile_features(mfq-model-layout PRIVATE cxx_std_20)
target_include_directories(mfq-model-layout PRIVATE ${PROJECT_SOURCE_DIR} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(mfq-model-layout PRIVATE mfq-qsa-kv-store)
set_target_properties(mfq-model-layout PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-model-layout PRIVATE /utf-8 /EHsc)
endif()

add_library(mfq-cuda-core STATIC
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
target_link_libraries(mfq-cuda-core PRIVATE mfq-model-layout CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cuda_driver mfq-host-parallel mfq-host-memory)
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
set(_tyloinfer_ggml_cuda ${PROJECT_SOURCE_DIR}/engine/backends/cuda/kernels/ggml)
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
    ${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/include
    ${TYLOINFER_CUDA_KERNEL_ROOT}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(mfq-cuda-native-kernels
    PRIVATE mfq-cuda-core CUDA::cuda_driver mfq-formats mfq-ggml-device-headers mfq-ggml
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
        mfq-ggml-device-headers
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
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/ops/attention/kv/quantization.cpp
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

function(tyloinfer_rescan_cuda_engine target)
    if(CMAKE_LINK_GROUP_USING_RESCAN_SUPPORTED)
        target_link_libraries(${target} PRIVATE
            "$<LINK_GROUP:RESCAN,mfq-cuda-engine,mfq-engine,mfq-kv-layout,mfq-cuda-native-kernels,mfq-cuda-core,mfq-tensor,mfq-model-source,mfq-weight-source,tyloinfer-d1-serving,tyloinfer-d1-kernels>")
    endif()
endfunction()

include(${PROJECT_SOURCE_DIR}/engine/cuda.cmake)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
