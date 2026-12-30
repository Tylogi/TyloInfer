find_package(Threads REQUIRED)

set(TYLOINFER_METAL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(TYLOINFER_METAL_INCLUDE_DIRS
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/backends/metal/storage
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/gguf
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/mlx
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime
    ${TYLOINFER_METAL_ROOT}/ops/common
    ${TYLOINFER_METAL_ROOT}/ops/tq
    ${TYLOINFER_METAL_ROOT}/ops/gguf
    ${TYLOINFER_METAL_ROOT}/ops/mlx
    ${TYLOINFER_METAL_ROOT}/ops/mfq
    ${PROJECT_SOURCE_DIR}/backends/metal/models/flash_next
)

set(TYLOINFER_MLX_ROOT "$ENV{TYLOINFER_MLX_ROOT}" CACHE PATH "Native MLX include/ and lib/ directory")
if(NOT TYLOINFER_MLX_ROOT)
    tyloinfer_fetch_mlx()
else()
    set(TYLOINFER_MLX_INCLUDE "${TYLOINFER_MLX_ROOT}/include")
    foreach(_TYLOINFER_MLX_REQUIRED
            "${TYLOINFER_MLX_ROOT}/include/mlx/mlx.h"
            "${TYLOINFER_MLX_ROOT}/lib/libmlx.dylib"
            "${TYLOINFER_MLX_ROOT}/lib/mlx.metallib")
        if(NOT EXISTS "${_TYLOINFER_MLX_REQUIRED}")
            message(FATAL_ERROR
                "MLX native runtime file not found: ${_TYLOINFER_MLX_REQUIRED}. "
                "Set -DTYLOINFER_MLX_ROOT=/path/to/mlx")
        endif()
    endforeach()

    add_library(mfq-mlx SHARED IMPORTED GLOBAL)
    set_target_properties(mfq-mlx PROPERTIES
        IMPORTED_LOCATION "${TYLOINFER_MLX_ROOT}/lib/libmlx.dylib"
        INTERFACE_INCLUDE_DIRECTORIES
            "${TYLOINFER_MLX_ROOT}/include;${TYLOINFER_MLX_ROOT}/include/metal_cpp"
        INTERFACE_COMPILE_DEFINITIONS
            "_METAL_;ACCELERATE_NEW_LAPACK"
    )
    if(EXISTS "${TYLOINFER_MLX_ROOT}/include/mlx/backend/metal/kernels/metal_3_1")
        set_property(TARGET mfq-mlx APPEND PROPERTY
            INTERFACE_INCLUDE_DIRECTORIES
            "${TYLOINFER_MLX_ROOT}/include/mlx/backend/metal/kernels/metal_3_1")
    endif()

    if(EXISTS "${TYLOINFER_MLX_ROOT}/lib/libjaccl.dylib")
        add_library(mfq-jaccl SHARED IMPORTED GLOBAL)
        set_target_properties(mfq-jaccl PROPERTIES IMPORTED_LOCATION "${TYLOINFER_MLX_ROOT}/lib/libjaccl.dylib")
    endif()
endif()
add_library(mfq::mlx ALIAS mfq-mlx)

find_library(TYLOINFER_METAL_FRAMEWORK Metal REQUIRED)
find_library(TYLOINFER_FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(TYLOINFER_QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)
find_library(TYLOINFER_ACCELERATE_FRAMEWORK Accelerate REQUIRED)
find_library(TYLOINFER_AVFOUNDATION_FRAMEWORK AVFoundation REQUIRED)
find_library(TYLOINFER_COREMEDIA_FRAMEWORK CoreMedia REQUIRED)
find_library(TYLOINFER_COREVIDEO_FRAMEWORK CoreVideo REQUIRED)
find_library(TYLOINFER_IOSURFACE_FRAMEWORK IOSurface REQUIRED)
find_library(TYLOINFER_IOKIT_FRAMEWORK IOKit REQUIRED)

add_library(mfq-metal-ops STATIC
    ${TYLOINFER_METAL_ROOT}/native/stream.cpp
    ${TYLOINFER_METAL_ROOT}/native/tensor/tensor.cpp
    ${TYLOINFER_METAL_ROOT}/ops/tensor.cpp
    ${TYLOINFER_METAL_ROOT}/ops/norm/rms.cpp
    ${TYLOINFER_METAL_ROOT}/ops/norm/layer.cpp
    ${TYLOINFER_METAL_ROOT}/ops/projection/dense.cpp
    ${TYLOINFER_METAL_ROOT}/ops/projection/projection.cpp
    ${TYLOINFER_METAL_ROOT}/ops/rope/rope.cpp
    ${TYLOINFER_METAL_ROOT}/ops/rope/tail.cpp
    ${TYLOINFER_METAL_ROOT}/ops/sampling.cpp
)
target_include_directories(mfq-metal-ops PUBLIC ${PROJECT_SOURCE_DIR}
    PRIVATE ${TYLOINFER_METAL_INCLUDE_DIRS})
target_compile_features(mfq-metal-ops PUBLIC cxx_std_20)
target_link_libraries(mfq-metal-ops PUBLIC mfq-tensor PRIVATE
    mfq-mlx Threads::Threads
    ${TYLOINFER_METAL_FRAMEWORK} ${TYLOINFER_FOUNDATION_FRAMEWORK})
set_target_properties(mfq-metal-ops PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-ane STATIC ${TYLOINFER_METAL_ROOT}/native/ane.mm ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mtp_lora.cpp)
target_include_directories(mfq-ane PUBLIC ${TYLOINFER_METAL_ROOT}/native)
target_include_directories(mfq-ane PUBLIC ${PROJECT_SOURCE_DIR}/backends/metal/runtime)
target_compile_features(mfq-ane PUBLIC cxx_std_20)
target_compile_options(mfq-ane PRIVATE -fobjc-arc)
target_link_libraries(mfq-ane PRIVATE ${TYLOINFER_FOUNDATION_FRAMEWORK} ${TYLOINFER_IOSURFACE_FRAMEWORK})

if(BUILD_TESTING)
add_executable(mfq-ane-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mfq_ane_test.cpp)
target_link_libraries(mfq-ane-test PRIVATE mfq-ane)
target_compile_features(mfq-ane-test PRIVATE cxx_std_20)
endif()

add_library(mfq-avfoundation-video SHARED
    ${PROJECT_SOURCE_DIR}/engine/requests/media/avfoundation.mm
)
target_compile_features(mfq-avfoundation-video PRIVATE cxx_std_20)
target_compile_options(mfq-avfoundation-video PRIVATE -fobjc-arc)
target_link_libraries(mfq-avfoundation-video PRIVATE
    ${TYLOINFER_FOUNDATION_FRAMEWORK}
    ${TYLOINFER_AVFOUNDATION_FRAMEWORK}
    ${TYLOINFER_COREMEDIA_FRAMEWORK}
    ${TYLOINFER_COREVIDEO_FRAMEWORK}
)
set_target_properties(mfq-avfoundation-video PROPERTIES
    OUTPUT_NAME "mfq_avfoundation_video"
)

# MLX's runtime Metal compiler does not expose filesystem include paths.  Fold
# the Steel MMA implementation into the MFE prefill source at configure time
# so the native primitive can use the same tiled MMA machinery as MLX/oMLX
# without requiring a full Xcode Metal command-line toolchain at build time.
set(_TYLOINFER_STEEL_STUB_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/metal-include-stubs")
file(MAKE_DIRECTORY "${_TYLOINFER_STEEL_STUB_DIR}")
foreach(_TYLOINFER_METAL_SYSTEM_HEADER
        metal_stdlib metal_math metal_simdgroup metal_simdgroup_matrix)
    file(TOUCH
        "${_TYLOINFER_STEEL_STUB_DIR}/${_TYLOINFER_METAL_SYSTEM_HEADER}")
endforeach()
file(MAKE_DIRECTORY
    "${_TYLOINFER_STEEL_STUB_DIR}/MetalPerformancePrimitives")
file(TOUCH
    "${_TYLOINFER_STEEL_STUB_DIR}/MetalPerformancePrimitives/MetalPerformancePrimitives.h")
set(_TYLOINFER_STEEL_ENTRY
    "${CMAKE_CURRENT_BINARY_DIR}/mfq_steel_mma_entry.h")
set(TYLOINFER_MLX_UTILS_SOURCE "#define MLX_METAL_JIT\n")
foreach(_TYLOINFER_UTILS_HEADER bf16.h bf16_math.h complex.h defines.h logging.h utils.h)
    set(_TYLOINFER_UTILS_PATH "${TYLOINFER_MLX_INCLUDE}/mlx/backend/metal/kernels/${_TYLOINFER_UTILS_HEADER}")
    file(READ "${_TYLOINFER_UTILS_PATH}" _TYLOINFER_UTILS_CONTENT)
    string(REGEX REPLACE "#[ \t]*include[ \t]+\"[^\"]*\"" "" _TYLOINFER_UTILS_CONTENT "${_TYLOINFER_UTILS_CONTENT}")
    string(REPLACE "#pragma once" "" _TYLOINFER_UTILS_CONTENT "${_TYLOINFER_UTILS_CONTENT}")
    string(APPEND TYLOINFER_MLX_UTILS_SOURCE "\n${_TYLOINFER_UTILS_CONTENT}\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_TYLOINFER_UTILS_PATH}")
endforeach()
configure_file("${TYLOINFER_METAL_ROOT}/kernels/common/mfq_mlx_utils_embedded.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/mfq_mlx_utils_embedded.h" @ONLY)
file(WRITE "${_TYLOINFER_STEEL_ENTRY}"
    "#include \"mlx/backend/metal/kernels/utils.h\"\n"
    "#include \"mlx/backend/metal/kernels/steel/gemm/gemm.h\"\n")
execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" -E -P -x c++
        -D__METAL_VERSION__=310
        -DMLX_METAL_JIT
        "-I${TYLOINFER_MLX_INCLUDE}"
        "-I${_TYLOINFER_STEEL_STUB_DIR}"
        "${_TYLOINFER_STEEL_ENTRY}"
    RESULT_VARIABLE _TYLOINFER_STEEL_EXPAND_RESULT
    OUTPUT_VARIABLE TYLOINFER_STEEL_MMA_SOURCE
    ERROR_VARIABLE _TYLOINFER_STEEL_EXPAND_ERROR)
if(NOT _TYLOINFER_STEEL_EXPAND_RESULT EQUAL 0)
    message(FATAL_ERROR
        "Failed to embed MLX Steel MMA headers: "
        "${_TYLOINFER_STEEL_EXPAND_ERROR}")
endif()
set(_TYLOINFER_STEEL_NAX_ENTRY
    "${CMAKE_CURRENT_BINARY_DIR}/mfq_steel_nax_entry.h")
file(WRITE "${_TYLOINFER_STEEL_NAX_ENTRY}"
    "#include \"mlx/backend/metal/kernels/complex.h\"\n"
    "#include \"mlx/backend/metal/kernels/steel/gemm/mma.h\"\n"
    "#include \"mlx/backend/metal/kernels/steel/gemm/nax.h\"\n")
execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" -E -P -x c++
        -D__METAL_VERSION__=320
        "-I${TYLOINFER_MLX_INCLUDE}"
        "-I${_TYLOINFER_STEEL_STUB_DIR}"
        "${_TYLOINFER_STEEL_NAX_ENTRY}"
    RESULT_VARIABLE _TYLOINFER_STEEL_NAX_EXPAND_RESULT
    OUTPUT_VARIABLE TYLOINFER_STEEL_NAX_SOURCE
    ERROR_VARIABLE _TYLOINFER_STEEL_NAX_EXPAND_ERROR)
if(NOT _TYLOINFER_STEEL_NAX_EXPAND_RESULT EQUAL 0)
    message(FATAL_ERROR
        "Failed to embed MLX Steel NAX headers: "
        "${_TYLOINFER_STEEL_NAX_EXPAND_ERROR}")
endif()
set(_TYLOINFER_STEEL_ATTN_ENTRY
    "${CMAKE_CURRENT_BINARY_DIR}/mfq_steel_attn_entry.h")
file(WRITE "${_TYLOINFER_STEEL_ATTN_ENTRY}"
    "#include \"mlx/backend/metal/kernels/utils.h\"\n"
    "#include \"mlx/backend/metal/kernels/steel/attn/attn.h\"\n")
execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" -E -P -x c++
        -D__METAL_VERSION__=310
        -DMLX_METAL_JIT
        "-I${TYLOINFER_MLX_INCLUDE}"
        "-I${_TYLOINFER_STEEL_STUB_DIR}"
        "${_TYLOINFER_STEEL_ATTN_ENTRY}"
    RESULT_VARIABLE _TYLOINFER_STEEL_ATTN_EXPAND_RESULT
    OUTPUT_VARIABLE TYLOINFER_STEEL_ATTN_SOURCE
    ERROR_VARIABLE _TYLOINFER_STEEL_ATTN_EXPAND_ERROR)
if(NOT _TYLOINFER_STEEL_ATTN_EXPAND_RESULT EQUAL 0)
    message(FATAL_ERROR
        "Failed to embed MLX Steel attention headers: "
        "${_TYLOINFER_STEEL_ATTN_EXPAND_ERROR}")
endif()
set(_TYLOINFER_DSA_SPARSE_PREFILL_METAL
    "${TYLOINFER_METAL_ROOT}/kernels/common/mfq_dsa_sparse_prefill.metal")
file(READ "${_TYLOINFER_DSA_SPARSE_PREFILL_METAL}"
    TYLOINFER_DSA_SPARSE_PREFILL_SOURCE)
string(REPLACE
    "#include \"mlx/backend/metal/kernels/steel/attn/attn.h\""
    ""
    TYLOINFER_DSA_SPARSE_PREFILL_SOURCE
    "${TYLOINFER_DSA_SPARSE_PREFILL_SOURCE}")
set(_TYLOINFER_SPARSE_BLOCK_GQA_METAL
    "${TYLOINFER_METAL_ROOT}/kernels/common/mfq_sparse_block_gqa.metal")
file(READ "${_TYLOINFER_SPARSE_BLOCK_GQA_METAL}"
    TYLOINFER_SPARSE_BLOCK_GQA_SOURCE)
string(REPLACE
    "#include \"mlx/backend/metal/kernels/steel/attn/attn.h\""
    ""
    TYLOINFER_SPARSE_BLOCK_GQA_SOURCE
    "${TYLOINFER_SPARSE_BLOCK_GQA_SOURCE}")
set(_TYLOINFER_CSA2_PREFILL_METAL
    "${TYLOINFER_METAL_ROOT}/kernels/common/mfq_csa2_prefill.metal")
file(READ "${_TYLOINFER_CSA2_PREFILL_METAL}" TYLOINFER_CSA2_PREFILL_SOURCE)
string(REPLACE
    "#include \"mlx/backend/metal/kernels/steel/attn/attn.h\"" ""
    TYLOINFER_CSA2_PREFILL_SOURCE "${TYLOINFER_CSA2_PREFILL_SOURCE}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_TYLOINFER_CSA2_PREFILL_METAL}"
    "${_TYLOINFER_MFE_PREFILL_METAL}"
    "${_TYLOINFER_NINT_PREFILL_METAL}"
    "${_TYLOINFER_DSA_SPARSE_PREFILL_METAL}"
    "${_TYLOINFER_SPARSE_BLOCK_GQA_METAL}"
    "${TYLOINFER_MLX_INCLUDE}/mlx/backend/metal/kernels/utils.h"
    "${TYLOINFER_MLX_INCLUDE}/mlx/backend/metal/kernels/steel/attn/attn.h"
    "${TYLOINFER_MLX_INCLUDE}/mlx/backend/metal/kernels/steel/gemm/gemm.h"
    "${TYLOINFER_MLX_INCLUDE}/mlx/backend/metal/kernels/steel/gemm/mma.h"
    "${TYLOINFER_MLX_INCLUDE}/mlx/backend/metal/kernels/steel/gemm/nax.h")
configure_file(
    "${TYLOINFER_METAL_ROOT}/kernels/common/mfq_mfe_prefill_embedded.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/mfq_mfe_prefill_embedded.h"
    @ONLY)

file(READ "${TYLOINFER_METAL_ROOT}/kernels/tq/tq_decode.h" TYLOINFER_TQ_DECODE_SOURCE)
file(READ "${TYLOINFER_METAL_ROOT}/kernels/tq/tq_matmul.h" TYLOINFER_TQ_MATMUL_SOURCE)
set(_TYLOINFER_NAX_FRAGMENT_ENTRY "${CMAKE_CURRENT_BINARY_DIR}/tyloinfer_nax_fragment_entry.h")
file(WRITE "${_TYLOINFER_NAX_FRAGMENT_ENTRY}"
    "#include \"mlx/backend/metal/kernels/steel/gemm/nax.h\"\n")
execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" -E -P -x c++
        -D__METAL_VERSION__=320
        "-I${TYLOINFER_MLX_INCLUDE}"
        "-I${_TYLOINFER_STEEL_STUB_DIR}"
        "${_TYLOINFER_NAX_FRAGMENT_ENTRY}"
    RESULT_VARIABLE _TYLOINFER_NAX_FRAGMENT_EXPAND_RESULT
    OUTPUT_VARIABLE TYLOINFER_NAX_FRAGMENT_SOURCE
    ERROR_VARIABLE _TYLOINFER_NAX_FRAGMENT_EXPAND_ERROR)
if(NOT _TYLOINFER_NAX_FRAGMENT_EXPAND_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to embed NAX fragment headers: ${_TYLOINFER_NAX_FRAGMENT_EXPAND_ERROR}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${TYLOINFER_METAL_ROOT}/kernels/tq/tq_decode.h"
    "${TYLOINFER_METAL_ROOT}/kernels/tq/tq_matmul.h")
configure_file(${TYLOINFER_METAL_ROOT}/kernels/tq/mfq_tq_embedded.h.in mfq_tq_embedded.h @ONLY)
file(READ "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src/ggml-common.h" TYLOINFER_GGUF_COMMON_SOURCE)
function(tyloinfer_gguf_table type name count pattern output)
    set(_marker "GGML_TABLE_BEGIN(${type}, ${name}, ${count})")
    string(FIND "${TYLOINFER_GGUF_COMMON_SOURCE}" "${_marker}" _start)
    if(_start LESS 0)
        message(FATAL_ERROR "GGUF codebook ${name} is missing")
    endif()
    string(LENGTH "${_marker}" _marker_length)
    math(EXPR _start "${_start} + ${_marker_length}")
    string(SUBSTRING "${TYLOINFER_GGUF_COMMON_SOURCE}" ${_start} -1 _table)
    string(FIND "${_table}" "GGML_TABLE_END" _end)
    string(SUBSTRING "${_table}" 0 ${_end} _table)
    string(REGEX MATCHALL "${pattern}" _entries "${_table}")
    list(LENGTH _entries _count)
    if(NOT _count EQUAL count)
        message(FATAL_ERROR "GGUF codebook ${name} must have ${count} entries")
    endif()
    set(${output} "${_entries}" PARENT_SCOPE)
endfunction()
function(tyloinfer_gguf_signed_vectors name count output)
    tyloinfer_gguf_table(uint32_t ${name} ${count} "0x[0-9a-fA-F]+" _words)
    set(_source "")
    foreach(_sign RANGE 0 15)
        foreach(_word IN LISTS _words)
            foreach(_byte RANGE 0 3)
                math(EXPR _value "((${_word} >> (8 * ${_byte})) & 255) * (1 - 2 * ((${_sign} >> ${_byte}) & 1))")
                set(_value_${_byte} ${_value})
            endforeach()
            string(APPEND _source "half4(${_value_0}, ${_value_1}, ${_value_2}, ${_value_3}),\n")
        endforeach()
    endforeach()
    set(${output} "${_source}" PARENT_SCOPE)
endfunction()
tyloinfer_gguf_signed_vectors(iq3xxs_grid 256 TYLOINFER_GGUF_IQ3_VECTOR_SOURCE)
tyloinfer_gguf_signed_vectors(iq3s_grid 512 TYLOINFER_GGUF_IQ3S_VECTOR_SOURCE)
tyloinfer_gguf_table(int8_t kvalues_iq4nl 16 "-?[0-9]+" _TYLOINFER_IQ4_VALUES)
set(TYLOINFER_GGUF_IQ4_PAIR_SOURCE "")
foreach(_TYLOINFER_IQ4_HIGH RANGE 0 15)
    list(GET _TYLOINFER_IQ4_VALUES ${_TYLOINFER_IQ4_HIGH} _TYLOINFER_IQ4_B)
    foreach(_TYLOINFER_IQ4_LOW RANGE 0 15)
        list(GET _TYLOINFER_IQ4_VALUES ${_TYLOINFER_IQ4_LOW} _TYLOINFER_IQ4_A)
        string(APPEND TYLOINFER_GGUF_IQ4_PAIR_SOURCE "half2(${_TYLOINFER_IQ4_A}, ${_TYLOINFER_IQ4_B}),\n")
    endforeach()
endforeach()
file(READ "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/gyro/codebook_f16.inc" TYLOINFER_GYRO_CODEBOOK_SOURCE)
file(READ "${TYLOINFER_METAL_ROOT}/kernels/gguf/gguf_decode.h" TYLOINFER_GGUF_DECODE_SOURCE)
file(READ "${TYLOINFER_METAL_ROOT}/kernels/gguf/gguf_matmul.h" TYLOINFER_GGUF_MATMUL_SOURCE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src/ggml-common.h"
    "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/gyro/codebook_f16.inc"
    "${TYLOINFER_METAL_ROOT}/kernels/gguf/gguf_decode.h"
    "${TYLOINFER_METAL_ROOT}/kernels/gguf/gguf_matmul.h")
configure_file(${TYLOINFER_METAL_ROOT}/kernels/gguf/gguf_embedded.h.in gguf_embedded.h @ONLY)
configure_file(${TYLOINFER_METAL_ROOT}/kernels/mlx/mlx_affine_nax.h.in mlx_affine_nax.h @ONLY)

function(mfq_configure_metal target)
    target_include_directories(${target} PRIVATE
        ${TYLOINFER_METAL_INCLUDE_DIRS} ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(${target} PRIVATE
        mfq-tensor mfq-weight-source mfq-quant-readers mfq-model-graph mfq-formats mfq::json
        mfq-mlx Threads::Threads)
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_compile_definitions(${target} PRIVATE
        TYLOINFER_HAS_CUDA=0 TYLOINFER_HAS_METAL=1
        )
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

add_library(mfq-metal-compute OBJECT
    ${TYLOINFER_METAL_ROOT}/native/pool.cpp
    ${TYLOINFER_METAL_ROOT}/native/tq_pool.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_kernel_prepare.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/native/kernel.cpp
    ${TYLOINFER_METAL_ROOT}/kernels/source.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_tensor.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_projection_batch.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/flash_next/qwen4_ops.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_transformer.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/mlx_tq_rows.cpp
    ${TYLOINFER_METAL_ROOT}/ops/attention/attention.cpp
    ${TYLOINFER_METAL_ROOT}/ops/attention/kv.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_linear_attention.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_staged_attention.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_moe_ops.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_expert_route_tiles.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_mx.cpp
    ${TYLOINFER_METAL_ROOT}/ops/tq/mlx_tq.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_sparse_attention.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_sparse_prefill_tiles.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_csa2.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_dsa_cache_ops.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_dsa.cpp
    ${TYLOINFER_METAL_ROOT}/ops/core.cpp
    ${TYLOINFER_METAL_ROOT}/ops/dispatch.cpp
    ${TYLOINFER_METAL_ROOT}/ops/loop.cpp
    ${TYLOINFER_METAL_ROOT}/ops/attention/latent.cpp
    ${TYLOINFER_METAL_ROOT}/ops/ffn/independent_hc.cpp
    ${TYLOINFER_METAL_ROOT}/ops/common/mlx_hyper_connection.cpp
    ${TYLOINFER_METAL_ROOT}/ops/moe.cpp
    ${TYLOINFER_METAL_ROOT}/ops/attention/gdn.cpp
    ${TYLOINFER_METAL_ROOT}/ops/attention/qsa.cpp
    ${TYLOINFER_METAL_ROOT}/ops/ffn/mixer.cpp
    ${TYLOINFER_METAL_ROOT}/ops/ffn/ffn.cpp
    ${TYLOINFER_METAL_ROOT}/ops/ple.cpp
)
mfq_configure_metal(mfq-metal-compute)

add_library(mfq-metal-engine STATIC
    ${TYLOINFER_MODEL_ASSEMBLY_SOURCES}
    ${PROJECT_SOURCE_DIR}/engine/models/lfm3/config.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/lfm3/input.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/lfm3/serving.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/lfm3/engine.cpp
    $<TARGET_OBJECTS:mfq-metal-compute>
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/native/profile.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/native/memory.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/native/allocation.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/native/resident_allocations.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/executor/executor.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_tq_expert_cache.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_expert_segment_cache.cpp
    ${PROJECT_SOURCE_DIR}/engine/load.cpp
    ${TYLOINFER_METAL_ROOT}/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/metal.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4/metal.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen35/metal_batch.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/executor/residency/residency.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/executor/residency/loader.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/native/encoded.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/metal/executor/residency/stage.cpp
    ${TYLOINFER_METAL_ROOT}/native/device.cpp
)
mfq_configure_metal(mfq-metal-engine)
target_link_libraries(mfq-metal-engine PUBLIC mfq-engine mfq-metal-ops
    PRIVATE $<TARGET_NAME_IF_EXISTS:mfq-jaccl> mfq-host-memory
    mfq-ggml
    ${TYLOINFER_METAL_FRAMEWORK} ${TYLOINFER_FOUNDATION_FRAMEWORK}
    ${TYLOINFER_QUARTZCORE_FRAMEWORK} ${TYLOINFER_ACCELERATE_FRAMEWORK}
    ${TYLOINFER_IOKIT_FRAMEWORK})

target_sources(mfq-metal-compute PRIVATE ${TYLOINFER_METAL_ROOT}/ops/common/mlx_grouped_linear.cpp)
target_sources(mfq-metal-engine PRIVATE
    ${PROJECT_SOURCE_DIR}/backends/metal/models/dflash2/mlx_dflash2.cpp
    ${TYLOINFER_METAL_ROOT}/ops/decode/dflash2.cpp)
if(BUILD_TESTING)
add_executable(tyloinfer-metal-kv-ring-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/kv_ring_test.cpp)
target_link_libraries(tyloinfer-metal-kv-ring-test PRIVATE mfq-metal-engine mfq-mlx)
target_compile_features(tyloinfer-metal-kv-ring-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-kv-ring-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
tyloinfer_test(gpu-fast tyloinfer-metal-kv-ring-test)
add_executable(tyloinfer-metal-loop-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/loop_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-loop-bridge-test PRIVATE mfq-metal-engine mfq-mlx)
target_compile_features(tyloinfer-metal-loop-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-loop-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
tyloinfer_test(gpu-fast tyloinfer-metal-loop-bridge-test)
add_executable(tyloinfer-metal-latent-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/latent_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-latent-bridge-test PRIVATE mfq-metal-engine mfq-mlx)
target_compile_features(tyloinfer-metal-latent-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-latent-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
tyloinfer_test(gpu-fast tyloinfer-metal-latent-bridge-test)
add_executable(tyloinfer-metal-qwen35-native-batch-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/qwen35_native_batch_test.cpp)
target_link_libraries(tyloinfer-metal-qwen35-native-batch-test PRIVATE mfq-metal-engine mfq-mlx mfq::json)
target_compile_features(tyloinfer-metal-qwen35-native-batch-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-qwen35-native-batch-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
tyloinfer_test(gpu-fast tyloinfer-metal-qwen35-native-batch-test)
add_executable(tyloinfer-metal-weight-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/weight_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-weight-bridge-test PRIVATE mfq-metal-engine mfq-mlx mfq-ggml mfq::json)
target_include_directories(tyloinfer-metal-weight-bridge-test PRIVATE
    "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src" ${TYLOINFER_METAL_INCLUDE_DIRS})
target_compile_features(tyloinfer-metal-weight-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-weight-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
tyloinfer_test(gpu-fast tyloinfer-metal-weight-bridge-test)
add_executable(tyloinfer-metal-gdn-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/gdn_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-gdn-bridge-test PRIVATE mfq-metal-engine mfq-mlx mfq-ggml)
target_compile_features(tyloinfer-metal-gdn-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-gdn-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
tyloinfer_test(gpu-fast tyloinfer-metal-gdn-bridge-test)
add_executable(tyloinfer-metal-dflash2-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/dflash2_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-dflash2-bridge-test PRIVATE mfq-metal-engine mfq-mlx mfq::json)
target_compile_features(tyloinfer-metal-dflash2-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-dflash2-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
tyloinfer_test(gpu-fast tyloinfer-metal-dflash2-bridge-test)
add_executable(tyloinfer-metal-qsa-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/qsa_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-qsa-bridge-test PRIVATE mfq-metal-engine mfq-mlx)
target_compile_features(tyloinfer-metal-qsa-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-qsa-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
tyloinfer_test(gpu-fast tyloinfer-metal-qsa-bridge-test)
endif()

function(tyloinfer_add_metal_format target)
    add_library(${target} OBJECT ${ARGN})
    mfq_configure_metal(${target})
    target_sources(mfq-metal-engine PRIVATE $<TARGET_OBJECTS:${target}>)
endfunction()

add_subdirectory("${TYLOINFER_METAL_ROOT}/ops/gguf/native"
    "${CMAKE_CURRENT_BINARY_DIR}/ops/gguf/native")
target_sources(mfq-metal-engine PRIVATE $<TARGET_OBJECTS:tyloinfer-metal-gguf-plans>)

tyloinfer_add_metal_format(tyloinfer-metal-gguf-ops
    ${TYLOINFER_METAL_ROOT}/ops/gguf/native/mlx_native_gguf.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf_mixed.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf_rotation.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf_prefill.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf_routes.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf_staged.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf_split.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf_mhc.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/gguf/mlx_gguf_expert_cache.cpp)
target_include_directories(tyloinfer-metal-gguf-ops PRIVATE
    "${TYLOINFER_METAL_ROOT}/ops/gguf/native"
    "${TYLOINFER_METAL_ROOT}/ops/gguf/native/metal"
    "${CMAKE_CURRENT_BINARY_DIR}/ops/gguf/native"
    "${PROJECT_SOURCE_DIR}/engine/backends/metal/ops/gguf/runtime")
target_compile_options(tyloinfer-metal-gguf-ops PRIVATE
    -include "${CMAKE_CURRENT_BINARY_DIR}/ops/gguf/native/native_limits.h")
tyloinfer_add_metal_format(tyloinfer-metal-mlx-ops
    ${TYLOINFER_METAL_ROOT}/ops/mlx/mlx_affine.cpp
    ${TYLOINFER_METAL_ROOT}/ops/mlx/mlx_affine_staged.cpp
    ${TYLOINFER_METAL_ROOT}/ops/mlx/mlx_affine_mhc.cpp
    ${TYLOINFER_METAL_ROOT}/ops/mlx/mlx_affine_indirect.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/mlx/mlx_affine_expert_cache.cpp)
target_link_libraries(tyloinfer-metal-gguf-ops PRIVATE mfq-ggml)

if(TARGET tyloi-engine)
    target_link_libraries(tyloi-engine PRIVATE mfq-metal-engine)
    target_link_options(tyloi-engine PRIVATE -Wl,-dead_strip)
    set_target_properties(tyloi-engine PROPERTIES BUILD_RPATH "@executable_path/lib"
        BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "@executable_path/lib")
endif()

# Native executables live in this binary directory and use the same
# relocatable MLX runtime bundle. A single dependency target prevents parallel
# links from copying the same runtime files at once.
set(_TYLOINFER_METAL_RUNTIME_BUNDLE_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/lib")
option(TYLOINFER_BUILD_PRECOMPILED_METAL "Build bundled MFQ Metal libraries" OFF)
add_executable(mfq-metal-source-export
    ${PROJECT_SOURCE_DIR}/backends/metal/apps/mfq_metal_source_export.cpp ${TYLOINFER_METAL_ROOT}/kernels/source.cpp)
target_include_directories(mfq-metal-source-export PRIVATE
    "${PROJECT_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/ops/gguf/native"
    "${PROJECT_SOURCE_DIR}/backends/metal/runtime" "${TYLOINFER_METAL_ROOT}/ops/common" "${TYLOINFER_METAL_ROOT}/ops/tq" "${TYLOINFER_METAL_ROOT}/ops/mfq" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(mfq-metal-source-export PRIVATE cxx_std_20)
if(TYLOINFER_BUILD_PRECOMPILED_METAL)
    find_program(TYLOINFER_NODE_EXECUTABLE node REQUIRED)
    execute_process(COMMAND xcrun --find metal OUTPUT_VARIABLE _TYLOINFER_METAL_COMPILER
        RESULT_VARIABLE _TYLOINFER_METAL_COMPILER_RESULT OUTPUT_STRIP_TRAILING_WHITESPACE)
    execute_process(COMMAND xcrun --find metallib OUTPUT_VARIABLE _TYLOINFER_METALLIB_COMPILER
        RESULT_VARIABLE _TYLOINFER_METALLIB_COMPILER_RESULT OUTPUT_STRIP_TRAILING_WHITESPACE)
    execute_process(COMMAND xcrun --sdk macosx --show-sdk-path OUTPUT_VARIABLE _TYLOINFER_METAL_SDK
        RESULT_VARIABLE _TYLOINFER_METAL_SDK_RESULT OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _TYLOINFER_METAL_COMPILER_RESULT EQUAL 0 OR NOT _TYLOINFER_METALLIB_COMPILER_RESULT EQUAL 0
            OR NOT _TYLOINFER_METAL_SDK_RESULT EQUAL 0)
        message(FATAL_ERROR "Precompiled Metal libraries require the Xcode Metal Toolchain (metal and metallib)")
    endif()
    set(_TYLOINFER_AOT_ROOT "${_TYLOINFER_METAL_RUNTIME_BUNDLE_DIR}/mfq-metal")
    file(CONFIGURE OUTPUT "metal-sources/mlx_steel_mma.h" CONTENT "@TYLOINFER_STEEL_MMA_SOURCE@" @ONLY)
    file(CONFIGURE OUTPUT "metal-sources/mlx_steel_attn.h" CONTENT "@TYLOINFER_STEEL_ATTN_SOURCE@" @ONLY)
    add_custom_command(OUTPUT "${_TYLOINFER_AOT_ROOT}/manifest.json"
        COMMAND $<TARGET_FILE:mfq-metal-source-export> "${CMAKE_CURRENT_BINARY_DIR}/metal-sources"
        COMMAND "${TYLOINFER_NODE_EXECUTABLE}" "${TYLOINFER_REPOSITORY_ROOT}/scripts/compile_metal_libraries.mjs"
            "${CMAKE_CURRENT_BINARY_DIR}/metal-sources" "${_TYLOINFER_AOT_ROOT}"
            --metal "${_TYLOINFER_METAL_COMPILER}" --metallib "${_TYLOINFER_METALLIB_COMPILER}" --sdk "${_TYLOINFER_METAL_SDK}"
        DEPENDS mfq-metal-source-export "${TYLOINFER_REPOSITORY_ROOT}/scripts/compile_metal_libraries.mjs"
        VERBATIM)
    add_custom_target(mfq-metal-precompiled DEPENDS "${_TYLOINFER_AOT_ROOT}/manifest.json")
    if(TARGET tyloi-engine)
        add_dependencies(tyloi-engine mfq-metal-precompiled)
    endif()
endif()
set(_TYLOINFER_METAL_RUNTIME_BUNDLE_STAMP
    "${_TYLOINFER_METAL_RUNTIME_BUNDLE_DIR}/.mfq-runtime-bundle.stamp")
add_custom_command(
    OUTPUT "${_TYLOINFER_METAL_RUNTIME_BUNDLE_STAMP}"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "${_TYLOINFER_METAL_RUNTIME_BUNDLE_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${TYLOINFER_MLX_ROOT}/lib/libmlx.dylib"
        "${_TYLOINFER_METAL_RUNTIME_BUNDLE_DIR}/libmlx.dylib"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${TYLOINFER_MLX_ROOT}/lib/mlx.metallib"
        "${_TYLOINFER_METAL_RUNTIME_BUNDLE_DIR}/mlx.metallib"
    DEPENDS
        "${TYLOINFER_MLX_ROOT}/lib/libmlx.dylib"
        "${TYLOINFER_MLX_ROOT}/lib/mlx.metallib"
    COMMAND_EXPAND_LISTS
    COMMENT "Building the shared native Metal runtime bundle"
)
if(TARGET mfq-jaccl)
    add_custom_command(OUTPUT "${_TYLOINFER_METAL_RUNTIME_BUNDLE_STAMP}" APPEND
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:mfq-jaccl>" "${_TYLOINFER_METAL_RUNTIME_BUNDLE_DIR}/libjaccl.dylib"
        DEPENDS mfq-jaccl)
else()
    add_custom_command(OUTPUT "${_TYLOINFER_METAL_RUNTIME_BUNDLE_STAMP}" APPEND
        COMMAND ${CMAKE_COMMAND} -E rm -f "${_TYLOINFER_METAL_RUNTIME_BUNDLE_DIR}/libjaccl.dylib")
endif()

add_custom_command(
    OUTPUT "${_TYLOINFER_METAL_RUNTIME_BUNDLE_STAMP}"
    APPEND
    COMMAND ${CMAKE_COMMAND} -E touch
        "${_TYLOINFER_METAL_RUNTIME_BUNDLE_STAMP}"
)
add_custom_target(mfq-metal-runtime-bundle
    DEPENDS "${_TYLOINFER_METAL_RUNTIME_BUNDLE_STAMP}")
if(TARGET tyloi-engine)
    add_dependencies(tyloi-engine mfq-metal-runtime-bundle)
    add_dependencies(tyloi-engine mfq-avfoundation-video)
endif()

