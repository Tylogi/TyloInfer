find_package(Threads REQUIRED)

set(TYLOINFER_METAL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(TYLOINFER_METAL_INCLUDE_DIRS
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/backends/metal/storage
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/gguf
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/mlx
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/compat
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime
    ${TYLOINFER_METAL_ROOT}/ops/common
    ${TYLOINFER_METAL_ROOT}/ops/tq
    ${TYLOINFER_METAL_ROOT}/ops/gguf
    ${TYLOINFER_METAL_ROOT}/ops/mlx
    ${TYLOINFER_METAL_ROOT}/ops/mfq
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v4
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v41
    ${PROJECT_SOURCE_DIR}/backends/metal/models/flash_next
    ${PROJECT_SOURCE_DIR}/backends/metal/models/qwen35
    ${PROJECT_SOURCE_DIR}/backends/metal/models/inkling2
    ${PROJECT_SOURCE_DIR}/backends/metal/models/hy4
    ${PROJECT_SOURCE_DIR}/backends/metal/models/minicpmo45
    ${PROJECT_SOURCE_DIR}/backends/metal/models/nemotron_h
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
set(TYLOINFER_MLX_METALLIB_DEFAULT "AUTO" CACHE STRING
    "Default mlx.metallib path embedded in the native Metal runtime; leave empty for relocatable packages")

if(TYLOINFER_MLX_METALLIB_DEFAULT STREQUAL "AUTO")
    set(TYLOINFER_MLX_METALLIB_DEFAULT "${TYLOINFER_MLX_ROOT}/lib/mlx.metallib")
endif()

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
target_compile_definitions(mfq-metal-engine PRIVATE
    TYLOINFER_MLX_METALLIB_DEFAULT="${TYLOINFER_MLX_METALLIB_DEFAULT}")
target_link_libraries(mfq-metal-engine PUBLIC mfq-engine mfq-metal-ops
    PRIVATE $<TARGET_NAME_IF_EXISTS:mfq-jaccl> mfq-host-memory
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
add_test(NAME tyloinfer-metal-kv-ring-test COMMAND tyloinfer-metal-kv-ring-test)
add_executable(tyloinfer-metal-loop-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/loop_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-loop-bridge-test PRIVATE mfq-metal-engine mfq-mlx)
target_compile_features(tyloinfer-metal-loop-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-loop-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-loop-bridge-test COMMAND tyloinfer-metal-loop-bridge-test)
add_executable(tyloinfer-metal-latent-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/latent_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-latent-bridge-test PRIVATE mfq-metal-engine mfq-mlx)
target_compile_features(tyloinfer-metal-latent-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-latent-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-latent-bridge-test COMMAND tyloinfer-metal-latent-bridge-test)
add_executable(tyloinfer-metal-qwen35-native-batch-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/qwen35_native_batch_test.cpp)
target_link_libraries(tyloinfer-metal-qwen35-native-batch-test PRIVATE mfq-metal-engine mfq-mlx mfq::json)
target_compile_features(tyloinfer-metal-qwen35-native-batch-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-qwen35-native-batch-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-qwen35-native-batch-test COMMAND tyloinfer-metal-qwen35-native-batch-test)
add_executable(tyloinfer-metal-weight-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/weight_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-weight-bridge-test PRIVATE mfq-metal-engine mfq-mlx mfq-ggml mfq::json)
target_include_directories(tyloinfer-metal-weight-bridge-test PRIVATE
    "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src" ${TYLOINFER_METAL_INCLUDE_DIRS})
target_compile_features(tyloinfer-metal-weight-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-weight-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-weight-bridge-test COMMAND tyloinfer-metal-weight-bridge-test)
add_executable(tyloinfer-metal-gdn-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/gdn_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-gdn-bridge-test PRIVATE mfq-metal-engine mfq-mlx mfq-ggml)
target_compile_features(tyloinfer-metal-gdn-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-gdn-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-gdn-bridge-test COMMAND tyloinfer-metal-gdn-bridge-test)
add_executable(tyloinfer-metal-dflash2-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/dflash2_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-dflash2-bridge-test PRIVATE mfq-metal-engine mfq-mlx mfq::json)
target_compile_features(tyloinfer-metal-dflash2-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-dflash2-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-dflash2-bridge-test COMMAND tyloinfer-metal-dflash2-bridge-test)
add_executable(tyloinfer-metal-qsa-bridge-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/qsa_bridge_test.cpp)
target_link_libraries(tyloinfer-metal-qsa-bridge-test PRIVATE mfq-metal-engine mfq-mlx)
target_compile_features(tyloinfer-metal-qsa-bridge-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-qsa-bridge-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-qsa-bridge-test COMMAND tyloinfer-metal-qsa-bridge-test)
endif()

option(TYLOINFER_BUILD_LEGACY_METAL_TOOLS "Build frozen pre-convergence Metal diagnostic tools" OFF)
if(TYLOINFER_BUILD_LEGACY_METAL_TOOLS)
add_library(mfq-metal-runtime STATIC
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/hf_safetensors_store.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/mfq_container.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/mfe_expert_store.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/mlx_quantized_row_store.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/compat/mlx_legacy_tensor_compat.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_axial_patch_vision.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_grid_vision.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_mtp.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_mtp_lora.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_ane_matmul.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mtp_lora_sessions.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_multimodal.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_pre_ln_vision.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_inference_warmup.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_tensor_load.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_qsa_kv_offload.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/dflash2/mlx_dflash2_generation.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v4/deepseek_v4_model.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v4/mlx_deepseek_v4_attention.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v4/mlx_deepseek_v4_causal_lm.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v4/mlx_deepseek_v4_dspark.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v4/mlx_deepseek_v4_hc.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v4/mlx_deepseek_v4_moe.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v4/mlx_deepseek_v4_vision.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v41/mlx_deepseek_v41_attention.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v41/mlx_deepseek_v41_causal_lm.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v41/mlx_deepseek_v41_dspark.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v41/mlx_deepseek_v41_engram.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v41/mlx_deepseek_v41_mhc.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v41/mlx_deepseek_v41_moe.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/deepseek_v41/mlx_deepseek_v41_vision.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/flash_next/mlx_qwen4_causal_lm.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/minicpmo45/mlx_minicpmo45.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/qwen35/mlx_qwen35_causal_lm.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/qwen35/mlx_qwen35_full_attention.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/qwen35/mlx_qwen35_linear_attention.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/qwen35/qwen35_model.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/nemotron_h/mlx_nemotron_h_attention.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/nemotron_h/mlx_nemotron_h_causal_lm.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/nemotron_h/mlx_nemotron_h_linear_attention.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/nemotron_h/mlx_nemotron_h_moe.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/nemotron_h/mlx_nemotron_h_ops.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/nemotron_h/mlx_nemotron_h_vision.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/nemotron_h/nemotron_h_model.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_projection_batch_norm.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_tq_expert_cache_load.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_expert_segment_cache_load.cpp
    ${TYLOINFER_METAL_ROOT}/ops/tq/mlx_tq_load.cpp
    ${TYLOINFER_METAL_ROOT}/ops/mlx/mlx_affine_load.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf_load.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/mlx_gguf_rotation_load.cpp
    ${TYLOINFER_METAL_ROOT}/ops/gguf/native/mlx_native_gguf_load.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/gguf/mlx_gguf_rows.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/gguf/mlx_gguf_expert_cache_load.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/mlx/mlx_affine_rows.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/mlx/mlx_affine_expert_cache_load.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/inkling2/mlx_inkling2.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/models/hy4/mlx_hy4.cpp
)
if(BUILD_TESTING)
add_executable(tyloinfer-metal-affine-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_affine_test.cpp)
add_executable(tyloinfer-metal-dflash2-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_dflash2_test.cpp)
target_link_libraries(tyloinfer-metal-dflash2-test PRIVATE mfq-metal-engine mfq::json)
target_compile_features(tyloinfer-metal-dflash2-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-dflash2-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-dflash2-test COMMAND tyloinfer-metal-dflash2-test)

target_link_libraries(tyloinfer-metal-affine-test PRIVATE mfq-metal-runtime)
target_compile_features(tyloinfer-metal-affine-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-affine-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-affine-test COMMAND tyloinfer-metal-affine-test)
add_executable(tyloinfer-metal-channel-fp8-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_channel_fp8_test.cpp)
target_link_libraries(tyloinfer-metal-channel-fp8-test PRIVATE mfq-metal-runtime)
target_compile_features(tyloinfer-metal-channel-fp8-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-channel-fp8-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-channel-fp8-test COMMAND tyloinfer-metal-channel-fp8-test)

add_executable(tyloinfer-metal-gguf-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_gguf_test.cpp)
target_include_directories(tyloinfer-metal-gguf-test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/ops/gguf/native")
target_link_libraries(tyloinfer-metal-gguf-test PRIVATE mfq-metal-runtime mfq-ggml)
target_include_directories(tyloinfer-metal-gguf-test PRIVATE "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src")
target_compile_features(tyloinfer-metal-gguf-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-gguf-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-gguf-test COMMAND tyloinfer-metal-gguf-test)
add_test(NAME tyloinfer-metal-gguf-iq1-s-test COMMAND tyloinfer-metal-gguf-test iq1_s)
add_test(NAME tyloinfer-metal-gguf-iq1-m-test COMMAND tyloinfer-metal-gguf-test iq1_m)
add_test(NAME tyloinfer-metal-gguf-native-iq1-test COMMAND tyloinfer-metal-gguf-test native-iq1)
add_test(NAME tyloinfer-metal-gguf-native-iq4-vector-test COMMAND tyloinfer-metal-gguf-test native-iq4-vector)
add_test(NAME tyloinfer-metal-gguf-native-grid-vector-test COMMAND tyloinfer-metal-gguf-test native-grid-vector)
add_test(NAME tyloinfer-metal-gguf-native-long-expansion-test COMMAND tyloinfer-metal-gguf-test native-long-expansion)
add_test(NAME tyloinfer-metal-gguf-native-grid-decoder-exact-test COMMAND tyloinfer-metal-gguf-test native-grid-decoder-exact)
add_test(NAME tyloinfer-metal-gguf-native-grouped-occupancy-test COMMAND tyloinfer-metal-gguf-test native-grouped-occupancy)
add_test(NAME tyloinfer-metal-gguf-native-grouped-occupancy-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-test> native-grouped-occupancy)
add_test(NAME tyloinfer-metal-gguf-native-dense-test COMMAND tyloinfer-metal-gguf-test native-dense)
add_test(NAME tyloinfer-metal-gguf-normalized-projections-test COMMAND tyloinfer-metal-gguf-test normalized-projections)
add_test(NAME tyloinfer-metal-gguf-native-dense-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-test> native-dense)
add_test(NAME tyloinfer-metal-gguf-native-iq1-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-test> native-iq1)
add_test(NAME tyloinfer-metal-gguf-split-test COMMAND tyloinfer-metal-gguf-test splits)
add_test(NAME tyloinfer-metal-gguf-heterogeneous-test COMMAND tyloinfer-metal-gguf-test heterogeneous)
add_test(NAME tyloinfer-metal-gguf-gyro-test COMMAND tyloinfer-metal-gguf-test gyro)
add_test(NAME tyloinfer-metal-gguf-gyro-dense-test COMMAND tyloinfer-metal-gguf-test gyro-dense)
add_test(NAME tyloinfer-metal-gguf-gyro-dense-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-test> gyro-dense)
add_test(NAME tyloinfer-metal-gguf-gyro-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-test> gyro)
add_test(NAME tyloinfer-metal-gguf-heterogeneous-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-test> heterogeneous)
add_test(NAME tyloinfer-metal-gguf-native-stack-test COMMAND tyloinfer-metal-gguf-test native-stack)
add_test(NAME tyloinfer-metal-gguf-native-hyper-test COMMAND tyloinfer-metal-gguf-test native-hyper)
add_test(NAME tyloinfer-metal-gguf-native-stack-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-test> native-stack)
add_test(NAME tyloinfer-metal-gguf-native-hyper-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-test> native-hyper)
add_test(NAME tyloinfer-metal-gguf-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-test>)
set_tests_properties(
    tyloinfer-metal-gguf-test
    tyloinfer-metal-gguf-iq1-s-test
    tyloinfer-metal-gguf-iq1-m-test
    tyloinfer-metal-gguf-native-iq1-test
    tyloinfer-metal-gguf-native-iq4-vector-test
    tyloinfer-metal-gguf-native-grid-vector-test
    tyloinfer-metal-gguf-native-long-expansion-test
    tyloinfer-metal-gguf-native-grid-decoder-exact-test
    tyloinfer-metal-gguf-native-grouped-occupancy-test
    tyloinfer-metal-gguf-native-grouped-occupancy-no-nax-test
    tyloinfer-metal-gguf-native-dense-test
    tyloinfer-metal-gguf-normalized-projections-test
    tyloinfer-metal-gguf-native-dense-no-nax-test
    tyloinfer-metal-gguf-native-iq1-no-nax-test
    tyloinfer-metal-gguf-split-test
    tyloinfer-metal-gguf-heterogeneous-test
    tyloinfer-metal-gguf-gyro-test
    tyloinfer-metal-gguf-gyro-dense-test
    tyloinfer-metal-gguf-gyro-dense-no-nax-test
    tyloinfer-metal-gguf-gyro-no-nax-test
    tyloinfer-metal-gguf-heterogeneous-no-nax-test
    tyloinfer-metal-gguf-native-stack-test
    tyloinfer-metal-gguf-native-hyper-test
    tyloinfer-metal-gguf-native-stack-no-nax-test
    tyloinfer-metal-gguf-native-hyper-no-nax-test
    tyloinfer-metal-gguf-no-nax-test
    PROPERTIES SKIP_RETURN_CODE 77)
add_executable(tyloinfer-metal-gguf-cache-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_gguf_expert_cache_test.cpp)
add_executable(tyloinfer-metal-gguf-deepseek41-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_gguf_deepseek41_test.cpp)
target_link_libraries(tyloinfer-metal-gguf-deepseek41-test PRIVATE mfq-metal-runtime mfq-ggml mfq::json)
target_include_directories(tyloinfer-metal-gguf-deepseek41-test PRIVATE "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src")
target_compile_features(tyloinfer-metal-gguf-deepseek41-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-gguf-deepseek41-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-gguf-deepseek41-test COMMAND tyloinfer-metal-gguf-deepseek41-test)
add_test(NAME tyloinfer-metal-gguf-deepseek41-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-deepseek41-test>)
add_executable(tyloinfer-metal-gguf-gyro-rotation-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_gguf_gyro_test.cpp)
target_link_libraries(tyloinfer-metal-gguf-gyro-rotation-test PRIVATE mfq-metal-runtime mfq-ggml)
target_compile_features(tyloinfer-metal-gguf-gyro-rotation-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-gguf-gyro-rotation-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-gguf-gyro-rotation-test COMMAND tyloinfer-metal-gguf-gyro-rotation-test)
add_executable(tyloinfer-metal-gguf-projection-moe-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_gguf_projection_moe_test.cpp)
target_link_libraries(tyloinfer-metal-gguf-projection-moe-test PRIVATE mfq-metal-runtime mfq-ggml)
target_include_directories(tyloinfer-metal-gguf-projection-moe-test PRIVATE "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src")
target_compile_features(tyloinfer-metal-gguf-projection-moe-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-gguf-projection-moe-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-gguf-projection-moe-test COMMAND tyloinfer-metal-gguf-projection-moe-test)
add_test(NAME tyloinfer-metal-gguf-projection-alignment-test COMMAND tyloinfer-metal-gguf-projection-moe-test check-alignment)
add_test(NAME tyloinfer-metal-gguf-projection-shared-test COMMAND tyloinfer-metal-gguf-projection-moe-test check-shared)
add_test(NAME tyloinfer-metal-gguf-projection-cache-test COMMAND tyloinfer-metal-gguf-projection-moe-test check-cache)
add_executable(tyloinfer-metal-gguf-staged-pair-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_gguf_staged_pair_test.cpp)
target_link_libraries(tyloinfer-metal-gguf-staged-pair-test PRIVATE mfq-metal-runtime mfq-ggml)
mfq_configure_metal(tyloinfer-metal-gguf-staged-pair-test)
set_target_properties(tyloinfer-metal-gguf-staged-pair-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-gguf-staged-pair-test COMMAND tyloinfer-metal-gguf-staged-pair-test)
add_test(NAME tyloinfer-metal-gguf-projection-alignment-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-projection-moe-test> check-alignment)
add_test(NAME tyloinfer-metal-gguf-projection-moe-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-projection-moe-test>)
set_tests_properties(tyloinfer-metal-gguf-projection-shared-test tyloinfer-metal-gguf-projection-moe-test
    tyloinfer-metal-gguf-projection-alignment-test tyloinfer-metal-gguf-projection-cache-test
    tyloinfer-metal-gguf-projection-alignment-no-nax-test tyloinfer-metal-gguf-projection-moe-no-nax-test
    PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME tyloinfer-metal-gguf-gyro-rotation-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-gyro-rotation-test>)
target_link_libraries(tyloinfer-metal-gguf-cache-test PRIVATE mfq-metal-runtime mfq-ggml mfq::json)
target_include_directories(tyloinfer-metal-gguf-cache-test PRIVATE "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src")
target_compile_features(tyloinfer-metal-gguf-cache-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-gguf-cache-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-gguf-cache-test COMMAND tyloinfer-metal-gguf-cache-test)
add_test(NAME tyloinfer-metal-gguf-cache-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-gguf-cache-test>)
add_executable(tyloinfer-metal-affine-cache-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_affine_expert_cache_test.cpp)
target_link_libraries(tyloinfer-metal-affine-cache-test PRIVATE mfq-metal-runtime mfq::json)
target_compile_features(tyloinfer-metal-affine-cache-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-affine-cache-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-affine-cache-test COMMAND tyloinfer-metal-affine-cache-test)
add_test(NAME tyloinfer-metal-affine-cache-no-nax-test
    COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:tyloinfer-metal-affine-cache-test>)
add_executable(tyloinfer-metal-compiled-prepare-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_compiled_prepare_test.cpp)
target_link_libraries(tyloinfer-metal-compiled-prepare-test PRIVATE mfq-metal-runtime)
target_compile_features(tyloinfer-metal-compiled-prepare-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-compiled-prepare-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-compiled-prepare-test COMMAND tyloinfer-metal-compiled-prepare-test)
add_executable(tyloinfer-metal-cached-kernel-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_cached_kernel_test.cpp)
target_link_libraries(tyloinfer-metal-cached-kernel-test PRIVATE mfq-metal-runtime)
target_compile_features(tyloinfer-metal-cached-kernel-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-cached-kernel-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-cached-kernel-test COMMAND tyloinfer-metal-cached-kernel-test)
endif()
target_include_directories(mfq-metal-runtime PRIVATE
    ${TYLOINFER_METAL_INCLUDE_DIRS}
)
target_include_directories(mfq-metal-runtime PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(mfq-metal-runtime PRIVATE
    mfq-metal-engine
    mfq-ggml
    mfq-core
    mfq-engine
    mfq-mlx
    $<TARGET_NAME_IF_EXISTS:mfq-jaccl>
    mfq-ane
    Threads::Threads
    ${TYLOINFER_METAL_FRAMEWORK}
    ${TYLOINFER_FOUNDATION_FRAMEWORK}
    ${TYLOINFER_QUARTZCORE_FRAMEWORK}
    ${TYLOINFER_ACCELERATE_FRAMEWORK}
    ${TYLOINFER_IOKIT_FRAMEWORK}
)
target_link_libraries(mfq-metal-runtime PRIVATE mfq-json mfq-formats)
if(TARGET mfq-paged-prefix-cache)
    target_link_libraries(mfq-metal-runtime PRIVATE mfq-paged-prefix-cache)
    set_property(SOURCE ${PROJECT_SOURCE_DIR}/backends/metal/models/dflash2/mlx_dflash2.cpp APPEND PROPERTY
        COMPILE_DEFINITIONS TYLOINFER_METAL_PAGED_PREFIX_CACHE=1)
endif()
target_compile_features(mfq-metal-runtime PUBLIC cxx_std_20)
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

if(TYLOINFER_BUILD_LEGACY_METAL_TOOLS)
add_executable(mfq-metal-tq-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_tq_test.cpp)
target_link_libraries(mfq-metal-tq-test PRIVATE mfq-metal-runtime mfq::json)
target_include_directories(mfq-metal-tq-test PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_features(mfq-metal-tq-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-tq-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
if(BUILD_TESTING)
    add_test(NAME tyloinfer-metal-tq-nemotron-test COMMAND mfq-metal-tq-test --nemotron)
    add_test(NAME tyloinfer-metal-tq-container-test COMMAND mfq-metal-tq-test unused --expert-containers)
    add_test(NAME tyloinfer-metal-tq-streamed-expert-test COMMAND mfq-metal-tq-test --streamed-experts)
    add_test(NAME tyloinfer-metal-tq-streamed-expert-no-nax-test
        COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:mfq-metal-tq-test> --streamed-experts)
    add_test(NAME tyloinfer-metal-tq-indirect-residency-test COMMAND mfq-metal-tq-test --indirect-residency)
    add_test(NAME tyloinfer-metal-tq-prefill-reduction-test COMMAND mfq-metal-tq-test --prefill-reduction)
    add_test(NAME tyloinfer-metal-tq-projection-cache-test COMMAND mfq-metal-tq-test --projection-cache)
    add_test(NAME tyloinfer-metal-tq-projection-cache-no-nax-test
        COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:mfq-metal-tq-test> --projection-cache)
    add_test(NAME tyloinfer-metal-tq-expansion-vector-test COMMAND mfq-metal-tq-test --expansion-vectors)
    add_test(NAME tyloinfer-metal-tq-column-input-test COMMAND mfq-metal-tq-test --column-inputs)
    add_test(NAME tyloinfer-metal-tq-gated-residual-test COMMAND mfq-metal-tq-test --gated-residual)
    add_test(NAME tyloinfer-metal-tq-gated-residual-no-nax-test
        COMMAND ${CMAKE_COMMAND} -E env TYLOINFER_METAL_DISABLE_NAX=1 $<TARGET_FILE:mfq-metal-tq-test> --gated-residual)
    add_test(NAME tyloinfer-metal-tq-compact-reuse-test COMMAND mfq-metal-tq-test --compact-reuse)
endif()
add_executable(mfq-qsa-kv-offload-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/qsa_kv_offload_test.cpp ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_paged_session_codec.cpp)
target_link_libraries(mfq-qsa-kv-offload-test PRIVATE mfq-metal-runtime mfq::json)
target_compile_features(mfq-qsa-kv-offload-test PRIVATE cxx_std_20)
add_test(NAME mfq-qsa-kv-offload-test COMMAND mfq-qsa-kv-offload-test)

endif()

if(TARGET mfq-transport)
    include(${PROJECT_SOURCE_DIR}/host/targets.cmake)
    foreach(target IN LISTS TYLOI_CLI_COMPILE_TARGETS)
        target_link_libraries(${target} PRIVATE mfq-metal-engine mfq-transport mfq::json)
        target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR})
        target_compile_definitions(${target} PRIVATE
            TYLOINFER_CLI_CUDA=0 TYLOINFER_CLI_METAL=1)
        target_compile_features(${target} PRIVATE cxx_std_20)
    endforeach()
    foreach(runtime IN LISTS TYLOI_RUNTIME_TARGETS)
        target_link_options(${runtime} PRIVATE -Wl,-dead_strip)
        set_target_properties(${runtime} PROPERTIES
            BUILD_RPATH "@executable_path/lib"
            BUILD_WITH_INSTALL_RPATH ON
            INSTALL_RPATH "@executable_path/lib")
        # Keep the executables beside their Metal libraries and expose the common build paths.
        add_custom_command(TARGET ${runtime} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E create_symlink "$<TARGET_FILE:${runtime}>" "${PROJECT_BINARY_DIR}/${runtime}"
            BYPRODUCTS "${PROJECT_BINARY_DIR}/${runtime}"
            VERBATIM)
    endforeach()
    if(BUILD_TESTING)
        add_test(NAME tyloi-host-metal-self-test COMMAND tyloi-host --self-test-metal)
        set_tests_properties(tyloi-host-metal-self-test PROPERTIES LABELS tyloi-host)
    endif()
endif()
if(TYLOINFER_BUILD_LEGACY_METAL_TOOLS)

if(TARGET mfq-paged-prefix-cache)

    add_executable(mfq-metal-paged-session-codec-test
        ${PROJECT_SOURCE_DIR}/backends/metal/runtime/mlx_paged_session_codec.cpp
        ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_paged_session_codec_test.cpp
    )
    target_link_libraries(mfq-metal-paged-session-codec-test PRIVATE
        mfq-metal-runtime
        mfq-paged-prefix-cache
        mfq::json
    )
    target_compile_features(
        mfq-metal-paged-session-codec-test PRIVATE cxx_std_20)
    add_test(
        NAME mfq-metal-paged-session-codec-test
        COMMAND mfq-metal-paged-session-codec-test
    )
endif()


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

add_executable(tyloinfer-d1-native
    "${PROJECT_SOURCE_DIR}/models/lfm3/main.cpp"
    "${PROJECT_SOURCE_DIR}/models/lfm3/input.cpp"
    "${PROJECT_SOURCE_DIR}/models/lfm3/config.cpp"
    ${PROJECT_SOURCE_DIR}/backends/metal/models/lfm3/engine.cpp
)
target_include_directories(tyloinfer-d1-native PRIVATE
    ${TYLOINFER_METAL_INCLUDE_DIRS}
    "${TYLOINFER_REPOSITORY_ROOT}/csrc"
    "${PROJECT_SOURCE_DIR}/engine/tensor/encoding/ggml/src"
    "${TYLOINFER_METAL_ROOT}/ops/gguf"
)
target_link_libraries(tyloinfer-d1-native PRIVATE mfq-metal-engine mfq-mlx mfq-formats mfq-ggml)
target_compile_features(tyloinfer-d1-native PRIVATE cxx_std_20)
set_target_properties(tyloinfer-d1-native PROPERTIES
    BUILD_RPATH "@executable_path/lib"
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "@executable_path/lib"
)
add_dependencies(tyloinfer-d1-native mfq-metal-runtime-bundle)
if(TARGET tyloi-engine)
    add_dependencies(tyloi-engine tyloinfer-d1-native)
endif()

if(TYLOINFER_BUILD_LEGACY_METAL_TOOLS)
add_executable(tyloinfer-metal-native-projection-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_mx_test.cpp)
target_link_libraries(tyloinfer-metal-native-projection-test PRIVATE mfq-metal-runtime)
target_compile_features(tyloinfer-metal-native-projection-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-native-projection-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-native-projection-test COMMAND tyloinfer-metal-native-projection-test)




add_executable(mfq-metal-inference-warmup-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_inference_warmup_test.cpp)
target_link_libraries(mfq-metal-inference-warmup-test PRIVATE mfq-metal-runtime)
target_compile_features(mfq-metal-inference-warmup-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-inference-warmup-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME mfq-metal-inference-warmup-test COMMAND mfq-metal-inference-warmup-test)


add_executable(mfq-metal-memory-residency-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_memory_residency_test.cpp)
target_link_libraries(mfq-metal-memory-residency-test PRIVATE mfq-metal-runtime)
target_compile_features(mfq-metal-memory-residency-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-memory-residency-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME mfq-metal-memory-residency-test COMMAND mfq-metal-memory-residency-test)







add_executable(mfq-metal-mx-benchmark
    ${PROJECT_SOURCE_DIR}/backends/metal/benchmarks/mlx_mx_benchmark.cpp
)
target_link_libraries(mfq-metal-mx-benchmark PRIVATE
    mfq-metal-runtime
)
target_compile_features(mfq-metal-mx-benchmark PRIVATE cxx_std_20)
set_target_properties(mfq-metal-mx-benchmark PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)


add_executable(mfq-metal-dense-smallm-benchmark
    ${PROJECT_SOURCE_DIR}/backends/metal/benchmarks/mlx_dense_smallm_benchmark.cpp
)
mfq_configure_metal(mfq-metal-dense-smallm-benchmark)
target_link_libraries(mfq-metal-dense-smallm-benchmark PRIVATE
    mfq-metal-runtime
)
target_include_directories(mfq-metal-dense-smallm-benchmark PRIVATE
    ${PROJECT_SOURCE_DIR}/backends/bench
)
set_target_properties(mfq-metal-dense-smallm-benchmark PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)







add_executable(mfq-metal-qwen35-decode-overhead-profile
    ${PROJECT_SOURCE_DIR}/backends/metal/tools/qwen35_decode_overhead_profile.cpp
)
target_link_libraries(
    mfq-metal-qwen35-decode-overhead-profile PRIVATE
    mfq-metal-runtime mfq-mlx mfq::json
)
target_include_directories(mfq-metal-qwen35-decode-overhead-profile PRIVATE ${TYLOINFER_METAL_INCLUDE_DIRS})
target_compile_definitions(mfq-metal-qwen35-decode-overhead-profile PRIVATE

    TYLOINFER_MLX_METALLIB_DEFAULT="${TYLOINFER_MLX_METALLIB_DEFAULT}")
target_compile_features(
    mfq-metal-qwen35-decode-overhead-profile PRIVATE cxx_std_20
)
set_target_properties(
    mfq-metal-qwen35-decode-overhead-profile PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)



add_executable(mfq-metal-deepseek-v4-hc-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_deepseek_v4_hc_test.cpp
)
target_link_libraries(
    mfq-metal-deepseek-v4-hc-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-deepseek-v4-hc-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-deepseek-v4-hc-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-deepseek-v4-hc-test
    COMMAND mfq-metal-deepseek-v4-hc-test
)

add_executable(mfq-metal-deepseek-v41-fusions-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_deepseek_v41_fusions_test.cpp
)
target_link_libraries(mfq-metal-deepseek-v41-fusions-test PRIVATE mfq-metal-runtime)
target_compile_features(mfq-metal-deepseek-v41-fusions-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-deepseek-v41-fusions-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(NAME mfq-metal-deepseek-v41-fusions-test COMMAND mfq-metal-deepseek-v41-fusions-test)


add_executable(mfq-metal-hf-safetensors-store-test
    ${PROJECT_SOURCE_DIR}/backends/metal/storage/hf_safetensors_store.cpp
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/hf_safetensors_store_test.cpp
)

target_include_directories(mfq-metal-hf-safetensors-store-test PRIVATE
    ${PROJECT_SOURCE_DIR}/backends/metal/storage
)
target_link_libraries(mfq-metal-hf-safetensors-store-test PRIVATE mfq-model-source mfq::json)
target_compile_features(
    mfq-metal-hf-safetensors-store-test PRIVATE cxx_std_20)
add_test(
    NAME mfq-metal-hf-safetensors-store-test
    COMMAND mfq-metal-hf-safetensors-store-test
)

add_executable(mfq-metal-quantized-row-store-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_quantized_row_store_test.cpp
)
target_link_libraries(mfq-metal-quantized-row-store-test PRIVATE
    mfq-metal-runtime mfq::json
)
target_compile_features(
    mfq-metal-quantized-row-store-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-quantized-row-store-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-quantized-row-store-test
    COMMAND mfq-metal-quantized-row-store-test
)





add_executable(mfq-metal-ssd-hf-model-smoke
    ${PROJECT_SOURCE_DIR}/backends/metal/tools/ssd_hf_model_smoke.cpp
)
target_link_libraries(
    mfq-metal-ssd-hf-model-smoke PRIVATE
    mfq-metal-runtime mfq-mlx
)
target_include_directories(mfq-metal-ssd-hf-model-smoke PRIVATE ${TYLOINFER_METAL_INCLUDE_DIRS})
target_compile_features(
    mfq-metal-ssd-hf-model-smoke PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-ssd-hf-model-smoke PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)

add_executable(mfq-metal-ssd-hf-prefill-smoke
    ${PROJECT_SOURCE_DIR}/backends/metal/tools/ssd_hf_prefill_smoke.cpp
)
target_link_libraries(
    mfq-metal-ssd-hf-prefill-smoke PRIVATE
    mfq-metal-runtime mfq-mlx
)
target_include_directories(mfq-metal-ssd-hf-prefill-smoke PRIVATE ${TYLOINFER_METAL_INCLUDE_DIRS})
target_compile_features(
    mfq-metal-ssd-hf-prefill-smoke PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-ssd-hf-prefill-smoke PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)

add_executable(mfq-metal-deepseek-v4-attention-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_deepseek_v4_attention_test.cpp
)
target_link_libraries(
    mfq-metal-deepseek-v4-attention-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-deepseek-v4-attention-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-deepseek-v4-attention-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-deepseek-v4-attention-test
    COMMAND mfq-metal-deepseek-v4-attention-test
)


add_executable(mfq-metal-deepseek-v4-sparse-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_deepseek_v4_sparse_test.cpp
)
target_link_libraries(
    mfq-metal-deepseek-v4-sparse-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-deepseek-v4-sparse-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-deepseek-v4-sparse-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-deepseek-v4-sparse-test
    COMMAND mfq-metal-deepseek-v4-sparse-test
)


add_executable(mfq-metal-mtp-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_mtp_test.cpp)
target_link_libraries(mfq-metal-mtp-test PRIVATE mfq-metal-runtime mfq::json)
target_compile_features(mfq-metal-mtp-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-mtp-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(NAME mfq-metal-mtp-test COMMAND mfq-metal-mtp-test)

add_executable(mfq-mtp-lora-sessions-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mtp_lora_sessions_test.cpp)
target_link_libraries(mfq-mtp-lora-sessions-test PRIVATE mfq-metal-runtime)
target_compile_features(mfq-mtp-lora-sessions-test PRIVATE cxx_std_20)
add_test(NAME mfq-mtp-lora-sessions-test COMMAND mfq-mtp-lora-sessions-test)


add_executable(mfq-metal-deepseek-v4-vision-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_deepseek_v4_vision_test.cpp
)
target_link_libraries(
    mfq-metal-deepseek-v4-vision-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-deepseek-v4-vision-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-deepseek-v4-vision-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-deepseek-v4-vision-test
    COMMAND mfq-metal-deepseek-v4-vision-test
)

add_executable(mfq-metal-deepseek-v41-vision-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_deepseek_v41_vision_test.cpp
)
target_link_libraries(mfq-metal-deepseek-v41-vision-test PRIVATE mfq-metal-runtime)
target_compile_features(mfq-metal-deepseek-v41-vision-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-deepseek-v41-vision-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(NAME mfq-metal-deepseek-v41-vision-test COMMAND mfq-metal-deepseek-v41-vision-test)

add_executable(mfq-metal-moe-ops-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_moe_ops_test.cpp
)
target_link_libraries(mfq-metal-moe-ops-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-moe-ops-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-moe-ops-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-moe-ops-test
    COMMAND mfq-metal-moe-ops-test
)





add_executable(mfq-metal-transformer-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_transformer_test.cpp
)
target_link_libraries(mfq-metal-transformer-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(mfq-metal-transformer-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-transformer-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-transformer-test
    COMMAND mfq-metal-transformer-test
)

add_executable(mfq-metal-multimodal-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_multimodal_test.cpp
)
target_link_libraries(mfq-metal-multimodal-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(mfq-metal-multimodal-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-multimodal-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-multimodal-test
    COMMAND mfq-metal-multimodal-test
)

add_executable(mfq-metal-linear-attention-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_linear_attention_test.cpp
)
target_link_libraries(mfq-metal-linear-attention-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-linear-attention-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-linear-attention-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-linear-attention-test
    COMMAND mfq-metal-linear-attention-test
)


add_executable(mfq-metal-qwen4-config-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/qwen4_config_test.cpp
)

target_link_libraries(mfq-metal-qwen4-config-test PRIVATE
    mfq-metal-runtime mfq::json
)
target_compile_features(
    mfq-metal-qwen4-config-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-qwen4-config-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-qwen4-config-test
    COMMAND mfq-metal-qwen4-config-test
)


add_executable(mfq-metal-sparse-attention-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_sparse_attention_test.cpp
)
target_link_libraries(mfq-metal-sparse-attention-test PRIVATE
    mfq-metal-runtime
)
mfq_configure_metal(mfq-metal-sparse-attention-test)
target_compile_features(
    mfq-metal-sparse-attention-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-sparse-attention-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-sparse-attention-test
    COMMAND mfq-metal-sparse-attention-test
)

add_executable(tyloinfer-metal-dense-hc-test ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_dense_hc_test.cpp)
target_link_libraries(tyloinfer-metal-dense-hc-test PRIVATE mfq-metal-runtime)
target_compile_features(tyloinfer-metal-dense-hc-test PRIVATE cxx_std_20)
set_target_properties(tyloinfer-metal-dense-hc-test PROPERTIES BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib")
add_test(NAME tyloinfer-metal-dense-hc-test COMMAND tyloinfer-metal-dense-hc-test)

add_executable(mfq-metal-qwen-gated-hc-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/qwen_gated_hc_test.cpp
)
target_link_libraries(mfq-metal-qwen-gated-hc-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-qwen-gated-hc-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-qwen-gated-hc-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-qwen-gated-hc-test
    COMMAND mfq-metal-qwen-gated-hc-test
)
add_test(NAME mfq-metal-qwen-gated-hc-no-nax-test COMMAND mfq-metal-qwen-gated-hc-test)
set_tests_properties(mfq-metal-qwen-gated-hc-no-nax-test PROPERTIES
    ENVIRONMENT "TYLOINFER_METAL_DISABLE_NAX=1;MFQ_METAL_DISABLE_NAX=1")

add_executable(mfq-metal-grid-vision-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_grid_vision_test.cpp
)
target_link_libraries(
    mfq-metal-grid-vision-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-grid-vision-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-grid-vision-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-grid-vision-test
    COMMAND mfq-metal-grid-vision-test
)

add_executable(mfq-metal-qwen35-full-attention-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_qwen35_full_attention_test.cpp
)
target_link_libraries(
    mfq-metal-qwen35-full-attention-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-qwen35-full-attention-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-qwen35-full-attention-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-qwen35-full-attention-test
    COMMAND mfq-metal-qwen35-full-attention-test
)

add_executable(mfq-metal-qwen35-linear-attention-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_qwen35_linear_attention_test.cpp
)
target_link_libraries(
    mfq-metal-qwen35-linear-attention-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-qwen35-linear-attention-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-qwen35-linear-attention-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-qwen35-linear-attention-test
    COMMAND mfq-metal-qwen35-linear-attention-test
)

add_executable(mfq-metal-sampling-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_sampling_test.cpp
)
target_link_libraries(mfq-metal-sampling-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(mfq-metal-sampling-test PRIVATE cxx_std_20)
set_target_properties(mfq-metal-sampling-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-sampling-test
    COMMAND mfq-metal-sampling-test
)

add_executable(mfq-metal-qwen35-causal-lm-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_qwen35_causal_lm_test.cpp
)
target_link_libraries(
    mfq-metal-qwen35-causal-lm-test PRIVATE
    mfq-metal-runtime mfq::json
)
target_compile_features(
    mfq-metal-qwen35-causal-lm-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-qwen35-causal-lm-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-qwen35-causal-lm-test
    COMMAND mfq-metal-qwen35-causal-lm-test
)

add_executable(mfq-metal-nemotron-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_nemotron_h_test.cpp
)
target_link_libraries(
    mfq-metal-nemotron-test PRIVATE
    mfq-metal-runtime mfq::json
)
target_compile_features(
    mfq-metal-nemotron-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-nemotron-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(NAME mfq-metal-nemotron-conv-test
    COMMAND mfq-metal-nemotron-test --check-cached-conv)
add_executable(mfq-metal-minicpmo45-test
    ${PROJECT_SOURCE_DIR}/backends/metal/tests/mlx_minicpmo45_test.cpp
)
target_link_libraries(
    mfq-metal-minicpmo45-test PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-minicpmo45-test PRIVATE cxx_std_20)
set_target_properties(
    mfq-metal-minicpmo45-test PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)
add_test(
    NAME mfq-metal-minicpmo45-test
    COMMAND mfq-metal-minicpmo45-test
)

add_executable(mfq-metal-qwen35-grouped-parity
    ${PROJECT_SOURCE_DIR}/backends/metal/tools/qwen35_grouped_parity.cpp
)
target_link_libraries(
    mfq-metal-qwen35-grouped-parity PRIVATE
    mfq-metal-runtime
)
target_compile_features(
    mfq-metal-qwen35-grouped-parity PRIVATE cxx_std_20
)
set_target_properties(
    mfq-metal-qwen35-grouped-parity PROPERTIES
    BUILD_RPATH "${TYLOINFER_MLX_ROOT}/lib"
)

endif()
