set(TYLOINFER_NATIVE_GGUF_ROOT "${PROJECT_SOURCE_DIR}/components/splash/runtime")
set(TYLOINFER_NATIVE_PREFILL_TOKEN_BUDGET 4096)
configure_file(native_limits.h.in native_limits.h @ONLY)

function(tyloinfer_native_gguf_expand path output visited)
    if(path IN_LIST visited)
        set(${output} "" PARENT_SCOPE)
        set(${output}_VISITED "${visited}" PARENT_SCOPE)
        return()
    endif()
    list(APPEND visited "${path}")
    file(READ "${TYLOINFER_NATIVE_GGUF_ROOT}/${path}" source)
    if(path STREQUAL "metal/abi/ExecutionGeometry.h")
        string(REGEX REPLACE "#define SPLASH_PREFILL_TOKEN_BUDGET [0-9]+u"
            "#define SPLASH_PREFILL_TOKEN_BUDGET ${TYLOINFER_NATIVE_PREFILL_TOKEN_BUDGET}u" source "${source}")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${TYLOINFER_NATIVE_GGUF_ROOT}/${path}")
    string(REGEX MATCHALL "#[ \t]*include[ \t]+\"[^\"]+\"" includes "${source}")
    foreach(include IN LISTS includes)
        string(REGEX REPLACE "^[^\"]*\"([^\"]+)\".*$" "\\1" dependency "${include}")
        tyloinfer_native_gguf_expand("${dependency}" expanded "${visited}")
        set(visited "${expanded_VISITED}")
        string(REPLACE "${include}" "${expanded}" source "${source}")
    endforeach()
    string(REPLACE "#pragma once" "" source "${source}")
    set(${output} "${source}" PARENT_SCOPE)
    set(${output}_VISITED "${visited}" PARENT_SCOPE)
endfunction()

tyloinfer_native_gguf_expand("metal/kernels/shared/gguf_linear.metal" TYLOINFER_NATIVE_GGUF_LINEAR_SOURCE "")
tyloinfer_native_gguf_expand("metal/kernels/common/paged_attention_tile.h" TYLOINFER_NATIVE_STAGED_ATTENTION_SOURCE "")
tyloinfer_native_gguf_expand("metal/kernels/decode/linear_gguf_sgmatrix.metal" TYLOINFER_NATIVE_GGUF_REGISTER_SOURCE "")
tyloinfer_native_gguf_expand("metal/kernels/shared/gguf_float.metal" TYLOINFER_NATIVE_GGUF_FLOAT_SOURCE "")
tyloinfer_native_gguf_expand("metal/kernels/shared/gguf_repack.metal" TYLOINFER_NATIVE_GGUF_REPACK_SOURCE "")
tyloinfer_native_gguf_expand("metal/kernels/shared/moe.metal" TYLOINFER_NATIVE_GGUF_MOE_SOURCE "")
tyloinfer_native_gguf_expand("metal/kernels/shared/moe_gguf.metal" TYLOINFER_NATIVE_GGUF_MOE_PROJECTION_SOURCE "")
tyloinfer_native_gguf_expand("metal/kernels/shared/hyper_connection.metal" TYLOINFER_NATIVE_GGUF_HYPER_SOURCE "")
tyloinfer_native_gguf_expand("metal/kernels/common/gguf_staged.h" TYLOINFER_NATIVE_DRAFT_QUANT "")
tyloinfer_native_gguf_expand("metal/kernels/common/gguf_tile.h" TYLOINFER_NATIVE_DRAFT_TILE "${TYLOINFER_NATIVE_DRAFT_QUANT_VISITED}")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/draft_matrix.metal" TYLOINFER_NATIVE_DRAFT_MATRIX)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/draft_matrix.metal")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/affine_vector.metal" TYLOINFER_NATIVE_AFFINE_VECTOR_SOURCE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/affine_vector.metal")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/gguf_vector.metal" TYLOINFER_NATIVE_GGUF_VECTOR_SOURCE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gguf_vector.metal")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/single_moe.metal" TYLOINFER_NATIVE_GGUF_SINGLE_MOE_SOURCE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/single_moe.metal")
tyloinfer_native_gguf_expand("metal/kernels/common/gguf_column_tile.h" TYLOINFER_NATIVE_PAIR_COLUMNS "")
set(TYLOINFER_NATIVE_GGUF_VECTOR_SOURCE "#pragma clang fp reassociate(off)\n${TYLOINFER_NATIVE_PAIR_COLUMNS}\n${TYLOINFER_NATIVE_GGUF_VECTOR_SOURCE}")
tyloinfer_native_gguf_expand("metal/kernels/common/moe_expert_slab.h" TYLOINFER_NATIVE_PAIR_EXPERTS "${TYLOINFER_NATIVE_PAIR_COLUMNS_VISITED}")
tyloinfer_native_gguf_expand("metal/kernels/common/activation.h" TYLOINFER_NATIVE_PAIR_ACTIVATION "${TYLOINFER_NATIVE_PAIR_EXPERTS_VISITED}")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/dense_gate_up.metal" TYLOINFER_NATIVE_DENSE_GATE_UP)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/dense_gate_up.metal")
set(TYLOINFER_NATIVE_GGUF_DENSE_SOURCE "#pragma clang fp reassociate(off)\n${TYLOINFER_NATIVE_PAIR_COLUMNS}\n${TYLOINFER_NATIVE_PAIR_ACTIVATION}\n${TYLOINFER_NATIVE_DENSE_GATE_UP}")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/dense_gate_up_pair.metal" TYLOINFER_NATIVE_DENSE_GATE_UP_PAIR)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/dense_gate_up_pair.metal")
set(TYLOINFER_NATIVE_GGUF_DENSE_PAIR_SOURCE "#pragma clang fp reassociate(off)\n${TYLOINFER_NATIVE_PAIR_COLUMNS}\n${TYLOINFER_NATIVE_PAIR_ACTIVATION}\n${TYLOINFER_NATIVE_DENSE_GATE_UP_PAIR}")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/pair_moe.metal" TYLOINFER_NATIVE_PAIR_KERNELS)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/pair_moe.metal")
set(TYLOINFER_NATIVE_GGUF_PAIR_SOURCE "#pragma clang fp reassociate(off)\n${TYLOINFER_NATIVE_PAIR_COLUMNS}\n${TYLOINFER_NATIVE_PAIR_EXPERTS}\n${TYLOINFER_NATIVE_PAIR_ACTIVATION}\n${TYLOINFER_NATIVE_PAIR_KERNELS}")
tyloinfer_native_gguf_expand("metal/kernels/common/gguf_staged_tile.h" TYLOINFER_NATIVE_CHAIN_TILE "${TYLOINFER_NATIVE_PAIR_ACTIVATION_VISITED}")
tyloinfer_native_gguf_expand("metal/kernels/common/split_reduce.h" TYLOINFER_NATIVE_CHAIN_SPLIT "${TYLOINFER_NATIVE_CHAIN_TILE_VISITED}")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/chain_moe.metal" TYLOINFER_NATIVE_CHAIN_KERNELS)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/chain_moe.metal")
set(TYLOINFER_NATIVE_GGUF_CHAIN_SOURCE "#pragma clang fp reassociate(off)\n${TYLOINFER_NATIVE_PAIR_COLUMNS}\n${TYLOINFER_NATIVE_PAIR_EXPERTS}\n${TYLOINFER_NATIVE_PAIR_ACTIVATION}\n${TYLOINFER_NATIVE_CHAIN_TILE}\n${TYLOINFER_NATIVE_CHAIN_SPLIT}\n${TYLOINFER_NATIVE_CHAIN_KERNELS}")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/hyper_bfloat.metal" TYLOINFER_NATIVE_HYPER_BFLOAT_SOURCE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hyper_bfloat.metal")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/hyper_q8.metal" TYLOINFER_NATIVE_HYPER_Q8_SOURCE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hyper_q8.metal")
configure_file(gguf_sources.h.in gguf_sources.h @ONLY)

add_library(tyloinfer-metal-gguf-plans OBJECT
    "${TYLOINFER_NATIVE_GGUF_ROOT}/ops/Linear.cpp"
    "${TYLOINFER_NATIVE_GGUF_ROOT}/ops/LinearGguf.cpp"
    "${TYLOINFER_NATIVE_GGUF_ROOT}/ops/MoE.cpp"
    "${TYLOINFER_NATIVE_GGUF_ROOT}/ops/HyperConnection.cpp")
target_include_directories(tyloinfer-metal-gguf-plans PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/metal"
    "${TYLOINFER_NATIVE_GGUF_ROOT}")
target_compile_features(tyloinfer-metal-gguf-plans PRIVATE cxx_std_20)
target_compile_options(tyloinfer-metal-gguf-plans PRIVATE
    -include "${CMAKE_CURRENT_BINARY_DIR}/native_limits.h")

if(BUILD_TESTING)
    add_executable(tyloinfer-native-gguf-plan-test
        "${PROJECT_SOURCE_DIR}/backends/metal/tests/native_gguf_plan_test.cpp"
        $<TARGET_OBJECTS:tyloinfer-metal-gguf-plans>)
    target_include_directories(tyloinfer-native-gguf-plan-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/metal"
        "${TYLOINFER_NATIVE_GGUF_ROOT}")
    target_compile_features(tyloinfer-native-gguf-plan-test PRIVATE cxx_std_20)
    target_compile_options(tyloinfer-native-gguf-plan-test PRIVATE
        -include "${CMAKE_CURRENT_BINARY_DIR}/native_limits.h")
    add_test(NAME tyloinfer-native-gguf-plan-test COMMAND tyloinfer-native-gguf-plan-test)
endif()
