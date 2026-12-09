add_library(tyloinfer-opt-qwen4 MODULE plugin.cpp mmq_prepare.cu repeat.cu router.cu residual.cu native_residual.cu prefill.cu indexed.cu indexed_short.cu decode.cu fixed.cu topk.cu tail.cu gdn.cu gate_up.cu down.cu)
set(TYLOINFER_PLUGIN_CUDA_ARCHITECTURES "" CACHE STRING
    "CUDA architectures for standalone plugins; empty inherits the Core build")
set(plugin_architectures "${TYLOINFER_PLUGIN_CUDA_ARCHITECTURES}")
if(NOT plugin_architectures)
    set(plugin_architectures "${TYLOINFER_CUDA_ARCHITECTURES}")
endif()
target_include_directories(tyloinfer-opt-qwen4 PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor
    ${TYLOINFER_CUDA_KERNEL_ROOT})
target_link_libraries(tyloinfer-opt-qwen4 PRIVATE CUDA::cudart mfq-ggml-internal-headers)
target_compile_features(tyloinfer-opt-qwen4 PRIVATE cxx_std_20)
target_compile_definitions(tyloinfer-opt-qwen4 PRIVATE NOMINMAX)
if(MSVC)
    target_compile_options(tyloinfer-opt-qwen4 PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>" "$<$<COMPILE_LANGUAGE:CXX>:/EHsc>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
endif()
set_target_properties(tyloinfer-opt-qwen4 PROPERTIES
    PREFIX ""
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    CUDA_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN"
    CUDA_ARCHITECTURES "${plugin_architectures}"
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins/cuda/qwen4"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins/cuda/qwen4")
install(TARGETS tyloinfer-opt-qwen4
    LIBRARY DESTINATION plugins/cuda/qwen4 COMPONENT qwen4-plugin
    RUNTIME DESTINATION plugins/cuda/qwen4
    COMPONENT qwen4-plugin)
set(manifest_architectures "${plugin_architectures}")
if(manifest_architectures STREQUAL "native")
    set(manifest_architectures "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
endif()
string(REPLACE ";" "\",\"" manifest_architectures "${manifest_architectures}")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plugin.json" CONTENT
"{
  \"schema\": 1,
  \"id\": \"qwen4\",
  \"version\": \"1.16.0\",
  \"abi\": 1,
  \"interface\": \"qwen4.cuda/1\",
  \"backend\": \"cuda\",
  \"platform\": \"${CMAKE_SYSTEM_NAME}\",
  \"architecture\": \"${CMAKE_SYSTEM_PROCESSOR}\",
  \"cuda_runtime_major\": ${CUDAToolkit_VERSION_MAJOR},
  \"cuda_architectures\": [\"${manifest_architectures}\"],
  \"library\": \"$<TARGET_FILE_NAME:tyloinfer-opt-qwen4>\"
}
")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plugin.json"
    DESTINATION plugins/cuda/qwen4 COMPONENT qwen4-plugin)
