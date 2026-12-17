set(TYLOINFER_PLUGIN_CUDA_ARCHITECTURES "" CACHE STRING
    "CUDA architectures for standalone plugins; empty inherits the Core build")

function(tyloinfer_add_cuda_optimization id version)
    add_library(tyloinfer-opt-${id} MODULE ${ARGN})
    set(plugin_architectures "${TYLOINFER_PLUGIN_CUDA_ARCHITECTURES}")
    if(NOT plugin_architectures)
        set(plugin_architectures "${TYLOINFER_CUDA_ARCHITECTURES}")
    endif()
    target_include_directories(tyloinfer-opt-${id} PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native
        ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor
        ${TYLOINFER_CUDA_KERNEL_ROOT})
    target_link_libraries(tyloinfer-opt-${id} PRIVATE CUDA::cudart)
    target_compile_features(tyloinfer-opt-${id} PRIVATE cxx_std_20)
    target_compile_definitions(tyloinfer-opt-${id} PRIVATE NOMINMAX)
    if(MSVC)
        target_compile_options(tyloinfer-opt-${id} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>" "$<$<COMPILE_LANGUAGE:CXX>:/EHsc>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
    endif()
    set_target_properties(tyloinfer-opt-${id} PROPERTIES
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
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins/cuda/${id}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins/cuda/${id}")
    install(TARGETS tyloinfer-opt-${id}
        LIBRARY DESTINATION plugins/cuda/${id} COMPONENT ${id}-plugin
        RUNTIME DESTINATION plugins/cuda/${id}
        COMPONENT ${id}-plugin)
    set(manifest_architectures "${plugin_architectures}")
    if(manifest_architectures STREQUAL "native")
        set(manifest_architectures "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    endif()
    string(REPLACE ";" "\",\"" manifest_architectures "${manifest_architectures}")
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plugin.json" CONTENT
"{
  \"schema\": 1,
  \"id\": \"${id}\",
  \"version\": \"${version}\",
  \"abi\": 1,
  \"interface\": \"${id}.cuda/1\",
  \"backend\": \"cuda\",
  \"platform\": \"${CMAKE_SYSTEM_NAME}\",
  \"architecture\": \"${CMAKE_SYSTEM_PROCESSOR}\",
  \"cuda_runtime_major\": ${CUDAToolkit_VERSION_MAJOR},
  \"cuda_architectures\": [\"${manifest_architectures}\"],
  \"library\": \"$<TARGET_FILE_NAME:tyloinfer-opt-${id}>\"
}
")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/plugin.json"
        DESTINATION plugins/cuda/${id} COMPONENT ${id}-plugin)
endfunction()
