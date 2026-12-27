add_library(tyloinfer-d1-kernels STATIC config.cpp input.cpp vision.cpp engine.cu)
target_include_directories(tyloinfer-d1-kernels PRIVATE ${PROJECT_SOURCE_DIR})
target_include_directories(tyloinfer-d1-kernels PUBLIC
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/kernels)
target_link_libraries(tyloinfer-d1-kernels PUBLIC mfq-cuda-core mfq-model-source mfq-ggml CUDA::cudart CUDA::cublas
    PRIVATE mfq::json)
set_target_properties(tyloinfer-d1-kernels PROPERTIES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}")
add_library(tyloinfer-d1-serving STATIC serving.cpp)
target_link_libraries(tyloinfer-d1-serving PUBLIC tyloinfer-d1-kernels mfq-engine mfq-cuda-core PRIVATE mfq::json)
add_executable(tyloinfer-d1-native main.cpp)
target_link_libraries(tyloinfer-d1-native PRIVATE tyloinfer-d1-kernels mfq-cuda-engine mfq-cuda-core mfq-engine mfq::json)
if(CMAKE_LINK_GROUP_USING_RESCAN_SUPPORTED)
    target_link_libraries(tyloinfer-d1-native PRIVATE
        "$<LINK_GROUP:RESCAN,mfq-cuda-engine,mfq-engine,mfq-cuda-core,mfq-tensor>")
endif()
set_target_properties(tyloinfer-d1-native PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(MSVC)
    foreach(_d1_target IN ITEMS tyloinfer-d1-kernels tyloinfer-d1-serving tyloinfer-d1-native)
        target_compile_options(${_d1_target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>" "$<$<COMPILE_LANGUAGE:CXX>:/EHsc>")
    endforeach()
endif()
