# Engine assembly uses model and weight dependencies. Kernel/quant
# ops have no Engine, model-family, scheduler or transport link.
function(mfq_configure_cuda_engine_target target)
    mfq_configure_cuda_backend_target(${target})
    target_link_libraries(${target} PRIVATE
        mfq-model-source
        mfq-quant-readers
        mfq-engine
        mfq-host-memory
        mfq-prefix-blocks
        mfq-qsa-kv-store
        mfq-cpu-execution
    )
endfunction()

set(TYLOINFER_CUDA_LOADING_SOURCES
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/tq/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/tq/device.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/tq/cache.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/tq/routed.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/rows/tq.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/rows/gguf_read.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/rows/packet.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/rows/stage.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/loader.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/routed.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/cache.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/images.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/workspace.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/storage.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/admission.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/kv_expert_loan.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/group.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/format.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/prepare/quant.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/prepare/channel_fp8.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/prepare/gguf_weight.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/experts.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/batch.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/residency/matrix_bank.cpp
)
add_library(mfq-cuda-loading OBJECT ${TYLOINFER_CUDA_LOADING_SOURCES})
mfq_configure_cuda_engine_target(mfq-cuda-loading)
target_compile_definitions(mfq-cuda-loading PRIVATE NOMINMAX TYLOINFER_HAS_CUDA=1 TYLOINFER_HAS_METAL=0)
set_target_properties(mfq-cuda-loading PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-cuda-models OBJECT ${TYLOINFER_MODELS_CUDA_SOURCES})
mfq_configure_cuda_backend_target(mfq-cuda-models)
target_link_libraries(mfq-cuda-models PRIVATE mfq-engine)
target_compile_definitions(mfq-cuda-models PRIVATE NOMINMAX)
set_target_properties(mfq-cuda-models PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Library loading calls the model factory and prepares execution resources.
# The unified model factory names concrete families, so it belongs to the CUDA
# composition target rather than the generic Engine.
set(TYLOINFER_CUDA_ENGINE_SOURCES
    ${TYLOINFER_MODEL_ASSEMBLY_SOURCES}
    ${PROJECT_SOURCE_DIR}/engine/models/minicpmo45/duplex.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/minicpmo45/engine.cpp
    ${PROJECT_SOURCE_DIR}/engine/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/layer_stream.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/graph/qwen4/support.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/graph/qwen4/batch.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/graph/qwen4/prefill.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/graph/qwen4/decode.cpp
    ${PROJECT_SOURCE_DIR}/engine/backends/cuda/executor/graph/qwen4/predictor.cpp
    ${TYLOINFER_CUDA_MODEL_SOURCES}
)
add_library(mfq-cuda-engine STATIC
    $<TARGET_OBJECTS:mfq-cuda-ops>
    $<TARGET_OBJECTS:mfq-cuda-execution>
    $<TARGET_OBJECTS:mfq-cuda-loading>
    $<TARGET_OBJECTS:mfq-cuda-models>
    ${TYLOINFER_CUDA_ENGINE_SOURCES}
)
add_library(mfq::cuda-engine ALIAS mfq-cuda-engine)
mfq_configure_cuda_engine_target(mfq-cuda-engine)
target_link_libraries(mfq-cuda-engine PRIVATE
    CUDA::cuda_driver
    CUDA::cudart
    CUDA::cublas
    mfq-cuda-core
    mfq-cuda-native-kernels
    mfq-gguf-cpu
    tyloinfer-d1-serving
)
target_compile_definitions(mfq-cuda-engine PRIVATE NOMINMAX TYLOINFER_HAS_CUDA=1 TYLOINFER_HAS_METAL=0)
target_sources(mfq-cuda-engine PRIVATE
    ${PROJECT_SOURCE_DIR}/engine/plugins/qwen4/model.cpp
    ${PROJECT_SOURCE_DIR}/engine/plugins/qwen4/prefill_adapter.cpp
    ${PROJECT_SOURCE_DIR}/engine/plugins/qwen4/bridge.cpp
    ${PROJECT_SOURCE_DIR}/engine/plugins/dflash2/bridge.cpp)
set_property(SOURCE "${PROJECT_SOURCE_DIR}/engine/models/qwen4/factory.cpp"
    TARGET_DIRECTORY mfq-cuda-engine APPEND PROPERTY COMPILE_DEFINITIONS
    TYLOINFER_DYNAMIC_OPTIMIZATIONS=1)
if(TYLOINFER_MODEL_OPTIMIZATIONS)
    include("${PROJECT_SOURCE_DIR}/optimizations/cuda_plugin.cmake")
    foreach(package IN LISTS TYLOINFER_MODEL_OPTIMIZATIONS)
        add_subdirectory("${PROJECT_SOURCE_DIR}/optimizations/${package}" optimizations/${package})
    endforeach()
endif()

if(MSVC)
    foreach(target mfq-cuda-ops mfq-cuda-execution mfq-cuda-loading mfq-cuda-models mfq-cuda-engine)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
            "$<$<COMPILE_LANGUAGE:CXX>:/EHsc>"
            "$<$<COMPILE_LANGUAGE:CXX>:/bigobj>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
        )
    endforeach()
endif()
set_target_properties(mfq-cuda-engine PROPERTIES
    CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Shared
    POSITION_INDEPENDENT_CODE ON
)

# Wire the CUDA engine into the production worker target.
if(TARGET tyloi-engine)
    if(WIN32)
        set(worker tyloi-runtime)
    else()
        set(worker tyloi-engine)
        set(TYLOINFER_SYSTEM_RUNTIME_DIR "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}" CACHE PATH
            "directory containing the host libstdc++ runtime")
        set_property(TARGET tyloi-engine PROPERTY BUILD_RPATH "${TYLOINFER_SYSTEM_RUNTIME_DIR}")
    endif()
    mfq_configure_cuda_engine_target(${worker})
    target_link_libraries(${worker} PRIVATE mfq-cuda-engine CUDA::cuda_driver ${CMAKE_DL_LIBS})
    tyloinfer_rescan_cuda_engine(${worker})
endif()
