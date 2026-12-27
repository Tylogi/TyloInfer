add_library(mfq-weight-source STATIC
    source.h
    checkpoint_identity.cpp
    ../moe/profile.cpp
    ../moe/residency/startup_profile.cpp
    ../moe/residency/flash_next_expert_profile.cpp
    read.cpp
    read.h
    owned.cpp
    owned.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/mfq.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/mapped.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/buffered.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/files.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/json.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/safetensors.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/prepare/hf.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/prepare/hf.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/tensor.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/assets.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/prepare/mlx.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/gguf.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/prepare/gguf.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/prepare/gguf.h
    ${PROJECT_SOURCE_DIR}/engine/weights/prepare/mlx.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/gguf.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/mfq.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/json.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/safetensors.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/hf.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/hf.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/row_residual.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/row_residual.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/transform.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/transform.h
    ${PROJECT_SOURCE_DIR}/engine/weights/tq/source.cpp
    ${PROJECT_SOURCE_DIR}/engine/weights/source/assets.h
    ${PROJECT_SOURCE_DIR}/engine/weights/tq/source.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/mapped.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/buffered.h
    ${PROJECT_SOURCE_DIR}/engine/weights/source/files.h
)
add_library(mfq::weight-source ALIAS mfq-weight-source)
target_include_directories(mfq-weight-source PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(mfq-weight-source PUBLIC mfq-formats mfq-io mfq-quant-readers
    PRIVATE mfq-ggml mfq-host-memory)
target_compile_features(mfq-weight-source PUBLIC cxx_std_17 PRIVATE cxx_std_20)
set_target_properties(mfq-weight-source PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-weight-source PRIVATE /EHsc)
endif()
