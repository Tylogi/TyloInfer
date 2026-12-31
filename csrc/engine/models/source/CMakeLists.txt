add_library(mfq-model-graph STATIC
    model_graph.cpp
    model_graph.h
    model_config.cpp
    model_config.h
    gguf.cpp
    gguf.h
    hf.cpp
    hf.h
    legacy_names.cpp
    legacy_names.h
    mlx_names.h)
add_library(mfq::model-graph ALIAS mfq-model-graph)
target_include_directories(mfq-model-graph PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(mfq-model-graph PRIVATE mfq-json mfq-formats)
target_compile_features(mfq-model-graph PUBLIC cxx_std_17)
set_target_properties(mfq-model-graph PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_program(TYLOINFER_NODE_EXECUTABLE node REQUIRED)
set(_engram_normalizer "${TYLOINFER_REPOSITORY_ROOT}/scripts/engram_normalization.mjs")
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/engram_normalization.inc"
    COMMAND "${TYLOINFER_NODE_EXECUTABLE}" "${_engram_normalizer}" "${CMAKE_CURRENT_BINARY_DIR}/engram_normalization.inc"
    DEPENDS "${_engram_normalizer}" VERBATIM)

add_library(mfq-model-source STATIC
    "${CMAKE_CURRENT_BINARY_DIR}/engram_normalization.inc"
    engram.cpp
    engram.h
    tokenizer_inspect.cpp
    ../lfm3/assets.cpp
    model.cpp
    model.h
    decision.cpp
    decision.h
    tq_fixture_source.cpp
    tq_fixture_source.h
    mfq_source.cpp
    mfq.cpp
    hf_source.cpp
    gguf_source.cpp
    generated_assets.cpp
    generated_assets.h
    residual.cpp
    residual.h
    gguf_source.h
    mfq_source.h
    mfq.h
    hf_source.h
)
add_library(mfq::model-source ALIAS mfq-model-source)
target_include_directories(mfq-model-source
    PUBLIC ${PROJECT_SOURCE_DIR}
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(mfq-model-source PUBLIC mfq-model-graph mfq-weight-source
    PRIVATE mfq-json mfq-tokenizer)
target_compile_features(mfq-model-source PUBLIC cxx_std_20)
set_target_properties(mfq-model-source PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-model-source PRIVATE /EHsc)
endif()
