add_library(mfq-formats STATIC meta.cpp meta.h)
target_include_directories(mfq-formats PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(mfq-formats PRIVATE mfq::json mfq-quant-readers mfq-io)
target_compile_features(mfq-formats PUBLIC cxx_std_17 PRIVATE cxx_std_20)
set_target_properties(mfq-formats PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-formats PRIVATE /EHsc)
endif()

add_library(mfq-weight-source STATIC
    source.cpp source.h
    formats.h mfq.cpp gguf.cpp safetensors.cpp hf.cpp
    ../memory.cpp
    ../moe/profile.cpp ../moe/spec.cpp ../moe/cost.cpp ../moe/policy.cpp
    ../tables/rows.cpp ../tables/tq.cpp
)
add_library(mfq::weight-source ALIAS mfq-weight-source)
target_include_directories(mfq-weight-source PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(mfq-weight-source PUBLIC mfq-formats mfq-io mfq-quant-readers
    PRIVATE mfq-ggml mfq-host-memory mfq-tensor mfq-host-parallel)
target_compile_features(mfq-weight-source PUBLIC cxx_std_17 PRIVATE cxx_std_20)
set_target_properties(mfq-weight-source PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-weight-source PRIVATE /EHsc)
endif()
