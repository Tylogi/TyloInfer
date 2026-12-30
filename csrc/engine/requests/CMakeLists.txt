add_library(mfq-requests STATIC
    capabilities.cpp
    emitter.cpp
    policy.cpp
    progress.cpp
    result.cpp
)
add_library(mfq::requests ALIAS mfq-requests)
target_include_directories(mfq-requests PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-requests PUBLIC cxx_std_20)
set_target_properties(mfq-requests PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-requests PRIVATE /utf-8 /EHsc)
endif()

add_subdirectory(text)
add_subdirectory(media)
