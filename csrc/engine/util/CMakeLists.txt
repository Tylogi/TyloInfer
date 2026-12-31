add_library(mfq-util STATIC
    log.cpp
    strings.cpp
)
add_library(mfq::util ALIAS mfq-util)
target_include_directories(mfq-util PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-util PUBLIC cxx_std_20)
set_target_properties(mfq-util PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-util PRIVATE /utf-8 /EHsc)
endif()
