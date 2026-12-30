add_library(mfq-media STATIC
    prepare.cpp
    grid.cpp
    images.cpp
    minicpm.cpp
    mel.cpp
)
add_library(mfq::media ALIAS mfq-media)
target_include_directories(mfq-media PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(mfq-media PRIVATE mfq-io)
target_compile_features(mfq-media PUBLIC cxx_std_20)
set_target_properties(mfq-media PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-media PRIVATE /utf-8 /EHsc)
endif()
