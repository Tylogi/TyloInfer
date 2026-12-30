add_library(mfq-io STATIC
    reader.cpp
    reader.h
    sha256.cpp
    sha256.h
    temporary_file.cpp
    temporary_file.h
    mirrored.cpp
    mirrored.h
    path.cpp
    path.h
    read_window.h
)
target_include_directories(mfq-io PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
)
target_link_libraries(mfq-io PRIVATE mfq-host-parallel)
if(WIN32)
    target_link_libraries(mfq-io PRIVATE bcrypt)
endif()
target_compile_features(mfq-io PUBLIC cxx_std_17)
set_target_properties(mfq-io PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-io PRIVATE /EHsc)
endif()
