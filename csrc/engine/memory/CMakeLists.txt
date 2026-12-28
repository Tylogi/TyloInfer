# Thread primitives do not pull in expert scheduling or model loading.
find_package(Threads REQUIRED)
add_library(mfq-host-parallel STATIC
    parallel.cpp
    parallel.h
)
target_include_directories(mfq-host-parallel PRIVATE
    ${PROJECT_SOURCE_DIR}
)
target_compile_features(mfq-host-parallel PUBLIC cxx_std_17)
target_link_libraries(mfq-host-parallel PUBLIC Threads::Threads)
set_target_properties(mfq-host-parallel PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(mfq::host-parallel ALIAS mfq-host-parallel)

if(MSVC)
    target_compile_options(mfq-host-parallel PRIVATE /EHsc)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64|i.86)$")
    target_sources(mfq-host-parallel PRIVATE parallel_avx2.cpp)
    target_compile_definitions(mfq-host-parallel PRIVATE TYLOINFER_CPU_PACKED_AVX2=1)
    if(MSVC)
        set_source_files_properties(parallel_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
    else()
        set_source_files_properties(parallel_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-ffp-contract=off")
    endif()
endif()
