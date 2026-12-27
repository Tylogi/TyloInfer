# Minimal GGML/GGUF support retained by MFQ.
# SPDX-License-Identifier: MIT

enable_language(C)
find_package(Threads REQUIRED)

add_library(mfq-ggml STATIC
    include/ggml.h
    src/ggml-backend.h
    include/gguf.h
    src/ggml.c
    src/ggml-backend.cpp
    src/ggml-threading.cpp
    src/ggml-quants.c
    src/gguf.cpp
)
add_library(mfq::ggml ALIAS mfq-ggml)
# Preserve the pre-reorganization target name for downstream CMake users.
add_library(mfq-gguf ALIAS mfq-ggml)
target_include_directories(mfq-ggml
    PUBLIC include
    PRIVATE src
)
target_compile_features(mfq-ggml PUBLIC cxx_std_17)
target_compile_definitions(mfq-ggml PRIVATE
    GGML_VERSION="mfq-integrated"
    GGML_COMMIT="mfq-integrated"
)
target_link_libraries(mfq-ggml PRIVATE Threads::Threads)
set_target_properties(mfq-ggml PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)
# The adapted GGML source files keep upstream compiler conventions.
if(MSVC)
    target_compile_options(mfq-ggml PRIVATE /w /utf-8)
else()
    target_compile_options(mfq-ggml PRIVATE -w)
endif()

add_library(mfq-ggml-internal-headers INTERFACE)
target_include_directories(mfq-ggml-internal-headers INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(CMAKE_SYSTEM_NAME MATCHES "Linux")
    target_compile_definitions(mfq-ggml PRIVATE _GNU_SOURCE _XOPEN_SOURCE=600)
    target_link_libraries(mfq-ggml PRIVATE dl)
elseif(APPLE)
    target_compile_definitions(mfq-ggml PRIVATE _DARWIN_C_SOURCE _XOPEN_SOURCE=600)
elseif(WIN32)
    target_compile_definitions(mfq-ggml PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
