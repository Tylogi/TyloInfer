cmake_minimum_required(VERSION 3.26)

option(TYLOINFER_BUILD_TRANSPORT "Build private transport for Engine applications" ON)
option(TYLOINFER_BUILD_RPC "Build the gRPC transport and protocol tests" OFF)
set(TYLOINFER_DEPS_CACHE_DIR "$ENV{TYLOINFER_DEPS_CACHE_DIR}" CACHE PATH
    "Shared cache for native dependencies")

# Keep direct Ninja/Makefile builds consistent with make, respecting toolchains and CC/CXX.
if(NOT CMAKE_TOOLCHAIN_FILE AND NOT DEFINED ENV{CMAKE_TOOLCHAIN_FILE}
   AND CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
    if(CMAKE_HOST_WIN32)
        set(_cc clang-cl)
        set(_cxx clang-cl)
    else()
        set(_cc clang)
        set(_cxx clang++)
    endif()
    if(NOT DEFINED ENV{CC})
        set(CMAKE_C_COMPILER "${_cc}" CACHE STRING "C compiler")
    endif()
    if(NOT DEFINED ENV{CXX})
        set(CMAKE_CXX_COMPILER "${_cxx}" CACHE STRING "C++ compiler")
    endif()
endif()
if(TYLOINFER_BUILD_TRANSPORT AND TYLOINFER_BUILD_RPC)
    include(cmake/rpc.cmake)
endif()
project(mfq_cpp_runtime LANGUAGES CXX)

include(CTest)

function(tyloinfer_test label name)
    if(NOT BUILD_TESTING)
        return()
    endif()
    if(NOT label MATCHES "^(cpu|gpu-fast|gpu-heavy|real-weights)$")
        message(FATAL_ERROR "Invalid CTest label for ${name}: ${label}")
    endif()
    if(ARGC EQUAL 2)
        set(ARGN "${name}")
    endif()
    add_test(NAME "${name}" COMMAND ${ARGN})
    set_tests_properties("${name}" PROPERTIES LABELS "${label}")
    if(NOT label STREQUAL "cpu")
        set_tests_properties("${name}" PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    if(label STREQUAL "gpu-heavy" OR label STREQUAL "real-weights")
        set_tests_properties("${name}" PROPERTIES RESOURCE_LOCK gpu_heavy)
    endif()
endfunction()

option(TYLOINFER_ENABLE_REAL_WEIGHT_TESTS "Build integration tests requiring external model weights" OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(TYLOINFER_REPOSITORY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")

set(TYLOINFER_MODEL_OPTIMIZATIONS "" CACHE STRING
    "Standalone runtime plugins to build (semicolon-separated)")
list(REMOVE_DUPLICATES TYLOINFER_MODEL_OPTIMIZATIONS)
foreach(package IN LISTS TYLOINFER_MODEL_OPTIMIZATIONS)
    string(LENGTH "${package}" package_length)
    if(package_length GREATER 64 OR NOT package MATCHES "^[a-z0-9][a-z0-9-]*$" OR
       NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/optimizations/${package}/CMakeLists.txt")
        message(FATAL_ERROR "Unknown model optimization package: ${package}")
    endif()
endforeach()

option(
    TYLOINFER_BUILD_METAL_RUNTIME
    "Build the native MLX/Metal runtime on Apple Silicon"
    ${APPLE}
)

include(CheckLanguage)
# The CUDA probe runs in a separate CMake process and caches its host compiler.
if(NOT APPLE AND NOT WIN32)
    if(CMAKE_CUDA_HOST_COMPILER)
        set(ENV{CUDAHOSTCXX} "${CMAKE_CUDA_HOST_COMPILER}")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND NOT DEFINED ENV{CUDAHOSTCXX})
        set(ENV{CUDAHOSTCXX} "${CMAKE_CXX_COMPILER}")
    endif()
endif()
check_language(CUDA)
if(NOT APPLE AND CMAKE_CUDA_COMPILER AND NOT TYLOINFER_BUILD_HIP_RUNTIME)
    set(_TYLOINFER_BUILD_CUDA_ENGINE_DEFAULT ON)
else()
    set(_TYLOINFER_BUILD_CUDA_ENGINE_DEFAULT OFF)
endif()
option(
    TYLOINFER_BUILD_CUDA_ENGINE
    "Build the native CUDA Engine (requires the CUDA toolkit)"
    ${_TYLOINFER_BUILD_CUDA_ENGINE_DEFAULT}
)
unset(_TYLOINFER_BUILD_CUDA_ENGINE_DEFAULT)

check_language(HIP)
if(NOT APPLE AND CMAKE_HIP_COMPILER AND NOT TYLOINFER_BUILD_CUDA_ENGINE)
    set(_TYLOINFER_BUILD_HIP_RUNTIME_DEFAULT ON)
else()
    set(_TYLOINFER_BUILD_HIP_RUNTIME_DEFAULT OFF)
endif()
option(
    TYLOINFER_BUILD_HIP_RUNTIME
    "Build the native HIP runtime on AMD ROCm hosts"
    ${_TYLOINFER_BUILD_HIP_RUNTIME_DEFAULT}
)
unset(_TYLOINFER_BUILD_HIP_RUNTIME_DEFAULT)

if(TYLOINFER_BUILD_CUDA_ENGINE AND TYLOINFER_BUILD_HIP_RUNTIME)
    message(FATAL_ERROR
        "Select either TYLOINFER_BUILD_CUDA_ENGINE or TYLOINFER_BUILD_HIP_RUNTIME; use separate build directories for both backends")
endif()

if(TYLOINFER_MODEL_OPTIMIZATIONS AND NOT TYLOINFER_BUILD_CUDA_ENGINE)
    message(FATAL_ERROR "Building optimization packages currently requires the CUDA backend")
endif()

if(TYLOINFER_BUILD_CUDA_ENGINE AND TYLOINFER_BUILD_METAL_RUNTIME)
    message(FATAL_ERROR
        "Select either TYLOINFER_BUILD_CUDA_ENGINE or TYLOINFER_BUILD_METAL_RUNTIME; use separate build directories for both backends")
endif()

if(TYLOINFER_BUILD_METAL_RUNTIME AND NOT APPLE)
    message(FATAL_ERROR "TYLOINFER_BUILD_METAL_RUNTIME requires macOS")
endif()

# engine/ links CUDA::cudart and CUDA::cublas, so the toolkit targets must exist
# before the shared Engine directory is processed.
if(TYLOINFER_BUILD_CUDA_ENGINE)
    find_package(CUDAToolkit REQUIRED)
endif()

# On Linux, host tests use only part of the engine. Discard unused functions that call GPU backends.
if(BUILD_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT TYLOINFER_BUILD_CUDA_ENGINE)
    add_compile_options(-ffunction-sections -fdata-sections)
    add_link_options(-Wl,--gc-sections)
endif()

find_package(Threads REQUIRED)
include(cmake/deps.cmake)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")
endif()

add_subdirectory(engine/tensor/encoding/ggml)
if(TYLOINFER_BUILD_CUDA_ENGINE OR TYLOINFER_BUILD_HIP_RUNTIME)
    # Both GPU backends use the same adapted MMQ and FlashAttention headers.
    add_library(mfq-ggml-device-headers INTERFACE)
    target_link_libraries(mfq-ggml-device-headers INTERFACE mfq-ggml-internal-headers)
    target_include_directories(mfq-ggml-device-headers INTERFACE
        ${PROJECT_SOURCE_DIR}/engine/backends/cuda/kernels/ggml)
endif()

add_library(mfq-host-memory STATIC engine/memory/host.cpp engine/memory/pool.cpp)
target_link_libraries(mfq-host-memory PRIVATE Threads::Threads)
target_include_directories(mfq-host-memory PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-host-memory PUBLIC cxx_std_20)
set_target_properties(mfq-host-memory PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(WIN32)
    target_link_libraries(mfq-host-memory PRIVATE psapi)
endif()
if(MSVC)
    target_compile_options(mfq-host-memory PRIVATE /EHsc)
endif()
add_subdirectory(engine/memory)
add_subdirectory(engine/tensor/encoding)
add_subdirectory(engine/models/source)
add_subdirectory(engine/backends/cpu)
add_subdirectory(engine/state)
add_subdirectory(engine/io)
add_subdirectory(engine/weights/source)
# Engine request/text headers include the tokenizer chat API even for
# communication-free CUDA/CPU consumers. Keep that real dependency available
# independently of the transport modules.
add_subdirectory(engine/requests/text)

add_subdirectory(engine)
add_subdirectory(engine/models)

if(TYLOINFER_BUILD_TRANSPORT)
    add_subdirectory(transport)
    add_subdirectory(host)
endif()

if(TYLOINFER_BUILD_METAL_RUNTIME)
    # MLX defaults to the host version. Use it for every Metal consumer, including tests.
    if(NOT CMAKE_OSX_DEPLOYMENT_TARGET AND NOT TYLOINFER_MLX_ROOT AND NOT DEFINED ENV{TYLOINFER_MLX_ROOT})
        execute_process(COMMAND sw_vers -productVersion OUTPUT_VARIABLE CMAKE_OSX_DEPLOYMENT_TARGET
            OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    endif()
    enable_language(OBJCXX)
    # Keep the established build output path and executable locations.
    add_subdirectory(engine/backends/metal metal)
endif()

if(TYLOINFER_BUILD_CUDA_ENGINE)
    add_subdirectory(engine/backends/cuda cuda)
endif()

if(TYLOINFER_BUILD_HIP_RUNTIME)
    add_subdirectory(backends/hip hip)
endif()

# Umbrella for the backend-independent core modules that test targets link.
add_library(mfq-core INTERFACE)
add_library(mfq::core ALIAS mfq-core)
target_include_directories(mfq-core INTERFACE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/engine
)
target_link_libraries(mfq-core INTERFACE
    mfq-host-memory
    mfq-host-parallel
    mfq-model-graph
    mfq-model-source
    mfq-qsa-kv-store
)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

add_executable(tyloi-fit-residual tools/fit_residual.cpp engine/tensor/encoding/gyro/fit.cpp)
target_link_libraries(tyloi-fit-residual PRIVATE mfq-weight-source)
target_compile_features(tyloi-fit-residual PRIVATE cxx_std_20)
if(BUILD_TESTING)
    tyloinfer_test(cpu tyloi-fit-residual tyloi-fit-residual --self-test)
endif()
