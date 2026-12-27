set(TYLOINFER_DEPS_CACHE_DIR "$ENV{TYLOINFER_DEPS_CACHE_DIR}" CACHE PATH
    "Shared FetchContent directory for native dependencies")
if(TYLOINFER_DEPS_CACHE_DIR AND NOT DEFINED FETCHCONTENT_BASE_DIR)
    set(FETCHCONTENT_BASE_DIR "${TYLOINFER_DEPS_CACHE_DIR}" CACHE PATH
        "Base directory for FetchContent dependencies")
endif()

include(FetchContent)

# Populate just the headers. MLX and JACCL reuse this first declaration of json.
FetchContent_Declare(json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR single_include)
FetchContent_MakeAvailable(json)
add_library(mfq-json INTERFACE)
add_library(mfq::json ALIAS mfq-json)
target_include_directories(mfq-json SYSTEM INTERFACE "${json_SOURCE_DIR}/single_include")

if(TYLOINFER_BUILD_TRANSPORT)
    FetchContent_Declare(cpp_httplib
        URL https://codeload.github.com/yhirose/cpp-httplib/tar.gz/refs/tags/v0.48.0
        URL_HASH SHA256=d9ed142d319c6e19a961f477257e67f846909ce15288502188df2281941be84e
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SOURCE_SUBDIR include)
    FetchContent_MakeAvailable(cpp_httplib)
    add_library(mfq-http INTERFACE)
    add_library(mfq::http ALIAS mfq-http)
    target_include_directories(mfq-http SYSTEM INTERFACE "${cpp_httplib_SOURCE_DIR}")
    target_compile_definitions(mfq-http INTERFACE
        CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576
        CPPHTTPLIB_LISTEN_BACKLOG=512
        CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768
        CPPHTTPLIB_TCP_NODELAY=1)
    target_link_libraries(mfq-http INTERFACE Threads::Threads)
    if(WIN32)
        target_link_libraries(mfq-http INTERFACE ws2_32)
    endif()
endif()

# Keep MLX's shared-library settings local to its source build.
function(tyloinfer_fetch_mlx)
    set(TYLOINFER_MLX_ROOT "${CMAKE_CURRENT_BINARY_DIR}/mlx")
    set(BUILD_SHARED_LIBS ON)
    set(MLX_BUILD_TESTS OFF)
    set(MLX_BUILD_EXAMPLES OFF)
    set(MLX_BUILD_PYTHON_BINDINGS OFF)
    set(MLX_BUILD_PYTHON_STUBS OFF)
    set(MLX_BUILD_GGUF OFF)
    set(MLX_METAL_PATH "${TYLOINFER_MLX_ROOT}/lib")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${MLX_METAL_PATH}")
    file(MAKE_DIRECTORY "${MLX_METAL_PATH}")
    FetchContent_Declare(metal_cpp
        URL https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip
        URL_HASH SHA256=4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_Declare(fmt
        URL https://codeload.github.com/fmtlib/fmt/tar.gz/refs/tags/12.1.0
        URL_HASH SHA256=ea7de4299689e12b6dddd392f9896f08fb0777ac7168897a244a6d6085043fea
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SYSTEM)
    FetchContent_Declare(mlx
        URL https://codeload.github.com/ml-explore/mlx/tar.gz/refs/tags/v0.32.4
        URL_HASH SHA256=0276db8d7bf1af8db6d4ae25c7c550abea4d5b3b6a16207610a5d4a0c19fe1a0
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SYSTEM)
    FetchContent_MakeAvailable(mlx)
    add_library(mfq-mlx INTERFACE)
    target_link_libraries(mfq-mlx INTERFACE mlx)
    target_compile_definitions(mfq-mlx INTERFACE _METAL_ ACCELERATE_NEW_LAPACK)
    if(TARGET jaccl)
        add_library(mfq-jaccl ALIAS jaccl)
    endif()
    set(TYLOINFER_MLX_ROOT "${TYLOINFER_MLX_ROOT}" PARENT_SCOPE)
    set(TYLOINFER_MLX_INCLUDE "${mlx_SOURCE_DIR}" PARENT_SCOPE)
endfunction()
