# Keep MLX's shared-library settings local to its build.
include(FetchContent)
set(TYLOINFER_MLX_ROOT "${CMAKE_CURRENT_BINARY_DIR}/mlx")
block(PROPAGATE TYLOINFER_MLX_INCLUDE)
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
        URL_HASH SHA256=4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4)
    FetchContent_Declare(json
        URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
        URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
    FetchContent_Declare(fmt
        URL https://codeload.github.com/fmtlib/fmt/tar.gz/refs/tags/12.1.0
        URL_HASH SHA256=ea7de4299689e12b6dddd392f9896f08fb0777ac7168897a244a6d6085043fea)
    FetchContent_Declare(mlx
        URL https://codeload.github.com/ml-explore/mlx/tar.gz/refs/tags/v0.32.4
        URL_HASH SHA256=0276db8d7bf1af8db6d4ae25c7c550abea4d5b3b6a16207610a5d4a0c19fe1a0)
    FetchContent_MakeAvailable(mlx)
    set(TYLOINFER_MLX_INCLUDE "${mlx_SOURCE_DIR}")
endblock()
add_library(mfq-mlx INTERFACE)
target_link_libraries(mfq-mlx INTERFACE mlx)
target_compile_definitions(mfq-mlx INTERFACE _METAL_ ACCELERATE_NEW_LAPACK)
if(TARGET jaccl)
    add_library(mfq-jaccl ALIAS jaccl)
endif()
