add_library(tyloinfer-opt-qwen4 OBJECT model.cpp repeat.cu router.cu residual.cu gate_up.cu)
mfq_configure_cuda_engine_target(tyloinfer-opt-qwen4)
target_compile_definitions(tyloinfer-opt-qwen4 PRIVATE
    NOMINMAX TYLOINFER_HAS_CUDA=1 TYLOINFER_HAS_METAL=0)
set_target_properties(tyloinfer-opt-qwen4 PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_ARCHITECTURES "${TYLOINFER_CUDA_ARCHITECTURES}"
    CUDA_RUNTIME_LIBRARY Shared
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON)
target_sources(mfq-cuda-engine PRIVATE $<TARGET_OBJECTS:tyloinfer-opt-qwen4>)
set_property(SOURCE "${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/factory.cpp"
    TARGET_DIRECTORY mfq-cuda-engine APPEND PROPERTY COMPILE_DEFINITIONS
    TYLOINFER_QWEN4_OPTIMIZATION_PACKAGE=1)
