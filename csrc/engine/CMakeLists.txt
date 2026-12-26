# Keep storage and load accounting separate from DenseTensor numerical operations.
add_library(mfq-tensor STATIC tensor/tensor.cpp tensor/views.cpp tensor/dense.cpp weights/memory.cpp)
add_library(mfq::tensor ALIAS mfq-tensor)
target_include_directories(mfq-tensor PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-tensor PUBLIC cxx_std_20)
target_compile_definitions(mfq-tensor PRIVATE
    TYLOINFER_HAS_CUDA=$<BOOL:${TYLOINFER_BUILD_CUDA_ENGINE}>
    TYLOINFER_HAS_METAL=$<BOOL:${TYLOINFER_BUILD_METAL_RUNTIME}>)
if(TYLOINFER_BUILD_METAL_RUNTIME)
    target_link_libraries(mfq-tensor PRIVATE mfq-mlx)
endif()
set_target_properties(mfq-tensor PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-plugin-loader OBJECT plugins/loader.cpp)
target_include_directories(mfq-plugin-loader PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-plugin-loader PUBLIC cxx_std_20)
target_compile_definitions(mfq-plugin-loader PRIVATE NOMINMAX)
target_link_libraries(mfq-plugin-loader PUBLIC ${CMAKE_DL_LIBS})
set_target_properties(mfq-plugin-loader PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-engine STATIC
    config.cpp
    ops/storage.cpp
    ops/math.cpp
    ops/projection.cpp
    ops/rope.cpp
    ops/sampling.cpp
    ops/read.cpp
    weights/prefetch.cpp
    engine.cpp
    executor.cpp
    memory/budget.cpp
    memory/kv.cpp
    ops/kv.cpp
    generation/batch/driver.cpp
    generation/batch/ops.cpp
    generation/decode.cpp
    generation/generation.cpp
    generation/decision.cpp
    generation/prefill/prefill.cpp
    generation/prefill/preparation.cpp
    generation/mtp/metrics.cpp
    generation/mtp/generation.cpp
    generation/mtp/sampling.cpp
    models/prepare.cpp
    models/state.cpp
    models/session/tensors.cpp
    models/session/cache.cpp
    models/session/codec.cpp
    models/session/paged.cpp
    models/session/state.cpp
    models/qwen4_exp/session_codec.cpp
    models/qwen4/session_codec.cpp
    models/session/ram_session.cpp
    models/deepseek_v41/session_codec.cpp
    models/hy4_flash/session_codec.cpp
    models/deepseek_v4/input.cpp
    models/minicpmo45/input.cpp
    models/deepseek_v41/axial_patch_vision.cpp
    models/common/attention.cpp
    models/common/loader.cpp
    models/common/load.cpp
    models/common/ffn.cpp
    models/common/linear.cpp
    models/common/moe.cpp
    models/common/vision/prepare.cpp
    models/common/vision/grid_vision.cpp
    models/common/vision/grid_encoder.cpp
    models/deepseek_v4/config.cpp
    models/deepseek_v41/config.cpp
    models/gemma4/config.cpp
    models/glm5_next/config.cpp
    models/glm_dsa/config.cpp
    models/minicpmo45/config.cpp
    models/nemotron_h/config.cpp
    models/nemotron_h/vision_config.cpp
    models/qwen35/config.cpp
    models/qwen35/batch.cpp
    models/qwen35/model.cpp
    models/qwen35/forward.cpp
    models/qwen35/state.cpp
    models/qwen35/mtp_state.cpp
    models/qwen35/mtp.cpp
    models/qwen35/predictor.cpp
    models/qwen4_exp/config.cpp
    models/qwen4/config.cpp
    requests/constraint.cpp
    requests/emitter.cpp
    requests/output.cpp
    requests/policy.cpp
    requests/processor.cpp
    requests/tokenizer.cpp
    requests/hf_tokenizer.cpp
    scheduler/scheduler.cpp
    scheduler/request.cpp
    state/session/paged.cpp
    state/session/cache.cpp
    state/session/prefix_cache.cpp
    state/session/sessions.cpp
    state/kv/qsa_sequence.cpp
    state/recurrent/state.cpp
    state/recurrent/layout.cpp
    state/kv/view.cpp
    state/kv/layout.cpp
    state/kv/paged.cpp
    state/kv/sequence.cpp
    state/kv/offload.cpp
)
target_compile_definitions(mfq-engine PRIVATE

    TYLOINFER_HAS_CUDA=$<BOOL:${TYLOINFER_BUILD_CUDA_ENGINE}>
    TYLOINFER_HAS_METAL=$<BOOL:${TYLOINFER_BUILD_METAL_RUNTIME}>)
if(TYLOINFER_BUILD_CUDA_ENGINE)
    target_include_directories(mfq-engine PRIVATE
        ${TYLOINFER_REPOSITORY_ROOT}
        ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native
        ${PROJECT_SOURCE_DIR}/engine/backends/cuda/native/tensor
        ${PROJECT_SOURCE_DIR}/engine/backends/cuda/kernels)
    target_link_libraries(mfq-engine PRIVATE
        CUDA::cudart CUDA::cublas mfq-cuda-core mfq-ggml-internal-headers)
endif()
if(TYLOINFER_BUILD_METAL_RUNTIME)
    target_link_libraries(mfq-engine PRIVATE mfq-metal-ops)
endif()
add_library(mfq::engine ALIAS mfq-engine)
target_include_directories(mfq-engine
    PUBLIC
        ${PROJECT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/components/tokenizer/include
        ${PROJECT_SOURCE_DIR}/components/tokenizer/chat
    PRIVATE
        ${PROJECT_SOURCE_DIR}/components/tokenizer
        ${PROJECT_SOURCE_DIR}/components/tokenizer/src
)
target_compile_features(mfq-engine PUBLIC cxx_std_20)
target_link_libraries(mfq-engine PRIVATE mfq-host-memory Threads::Threads mfq-plugin-loader)
target_link_libraries(mfq-engine PUBLIC
    mfq-tensor
    mfq-model-source
    mfq-model-graph
    mfq-formats
    mfq-json
    mfq-prefix-blocks
    mfq-qsa-kv-store
    mfq-cpu-ops
)
set_target_properties(mfq-engine PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_link_libraries(mfq-engine PUBLIC mfq-tokenizer)
