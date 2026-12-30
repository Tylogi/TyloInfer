add_library(mfq-tensor STATIC tensor/tensor.cpp tensor/views.cpp tensor/dense.cpp)
add_library(mfq::tensor ALIAS mfq-tensor)
target_include_directories(mfq-tensor PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-tensor PUBLIC cxx_std_20)
set_target_properties(mfq-tensor PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-kv-layout STATIC state/kv/layout.cpp)
target_include_directories(mfq-kv-layout PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-kv-layout PUBLIC cxx_std_20)
set_target_properties(mfq-kv-layout PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-plan STATIC plan.cpp state/kv/plan.cpp models/source/cache_profile.cpp)
target_link_libraries(mfq-plan PUBLIC mfq-kv-layout PRIVATE mfq-model-source mfq-weight-source mfq-host-memory)
set_target_properties(mfq-plan PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(mfq-plan PRIVATE /utf-8 /EHsc)
    target_compile_options(mfq-kv-layout PRIVATE /utf-8 /EHsc)
endif()

add_library(mfq-plugin-loader OBJECT plugins/loader.cpp)
target_include_directories(mfq-plugin-loader PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(mfq-plugin-loader PUBLIC cxx_std_20)
target_compile_definitions(mfq-plugin-loader PRIVATE NOMINMAX)
target_link_libraries(mfq-plugin-loader PUBLIC ${CMAKE_DL_LIBS})
set_target_properties(mfq-plugin-loader PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mfq-engine STATIC
    config.cpp
    ops/tensor.cpp
    ops/storage.cpp
    ops/math.cpp
    ops/projection.cpp
    ops/rope.cpp
    ops/sampling.cpp
    ops/read.cpp
    engine.cpp
    executor.cpp
    budget.cpp
    weights/loader.cpp
    kv.cpp
    ops/kv.cpp
    generation/batch/driver.cpp
    generation/batch/ops.cpp
    generation/decode.cpp
    generation/generation.cpp
    generation/decision.cpp
    generation/prefill/prefill.cpp
    generation/prefill/preparation.cpp
    generation/mtp/metrics.cpp
    generation/mtp/policy.cpp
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
    models/deepseek_v41/axial_patch_vision.cpp
    models/common/attention.cpp
    models/common/qwen4/config.cpp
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
    requests/dsml.cpp
    requests/text/constraint.cpp
    requests/emitter.cpp
    requests/output.cpp
    requests/policy.cpp
    requests/processor.cpp
    models/source/tokenizer.cpp
    requests/text/chat_runtime.cpp
    requests/text/deepseek.cpp
    requests/text/minicpm.cpp
    requests/progress.cpp
    requests/media.cpp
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
        CUDA::cudart CUDA::cublas mfq-cuda-core mfq-ggml-device-headers)
endif()
if(TYLOINFER_BUILD_METAL_RUNTIME)
    target_link_libraries(mfq-engine PRIVATE mfq-metal-ops)
endif()
add_library(mfq::engine ALIAS mfq-engine)
target_include_directories(mfq-engine
    PUBLIC
        ${PROJECT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_features(mfq-engine PUBLIC cxx_std_20)
target_link_libraries(mfq-engine PRIVATE mfq-host-memory Threads::Threads mfq-plugin-loader mfq::json)
target_link_libraries(mfq-engine PUBLIC
    mfq-tensor
    mfq-kv-layout
    mfq-model-source
    mfq-model-graph
    mfq-formats
    mfq-prefix-blocks
    mfq-qsa-kv-store
    mfq-cpu-ops
)
set_target_properties(mfq-engine PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_link_libraries(mfq-engine PRIVATE mfq-tokenizer)

if(NOT TYLOINFER_BUILD_CUDA_ENGINE AND NOT TYLOINFER_BUILD_METAL_RUNTIME)
    target_sources(mfq-engine PRIVATE backends/cpu/executor/executor.cpp)
endif()
