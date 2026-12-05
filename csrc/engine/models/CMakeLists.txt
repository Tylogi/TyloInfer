set(TYLOINFER_MODEL_ASSEMBLY_SOURCES
    ${PROJECT_SOURCE_DIR}/engine/models/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen35/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/ops.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/factory.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/layer.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/state.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/components.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/predictor.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/batch.cpp
)
set(TYLOINFER_MODEL_ASSEMBLY_SOURCES "${TYLOINFER_MODEL_ASSEMBLY_SOURCES}" PARENT_SCOPE)

set(TYLOINFER_CUDA_MODEL_SOURCES
    ${PROJECT_SOURCE_DIR}/engine/models/hy4_flash/config.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/hy4_flash/dfly2_config.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/hy4_flash/dfly2.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/hy4_flash/model.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/inkling2/config.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/inkling2/model.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/inkling2/dspark.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/dflash2/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/dflash2/forward.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/dflash2/state.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v41/axial_patch_encoder.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v4/ops.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v41/ops.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v41/components.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v41/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v41/state.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v41/engram.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v41/prefill.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v41/dspark.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/deepseek_v41/vision.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen4_exp/cuda.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/glm5_next/ops.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/glm5_next/components.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/gemma4/forward.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/gemma4/load.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/gemma4/model.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/gemma4/state.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/glm_dsa/ops.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/minicpmo45/ops.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/nemotron_h/ops.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/nemotron_h/components.cpp
)
set(TYLOINFER_CUDA_MODEL_SOURCES "${TYLOINFER_CUDA_MODEL_SOURCES}" PARENT_SCOPE)

set(TYLOINFER_MODELS_CUDA_SOURCES
    ${PROJECT_SOURCE_DIR}/engine/models/minicpmo45/model.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/minicpmo45/state.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/minicpmo45/forward.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen35/batch_ops.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen35/cuda.cpp
    ${PROJECT_SOURCE_DIR}/engine/models/qwen35/mtp_cuda.cpp
)
set(TYLOINFER_MODELS_CUDA_SOURCES "${TYLOINFER_MODELS_CUDA_SOURCES}" PARENT_SCOPE)
