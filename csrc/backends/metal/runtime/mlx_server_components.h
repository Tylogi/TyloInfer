#pragma once

#include "mlx_deepseek_v4_causal_lm.h"
#include "mlx_deepseek_v41_causal_lm.h"
#include "mlx_minicpmo45.h"
#include "mlx_qwen4_causal_lm.h"
#include "mlx_nemotron_h_causal_lm.h"
#include "mlx_qwen35_causal_lm.h"

#include "engine/models/source/model_graph.h"
#include "engine/requests/media.h"
#include "mlx_generation_job.h"

#include <memory>
#include <mutex>
#include <optional>

#include <mlx/mlx.h>

namespace tyloi::metal { class Executor; }

namespace tyloi::metal {

class MlxDFlash2;
template <class Model> class MlxTextBackboneRuntime;

// Native payload translation is private to the Metal engine. The scheduler
// receives owned values from the generation job, never these device functions.
struct MlxDuplexComponent {
    std::function<void(const MfqDuplexSessionParams&)> start;
    std::function<MfqDuplexStepResult(const MfqDuplexStepInput&)> step;
    std::function<void()> stop;
    explicit operator bool() const { return bool(start) && bool(step) && bool(stop); }
};
struct MlxEngineComponents {
    std::shared_ptr<MlxDFlash2> dflash2;
    std::function<bool(const std::vector<std::int64_t>&, const MfqSamplingParams&,
        MlxGenerationJob&, const MfqTokenConstraintPtr&, int)> speculative_generate;
    std::function<void()> prepare_speculative;
    std::function<std::int32_t(const std::vector<std::int64_t>&,
        const MfqMultimodalInput&, const MfqSamplingParams&,
        MlxGenerationJob&, const MfqTokenConstraintPtr&)> multimodal_generate;
    MlxDuplexComponent duplex;
    bool mtp_available = false;
};

template <class Model>
MlxEngineComponents make_mlx_engine_components(const MfqModelGraph*,
    std::shared_ptr<std::mutex>,
    std::shared_ptr<std::optional<MlxTextBackboneRuntime<Model>>> runtime,
    mlx::core::Stream) {
    return {.mtp_available = runtime && *runtime && (*runtime)->supports_mtp()};
}

std::vector<MlxDeepseekV41ImageInput> prepare_deepseek_v41_images(
    const std::vector<std::int64_t>& prompt, const MfqMultimodalInput& media,
    const DeepseekV41Config& config);

MlxEngineComponents make_mlx_engine_components(
    const tyloi::ModelGraph* graph,
    std::shared_ptr<std::mutex> runtime_mutex,
    std::shared_ptr<std::optional<MlxQwen35CausalLm>> runtime,
    std::shared_ptr<tyloi::metal::Executor> runtime_executor);

MlxEngineComponents make_mlx_engine_components(
    const tyloi::ModelGraph* graph,
    std::shared_ptr<std::mutex> runtime_mutex,
    std::shared_ptr<std::optional<MlxMiniCPMO45Runtime>> runtime,
    std::shared_ptr<tyloi::metal::Executor> runtime_executor);

MlxEngineComponents make_mlx_engine_components(
    const tyloi::ModelGraph* graph,
    std::shared_ptr<std::mutex> runtime_mutex,
    std::shared_ptr<std::optional<MlxDeepseekV4CausalLm>> runtime,
    std::shared_ptr<tyloi::metal::Executor> runtime_executor);

MlxEngineComponents make_mlx_engine_components(
    const tyloi::ModelGraph* graph,
    std::shared_ptr<std::mutex> runtime_mutex,
    std::shared_ptr<std::optional<MlxDeepseekV41CausalLm>> runtime,
    std::shared_ptr<tyloi::metal::Executor> runtime_executor);

MlxEngineComponents make_mlx_engine_components(
    const tyloi::ModelGraph* graph,
    std::shared_ptr<std::mutex> runtime_mutex,
    std::shared_ptr<std::optional<MlxQwen4CausalLm>> runtime,
    std::shared_ptr<tyloi::metal::Executor> runtime_executor);

MlxEngineComponents make_mlx_engine_components(
    const tyloi::ModelGraph* graph,
    std::shared_ptr<std::mutex> runtime_mutex,
    std::shared_ptr<std::optional<MlxNemotronHCausalLm>> runtime,
    std::shared_ptr<tyloi::metal::Executor> runtime_executor);

} // namespace tyloi::metal
