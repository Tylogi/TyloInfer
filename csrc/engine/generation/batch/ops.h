#pragma once
namespace tyloi { class Residency; }

#include <memory>

namespace tyloi {
class Executor;
}

namespace tyloi::state {
class Sessions;
}
namespace tyloi::models {
class CausalModel;
struct ForwardOptions;
} // namespace tyloi::models
namespace tyloi::engine {
class Batch;
class Budget;
struct Config;
/** Construct the shared scheduler around model-owned batch computation. */
std::unique_ptr<Batch> make_batch(models::CausalModel& model, Executor& executor, Residency& weights,
                                  Budget& budget, state::Sessions& sessions, const Config& config,
                                  const models::ForwardOptions& forward, Executor* predictor_execution);
} // namespace tyloi::engine
