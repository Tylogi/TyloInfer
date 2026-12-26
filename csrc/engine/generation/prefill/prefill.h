#pragma once

#include "engine/models/input.h"
#include "engine/models/metadata.h"

namespace tyloi {
class Executor;
}
namespace tyloi::weights {
class Cache;
}
namespace tyloi::models {
class CausalModel;
class State;
} // namespace tyloi::models
namespace tyloi::engine {
class Budget;
class InferenceOutput;
} // namespace tyloi::engine

namespace tyloi::engine {

/** Retire unmanaged graph storage before planning ordinary forward growth. */
void exit_unmanaged_graph(models::State& state, weights::Cache& weights, Budget& budget);

/** Close the prompt's weight loan before decode takes ownership of the addresses. */
void prepare_decode_residency(Budget& budget, Device device, models::State& state,
                              const models::ForwardOptions& options, const models::Input* next = nullptr);

void slice_prepared_prefill(models::Input& input, const models::Prepared& prepared, std::int64_t offset,
                            std::int64_t count);

/** Select a logical span for the unprocessed portion of a prompt. */
std::int64_t prefill_span(const models::CausalModel& model, const models::State& state, const Budget& budget,
                          std::int64_t tokens, std::int64_t compute, bool transformed);

struct PrefillExecution {
    bool raw_host = false;
    // A final prompt window can use the same reservation as generation.
    std::int64_t decode_reserve_until = 0;
    std::int64_t maximum_verification_width = 0;
};

/** Drive a model's prefill job or its ordinary forward path with allocation reservations. */
models::Prefill prefill(const models::CausalModel& model, models::State& state, Executor& executor,
                        weights::Cache& weights, Budget& budget, const models::ForwardOptions& options,
                        models::Input input, std::int64_t compute, InferenceOutput& output,
                        PrefillExecution execution = {});

} // namespace tyloi::engine
