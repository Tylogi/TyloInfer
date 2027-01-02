#include "engine/models/qwen4/model.h"
#include "engine/models/qwen4/batch.h"
#include "engine/models/qwen4/predictor.h"

namespace tyloi::models::qwen4 {

PrefillPlan Model::prefill_plan(const models::State& value, const PrefillOptions&) const {
    checked_state<State>(value, *this);
    return {};
}

StepSequence<Prefill> Model::prefill(Input, models::State& value, const ForwardOptions&, const PrefillOptions&) const {
    checked_state<State>(value, *this);
    return {};
}

StepSequence<Decoded> Model::decode(Input, models::State& value, const ForwardOptions&, const DecodeOptions&) const {
    checked_state<State>(value, *this);
    return {};
}

StepSequence<Decoded> Model::warmup(models::State& value, const DecodeOptions&) const {
    checked_state<State>(value, *this);
    return {};
}

std::unique_ptr<models::Batch> Model::make_batch(const BatchConfig& config) const {
    return std::make_unique<qwen4::Batch>(const_cast<Model&>(*this), config, true);
}

StepSequence<MtpStep> Predictor::graph_step(const CausalModel&, MtpRow, MtpStepMode, const ForwardOptions&) const {
    return {};
}

StepSequence<std::vector<MtpStep>> Predictor::graph_batch_step(const CausalModel&, std::span<const MtpRow>,
                                                               const ForwardOptions&) const {
    return {};
}

StepSequence<MtpDraft> Predictor::greedy_draft(const CausalModel&, MtpRow, int, const ForwardOptions&) const {
    return {};
}

} // namespace tyloi::models::qwen4
