#include "engine/generation/prefill/preparation.h"

#include "engine/executor.h"
#include "engine/requests/output.h"
#include "engine/weights/cache/cache.h"
#include "engine/weights/cache/workspace.h"

#include <exception>
#include <stdexcept>
#include <utility>

namespace tyloi::engine {

Preparation::Preparation(StepSequence<models::Prepared> job, Executor& executor, weights::Cache& weights)
    : executor_(executor), weights_(weights), job_(std::move(job)) {}

Preparation::~Preparation() { close(); }

void Preparation::close() noexcept {
    if (closed_)
        return;
    closed_ = true;
    try {
        weights_.drain();
    } catch (...) {
    }
    try {
        executor_.drain();
    } catch (...) {
    }
    job_ = {};
    loan_.reset();
}

StepResult<models::Prepared> Preparation::next() {
    if (closed_)
        return {};
    StepResult<models::Prepared> step;
    try {
        for (;;) {
            step = job_.next();
            if (step.graph || step.layer)
                throw std::logic_error("preparation does not support graph or layer events");
            if (!step.workspace) {
                if (loan_)
                    throw std::logic_error("preparation yielded while workspace is borrowed");
                return step;
            }
            if (step.state != StepState::advanced || step.value)
                throw std::logic_error("invalid preparation workspace event");
            const auto request = *step.workspace;
            if (request.tile || request.extra)
                throw std::logic_error("preparation does not support tiled or multiple-output workspace");
            if (request.bytes) {
                if (loan_ || request.output)
                    throw std::logic_error("invalid preparation workspace acquisition");
                loan_ = std::make_unique<weights::Loan>(weights_);
                loan_->begin(request.bytes);
            } else {
                if (!loan_ || !request.output)
                    throw std::logic_error("invalid preparation workspace completion");
                loan_->finish(*request.output);
                loan_.reset();
            }
        }
    } catch (...) {
        const auto error = std::current_exception();
        close();
        std::rethrow_exception(error);
    }
}

std::optional<StepState> Preparation::advance(InferenceOutput& output, std::optional<models::Prepared>& prompt) {
    if (output.stopped())
        return std::nullopt;
    auto timer = executor_.timer();
    auto step = next();
    if (step.value)
        timer->stop({step.value->embeddings, step.value->positions, step.value->image_mask});
    else
        timer->stop();
    output.metrics.multimodal_ms += timer->elapsed_ms();
    if (!step)
        throw std::runtime_error("media preparation returned no prompt");
    if (!step.value)
        return step.state;
    prompt = std::move(step.value);
    return std::nullopt;
}

} // namespace tyloi::engine
