#include "engine/models/state.h"
#include "engine/models/batch.h"
#include "engine/models/common/mtp.h"
#include "engine/generation/prefill/budget.h"
#include "engine/models/session/snapshot.h"

#include <algorithm>

namespace tyloi::models {

std::unique_ptr<MtpState> State::make_predictor(const Mtp& model) { return model.make_state(); }

BatchGrowth Batch::step_growth(std::span<const BatchGrowthRow> rows, const ForwardOptions& options) const {
    BatchGrowth result;
    for (const auto& row : rows) {
        BatchGrowth growth;
        if (!row.verification_ids)
            growth = row.state->prefill_growth_bytes(row.tokens);
        else {
            Input input;
            input.ids = *row.verification_ids;
            input.confirmed = row.confirmed;
            growth = row.state->target()->growth(input, options);
        }
        for (const auto& [device, bytes] : growth) {
            const auto found =
                std::find_if(result.begin(), result.end(), [device](const auto& item) { return item.first == device; });
            if (found == result.end())
                result.emplace_back(device, bytes);
            else
                found->second = engine::prefill_budget_add(found->second, bytes);
        }
    }
    return result;
}

std::unique_ptr<Restore> MtpState::prepare_restore(const ::MtpSessionState&) {
    throw std::logic_error("predictor session restoration is not implemented");
}

::TextSessionState State::capture_text_session_state(const std::vector<std::int64_t>&) const {
    throw std::logic_error("text session capture is not implemented");
}

::TextSessionState State::capture_host_text_session_state(const std::vector<std::int64_t>& tokens) const {
    return capture_text_session_state(tokens);
}

std::unique_ptr<Restore> State::prepare_restore(const ::TextSessionState&, const Mtp*) {
    throw std::logic_error("text session restoration is not implemented");
}

} // namespace tyloi::models
