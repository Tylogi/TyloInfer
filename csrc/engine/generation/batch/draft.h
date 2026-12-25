#pragma once

#include "engine/generation/mtp/sampling.h"

namespace tyloi::engine {

struct BatchDraft {
    std::vector<std::int32_t> drafts;
    std::vector<mtp::CompactDistribution> compact_proposals;
    std::vector<std::vector<float>> proposals;
    std::int64_t predictor_base = 0;

    // An invalid suffix discards the whole proposal. The anchor will be queued again.
    bool sample_draft(int& limit, int depth, auto draw, auto rewind) {
        try {
            draw();
            return true;
        } catch (const mtp::InvalidLogits& error) {
            rewind(predictor_base);
            drafts.clear();
            proposals.clear();
            compact_proposals.clear();
            limit = depth;
            std::fprintf(stderr, "batch_mtp_draft depth=%d error=%s\n", depth, error.what());
            return false;
        }
    }
};

} // namespace tyloi::engine
