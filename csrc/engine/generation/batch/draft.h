#pragma once

#include "engine/generation/mtp/sampling.h"
#include "engine/util/log.h"
#include "engine/generation/batch/batch.h"

namespace tyloi::engine {

struct BatchDraft {
    std::vector<std::int32_t> drafts;
    std::vector<mtp::CompactDistribution> compact_proposals;
    std::vector<std::vector<float>> proposals;
    std::int64_t predictor_base = 0;

    void clear_draft() {
        drafts.clear();
        proposals.clear();
        compact_proposals.clear();
    }

    // An invalid suffix discards the whole proposal. The anchor will be queued again.
    bool sample_draft(int& limit, int depth, auto draw, auto rewind) {
        try {
            draw();
            return true;
        } catch (const mtp::InvalidLogits& error) {
            rewind(predictor_base);
            clear_draft();
            limit = depth;
            LOG_WRN("batch_mtp_draft depth=%d error=%s\n", depth, error.what());
            return false;
        }
    }
};

// Route owners stay local to verify until all rows have a target result.
// Rewinding KV can throw, so do it outside stack unwinding and surface cleanup failures.
template <class Rows, class Verify, class Rewind>
decltype(auto) verify_draft_round(const Rows& rows, Verify verify, Rewind rewind) {
    bool committed = false;
    try {
        return verify(committed);
    } catch (...) {
        if (committed)
            throw;
        const auto failure = std::current_exception();
        try {
            for (const auto& row : rows) {
                rewind(row);
                row->clear_draft();
                row->tree.reset();
                row->tree_depth = 0;
            }
        } catch (...) {
            rethrow_batch_cleanup(failure, std::current_exception());
        }
        throw;
    }
}

} // namespace tyloi::engine
