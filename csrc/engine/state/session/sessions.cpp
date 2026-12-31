#include "engine/state/session/sessions.h"

#include "engine/budget.h"
#include "engine/executor.h"
#include "engine/generation/prefill/budget.h"
#include "engine/models/common/mtp.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/state.h"
#include "engine/residency.h"

#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tyloi::state {

SessionRestore Sessions::restore_best(models::State& state, Executor& executor, Residency& weights,
                                      engine::Budget& budget, models::Mtp* mtp, const std::string& session,
                                      const std::vector<std::int64_t>& prompt, std::size_t maximum_prefix,
                                      const std::string& input_key, const std::function<void()>& before_restore,
                                      std::span<const MediaSpan> media) {
    const auto apply = [&](TextSessionState snapshot) {
        return restore(state, std::move(snapshot), executor, weights, budget, mtp);
    };
    return restore_matching(state, std::cref(apply), mtp, session, prompt, maximum_prefix, input_key, before_restore,
                            media);
}

tensor::Tensor restore(models::State& state, TextSessionState held, Executor& executor, Residency& weights,
                       engine::Budget& budget, models::Mtp* mtp) {
    std::unique_ptr<models::Restore> target, predictor;
    const auto dense_checkpoint = weights.dense_bytes_borrowed();
    std::vector<std::pair<tensor::Device, std::size_t>> growth;
    try {
        if (mtp) {
            if (!state.predictor || !state.predictor->belongs_to(*mtp) ||
                !mtp->supports_session_state(*state.predictor) || !held.mtp || held.cache_pos <= 0 ||
                !mtp->session_boundary(held.cache_pos, held.mtp->cache_pos))
                throw std::invalid_argument("joint predictor session state is incompatible");
        }
        target = state.prepare_restore(held);
        if (!target)
            throw std::invalid_argument("text session restore is unsupported");
        if (mtp) {
            predictor = mtp->prepare_restore(*state.predictor, *held.mtp);
            if (!predictor)
                throw std::invalid_argument("joint predictor session restore is unsupported");
        }
        const auto merge = [&](const auto& values) {
            for (const auto& [device, bytes] : values) {
                auto found = std::find_if(growth.begin(), growth.end(),
                                          [device](const auto& value) { return value.first == device; });
                if (found == growth.end())
                    growth.emplace_back(device, bytes);
                else {
                    if (found->second > std::numeric_limits<std::size_t>::max() - bytes)
                        throw std::overflow_error("session restore allocation size overflow");
                    found->second += bytes;
                }
            }
        };
        merge(target->growth());
        if (predictor)
            merge(predictor->growth());
        budget.reserve(growth, true);
        executor.drain();
        target->stage();
        if (predictor)
            predictor->stage();
        auto roots = target->storage();
        if (predictor) {
            auto more = predictor->storage();
            roots.insert(roots.end(), more.begin(), more.end());
        }
        executor.submit(roots);
        executor.drain();
        auto hidden = predictor ? predictor->target_hidden() : tensor::Tensor{};
        if (mtp && !hidden)
            hidden = held.mtp->last_target_hidden;
        target->publish();
        if (predictor)
            predictor->publish();
        return hidden;
    } catch (...) {
        const auto error = std::current_exception();
        try {
            executor.drain();
            predictor.reset();
            target.reset();
            if (weights.dense_bytes_borrowed() != dense_checkpoint) {
                for (const auto& [device, bytes] : growth) {
                    if (!bytes || !device.is_cuda())
                        continue;
                    try {
                        budget.restore_dense(device, 0, dense_checkpoint);
                    } catch (...) {
                    }
                }
            }
        } catch (...) {
        }
        std::rethrow_exception(error);
    }
}

} // namespace tyloi::state
