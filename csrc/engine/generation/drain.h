#pragma once

#include <exception>

namespace tyloi::engine {

// A forked predictor shares the root weights but drains only its own executor.
template <class ExecutorOwner, class ResidencyOwner>
void drain_owners(ExecutorOwner& executor, ResidencyOwner& weights) {
    std::exception_ptr failure;
    const auto drain = [&](auto& owner) {
        try {
            owner.drain();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    };
    if (&weights != &executor.residency())
        drain(weights);
    drain(executor);
    if (failure)
        std::rethrow_exception(failure);
}

} // namespace tyloi::engine
