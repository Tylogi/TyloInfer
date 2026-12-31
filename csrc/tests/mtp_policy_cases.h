#pragma once

#include <exception>
#include <source_location>

namespace tyloi::test {

void require(bool ok, std::source_location location = std::source_location::current());

template <class F> void rejects(F&& fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected);
}

void check_deferred_predictor_weights();
void check_probability_depth_policy();
void check_resident_depth_policy();

} // namespace tyloi::test
