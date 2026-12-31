#pragma once
#include "engine/weights/moe/cost.h"
#include <memory>
#include <string>

namespace tyloi::test {

inline int cpu_calibration_checks() {
    using tyloi::weights::collect_moe_cpu_calibration;
    using tyloi::weights::reset_moe_cpu_calibration;
    using tyloi::weights::start_moe_cpu_calibration;
    tyloi::weights::MoeCpuCostModel model;
    tyloi::weights::MoeCpuCalibrationState state;
    const tyloi::weights::MoeCpuCostModel::Key key{1, 2, 3, 1};
    std::promise<void> promise;
    const auto ready = promise.get_future().share();
    tyloi::weights::start_moe_cpu_calibration(state, key, [ready] { ready.get(); });
    const bool still_pending = tyloi::weights::collect_moe_cpu_calibration(state, model, false);
    const auto pending_observations = model.observations(key);
    bool rejected = false;
    try {
        tyloi::weights::start_moe_cpu_calibration(state, key, [] {});
    } catch (const std::logic_error&) {
        rejected = true;
    }
    promise.set_value();
    if (!still_pending || pending_observations)
        throw std::runtime_error("pending CPU calibration blocked or altered costs");
    if (!rejected)
        throw std::runtime_error("CPU calibration accepted concurrent work");
    tyloi::weights::collect_moe_cpu_calibration(state, model, true);
    if (state.busy() || model.observations(key) != 1 || state.jobs() != 1 || state.observations() != 1)
        throw std::runtime_error("CPU calibration lost its completed observation");
    tyloi::weights::MoeCpuCostModel stable;
    const auto inject_measurement = [&](double elapsed) {
        std::promise<double> measured;
        state.pending = measured.get_future();
        state.key = key;
        measured.set_value(elapsed);
        tyloi::weights::collect_moe_cpu_calibration(state, stable, true);
    };
    for (const auto elapsed : {1000., 1200., 1100.})
        inject_measurement(elapsed);
    if (stable.estimate(key) != 1100 || stable.observations(key) != 3)
        throw std::runtime_error("CPU background median differs from measured work");
    tyloi::weights::start_moe_cpu_calibration(state, key,
                                              [] { throw std::runtime_error("required calibration error"); });
    rejected = false;
    try {
        tyloi::weights::collect_moe_cpu_calibration(state, stable, true);
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()) == "required calibration error";
    }
    if (!rejected || state.busy())
        throw std::runtime_error("CPU worker error was swallowed");
    rejected = false;
    try {
        inject_measurement(-1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected || stable.observations(key) != 3)
        throw std::runtime_error("invalid background timing corrupted CPU costs");
    std::weak_ptr<int> weak;
    {
        tyloi::weights::MoeCpuCalibrationState lifetime;
        auto owner = std::make_shared<int>(7);
        weak = owner;
        tyloi::weights::start_moe_cpu_calibration(lifetime, key, [owner] {
            if (*owner != 7)
                throw std::runtime_error("CPU calibration input changed");
        });
        owner.reset();
        lifetime.wait();
    }
    if (!weak.expired())
        throw std::runtime_error("CPU calibration retained inputs after cleanup");
    tyloi::weights::reset_moe_cpu_calibration(state, stable);
    if (state.jobs() || state.observations() || state.work_ns() || stable.estimate(key) != 1100)
        throw std::runtime_error("CPU diagnostic reset changed observed costs");
    return 8;
}

inline int cpu_cost_checks() {
    tyloi::weights::MoeCpuCostModel model;
    const tyloi::weights::MoeCpuCostModel::Key key{17, 17, 23, 1};
    int cases = 0;
    if (model.estimate(key) != 0)
        throw std::runtime_error("unmeasured CPU work has a fabricated cost");
    ++cases;
    model.observe(key, 10000000, 1);
    if (model.estimate(key) != 0)
        throw std::runtime_error("one cold observation established the rate");
    ++cases;
    model.observe(key, 1000000, 1);
    if (model.estimate(key) != 0)
        throw std::runtime_error("CPU rate became ready before median calibration");
    ++cases;
    model.observe(key, 1000000, 1);
    if (model.estimate(key) != 1000000)
        throw std::runtime_error("cold wake poisoned shared CPU median");
    ++cases;
    for (int round = 0; round < 6; ++round) {
        model.observe(key, 1000000, 1);
        if (model.estimate(key) != 1000000)
            throw std::runtime_error("consistent warm samples changed median");
        ++cases;
    }
    for (int round = 0; round < 24; ++round) {
        model.observe(key, round % 5 == 0 ? 20000000 : 2000000, 2);
        if (model.estimate(key) != 1000000 || model.observations(key) > 9)
            throw std::runtime_error("CPU pooled samples or rolling outliers changed the rate");
        ++cases;
    }
    for (int round = 0; round < 9; ++round)
        model.observe(key, 4000000, 2);
    if (model.estimate(key) != 2000000)
        throw std::runtime_error("CPU cost failed to track sustained rate changes");
    ++cases;
    for (int field = 0; field < 4; ++field) {
        auto different = key;
        ++different[field];
        if (model.estimate(different) != 0)
            throw std::runtime_error("different CPU format or row count reused a rate");
        ++cases;
    }
    for (double value :
         {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        bool rejected = false;
        try {
            model.observe(key, value, 1);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected || model.estimate(key) != 2000000)
            throw std::runtime_error("invalid CPU timing corrupted history");
        ++cases;
    }
    for (std::size_t groups : {std::size_t(0), std::size_t(4)}) {
        auto invalid = key;
        if (groups)
            invalid[3] = 0;
        bool rejected = false;
        try {
            model.observe(invalid, 1.0, groups);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("empty CPU geometry accepted");
        ++cases;
    }
    tyloi::weights::MoeCpuCostModel shared;
    int calibrations = 0;
    // Forty-eight layer instances, three compatible FFN signatures. Actual
    // retained samples are shared; no per-layer measurement is fabricated.
    for (int layer = 0; layer < 48; ++layer) {
        tyloi::weights::MoeCpuCostModel::Key same{std::uintptr_t(layer % 3 + 1), 7, 9, 1};
        if (!shared.estimate(same)) {
            shared.observe(same, 1000.0 * (layer % 3 + 1), 1);
            ++calibrations;
        }
    }
    if (calibrations != 9)
        throw std::runtime_error("compatible layers recalibrated independently");
    ++cases;
    return cases + cpu_calibration_checks();
}

} // namespace tyloi::test
