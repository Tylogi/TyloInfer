#pragma once

#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine {

using Metrics = std::vector<std::pair<std::string, double>>;

} // namespace tyloi::engine

#include <algorithm>
#include <string>

namespace tyloi::engine {

inline Metrics live_memory_metrics(Metrics state, const Metrics& execution, const Metrics& batch, int primary_device) {
    const auto add = [&](const std::string& key, double bytes) {
        const auto found =
            std::find_if(state.begin(), state.end(), [&](const auto& item) { return item.first == key; });
        if (found == state.end())
            state.emplace_back(key, bytes);
        else
            found->second += bytes;
    };
    double shared = 0, requests = 0, contexts = 0;
    for (const auto& [key, value] : execution)
        if (key == "kv_memory_gpu_bytes" || key == "qsa_kv_resident_bytes")
            shared += value;
    for (const auto& [key, value] : batch) {
        if (key == "continuous_batching_request_kv_bytes")
            requests += value;
        if (key == "continuous_batching_request_contexts")
            contexts += value;
    }
    // Batch execution can retire the serial state. Publish fresh zeroes as well
    // as live allocations so observers cannot retain a former serial snapshot.
    add("kv_cache_bytes", shared + requests);
    add("kv_cache_contexts", contexts);
    add("gpu_" + std::to_string(primary_device) + "_live_kv_bytes", shared + requests);
    return state;
}

} // namespace tyloi::engine
