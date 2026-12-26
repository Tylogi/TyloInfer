#include "engine/memory/usage_metrics.h"
#include <stdexcept>

using tyloi::engine::live_memory_metrics;
using tyloi::engine::Metrics;

void require_metric(const Metrics& metrics, const char* key, double expected) {
    int count = 0;
    for (const auto& [name, value] : metrics)
        if (name == key) {
            ++count;
            if (value != expected)
                throw std::runtime_error("incorrect memory metric: " + name);
        }
    if (count != 1)
        throw std::runtime_error(std::string("missing or repeated memory metric: ") + key);
}

int main() {
    const Metrics shared{{"kv_memory_gpu_bytes", 256}, {"qsa_kv_resident_bytes", 192}};
    const Metrics batch{{"continuous_batching_request_kv_bytes", 64}, {"continuous_batching_request_contexts", 4}};
    const auto batched = live_memory_metrics({}, shared, batch, 2);
    require_metric(batched, "kv_cache_bytes", 512);
    require_metric(batched, "gpu_2_live_kv_bytes", 512);
    require_metric(batched, "kv_cache_contexts", 4);

    const Metrics serial{
        {"kv_cache_bytes", 128}, {"kv_cache_contexts", 1}, {"gpu_2_live_kv_bytes", 96}, {"gpu_3_live_kv_bytes", 32}};
    const auto combined = live_memory_metrics(serial, shared, batch, 2);
    require_metric(combined, "kv_cache_bytes", 640);
    require_metric(combined, "gpu_2_live_kv_bytes", 608);
    require_metric(combined, "gpu_3_live_kv_bytes", 32);
    require_metric(combined, "kv_cache_contexts", 5);

    const auto idle = live_memory_metrics({}, shared, {}, 2);
    require_metric(idle, "kv_cache_bytes", 448);
    require_metric(idle, "gpu_2_live_kv_bytes", 448);
    require_metric(idle, "kv_cache_contexts", 0);

    const auto released = live_memory_metrics({}, {}, {}, 2);
    require_metric(released, "kv_cache_bytes", 0);
    require_metric(released, "gpu_2_live_kv_bytes", 0);
    require_metric(released, "kv_cache_contexts", 0);
}
