#pragma once

#include "engine/state/kv/offload.h"
#include "engine/tensor/tensor.h"

namespace tyloi::models::hy4_flash {

struct LayerSnapshot {
    Tensor kv, records, pending_values, pending_logits, selection;
    std::int64_t kv_capacity = 0, index_capacity = 0;
    std::int64_t index_group_size = 0;
    int kv_bits = 0;
    bool ring = false;
    state::KvOffloadSequence::Bookmark backing;

    template <class Visit> void tensors(const Visit& visit) const {
        for (const auto* value : {&kv, &records, &pending_values, &pending_logits, &selection})
            if (*value)
                visit(*value);
    }
};

struct Snapshot {
    std::vector<LayerSnapshot> layers;
    std::vector<std::int64_t> engram_context;
    Device device;

    template <class Visit> void tensors(const Visit& visit) const {
        for (const auto& layer : layers)
            layer.tensors(visit);
    }
};

} // namespace tyloi::models::hy4_flash
