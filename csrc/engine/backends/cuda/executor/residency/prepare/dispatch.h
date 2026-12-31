#pragma once

#include "backend.h"

#include <vector>

enum class MixedNvqF16FormatGroup : int {
    All = 0,
    Standard = 1,
    Extended = 2,
    Legacy = 3,
};

struct MixedNvqDispatch {
    // Retain the packed device allocation and its asynchronous upload source.
    tyloi::tensor::DenseTensor metadata_device, metadata_host;
    tyloi::tensor::DenseTensor map_ptrs;
    tyloi::tensor::DenseTensor weight_ptrs;
    tyloi::tensor::DenseTensor weight_sizes;
    tyloi::tensor::DenseTensor pool_params;
    tyloi::tensor::DenseTensor initial_expert_pool;
    tyloi::tensor::DenseTensor initial_expert_local;
    int pool_count = 0;
    MixedNvqF16FormatGroup f16_format_group = MixedNvqF16FormatGroup::All;
    bool masked_experts = false;
    bool dense_groups = false;
};

struct MixedNintDispatch {
    tyloi::tensor::DenseTensor metadata_device, metadata_host;
    tyloi::tensor::DenseTensor map_ptrs, initial_expert_pool, initial_expert_local, pool_params;
    std::vector<int> pools;
};
