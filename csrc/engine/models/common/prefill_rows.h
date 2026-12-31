#pragma once

#include "engine/models/common/attention.h"
#include "engine/generation/prefill/budget.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tyloi::models {

inline AttentionStep prefill_row_step(const AttentionStep& step, std::int64_t first, std::int64_t last,
                                      std::int64_t complete_kv_length = 0) {
    auto result = step;
    result.positions = ops::contiguous(ops::slice(step.positions, -1, first, last));
    if (step.cache_positions)
        result.cache_positions = ops::contiguous(ops::slice(step.cache_positions, -1, first, last));
    result.cache_position += first;
    result.complete_kv_length = complete_kv_length;
    return result;
}

// Keep the input and output rows while releasing each tile's intermediates.
template <class Function>
tensor::Tensor map_prefill_rows(const tensor::Tensor& input, std::int64_t compute, Function&& transform) {
    const auto tokens = input.size(1);
    if (compute <= 0)
        throw std::invalid_argument("prefill compute tile must be positive");
    tensor::Tensor output;
    for (std::int64_t first = 0; first < tokens; first += compute) {
        const auto last = std::min(first + compute, tokens);
        auto part = transform(ops::contiguous(ops::slice(input, 1, first, last)), first, last);
        if (!output) {
            std::vector<std::int64_t> full(part.dim());
            for (std::int64_t dim = 0; dim < part.dim(); ++dim)
                full[dim] = part.size(dim);
            full.at(1) = tokens;
            output = ops::empty(full, part.options());
        }
        ops::copy_into(ops::slice(output, 1, first, last), part);
    }
    return output;
}

inline std::size_t prefill_retained_rows_bytes(std::int64_t tokens, std::int64_t width, std::size_t element_bytes,
                                               std::size_t buffers = 2) {
    return engine::prefill_budget_mul(engine::prefill_budget_mul(tokens, width),
                                      engine::prefill_budget_mul(element_bytes, buffers));
}

} // namespace tyloi::models
