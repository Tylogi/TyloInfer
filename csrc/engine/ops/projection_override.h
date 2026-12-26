#pragma once
#include "engine/ops/ops.h"

namespace tyloi::ops {
// Optional model-selected numerical implementation. Empty results decline.
// The default path retains the existing grouped operator and its arithmetic.
struct ProjectionOverride {
    using Function = Tensor (*)(const Tensor& input, const Tensor& weight);
    Function function = nullptr;
    using GroupFunction = std::vector<Tensor> (*)(const Tensor&, std::span<const Tensor>, std::size_t);
    GroupFunction group_function = nullptr;

    Tensor project(const Tensor& input, const Tensor& weight) const {
        if (function)
            if (auto result = function(input, weight))
                return result;
        return ops::project(input, weight);
    }
    std::vector<Tensor> group(const Tensor& input, std::span<const Tensor> weights, std::size_t prefix) const {
        if (group_function) {
            auto result = group_function(input, weights, prefix);
            if (!result.empty())
                return result;
        }
        if (!function)
            return ops::project_group(input, weights, prefix);
        if (prefix < 1 || prefix > weights.size())
            throw std::invalid_argument("invalid projection override joined prefix");
        std::vector<Tensor> result(weights.size());
        bool matched = false;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            result[i] = function(input, weights[i]);
            matched |= bool(result[i]);
        }
        if (!matched)
            return ops::project_group(input, weights, prefix);
        for (std::size_t i = 0; i < weights.size(); ++i)
            if (!result[i])
                result[i] = ops::project(input, weights[i]);
        if (prefix > 1) {
            auto joined = ops::cat(std::span<const Tensor>(result.data(), prefix), -1);
            result.erase(result.begin(), result.begin() + prefix);
            result.insert(result.begin(), std::move(joined));
        }
        return result;
    }
};
} // namespace tyloi::ops
