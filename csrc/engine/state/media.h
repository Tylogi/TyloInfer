#pragma once

#include "engine/tensor/tensor.h"

#include <algorithm>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tyloi::cache {

class Media {
  public:
    ::tyloi::Tensor find(std::string_view key) const {
        const auto found = values_.find(std::string(key));
        return found == values_.end() ? ::tyloi::Tensor{} : found->second;
    }

    void store(std::string key, ::tyloi::Tensor value) { values_.insert_or_assign(std::move(key), std::move(value)); }

    void retain(std::span<const std::string> keys) {
        for (auto it = values_.begin(); it != values_.end();) {
            if (std::find(keys.begin(), keys.end(), it->first) == keys.end())
                it = values_.erase(it);
            else
                ++it;
        }
    }

    void clear() { values_.clear(); }

    std::vector<::tyloi::Tensor> storage() const {
        std::vector<::tyloi::Tensor> result;
        result.reserve(values_.size());
        for (const auto& entry : values_)
            if (entry.second && entry.second.defined())
                result.push_back(entry.second);
        return result;
    }

  private:
    std::unordered_map<std::string, ::tyloi::Tensor> values_;
};

} // namespace tyloi::cache
