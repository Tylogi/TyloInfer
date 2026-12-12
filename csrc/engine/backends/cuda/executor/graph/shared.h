#pragma once

#include <algorithm>
#include <memory>
#include <vector>

namespace tyloi::cuda {

// Any participating request retires the shared graph before destroying its state.
template<class Resource>
class SharedGraphOwner {
public:
    struct Binding { std::unique_ptr<Resource> resource; };
    SharedGraphOwner() = default;
    SharedGraphOwner(const SharedGraphOwner&) = delete;
    SharedGraphOwner& operator=(const SharedGraphOwner&) = delete;
    ~SharedGraphOwner() { clear(); }

    void bind(const std::shared_ptr<Binding>& binding) {
        std::erase_if(bindings_, [](const auto& value) { return value.expired(); });
        bindings_.push_back(binding);
    }
    void clear() noexcept {
        for (auto& value : bindings_)
            if (auto binding = value.lock()) binding->resource.reset();
        bindings_.clear();
    }
private:
    std::vector<std::weak_ptr<Binding>> bindings_;
};

} // namespace tyloi::cuda
