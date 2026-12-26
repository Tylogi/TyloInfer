#pragma once

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

namespace tyloi::cuda {

// Any participating request retires the shared graph before destroying its state.
template <class Resource> class SharedGraphOwner {
  public:
    struct Binding {
        std::unique_ptr<Resource> resource;
    };
    SharedGraphOwner() = default;
    SharedGraphOwner(const SharedGraphOwner&) = delete;
    SharedGraphOwner& operator=(const SharedGraphOwner&) = delete;
    ~SharedGraphOwner() { clear(); }

    // Variants replay serially on the owner's stream. Retain the shared
    // upload packet across admission even if an older binding is retired.
    template <class... Args> std::shared_ptr<Binding> make_serial_variant(Args&&... args) const {
        auto fresh = std::make_shared<Binding>();
        fresh->resource = std::make_unique<Resource>(std::forward<Args>(args)...);
        for (const auto& value : bindings_) {
            if (auto previous = value.lock(); previous && previous->resource) {
                fresh->resource->window.share_pool(previous->resource->window);
                break;
            }
        }
        return fresh;
    }

    void bind(const std::shared_ptr<Binding>& binding) {
        std::erase_if(bindings_, [](const auto& value) { return value.expired(); });
        bindings_.push_back(binding);
    }
    void clear() noexcept {
        for (auto& value : bindings_)
            if (auto binding = value.lock())
                binding->resource.reset();
        bindings_.clear();
    }

  private:
    std::vector<std::weak_ptr<Binding>> bindings_;
};

} // namespace tyloi::cuda
