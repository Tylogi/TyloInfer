#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <typeindex>

namespace tyloi::cuda {

// Prepared operator metadata follows its weight owner. The executor drains
// consumers before clearing resources; captured graphs retain their own lease.
class OperatorResources {
  public:
    template <class T, class Factory>
    std::shared_ptr<T> get(const std::shared_ptr<const void>& owner, int device, Factory create) {
        std::lock_guard lock(mutex_);
        auto found = values_.find(owner);
        if (found == values_.end()) {
            for (auto it = values_.begin(); it != values_.end();)
                if (it->first.expired())
                    it = values_.erase(it);
                else
                    ++it;
            found = values_.try_emplace(owner).first;
        }
        auto& value = found->second[{std::type_index(typeid(T)), device}];
        if (!value)
            value = create();
        return std::static_pointer_cast<T>(value);
    }

    void clear() {
        std::lock_guard lock(mutex_);
        values_.clear();
    }

  private:
    std::mutex mutex_;
    std::map<std::weak_ptr<const void>, std::map<std::pair<std::type_index, int>, std::shared_ptr<void>>,
             std::owner_less<std::weak_ptr<const void>>>
        values_;
};

} // namespace tyloi::cuda
