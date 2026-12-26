#pragma once

#include <condition_variable>
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace tyloi::engine {
class Engine;

// Cooperating schedulers release their device work before releasing a turn.
// Requests and their state remain owned by the original scheduler while waiting.
class ExecutionGroup : public std::enable_shared_from_this<ExecutionGroup> {
  public:
    enum class Role { primary, auxiliary };
    enum class Priority { primary, auxiliary };

    class Member {
      public:
        ~Member() { group_->remove(id_); }
        Member(const Member&) = delete;
        Member& operator=(const Member&) = delete;

        void demand(bool pending) { group_->demand(id_, pending); }
        bool acquire() { return group_->acquire(id_); }
        // The caller has drained device work and returned temporary resources.
        void release() { group_->release(id_); }
        std::vector<Engine*> lenders() const { return group_->lenders(id_); }

      private:
        friend class ExecutionGroup;
        Member(std::shared_ptr<ExecutionGroup> group, std::uint64_t id) : group_(std::move(group)), id_(id) {}
        std::shared_ptr<ExecutionGroup> group_;
        std::uint64_t id_;
    };

    std::unique_ptr<Member> join(Role role, Priority priority, std::weak_ptr<std::condition_variable> wake = {},
                                 Engine* owner = nullptr) {
        auto self = shared_from_this();
        std::uint64_t id;
        {
            std::lock_guard lock(mutex_);
            id = ++next_;
            auto& entry = entries_.emplace(id, Entry{role, priority, std::move(wake)}).first->second;
            entry.owner = owner;
            entry.active = role == Role::primary;
        }
        try {
            return std::unique_ptr<Member>(new Member(std::move(self), id));
        } catch (...) {
            remove(id);
            throw;
        }
    }

  private:
    struct Entry {
        Role role;
        Priority priority;
        std::weak_ptr<std::condition_variable> wake;
        bool pending = false, active = false;
        std::uint64_t ticket = 0;
        Engine* owner = nullptr;
    };

    void notify() {
        for (const auto& [id, entry] : entries_)
            if (auto wake = entry.wake.lock())
                wake->notify_one();
    }

    std::uint64_t candidate() const {
        std::uint64_t selected = 0;
        for (const auto& [id, entry] : entries_) {
            if (entry.role != Role::auxiliary || !entry.pending)
                continue;
            if (!selected ||
                (entry.priority == Priority::auxiliary && entries_.at(selected).priority == Priority::primary) ||
                (entry.priority == entries_.at(selected).priority && entry.ticket < entries_.at(selected).ticket))
                selected = id;
        }
        return selected;
    }

    void demand(std::uint64_t id, bool pending) {
        std::lock_guard lock(mutex_);
        auto& entry = entries_.at(id);
        if (entry.pending == pending)
            return;
        entry.pending = pending;
        if (pending)
            entry.ticket = ++ticket_;
        notify();
    }

    bool acquire(std::uint64_t id) {
        std::lock_guard lock(mutex_);
        auto& entry = entries_.at(id);
        if (entry.role == Role::auxiliary && !entry.pending)
            return false;
        if (exclusive_)
            return exclusive_ == id;
        const auto selected = candidate();
        if (entry.role == Role::primary) {
            if (selected) {
                const bool primary_pending = std::any_of(entries_.begin(), entries_.end(), [](const auto& peer) {
                    return peer.second.role == Role::primary && peer.second.pending;
                });
                if (entries_.at(selected).priority == Priority::auxiliary || !primary_pending)
                    return false;
            }
        } else {
            if (!entry.pending)
                return false;
            if (selected != id)
                return false;
            for (const auto& [other, peer] : entries_) {
                if (peer.role != Role::primary)
                    continue;
                if (peer.active || (entry.priority == Priority::primary && peer.pending))
                    return false;
            }
            exclusive_ = id;
        }
        entry.active = true;
        return true;
    }

    std::vector<Engine*> lenders(std::uint64_t id) const {
        std::lock_guard lock(mutex_);
        if (exclusive_ != id)
            return {};
        std::vector<Engine*> result;
        for (const auto& [other, peer] : entries_) {
            if (peer.role != Role::primary || !peer.owner)
                continue;
            if (peer.active)
                throw std::logic_error("workspace lender has not paused");
            result.push_back(peer.owner);
        }
        return result;
    }

    void release(std::uint64_t id) {
        std::lock_guard lock(mutex_);
        auto& entry = entries_.at(id);
        if (!entry.active)
            return;
        entry.active = false;
        if (exclusive_ == id)
            exclusive_ = 0;
        notify();
    }

    void remove(std::uint64_t id) noexcept {
        std::lock_guard lock(mutex_);
        entries_.erase(id);
        if (exclusive_ == id)
            exclusive_ = 0;
        notify();
    }

    mutable std::mutex mutex_;
    std::map<std::uint64_t, Entry> entries_;
    std::uint64_t next_ = 0, ticket_ = 0, exclusive_ = 0;
};

} // namespace tyloi::engine
