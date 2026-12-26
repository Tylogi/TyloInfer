#pragma once

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda {

// A cohort owns stable request backing. Width variants and inactive cohorts
// survive scheduling changes; explicit memory admission evicts the oldest one.
template <class Buffers, class Request, class Checkpoint> class BatchGraphCache : public Buffers {
  public:
    struct Variant {
        Buffers buffers;
        std::unique_ptr<DecodeWindow> window;
        std::uint64_t used = 0;
    };
    std::unique_ptr<DecodeWindow> window;
    std::map<std::vector<int>, Variant> variants;
    std::vector<int> signature;
    std::vector<Request*> requests;
    std::vector<std::int64_t> capacities;
    std::vector<DenseTensor> position_storage;
    std::vector<std::vector<Checkpoint>> shared_checkpoints;

    DecodeWindow* find(const std::vector<int>& key) const {
        if (key == signature)
            return window.get();
        const auto found = variants.find(key);
        return found == variants.end() ? nullptr : found->second.window.get();
    }
    void protect(const std::vector<int>& key) { protected_ = key; }
    void select(const std::vector<int>& key, bool rebuild) {
        auto& buffers = static_cast<Buffers&>(*this);
        if (key != signature && window)
            variants.insert_or_assign(signature, Variant{std::move(buffers), std::move(window), ++clock_});
        if (rebuild) {
            variants.erase(key);
            auto fresh = std::make_unique<DecodeWindow>(timings_, true);
            if (auto* previous = shared_window())
                fresh->share_pool(*previous);
            window = std::move(fresh);
            buffers = {};
        } else if (!window) {
            auto entry = variants.extract(key);
            if (entry.empty())
                throw std::logic_error("batch graph variant was retired");
            window = std::move(entry.mapped().window);
            buffers = std::move(entry.mapped().buffers);
        }
        signature = key;
        protected_ = key;
        if (rebuild)
            trace("build");
    }
    void activate(const std::vector<Request*>& rows) {
        if (requests == rows)
            return;
        protected_.clear();
        if (!requests.empty()) {
            auto key = requests;
            held_.insert_or_assign(std::move(key), save());
        }
        if (auto entry = held_.extract(rows); !entry.empty()) {
            restore(std::move(entry.mapped()));
            trace("restore");
        } else {
            requests = rows;
            trace("new_cohort");
        }
    }
    bool contains(Request* request) const {
        const auto has = [request](const auto& rows) { return std::ranges::find(rows, request) != rows.end(); };
        if (has(requests))
            return true;
        return std::ranges::any_of(held_, [&](const auto& item) { return has(item.first); });
    }
    void forget(Request* request) {
        trace("forget");
        std::erase_if(
            held_, [request](const auto& item) { return std::ranges::find(item.first, request) != item.first.end(); });
        if (std::ranges::find(requests, request) != requests.end()) {
            drop_windows();
            requests.clear();
        }
    }
    template <class Visit> void each_request(Visit visit) const {
        std::vector<Request*> seen;
        const auto rows = [&](const auto& values) {
            for (auto* value : values)
                if (std::ranges::find(seen, value) == seen.end()) {
                    seen.push_back(value);
                    visit(*value);
                }
        };
        rows(requests);
        for (const auto& [key, value] : held_)
            rows(key);
    }
    bool evict_oldest() {
        auto group = held_.end();
        auto variant = variants.end();
        std::uint64_t oldest = UINT64_MAX;
        for (auto it = held_.begin(); it != held_.end(); ++it)
            if (it->second.used < oldest) {
                oldest = it->second.used;
                group = it;
            }
        for (auto it = variants.begin(); it != variants.end(); ++it)
            if (it->first != protected_ && it->second.used < oldest) {
                oldest = it->second.used;
                variant = it;
                group = held_.end();
            }
        if (group != held_.end()) {
            trace("evict_cohort");
            held_.erase(group);
            return true;
        }
        if (variant != variants.end()) {
            trace("evict_width");
            variants.erase(variant);
            // Live variants own their checkpoints. Release the growth cache's
            // extra references so evicting the last verifier frees its backing.
            shared_checkpoints.clear();
            return true;
        }
        return false;
    }
    void drop_programs() {
        trace("drop_programs");
        window.reset();
        variants.clear();
        signature.clear();
        shared_checkpoints.clear();
        protected_.clear();
        static_cast<Buffers&>(*this) = {};
    }
    void drop_windows() {
        drop_programs();
        capacities.clear();
        position_storage.clear();
    }
    void drop_all() {
        trace("drop_all");
        held_.clear();
        drop_windows();
        requests.clear();
    }
    explicit BatchGraphCache(bool timings) : timings_(timings) {}

  private:
    void trace(const char* action) const {
        if (!env_flag("TYLOINFER_TRACE_NATIVE_CUDA_GRAPH", false))
            return;
        std::fprintf(stderr, "runtime_batch_graph_cache action=%s rows=%zu cohorts=%zu variants=%zu signature=", action,
                     requests.size(), held_.size(), variants.size());
        for (auto value : signature)
            std::fprintf(stderr, "%d,", value);
        std::fputc('\n', stderr);
    }
    struct Group {
        Buffers buffers;
        std::unique_ptr<DecodeWindow> window;
        std::map<std::vector<int>, Variant> variants;
        std::vector<int> signature;
        std::vector<Request*> requests;
        std::vector<std::int64_t> capacities;
        std::vector<DenseTensor> position_storage;
        std::vector<std::vector<Checkpoint>> checkpoints;
        std::uint64_t used;
    };
    Group save() {
        Group value{std::move(static_cast<Buffers&>(*this)),
                    std::move(window),
                    std::move(variants),
                    std::move(signature),
                    std::move(requests),
                    std::move(capacities),
                    std::move(position_storage),
                    std::move(shared_checkpoints),
                    ++clock_};
        static_cast<Buffers&>(*this) = {};
        signature.clear();
        requests.clear();
        capacities.clear();
        variants.clear();
        position_storage.clear();
        shared_checkpoints.clear();
        return value;
    }
    void restore(Group value) {
        static_cast<Buffers&>(*this) = std::move(value.buffers);
        window = std::move(value.window);
        variants = std::move(value.variants);
        signature = std::move(value.signature);
        requests = std::move(value.requests);
        capacities = std::move(value.capacities);
        position_storage = std::move(value.position_storage);
        shared_checkpoints = std::move(value.checkpoints);
    }
    DecodeWindow* shared_window() const {
        if (window)
            return window.get();
        for (const auto& [key, value] : variants)
            if (value.window)
                return value.window.get();
        for (const auto& [key, value] : held_) {
            if (value.window)
                return value.window.get();
            for (const auto& [width, variant] : value.variants)
                if (variant.window)
                    return variant.window.get();
        }
        return nullptr;
    }
    std::map<std::vector<Request*>, Group> held_;
    std::vector<int> protected_;
    std::uint64_t clock_ = 0;
    bool timings_;
};

} // namespace tyloi::cuda
