#pragma once

#include "engine/engine.h"

#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <memory>

namespace tyloi {
class InstanceSnapshot;
class LoadEvent;
class LoadSpec;
} // namespace tyloi

namespace tyloi::worker {

struct PreparedMedia {
    std::string handle, mime_type, data;
};

class Runtime {
  public:
    Runtime(const LoadSpec&, std::function<bool(const LoadEvent&)> emit);
    ~Runtime();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    const engine::ScheduledEngine& engine() const;
    const engine::ScheduledEngine& decisions() const;
    const LoadSpec& spec() const;
    const InstanceSnapshot& ready() const;
    void store_media(PreparedMedia media);
    std::shared_ptr<const PreparedMedia> find_media(std::string_view handle) const;
    void stop();

  private:
    mutable std::mutex media_mutex_;
    std::deque<std::shared_ptr<const PreparedMedia>> media_;
    std::size_t media_bytes_ = 0;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::worker
