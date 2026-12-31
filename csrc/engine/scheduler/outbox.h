#pragma once

#include "engine/requests/result.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace tyloi::engine {

class Scheduler;

class Output {
  public:
    std::vector<EngineEvent> wait();
    std::vector<EngineEvent> wait_for(std::chrono::milliseconds timeout);
    bool done() const;

  private:
    friend class Scheduler;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<EngineEvent> events_;
    std::size_t bytes_ = 0;
    bool terminal_ = false;
    std::shared_ptr<std::condition_variable> wake_;
};

} // namespace tyloi::engine
