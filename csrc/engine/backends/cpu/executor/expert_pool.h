#pragma once
#include "engine/backends/cpu/native/host_parallel.h"
#include "engine/backends/cpu/native/topology.h"
#include <cstdint>
#include <functional>
#include <memory>

namespace tyloi::cpu {

// Each projection contributes rows to one batch on MFQ's persistent workers.
class ExpertPool {
public:
    explicit ExpertPool(int workers = 0, bool pin = true);
    ~ExpertPool();
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;
    void rows(std::int64_t count,
              const std::function<void(std::int64_t, std::int64_t)>& callback,
              tyloi::HostParallelProfile* profile=nullptr, bool pin_caller=true);
    int participants() const { return participants_; }
private:
    CpuTopology topology_;
    int participants_ = 1;
    bool pin_ = true;
    std::unique_ptr<tyloi::HostParallelPool> pool_;
};
ExpertPool& expert_pool();
} // namespace tyloi::cpu
