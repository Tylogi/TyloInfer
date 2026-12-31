#pragma once

#include "engine/executor.h"
#include "engine/residency.h"

namespace tyloi::cpu {
class Executor final : public tyloi::Executor {
  public:
    std::unique_ptr<Scope> enter() override { return std::make_unique<Scope>(); }
    std::unique_ptr<Timer> timer() override;
    std::unique_ptr<Profile> profile(const char*) override;
    std::unique_ptr<Graph> graph() override;
    std::vector<Memory> memory(std::span<const tensor::Device> devices) const override;
    void reclaim(tensor::Device device) override;
    void set_memory_limit(tensor::Device device, std::size_t bytes) override;
    Residency& residency() override { return residency_; }
    void drain() override { residency_.drain(); }
    void clear() override {
        drain();
        residency_.reset();
    }

  private:
    Residency residency_;
    std::size_t limit_ = 0;
};
} // namespace tyloi::cpu
