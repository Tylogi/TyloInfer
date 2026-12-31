#pragma once
#include "engine/residency.h"

#include "engine/executor.h"

namespace tyloi::metal {

class Stream;

class Executor final : public tyloi::Executor {
  public:
    explicit Executor(std::shared_ptr<Stream> stream);
    ~Executor() override = default;
    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;

    std::unique_ptr<tyloi::Executor::Scope> enter() override;
    std::unique_ptr<tyloi::Executor::Timer> timer() override;
    std::unique_ptr<tyloi::Executor::Profile> profile(const char* name) override;
    std::unique_ptr<tyloi::Executor::Graph> graph() override;
    void submit(std::span<const tensor::Tensor> outputs) override;
    std::vector<tyloi::Executor::Memory> memory(std::span<const tensor::Device> devices) const override;
    void reclaim(tensor::Device device) override;
    void set_memory_limit(tensor::Device device, std::size_t bytes) override;
    Residency& residency() override { return residency_; }
    void drain() override;
    void clear() override;
    void bind_budget(engine::Budget* budget) override { budget_ = budget; }
    engine::Budget* budget() const noexcept { return budget_; }

    Stream& stream() const noexcept { return *stream_; }
    static Executor& current();

  private:
    void require_current(const char* operation) const;
    std::shared_ptr<Stream> stream_;
    engine::Budget* budget_ = nullptr;
    Residency residency_;
};

} // namespace tyloi::metal
