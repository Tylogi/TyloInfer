#pragma once

#include "engine/backends/cuda/executor/executor.h"
#include "engine/budget.h"
#include "engine/models/session/snapshot.h"
#include "engine/state/session/sessions.h"
#include "engine/residency.h"
#include "engine/weights/memory.h"

namespace qsa_ram_runtime {

struct RecordingSessions final : tyloi::state::Sessions {
    std::vector<std::size_t> reservations;
    bool persistent_prefix_enabled() const noexcept override { return false; }
    tyloi::state::SessionRestore restore_matching(tyloi::models::State&, const RestoreSnapshot&, tyloi::models::Mtp*,
                                                  const std::string&, const std::vector<std::int64_t>&, std::size_t,
                                                  const std::string&, const std::function<void()>&,
                                                  std::span<const tyloi::MediaSpan>) override {
        return {};
    }
    void store(const std::string&, TextSessionState) override {}
    tyloi::engine::SessionResult control(const tyloi::engine::SessionCommand&) override { return {}; }
    std::vector<std::pair<std::string, double>> metrics() const override { return {}; }
    std::map<int, std::size_t> device_hot_bytes() const override { return {}; }
    std::uint64_t trim_hot(std::uint64_t) override { return 0; }
    void reserve_ram(std::uint64_t bytes) override { reservations.push_back(bytes); }
};

struct BoundBudget {
    tyloi::cuda::Executor& executor = tyloi::cuda::Executor::current();
    RecordingSessions sessions;
    tyloi::weights::Memory memory;
    tyloi::Residency& weights = executor.residency();
    tyloi::engine::Budget budget{executor, memory, sessions,
                                 tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device())};

    BoundBudget() { executor.bind_budget(&budget); }
    ~BoundBudget() { executor.bind_budget(nullptr); }
};

} // namespace qsa_ram_runtime
