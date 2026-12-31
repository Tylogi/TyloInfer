#pragma once

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/config.h"
#include "engine/budget.h"
#include "engine/state/session/cache.h"
#include "engine/residency.h"
#include "engine/weights/memory.h"

struct TestExecution {
    tyloi::tensor::Device device{tyloi::tensor::kCUDA, mfq_current_cuda_device()};
    tyloi::cuda::Executor executor{{}, device.index};
    std::unique_ptr<tyloi::Executor::Scope> scope = executor.enter();
    tyloi::engine::SessionCache sessions{{}, {}};
    tyloi::weights::Memory memory;
    tyloi::Residency& weights = executor.residency();
    tyloi::engine::Budget budget{executor, memory, sessions, device};

    TestExecution() { executor.bind_budget(&budget); }
    ~TestExecution() { executor.bind_budget(nullptr); }
};
