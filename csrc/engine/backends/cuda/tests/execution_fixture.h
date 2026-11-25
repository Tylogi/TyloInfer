#pragma once

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/config.h"
#include "engine/memory/budget.h"
#include "engine/state/session/cache.h"
#include "engine/weights/cache/cache.h"
#include "engine/weights/memory.h"

struct TestExecution {
    tyloi::Device device{tyloi::kCUDA, mfq_current_cuda_device()};
    tyloi::cuda::Executor executor{{}, device.index};
    std::unique_ptr<tyloi::Executor::Scope> scope = executor.enter();
    tyloi::engine::SessionCache sessions{{}, {}};
    tyloi::weights::Memory memory;
    tyloi::weights::Cache weights;
    tyloi::engine::Budget budget{executor, memory, weights, sessions, device};

    TestExecution() { executor.bind_budget(&budget); }
    ~TestExecution() { executor.bind_budget(nullptr); }
};
