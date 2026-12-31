#include "engine/generation/step.h"
#include "engine/ops/ops.h"
#include "engine/state/recurrent/state.h"

#include <iostream>
#include <stdexcept>

namespace {
using tyloi::state::Recurrent;
using tyloi::tensor::Tensor;

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class F> void rejects(F run, const char* message) {
    bool rejected = false;
    try {
        run();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, message);
}

void set(Recurrent::State& state, float convolution, float recurrent) {
    tyloi::ops::fill(state.convolution, convolution);
    tyloi::ops::fill(state.recurrent, recurrent);
}

bool values(const Recurrent::State& state, float convolution, float recurrent) {
    const auto scalar = [](const tyloi::tensor::Tensor& tensor) { return tensor.dense().data_ptr<float>()[0]; };
    return scalar(state.convolution) == convolution && scalar(state.recurrent) == recurrent;
}

Recurrent make_state() {
    using namespace tyloi;
    const auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    Recurrent state;
    state.view() = {ops::zeros({1, 2, 1}, options), ops::zeros({1, 1, 2, 2}, options), false};
    set(state.view(), 1, 2);
    return state;
}

void accept_and_rewind() {
    auto state = make_state();
    state.begin(4, 1, 5);
    set(state.view(), 7, 8);
    rejects([&] { state.snapshot(); }, "uncommitted recurrent state was exportable");
    rejects([&] { state.rewind(4); }, "rewind accepted position before confirmed rows");
    rejects([&] { state.rewind(9); }, "rewind accepted the unverified window end");
    check(state.pending() && values(state.view(), 7, 8), "invalid rollback changed the live state");
    check(state.rewind(7) == 3 && values(state.view(), 1, 2), "replay did not restore its checkpoint");
    check(state.pending() && values(state.checkpoint().state, 1, 2), "replay dropped its rollback owner");
    set(state.view(), 3, 4);
    state.commit();
    check(!state.pending() && values(state.snapshot(), 3, 4), "commit did not publish retained rows");
    rejects([&] { state.checkpoint(); }, "commit kept a stale replay checkpoint");
}

void replay_failure() {
    auto state = make_state();
    auto copied = state.snapshot();
    state.begin(3, 1, 4, copied);
    check(state.checkpoint().state.convolution.dense().data_ptr() == copied.convolution.dense().data_ptr(),
          "prebuilt checkpoints were copied instead of being retained");
    set(state.view(), 6, 7);
    check(state.rewind(5) == 2, "rollback returned the wrong accepted span");
    set(state.view(), 8, 9);
    state.abort();
    check(!state.pending() && values(state.view(), 1, 2), "failed replay did not restore committed state");
    check(values(copied, 1, 2), "replay modified the prebuilt checkpoint");
    state.abort();
    auto incompatible = state.snapshot();
    incompatible.transposed = true;
    rejects([&] { state.begin(3, 1, 4, incompatible); }, "incompatible recurrent layout accepted");
    check(!state.pending() && values(state.view(), 1, 2), "invalid checkpoint modified the live state");
}

void teardown_failure() {
    int releases = 0;
    std::exception_ptr failure;
    {
        tyloi::engine::ExecutionCleanup cleanup{failure, [&] {
                                                    ++releases;
                                                    throw std::runtime_error("teardown failed");
                                                }};
        rejects([&] { cleanup.finish(); }, "explicit release swallowed its error");
    }
    check(releases == 1 && bool(failure), "resource was freed twice or lost its failure");
    releases = 0;
    failure = {};
    {
        tyloi::engine::ExecutionCleanup cleanup{failure, [&] {
                                                    ++releases;
                                                    throw std::runtime_error("destruction failed");
                                                }};
    }
    check(releases == 1 && bool(failure), "destruction failed to preserve its cleanup error");
}
} // namespace

int main() try {
    accept_and_rewind();
    replay_failure();
    teardown_failure();
    std::cout << "Speculative recurrent commit, failed replay and cleanup checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
