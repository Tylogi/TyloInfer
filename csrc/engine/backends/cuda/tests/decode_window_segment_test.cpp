
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/state/kv/view.h"
#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {
void test_ring_resize() {
    using namespace tyloi;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    auto ring = state::allocate_kv(1, 2, 7, 1, true, device, tyloi::tensor::kFloat32);
    auto host = cuda::empty({1, 2, 7, 1},
                            tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
    for (int head = 0; head < 2; ++head)
        for (int row = 0; row < 7; ++row)
            host.data_ptr<float>()[head * 7 + row] = float(1 + head * 16 + row);
    const auto key_input = host.to(device);
    ring.physical_key.dense().copy_(key_input);
    ring.physical_value.dense().copy_(key_input * -1);
    const auto compact = state::resize_ring_kv(ring, 5, 16, 4);
    const auto grown = state::resize_ring_kv(compact, 9, 16, 4);
    for (const auto* state : {&compact, &grown}) {
        const auto size = state->physical_key.size(2);
        const auto key = state->physical_key.dense().to(tyloi::tensor::kCPU);
        const auto value = state->physical_value.dense().to(tyloi::tensor::kCPU);
        for (int head = 0; head < 2; ++head)
            for (int row = 12; row < 16; ++row) {
                const auto slot = head * size + row % size;
                const auto expected = float(1 + head * 16 + row % 7);
                if (key.data_ptr<float>()[slot] != expected || value.data_ptr<float>()[slot] != -expected)
                    throw std::runtime_error("ring resize changed wrapped KV rows");
            }
    }
    if (ring.physical_key.size(2) != 7 || compact.physical_key.size(2) != 5 || grown.physical_key.size(2) != 9)
        throw std::runtime_error("ring resize changed source capacity");
    auto appended = compact;
    const auto key_address = appended.physical_key.dense().data_ptr();
    const auto value_address = appended.physical_value.dense().data_ptr();
    state::RingKvAppend append;
    append.preserve(appended, 5);
    appended = state::resize_ring_kv(appended, 9, 16, 4);
    for (int row = 16; row < 20; ++row) {
        appended.physical_key.dense().select(2, row % 9).fill_(float(row));
        appended.physical_value.dense().select(2, row % 9).fill_(float(-row));
    }
    append.finish(20);
    if (appended.physical_key.dense().data_ptr() != key_address ||
        appended.physical_value.dense().data_ptr() != value_address)
        throw std::runtime_error("append replaced retained ring addresses");
    const auto final_key = appended.physical_key.dense().to(tyloi::tensor::kCPU);
    const auto final_value = appended.physical_value.dense().to(tyloi::tensor::kCPU);
    for (int head = 0; head < 2; ++head)
        for (int row = 16; row < 20; ++row) {
            const auto slot = head * 5 + row % 5;
            if (final_key.data_ptr<float>()[slot] != float(row) || final_value.data_ptr<float>()[slot] != float(-row))
                throw std::runtime_error("append lost the new ring tail");
        }
}

void test_capture_state_snapshots() {
    using namespace tyloi;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    const auto options = tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kFloat32);
    for (const bool on_device : {false, true}) {
        tyloi::tensor::Tensor state = cuda::full({31}, 1.25f, options);
        tyloi::tensor::Tensor second = cuda::full({17}, -3.5f, options);
        const auto original = state.dense().data_ptr();
        const auto other = second.dense().data_ptr();
        cuda::GraphStateSnapshots snapshots;
        snapshots.add(state);
        snapshots.add(second);
        auto placement = snapshots.request();
        if (placement.phase != GraphPhase::snapshot || !placement.prepared || placement.growth.size() != 1 ||
            placement.growth.front() != std::pair{device, state.nbytes() + second.nbytes()})
            throw std::runtime_error("capture snapshot did not aggregate backing bytes");
        *placement.prepared = on_device;
        snapshots.save();
        for (const float modified : {19.f, -7.f}) {
            state.dense().fill_(modified);
            second.dense().fill_(modified);
            snapshots.restore();
            if (state.dense().data_ptr() != original || second.dense().data_ptr() != other ||
                state.dense().select(0, 30).item<float>() != 1.25f ||
                second.dense().select(0, 16).item<float>() != -3.5f)
                throw std::runtime_error("capture snapshot changed state contents or addresses");
        }
        snapshots.clear();
        state.dense().fill_(6.f);
        snapshots.restore();
        if (!snapshots.empty() || state.dense().select(0, 30).item<float>() != 6.f)
            throw std::runtime_error("released capture snapshot restored stale state");
    }
}

void test_reusable_capture_sizes() {
    using namespace tyloi;
    cuda::DecodeStream stream;
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    const auto run = [&](std::int64_t key, std::int64_t width, float value, bool reject_hint = false,
                         bool host_work = false, cuda::SideBranch* branch = nullptr, cudaStream_t retired = nullptr,
                         std::unique_ptr<cuda::DecodeWindow>* previous = nullptr, std::size_t upload_bytes = 0) {
        auto scope = stream.enter();
        auto owner = std::make_unique<cuda::DecodeWindow>(false);
        auto& window = *owner;
        auto input = cuda::full({width}, value, options);
        auto output = cuda::zeros({1}, options);
        constexpr float initial_state = 37.f;
        auto state = cuda::full({1}, initial_state, options);
        auto snapshot = state.clone();
        const std::weak_ptr<tyloi::tensor::TensorStorage> snapshot_storage = snapshot.storage();
        const auto capture_stream = mfq_current_cuda_stream();
        const std::array layout{key};
        int passes = 0;
        int host_calls = 0;
        int record_boundaries = 0, discovery_boundaries = 0;
        int warm_passes = 0, strict_passes = 0, recorded_passes = 0;
        int restores = 0, released_restores = 0, releases = 0;
        bool used_plan = false;
        bool recorded = false;
        auto capture = cuda::record_batch_forward(
            window, stream, scope, recorded,
            [&] {
                ++passes;
                cudaStreamCaptureStatus status;
                TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(capture_stream, &status));
                if (status == cudaStreamCaptureStatusActive) {
                    ++recorded_passes;
                    if (releases != 1 || snapshot.defined() || !snapshot_storage.expired())
                        throw std::runtime_error("formal recording retained the restored warmup snapshot");
                } else {
                    ++warm_passes;
                    strict_passes += cuda::GraphAllocationPlan::warming() != nullptr;
                    if (releases || !snapshot.defined() || state.item<float>() != initial_state)
                        throw std::runtime_error("capture warmup did not restore the recurrent state");
                }
                auto scratch = [&] {
                    if (!branch)
                        return input + 2.f;
                    auto pool = branch->pool();
                    window.prepare_branch_stream(branch->stream(), pool);
                    branch->retain_pool(pool);
                    cuda::SideBranch::Scope fork(*branch, cuda::current_stream());
                    auto value = fork.submit([&](const auto&) { return input + 2.f; });
                    fork.join(value);
                    return value;
                }();
                output.copy_(scratch.narrow(0, 0, 1));
                state.add_(scratch.narrow(0, 0, 1));
                if (host_work)
                    window.host_barrier([&] { ++host_calls; });
            },
            [&] {
                if (snapshot.defined()) {
                    state.copy_(snapshot);
                    ++restores;
                } else
                    ++released_restores;
            },
            layout, {},
            [&] {
                cudaStreamCaptureStatus status;
                TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(capture_stream, &status));
                if (scope || cuda::DecodeWindow::recording() || cuda::GraphAllocationPlan::current() ||
                    cuda::GraphAllocationPlan::warming() || status != cudaStreamCaptureStatusNone || !strict_passes ||
                    restores != warm_passes || ++releases != 1)
                    throw std::runtime_error("warmup snapshot released outside the paused recording boundary");
                snapshot = {};
                if (!snapshot_storage.expired())
                    throw std::runtime_error("capture retained an owner of the released warmup snapshot");
            },
            upload_bytes);
        while (auto step = capture.next())
            if (step.graph) {
                if (step.graph->phase == GraphPhase::before_discovery) {
                    cudaStreamCaptureStatus status;
                    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(capture_stream, &status));
                    if (scope || passes || step.graph->prepared || cuda::DecodeWindow::recording() ||
                        cuda::GraphAllocationPlan::current() || cuda::GraphAllocationPlan::warming() ||
                        status != cudaStreamCaptureStatusNone || !snapshot.defined() || snapshot_storage.expired())
                        throw std::runtime_error("discovery reclamation did not pause before executing warmup");
                    if (upload_bytes) {
                        const auto& growth = step.graph->growth;
                        if (growth.size() != 2 || growth[0].second != upload_bytes ||
                            growth[1].second != upload_bytes || !growth[0].first.is_cuda() ||
                            !growth[1].first.is_cpu() || window.routed_upload_growth(upload_bytes) != upload_bytes)
                            throw std::runtime_error("upload packet allocated before its combined admission");
                    } else if (!step.graph->growth.empty()) {
                        throw std::runtime_error("capture without an upload requested packet storage");
                    }
                    ++discovery_boundaries;
                }
                if (step.graph->phase == GraphPhase::before_recording) {
                    if (step.graph->prepared || !passes)
                        throw std::runtime_error("batch graph reported its recording boundary before warmup");
                    if (releases != 1 || !snapshot_storage.expired())
                        throw std::runtime_error("recording boundary yielded before releasing restored state");
                    ++record_boundaries;
                } else if (releases || !snapshot.defined()) {
                    throw std::runtime_error("capture admission released state before warmup validation");
                }
                if (step.graph->prepared) {
                    used_plan = true;
                    if (previous)
                        previous->reset();
                    *step.graph->prepared = !reject_hint;
                }
            }
        if (discovery_boundaries != 1 || record_boundaries != 1)
            throw std::runtime_error("batch graph omitted a discovery or recording boundary");
        if (upload_bytes && window.routed_upload_growth(upload_bytes))
            throw std::runtime_error("admitted upload packet was not allocated before recording");
        if (releases != 1 || recorded_passes != 1 || released_restores != 1 || restores != warm_passes ||
            !strict_passes || state.item<float>() != initial_state)
            throw std::runtime_error("recording consumed state or repeated snapshot restoration after release");
        if (retired && cuda::default_context()->has_graph_pool(retired))
            throw std::runtime_error("discarded capture sizes retained an unused stream pool");
        window.run();
        if (output.item<float>() != value + 2.f)
            throw std::runtime_error("reused capture sizes changed the live inputs");
        if (host_calls != int(host_work))
            throw std::runtime_error("reused capture sizes changed host service");
        float expected_state = initial_state + value + 2.f;
        if (state.item<float>() != expected_state)
            throw std::runtime_error("first replay started from an unrestored warmup state");
        for (float next : {value + 4.f, -value}) {
            input.fill_(next);
            window.run();
            expected_state += next + 2.f;
            if (output.item<float>() != next + 2.f || state.item<float>() != expected_state)
                throw std::runtime_error("changing-input replay reused or restored a released snapshot");
        }
        if (host_calls != 3 * int(host_work) || releases != 1 || released_restores != 1)
            throw std::runtime_error("replay changed host service or the restored-state callback lifetime");
        if (previous && !used_plan)
            *previous = std::move(owner);
        return std::pair{used_plan, passes};
    };
    const auto cold = run(1, 128, 3.f);
    const auto reused = run(1, 128, 5.f);
    const auto changed = run(1, 8192, 7.f);
    const auto updated = run(1, 8192, 11.f);
    const auto unrelated = run(2, 8192, 13.f);
    const auto rejected = run(1, 128, 15.f, true);
    (void)run(7, 128, 29.f, false, false, nullptr, nullptr, nullptr, 65536);
    const auto host_cold = run(3, 128, 17.f, false, true);
    const auto host_reused = run(3, 128, 19.f, false, true);
    auto branch = std::make_unique<cuda::SideBranch>(mfq_current_cuda_device());
    const auto branch_cold = run(4, 128, 21.f, false, false, branch.get());
    const auto branch_reused = run(4, 128, 23.f, false, false, branch.get());
    const auto branch_changed = run(4, 128, 25.f, false, false, nullptr, branch->stream().stream());
    const auto old_branch = run(5, 128, 27.f, false, false, branch.get());
    branch = std::make_unique<cuda::SideBranch>(mfq_current_cuda_device());
    const auto branch_expired = run(5, 128, 29.f, false, false, branch.get());
    std::unique_ptr<cuda::DecodeWindow> previous;
    const auto retained = run(6, 128, 31.f, false, false, branch.get(), nullptr, &previous);
    const auto replaced = run(6, 128, 33.f, false, false, branch.get(), nullptr, &previous);
    if (cold.first || !reused.first || reused.second >= cold.second || !changed.first ||
        changed.second <= reused.second || !updated.first || updated.second >= changed.second || unrelated.first ||
        !rejected.first || rejected.second < cold.second || host_cold.first || !host_reused.first ||
        host_reused.second != host_cold.second - 1 || host_reused.second != 2 || branch_cold.first ||
        !branch_reused.first || branch_reused.second != 2 || !branch_changed.first ||
        branch_changed.second < cold.second || old_branch.first || branch_expired.first ||
        branch_expired.second != branch_cold.second || retained.first || !replaced.first || replaced.second != 2 ||
        previous)
        throw std::runtime_error("capture size cache failed to reuse or rediscover its plan");
}

void test_batch_position_history() {
    using namespace tyloi;
    cuda::DecodeStream stream;
    auto scope = stream.enter();
    cuda::DecodeWindow window(false);
    cuda::BatchDecodeInputs inputs;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    inputs.allocate(window, device, 3, true);
    if (!inputs.writes_position_history())
        return;
    const auto positions = inputs.tensor().dense().select(0, 1);
    const auto first = positions.narrow(0, 0, 2);
    const auto other = positions.narrow(0, 2, 1);
    tyloi::tensor::DenseTensor left, right, left_storage, right_storage;
    const auto stage = [&](std::int64_t base) {
        for (int i = 0; i < 3; ++i)
            inputs.set(i, i + 20, base + 3 * i, base - i);
        left = inputs.append_positions(0, left, first, left_storage, 4096);
        right = inputs.append_positions(2, right, other, right_storage, 4096);
        inputs.upload();
    };
    stage(8);
    auto output = cuda::empty({3}, positions.options());
    bool recorded = false;
    auto record = cuda::record_batch_forward(window, stream, scope, recorded, [&] { output.copy_(positions); }, [] {});
    while (record.next()) {
    }
    window.run();
    left = left.narrow(0, 0, 1);
    stage(25);
    window.run();
    const auto check = [](const tyloi::tensor::DenseTensor& value, std::span<const std::int64_t> expected) {
        const auto host = value.to(tyloi::tensor::kCPU);
        if (host.numel() != std::int64_t(expected.size()) ||
            !std::equal(expected.begin(), expected.end(), host.data_ptr<std::int64_t>()))
            throw std::runtime_error("batch position replay changed the committed history");
    };
    check(output, std::array<std::int64_t, 3>{25, 28, 31});
    check(left, std::array<std::int64_t, 3>{8, 25, 28});
    check(right, std::array<std::int64_t, 2>{14, 31});
}

void test_borrowed_graph_storage() {
    using namespace tyloi;
    cuda::DecodeWindow window(false);
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    const auto storage = cuda::zeros({4, 4}, options);
    const auto first = storage.narrow(0, 0, 2);
    const auto same = storage.narrow(0, 0, 2);
    const auto shifted = storage.narrow(0, 1, 2);
    const auto transposed = storage.transpose(0, 1);
    const std::array<const tyloi::tensor::DenseTensor*, 2> saved{&first, &storage};
    const std::array<const tyloi::tensor::DenseTensor*, 2> equivalent{&same, &storage};
    const std::array<const tyloi::tensor::DenseTensor*, 2> different_address{&shifted, &storage};
    const std::array<const tyloi::tensor::DenseTensor*, 2> different_stride{&first, &transposed};
    const std::array<tyloi::tensor::Tensor, 1> owners{cuda::zeros({1}, options)};
    window.retain(saved, owners);
    if (!window.matches(equivalent, owners) || window.matches(different_address, owners) ||
        window.matches(different_stride, owners) || window.matches(saved, {}))
        throw std::runtime_error("borrowed graph storage changed address or layout checks");
}

void test_batch_capture_restores_after_abort() {
    using namespace tyloi;
    cuda::DecodeStream stream;
    auto scope = stream.enter();
    cuda::DecodeWindow window(false);
    auto value =
        cuda::zeros({1}, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32));
    bool recorded = false;
    bool failed = false;
    struct CaptureFailure {};
    auto capture = cuda::record_batch_forward(
        window, stream, scope, recorded,
        [&] {
            value.fill_(1.f);
            window.host_barrier([] {});
            cudaStreamCaptureStatus status;
            if (cudaStreamIsCapturing(mfq_current_cuda_stream(), &status) != cudaSuccess)
                throw std::runtime_error("failed to query CUDA capture status");
            if (status == cudaStreamCaptureStatusActive) {
                failed = true;
                throw CaptureFailure{};
            }
        },
        [&] { value.fill_(failed ? 9.f : 2.f); });
    try {
        while (capture.next()) {
        }
    } catch (const CaptureFailure&) {
        if (window.valid() || value.item<float>() != 9.f)
            throw std::runtime_error("failed batch graph captured its state restoration");
        return;
    }
    throw std::runtime_error("batch graph did not reach its failing record pass");
}

void test_batch_capture_keeps_snapshot_after_warmup_failure() {
    using namespace tyloi;
    cuda::DecodeStream stream;
    auto scope = stream.enter();
    auto window = std::make_unique<cuda::DecodeWindow>(false);
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    constexpr float initial_state = 19.f;
    auto state = cuda::full({1}, initial_state, options);
    auto snapshot = state.clone();
    const std::weak_ptr<tyloi::tensor::TensorStorage> snapshot_storage = snapshot.storage();
    auto input = cuda::full({1}, 3.f, options);
    auto output = cuda::zeros({1}, options);
    const std::array<std::int64_t, 1> layout{1};
    bool recorded = false, inject_failure = true, failed = false;
    int warm_passes = 0, strict_passes = 0, restores = 0, releases = 0;
    struct WarmupFailure {};
    const auto forward = [&] {
        cudaStreamCaptureStatus status;
        TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(mfq_current_cuda_stream(), &status));
        if (status != cudaStreamCaptureStatusActive) {
            ++warm_passes;
            strict_passes += cuda::GraphAllocationPlan::warming() != nullptr;
            if (!snapshot.defined() || state.item<float>() != initial_state)
                throw std::runtime_error("warmup retry used state changed by its failed predecessor");
        } else if (releases != 1 || !snapshot_storage.expired()) {
            throw std::runtime_error("recovered capture retained its warmup snapshot");
        }
        auto scratch = input + 2.f;
        state.add_(scratch);
        output.copy_(state);
        if (inject_failure && cuda::GraphAllocationPlan::warming()) {
            inject_failure = false;
            throw WarmupFailure{};
        }
    };
    const auto restore = [&] {
        if (snapshot.defined()) {
            state.copy_(snapshot);
            ++restores;
        }
    };
    const auto release = [&] {
        if (scope || cuda::DecodeWindow::recording() || !strict_passes || restores != warm_passes || ++releases != 1)
            throw std::runtime_error("warmup failure changed the restored-state release boundary");
        snapshot = {};
        if (!snapshot_storage.expired())
            throw std::runtime_error("recovered recording retained the warmup state owner");
    };
    try {
        auto capture =
            cuda::record_batch_forward(*window, stream, scope, recorded, forward, restore, layout, {}, release);
        while (capture.next()) {
        }
    } catch (const WarmupFailure&) {
        failed = true;
    }
    if (!failed || window->valid() || releases || !snapshot.defined() || snapshot_storage.expired() || !strict_passes ||
        restores != warm_passes || state.item<float>() != initial_state)
        throw std::runtime_error("failed strict warmup released its snapshot or left modified GPU state");

    // A failed recording is discarded; the live recurrent state and its snapshot
    // remain usable for a new window on the same request stream.
    window = std::make_unique<cuda::DecodeWindow>(false);
    auto capture = cuda::record_batch_forward(*window, stream, scope, recorded, forward, restore, layout, {}, release);
    while (auto step = capture.next()) {
        if (step.graph && step.graph->phase == GraphPhase::before_recording &&
            (releases != 1 || !snapshot_storage.expired()))
            throw std::runtime_error("recovered recording yielded before releasing its restored state");
    }
    if (!window->valid() || releases != 1 || state.item<float>() != initial_state)
        throw std::runtime_error("strict-warmup recovery changed the initial replay state");
    float expected = initial_state;
    for (float value : {1.f, 4.f, -2.f}) {
        input.fill_(value);
        window->run();
        expected += value + 2.f;
        if (state.item<float>() != expected || output.item<float>() != expected || releases != 1)
            throw std::runtime_error("strict-warmup recovery changed consecutive replay state");
    }
}

void test_batch_capture_keeps_snapshot_for_missing_scratch() {
    using namespace tyloi;
    cuda::DecodeStream stream;
    auto scope = stream.enter();
    cuda::DecodeWindow window(false);
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    constexpr float initial_state = 23.f;
    auto state = cuda::full({1}, initial_state, options);
    auto snapshot = state.clone();
    const std::weak_ptr<tyloi::tensor::TensorStorage> snapshot_storage = snapshot.storage();
    auto input = cuda::full({128}, 3.f, options);
    auto output = cuda::zeros({1}, options);
    tyloi::tensor::DenseTensor retained_scratch;
    bool recorded = false;
    int warm_passes = 0, strict_passes = 0, restores = 0, releases = 0, boundaries = 0;
    auto capture = cuda::record_batch_forward(
        window, stream, scope, recorded,
        [&] {
            cudaStreamCaptureStatus status;
            TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(mfq_current_cuda_stream(), &status));
            if (status != cudaStreamCaptureStatusActive) {
                ++warm_passes;
                if (!snapshot.defined() || state.item<float>() != initial_state)
                    throw std::runtime_error("unprepared recording lost its warmup state restoration");
            } else if (releases || !snapshot.defined()) {
                throw std::runtime_error("nonzero graph growth released the recurrent snapshot");
            }
            auto scratch = input + 2.f;
            state.add_(scratch.narrow(0, 0, 1));
            output.copy_(state);
            if (cuda::GraphAllocationPlan::warming()) {
                ++strict_passes;
                // Keep the validated block busy until admission. The plan therefore
                // has real growth at before_recording and cannot promise a retry-free resume.
                retained_scratch = std::move(scratch);
            }
        },
        [&] {
            if (!snapshot.defined())
                throw std::runtime_error("unprepared recording cannot restore its state");
            state.copy_(snapshot);
            ++restores;
        },
        {}, {},
        [&] {
            ++releases;
            snapshot = {};
        });
    while (auto step = capture.next()) {
        if (!step.graph || step.graph->phase != GraphPhase::before_recording)
            continue;
        ++boundaries;
        if (!strict_passes || step.graph->growth.empty() || !retained_scratch.defined() || releases ||
            !snapshot.defined() || snapshot_storage.expired() || restores != warm_passes)
            throw std::runtime_error("missing graph scratch incorrectly sealed recording or released state");
        // Return the actual block before ordinary resume/materialize. This also
        // verifies that refusing to seal does not disable the existing resume path.
        retained_scratch = {};
    }
    if (boundaries != 1 || !window.valid() || releases || restores != warm_passes + 1 ||
        state.item<float>() != initial_state)
        throw std::runtime_error("unprepared recording changed restore or materialization behavior");
    snapshot = {};
    if (!snapshot_storage.expired())
        throw std::runtime_error("unprepared graph retained a warmup snapshot owner");
    float expected = initial_state;
    for (float value : {5.f, -3.f, 7.f}) {
        input.fill_(value);
        window.run();
        expected += value + 2.f;
        if (output.item<float>() != expected || state.item<float>() != expected || releases)
            throw std::runtime_error("unprepared recording replay restored stale snapshot contents");
    }
}

template <class Body, class Restore> void capture(tyloi::cuda::DecodeWindow& window, Body body, Restore restore) {
    window.prepare_pool();
    auto recording = window.begin_capture();
    while (recording->next()) {
        body();
        if (recording->finish()) {
            restore();
            recording->pause();
            recording->resume();
        }
    }
    recording->complete();
}

void test_capture_aborts_unjoined_participants() {
    using namespace tyloi;
    struct BodyFailure : std::runtime_error {
        BodyFailure() : std::runtime_error("injected side-stream capture failure") {}
    };
    for (const bool allocation_failure : {false, true})
        for (const bool segmented : {false, true}) {
            cuda::DecodeStream stream;
            auto scope = stream.enter();
            const auto options =
                tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
            auto input = cuda::full({8}, 2, options), output = cuda::zeros({8}, options);
            auto side = cuda::zeros({8}, options), zero = cuda::zeros({8}, options);
            cuda::SideBranch branch(input.get_device()), idle(input.get_device());
            cuda::Event tail_ready, tail_done;
            const auto parent = cuda::current_stream(input.get_device());
            const auto restore = [&] {
                output.zero_();
                side.zero_();
            };
            const auto body = [&](cuda::DecodeWindow& window, bool inject) {
                for (auto* participant : {&branch, &idle}) {
                    auto pool = participant->pool();
                    window.prepare_branch_stream(participant->stream(), pool);
                    participant->retain_pool(pool);
                }
                {
                    cuda::SideBranch::Scope fork(branch, parent);
                    auto result = fork.submit([&](const auto&) {
                        side.copy_(input * 2.f);
                        return side;
                    });
                    fork.join(result);
                }
                if (segmented)
                    window.host_barrier([] {});
                // Late consumers may add work after the operator's Scope joined
                // and left the stack. Abort must use the retained participants.
                tail_ready.record(parent.stream());
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(branch.stream().stream(), tail_ready.get(), 0));
                {
                    cuda::StreamGuard selected(branch.stream());
                    side.add_(input);
                }
                cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(parent.stream(), &status));
                if (inject && status == cudaStreamCaptureStatusActive) {
                    if (allocation_failure) {
                        // This size never appears during discovery/strict warmup.
                        auto unexpected = cuda::empty({123457}, options.dtype(tyloi::tensor::kUInt8));
                        (void)unexpected;
                        throw std::runtime_error("capture unexpectedly accepted an un-warmed allocation");
                    }
                    throw BodyFailure{};
                }
                tail_done.record(branch.stream().stream());
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(parent.stream(), tail_done.get(), 0));
                output.copy_(side);
            };
            cuda::DecodeWindow failed_window(parent.stream());
            bool recorded = false, caught = false;
            try {
                auto recording = cuda::record_batch_forward(
                    failed_window, stream, scope, recorded, [&] { body(failed_window, true); }, restore);
                while (recording.next()) {
                }
            } catch (const BodyFailure&) {
                if (allocation_failure)
                    throw;
                caught = true;
            } catch (const std::exception& error) {
                if (!allocation_failure ||
                    std::string(error.what()).find("CUDA graph capture requested an un-warmed allocation") ==
                        std::string::npos)
                    throw;
                caught = true;
            }
            if (!caught || failed_window.valid() || !output.equal(zero) || !side.equal(zero))
                throw std::runtime_error("capture abort replaced its original exception or skipped state restoration");
            for (const auto& participant : {parent, branch.stream(), idle.stream()}) {
                cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(participant.stream(), &status));
                if (status != cudaStreamCaptureStatusNone)
                    throw std::runtime_error("capture abort left a participant or idle stream capturing");
            }
            cuda::DecodeWindow recovered(parent.stream());
            capture(recovered, [&] { body(recovered, false); }, restore);
            if (!recovered.valid() || !recovered.nodes())
                throw std::runtime_error("capture cleanup prevented a subsequent public Graph");
            for (const float value : {1.f, -3.f, 7.f}) {
                input.fill_(value);
                recovered.run();
                if (!output.equal(input * 3.f))
                    throw std::runtime_error("Graph after a side-stream abort replayed stale arithmetic");
            }
        }
}

void test_capture_abort_ignores_another_capture() {
    using namespace tyloi;
    const auto parent = cuda::current_stream();
    auto unrelated = std::make_shared<cuda::Stream>(parent.device_index());
    const cuda::StreamHandle other(parent.device_index(), unrelated->get(), unrelated);
    const auto context = cuda::default_context(parent.device_index());
    auto primary_pool = cuda::GraphPoolLease::acquire(context, parent.stream());
    auto other_pool = cuda::GraphPoolLease::acquire(context, other.stream());
    auto value =
        cuda::zeros({1}, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32));
    cuda::Graph graph;
    graph.capture_begin_shared({other});
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamBeginCapture(other.stream(), cudaStreamCaptureModeThreadLocal));
    {
        cuda::StreamGuard selected(other);
        value.fill_(7);
    }
    unsigned long long before = 0, after = 0;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamGetCaptureInfo(other.stream(), &status, &before));
    graph.abort_capture();
    graph.reset();
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamGetCaptureInfo(other.stream(), &status, &after));
    const bool untouched = status == cudaStreamCaptureStatusActive && before == after;
    cudaGraph_t discard = nullptr;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamEndCapture(other.stream(), &discard));
    if (discard)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphDestroy(discard));
    if (!untouched)
        throw std::runtime_error("capture abort or retirement disturbed another capture ID");

    cuda::Graph retained, blocked;
    {
        cuda::StreamGuard selected(other);
        retained.capture_begin_shared();
        value.fill_(7);
    }
    bool rejected = false;
    try {
        blocked.capture_begin_shared({other});
    } catch (const cuda::Error& error) {
        if (std::string_view(error.what()) != "CUDA graph memory pool is already capturing")
            throw;
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("graph registered a participant owned by another capture");
    // Failure must release its origin mark, while the other Context mark is
    // still held. Retry with the same Graph while the retained capture runs.
    blocked.capture_begin_shared();
    blocked.abort_capture();
    bool other_mark_retained = false;
    try {
        context->begin_graph_capture(other.stream());
    } catch (const cuda::Error& error) {
        if (std::string_view(error.what()) != "CUDA graph memory pool is already capturing")
            throw;
        other_mark_retained = true;
    }
    if (!other_mark_retained) {
        context->end_graph_capture(other.stream());
        throw std::runtime_error("failed registration retired another graph's capture mark");
    }
    retained.capture_end();
    retained.replay();
    {
        cuda::StreamGuard selected(other);
        if (value.item<float>() != 7.f)
            throw std::runtime_error("failed registration left the independent capture unusable");
    }
}

void test_window_retains_unfenced_resources() {
    using namespace tyloi;
    struct SubmissionFailure : std::runtime_error {
        SubmissionFailure() : std::runtime_error("injected window submission failure") {}
    };
    struct ForeignCapture {
        cudaStream_t stream = nullptr;
        void begin(cudaStream_t value) {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamBeginCapture(value, cudaStreamCaptureModeRelaxed));
            stream = value;
        }
        void finish() {
            cudaGraph_t discarded = nullptr;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamEndCapture(stream, &discarded));
            stream = nullptr;
            if (discarded)
                TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphDestroy(discarded));
        }
        ~ForeignCapture() {
            if (!stream)
                return;
            cudaGraph_t discarded = nullptr;
            (void)cudaStreamEndCapture(stream, &discarded);
            if (discarded)
                (void)cudaGraphDestroy(discarded);
        }
    };
    // Discovery and replay both need quarantine when a consumer is still
    // capturing. A replay with a confirmed fence releases its short lease.
    const std::array cases{std::pair{false, true}, std::pair{true, true}, std::pair{true, false}};
    for (auto [replay, quarantine] : cases) {
        // A cleanup failure intentionally poisons this Context. Keep the
        // ordinary healthy-window tests on their own Executor.
        cuda::Executor isolated({}, mfq_current_cuda_device());
        auto execution = isolated.enter();
        const auto primary = cuda::current_stream();
        const auto context = cuda::default_context(primary.device_index());
        ForeignCapture foreign;
        std::weak_ptr<int> replay_lease, workspace;
        std::weak_ptr<cuda::DecodeWindow::Signal> signal;
        std::weak_ptr<weights::RoutedUploadPacket> packet;
        bool cancelled = false;
        bool original = false;
        auto cleanups = std::make_shared<int>(0);
        {
            cuda::DecodeWindow window(false);
            std::shared_ptr<cuda::DecodeWindow::Signal> ready = window.signal();
            signal = ready;
            packet = window.routed_upload();
            workspace = window.workspace<int>(&workspace, [] { return std::make_shared<int>(2); });
            const auto fail = [&] {
                if (quarantine) {
                    auto scope = window.transfer_scope();
                    foreign.begin(cuda::current_stream().stream());
                }
                throw SubmissionFailure();
            };
            auto value = cuda::zeros(
                {1}, tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32));
            window.retain_result(value);
            const auto body = [&] {
                window.enroll({ready.get(),
                               [ready] { ready->reset(); },
                               fail,
                               {},
                               [ready, &cancelled] {
                                   ready->cancel();
                                   cancelled = true;
                               },
                               [cleanups]() noexcept { ++*cleanups; },
                               {},
                               [&] {
                                   auto lease = std::make_shared<int>(7);
                                   replay_lease = lease;
                                   return lease;
                               }});
                cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(primary.stream(), &status));
                if (status == cudaStreamCaptureStatusActive)
                    ready->wait_device();
                value.fill_(3);
            };
            if (replay) {
                capture(window, body, [] {});
                try {
                    window.run();
                } catch (const SubmissionFailure&) {
                    original = true;
                }
                if (!quarantine && (!original || !cancelled || !replay_lease.expired() ||
                                    context->has_failed_retirements() || *cleanups != 0))
                    throw std::runtime_error("confirmed replay fence did not release just its current lease");
            } else {
                auto recording = window.begin_capture();
                if (!recording->next())
                    throw std::runtime_error("missing discovery pass");
                body();
                try {
                    fail();
                } catch (const SubmissionFailure&) {
                    original = true;
                    if (recording->retry(std::current_exception()))
                        throw std::runtime_error("unexpected capture retry after submission failure");
                }
                recording.reset();
            }
        }
        if (!quarantine) {
            if (*cleanups != 1 || !signal.expired() || !packet.expired() || !workspace.expired())
                throw std::runtime_error("confirmed window destruction did not clean up once");
            continue;
        }
        if (!original || !cancelled || !context->has_failed_retirements() || *cleanups != 0 || signal.expired() ||
            packet.expired() || workspace.expired() || (replay && replay_lease.expired()))
            throw std::runtime_error("unconfirmed window fence released its resources or original error");
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(foreign.stream, &status));
        if (status != cudaStreamCaptureStatusActive)
            throw std::runtime_error("window retirement disturbed a foreign capture");
        foreign.finish();
        bool preserved = false;
        try {
            context->drain_graph_retirements();
        } catch (const SubmissionFailure&) {
            preserved = true;
        }
        if (!preserved || context->has_failed_retirements() || *cleanups != 1 || !signal.expired() ||
            !packet.expired() || !workspace.expired() || !replay_lease.expired())
            throw std::runtime_error("window drain failed to release owners or preserve the original error");
    }
}
} // namespace

int main() try {
    {
        struct CountRelease {
            int* count;
            ~CountRelease() { ++*count; }
        };
        int released = 0;
        auto child = tyloi::cuda::make_graph_resource<CountRelease>(&released);
        auto parent = tyloi::cuda::make_graph_resource<decltype(child)>(std::move(child));
        {
            tyloi::cuda::HostRegistrationBlock active;
            parent.reset();
            if (released)
                throw std::runtime_error("nested resource was destroyed during graph work");
        }
        if (released != 1)
            throw std::runtime_error("nested resource was not retired after graph work");
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::cout << "CUDA unavailable\n";
        return 77;
    }
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto execution = executor.enter();
    test_ring_resize();
    test_capture_state_snapshots();
    test_reusable_capture_sizes();
    test_batch_position_history();
    test_borrowed_graph_storage();
    test_batch_capture_restores_after_abort();
    test_batch_capture_keeps_snapshot_after_warmup_failure();
    test_batch_capture_keeps_snapshot_for_missing_scratch();
    test_capture_aborts_unjoined_participants();
    test_capture_abort_ignores_another_capture();
    test_window_retains_unfenced_resources();
    auto stream = mfq_current_cuda_stream();
    auto options = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    {
        auto pool =
            tyloi::cuda::GraphPoolLease::acquire(tyloi::cuda::default_context(mfq_current_cuda_device()), stream);
        tyloi::cuda::MappedHostExchange flags(options);
        tyloi::cuda::GraphRegistry graphs(stream);
        graphs.begin(1, 1);
        flags.request(stream);
        tyloi::cuda::wait_mapped_flag(flags.ready(), stream);
        graphs.end(1, 1);
        const auto* graph = graphs.find(1, 1);
        for (int replay = 0; replay < 128; ++replay) {
            flags.reset();
            std::string error;
            if (!graph->launch(stream, error))
                throw std::runtime_error(error);
            flags.wait_request(stream);
            const bool stale = graph->wait_ms(0);
            flags.publish();
            if (!graph->wait_ms(1000))
                throw std::runtime_error("captured completion record did not finish");
            if (stale)
                throw std::runtime_error("graph reused a previous replay's completion record");
        }
    }
    auto value = ::tyloi::cuda::zeros({1}, options), two = ::tyloi::cuda::full({1}, 2, options),
         four = ::tyloi::cuda::full({1}, 4, options), eight = ::tyloi::cuda::full({1}, 8, options);
    {
        tyloi::cuda::DecodeWindow window(stream);
        int checks = 0;
        auto body = [&] {
            value.fill_(1);
            window.host_barrier([&] { value.add_(two); });
            window.host_barrier([&] {
                if (value.item<float>() != 3)
                    throw std::runtime_error("Empty middle segment lost preceding host GPU work");
                ++checks;
            });
            value.add_(four);
            window.host_barrier([&] { value.add_(eight); });
        };
        capture(window, body, [&] { value.fill_(0); });
        if (window.segments() != 4 || !window.nodes())
            throw std::runtime_error("Wrong segmented graph topology");
        for (int i = 0; i < 8; ++i) {
            window.run();
            if (value.item<float>() != 15)
                throw std::runtime_error("Trailing segment failed to fence host GPU work");
        }
        if (checks != 8)
            throw std::runtime_error("Host barrier order changed");
    }
    {
        tyloi::cuda::DecodeWindow window(stream);
        auto body = [&] {
            window.host_barrier([&] { value.fill_(5); });
            value.add_(two);
            window.host_barrier([&] {
                if (value.item<float>() != 7)
                    throw std::runtime_error("Leading empty segment lost host work");
            });
        };
        capture(window, body, [&] { value.fill_(0); });
        window.run();
    }
    {
        auto pool =
            tyloi::cuda::GraphPoolLease::acquire(tyloi::cuda::default_context(mfq_current_cuda_device()), stream);
        tyloi::cuda::GraphRegistry graphs(stream);
        bool rejected = false;
        try {
            graphs.begin(1, 1);
            graphs.end(1, 1);
        } catch (const std::exception& error) {
            rejected = std::string(error.what()).find("produced no work") != std::string::npos;
        }
        if (!rejected)
            throw std::runtime_error("ordinary empty capture was not rejected");
    }
    {
        tyloi::cuda::DecodeWindow window(stream);
        bool rejected = false;
        try {
            capture(window, [&] { window.host_barrier([] {}); }, [] {});
        } catch (const std::exception& e) {
            rejected = std::string(e.what()).find("produced no work") != std::string::npos;
        }
        if (!rejected)
            throw std::runtime_error("Entirely empty decode window was not rejected");
    }
    {
        tyloi::cuda::DecodeWindow window(stream);
        tyloi::cuda::SideBranch branch(mfq_current_cuda_device());
        auto parallel = tyloi::cuda::zeros({1}, options);
        int barriers = 0;
        capture(
            window,
            [&] {
                auto pool = branch.pool();
                window.prepare_branch_stream(branch.stream(), pool);
                branch.retain_pool(pool);
                const auto parent = tyloi::cuda::current_stream(mfq_current_cuda_device());
                tyloi::cuda::SideBranch::Scope fork(branch, parent);
                auto output = fork.submit([&](const auto&) {
                    parallel.copy_(two);
                    return parallel;
                });
                window.host_barrier([&] {
                    if (parallel.item<float>() != 2)
                        throw std::runtime_error("host barrier missed forked work");
                    ++barriers;
                    value.fill_(3);
                });
                fork.join(output);
                value.add_(output);
            },
            [&] {
                value.fill_(0);
                parallel.fill_(0);
            });
        for (int i = 0; i < 3; ++i) {
            window.run();
            if (value.item<float>() != 5)
                throw std::runtime_error("next segment missed the branch result");
        }
        if (barriers != 3)
            throw std::runtime_error("forked segment replay skipped its host barrier");
    }
    {
        const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
        auto other = tyloi::cuda::GraphPoolLease::acquire(context, stream);
        tyloi::cuda::DecodeWindow retained(stream);
        capture(
            retained,
            [&] {
                auto scratch = two + four;
                value.copy_(scratch);
            },
            [] {});
        other.reset();
        if (!context->has_graph_pool(stream))
            throw std::runtime_error("releasing another graph retired the live pool");
        retained.run();
        if (value.item<float>() != 6)
            throw std::runtime_error("retained graph lost its arithmetic workspace");
    }
    {
        tyloi::cuda::HostBuffer packet(sizeof(std::uint64_t), true);
        void* mapped = nullptr;
        if (cudaHostGetDevicePointer(&mapped, packet.data(), 0) != cudaSuccess)
            throw std::runtime_error("cannot map the graph payload fixture");
        auto output = tyloi::cuda::zeros({1}, options.dtype(tyloi::tensor::kInt64));
        tyloi::cuda::DecodeWindow window(stream);
        std::shared_ptr<tyloi::cuda::DecodeWindow::Signal> ready = window.signal();
        std::uint64_t value = 0;
        bool cancelled = false;
        capture(
            window,
            [&] {
                window.enroll({ready.get(),
                               [ready] { ready->reset(); },
                               [&, ready] {
                                   ready->wait_route();
                                   *static_cast<std::uint64_t*>(packet.data()) = value;
                                   if (cancelled)
                                       ready->cancel();
                                   else
                                       ready->publish(true);
                               },
                               [] {},
                               [ready] { ready->cancel(); },
                               [] {},
                               {}});
                cudaStreamCaptureStatus status;
                if (cudaStreamIsCapturing(stream, &status) != cudaSuccess)
                    throw std::runtime_error("cannot query decode capture status");
                if (status == cudaStreamCaptureStatusActive) {
                    ready->wait_device();
                    ready->snapshot(mapped, output.data_ptr(), sizeof(std::uint64_t));
                } else
                    output.zero_();
            },
            [] {});
        value = 7;
        window.run();
        if (output.item<std::int64_t>() != 7)
            throw std::runtime_error("missing mapped payload");
        cancelled = true;
        window.run();
        if (output.item<std::int64_t>() != 0)
            throw std::runtime_error("cancelled payload reused stale data");
        value = 11;
        cancelled = false;
        window.run();
        if (output.item<std::int64_t>() != 11)
            throw std::runtime_error("mapped payload was not reset");
        if (window.segments() != 1)
            throw std::runtime_error("payload created an unexpected graph segment");
    }
    std::cout << "Decode window graph, branch, and payload checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
