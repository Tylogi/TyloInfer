
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/state/kv/view.h"
#include <array>
#include <iostream>
#include <stdexcept>

namespace {
void test_ring_resize() {
    using namespace tyloi;
    const Device device(kCUDA, 0);
    auto ring = state::allocate_kv(1, 2, 7, 1, true, device, kFloat32);
    auto host = cuda::empty({1, 2, 7, 1}, TensorOptions{}.device(kCPU).dtype(kFloat32));
    for (int head = 0; head < 2; ++head)
        for (int row = 0; row < 7; ++row) host.data_ptr<float>()[head * 7 + row] = float(1 + head * 16 + row);
    const auto key_input = host.to(device);
    ring.physical_key.dense().copy_(key_input);
    ring.physical_value.dense().copy_(key_input * -1);
    const auto compact = state::resize_ring_kv(ring, 5, 16, 4);
    const auto grown = state::resize_ring_kv(compact, 9, 16, 4);
    for (const auto* state : {&compact, &grown}) {
        const auto size = state->physical_key.size(2);
        const auto key = state->physical_key.dense().to(kCPU);
        const auto value = state->physical_value.dense().to(kCPU);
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
}

void test_reusable_capture_sizes() {
    using namespace tyloi;
    cuda::DecodeStream stream;
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat32);
    const auto run = [&](std::int64_t key, std::int64_t width, float value,
            bool reject_hint = false, bool host_work = false, cuda::SideBranch* branch = nullptr,
            cudaStream_t retired = nullptr, std::unique_ptr<cuda::DecodeWindow>* previous = nullptr) {
        auto scope = stream.enter();
        auto owner = std::make_unique<cuda::DecodeWindow>(false);
        auto& window = *owner;
        auto input = cuda::full({width}, value, options);
        auto output = cuda::zeros({1}, options);
        const std::array layout{key};
        int passes = 0;
        int host_calls = 0;
        int record_boundaries = 0;
        bool used_plan = false;
        bool recorded = false;
        auto capture = cuda::record_batch_forward(window, stream, scope, recorded, [&] {
            ++passes;
            auto scratch = [&] {
                if (!branch) return input + 2.f;
                auto pool = branch->pool();
                window.prepare_branch_stream(branch->stream(), pool);
                branch->retain_pool(pool);
                cuda::SideBranch::Scope fork(*branch, cuda::current_stream());
                auto value = fork.submit([&](const auto&) { return input + 2.f; });
                fork.join(value);
                return value;
            }();
            output.copy_(scratch.narrow(0, 0, 1));
            if (host_work) window.host_barrier([&] { ++host_calls; });
        }, [] {}, layout);
        while (auto step = capture.next()) if (step.graph) {
            if (step.graph->phase == GraphPhase::before_recording) {
                if (step.graph->prepared || !passes)
                    throw std::runtime_error("batch graph reported its recording boundary before warmup");
                ++record_boundaries;
            }
            if (step.graph->prepared) {
                used_plan = true;
                if (previous) previous->reset();
                *step.graph->prepared = !reject_hint;
            }
        }
        if (record_boundaries != 1)
            throw std::runtime_error("batch graph did not report one recording boundary");
        if (retired && cuda::default_context()->has_graph_pool(retired))
            throw std::runtime_error("discarded capture sizes retained an unused stream pool");
        window.run();
        if (output.item<float>() != value + 2.f)
            throw std::runtime_error("reused capture sizes changed the live inputs");
        if (host_calls != int(host_work))
            throw std::runtime_error("reused capture sizes changed host service");
        if (previous && !used_plan) *previous = std::move(owner);
        return std::pair{used_plan, passes};
    };
    const auto cold = run(1, 128, 3.f);
    const auto reused = run(1, 128, 5.f);
    const auto changed = run(1, 8192, 7.f);
    const auto updated = run(1, 8192, 11.f);
    const auto unrelated = run(2, 8192, 13.f);
    const auto rejected = run(1, 128, 15.f, true);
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
    if (cold.first || !reused.first || reused.second >= cold.second ||
            !changed.first || changed.second <= reused.second ||
            !updated.first || updated.second >= changed.second || unrelated.first ||
            !rejected.first || rejected.second < cold.second || host_cold.first ||
            !host_reused.first || host_reused.second != host_cold.second - 1 || host_reused.second != 3 ||
            branch_cold.first || !branch_reused.first || branch_reused.second != 3 ||
            !branch_changed.first || branch_changed.second < cold.second || old_branch.first ||
            branch_expired.first || branch_expired.second != branch_cold.second || retained.first ||
            !replaced.first || replaced.second != 3 || previous)
        throw std::runtime_error("capture size cache failed to reuse or rediscover its plan");
}

void test_batch_position_history() {
    using namespace tyloi;
    cuda::DecodeStream stream;
    auto scope = stream.enter();
    cuda::DecodeWindow window(false);
    cuda::BatchDecodeInputs inputs;
    const Device device(kCUDA, mfq_current_cuda_device());
    inputs.allocate(window, device, 3, true);
    if (!inputs.writes_position_history()) return;
    const auto positions = inputs.tensor().dense().select(0, 1);
    const auto first = positions.narrow(0, 0, 2);
    const auto other = positions.narrow(0, 2, 1);
    DenseTensor left, right, left_storage, right_storage;
    const auto stage = [&](std::int64_t base) {
        for (int i = 0; i < 3; ++i) inputs.set(i, i + 20, base + 3 * i, base - i);
        left = inputs.append_positions(0, left, first, left_storage, 4096);
        right = inputs.append_positions(2, right, other, right_storage, 4096);
        inputs.upload();
    };
    stage(8);
    auto output = cuda::empty({3}, positions.options());
    bool recorded = false;
    auto record = cuda::record_batch_forward(window, stream, scope, recorded,
        [&] { output.copy_(positions); }, [] {});
    while (record.next()) {}
    window.run();
    left = left.narrow(0, 0, 1);
    stage(25);
    window.run();
    const auto check = [](const DenseTensor& value, std::span<const std::int64_t> expected) {
        const auto host = value.to(kCPU);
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
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat32);
    const auto storage = cuda::zeros({4, 4}, options);
    const auto first = storage.narrow(0, 0, 2);
    const auto same = storage.narrow(0, 0, 2);
    const auto shifted = storage.narrow(0, 1, 2);
    const auto transposed = storage.transpose(0, 1);
    const std::array<const DenseTensor*, 2> saved{&first, &storage};
    const std::array<const DenseTensor*, 2> equivalent{&same, &storage};
    const std::array<const DenseTensor*, 2> different_address{&shifted, &storage};
    const std::array<const DenseTensor*, 2> different_stride{&first, &transposed};
    const std::array<Tensor, 1> owners{cuda::zeros({1}, options)};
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
    auto value = cuda::zeros({1}, TensorOptions{}.device(kCUDA).dtype(kFloat32));
    bool recorded = false;
    bool failed = false;
    struct CaptureFailure {};
    auto capture = cuda::record_batch_forward(window, stream, scope, recorded, [&] {
        value.fill_(1.f);
        window.host_barrier([] {});
        cudaStreamCaptureStatus status;
        if (cudaStreamIsCapturing(mfq_current_cuda_stream(), &status) != cudaSuccess)
            throw std::runtime_error("failed to query CUDA capture status");
        if (status == cudaStreamCaptureStatusActive) {
            failed = true;
            throw CaptureFailure{};
        }
    }, [&] { value.fill_(failed ? 9.f : 2.f); });
    try {
        while (capture.next()) {}
    } catch (const CaptureFailure&) {
        if (window.valid() || value.item<float>() != 9.f)
            throw std::runtime_error("failed batch graph captured its state restoration");
        return;
    }
    throw std::runtime_error("batch graph did not reach its failing record pass");
}

template<class Body, class Restore>
void capture(tyloi::cuda::DecodeWindow& window, Body body, Restore restore) {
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
}

int main()try{
 {
    struct CountRelease { int* count; ~CountRelease() { ++*count; } };
    int released = 0;
    auto child = tyloi::cuda::make_graph_resource<CountRelease>(&released);
    auto parent = tyloi::cuda::make_graph_resource<decltype(child)>(std::move(child));
    {
        tyloi::cuda::HostRegistrationBlock active;
        parent.reset();
        if (released) throw std::runtime_error("nested resource was destroyed during graph work");
    }
    if (released != 1) throw std::runtime_error("nested resource was not retired after graph work");
 }
 int devices=0;if(cudaGetDeviceCount(&devices)!=cudaSuccess || !devices){std::cout<<"CUDA unavailable\n";return 77;}
 tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
 auto execution = executor.enter();
 test_ring_resize();
 test_reusable_capture_sizes();
 test_batch_position_history();
 test_borrowed_graph_storage();
 test_batch_capture_restores_after_abort();
 auto stream = mfq_current_cuda_stream();
 auto options=::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kFloat32);
 auto value=::tyloi::cuda::zeros({1},options),two=::tyloi::cuda::full({1},2,options),four=::tyloi::cuda::full({1},4,options),eight=::tyloi::cuda::full({1},8,options);
 {
  tyloi::cuda::DecodeWindow window(stream);int checks=0;
  auto body=[&]{value.fill_(1);window.host_barrier([&]{value.add_(two);});
   window.host_barrier([&]{if(value.item<float>()!=3)throw std::runtime_error("Empty middle segment lost preceding host GPU work");++checks;});
   value.add_(four);window.host_barrier([&]{value.add_(eight);});};
  capture(window,body,[&]{value.fill_(0);});
  if(window.segments()!=4 || !window.nodes())throw std::runtime_error("Wrong segmented graph topology");
  for(int i=0;i<8;++i){window.run();if(value.item<float>()!=15)throw std::runtime_error("Trailing segment failed to fence host GPU work");}
  if(checks!=8)throw std::runtime_error("Host barrier order changed");
 }
 {
  tyloi::cuda::DecodeWindow window(stream);
  auto body=[&]{window.host_barrier([&]{value.fill_(5);});value.add_(two);window.host_barrier([&]{if(value.item<float>()!=7)throw std::runtime_error("Leading empty segment lost host work");});};
  capture(window,body,[&]{value.fill_(0);});window.run();
 }
 {
  auto pool = tyloi::cuda::GraphPoolLease::acquire(
      tyloi::cuda::default_context(mfq_current_cuda_device()), stream);
  tyloi::cuda::GraphRegistry graphs(stream);
  bool rejected = false;
  try {
      graphs.begin(1, 1);
      graphs.end(1, 1);
  } catch (const std::exception& error) {
      rejected = std::string(error.what()).find("produced no work") != std::string::npos;
  }
  if (!rejected) throw std::runtime_error("ordinary empty capture was not rejected");
 }
 {
  tyloi::cuda::DecodeWindow window(stream);bool rejected=false;
  try{capture(window,[&]{window.host_barrier([]{});},[]{});}catch(const std::exception&e){rejected=std::string(e.what()).find("produced no work")!=std::string::npos;}
  if(!rejected)throw std::runtime_error("Entirely empty decode window was not rejected");
 }
 {
    tyloi::cuda::DecodeWindow window(stream);
    tyloi::cuda::SideBranch branch(mfq_current_cuda_device());
    auto parallel = tyloi::cuda::zeros({1}, options);
    int barriers = 0;
    capture(window, [&] {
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
            if (parallel.item<float>() != 2) throw std::runtime_error("host barrier missed forked work");
            ++barriers;
            value.fill_(3);
        });
        fork.join(output);
        value.add_(output);
    }, [&] { value.fill_(0); parallel.fill_(0); });
    for (int i = 0; i < 3; ++i) {
        window.run();
        if (value.item<float>() != 5) throw std::runtime_error("next segment missed the branch result");
    }
    if (barriers != 3) throw std::runtime_error("forked segment replay skipped its host barrier");
 }
 {
    const auto context = tyloi::cuda::default_context(mfq_current_cuda_device());
    auto other = tyloi::cuda::GraphPoolLease::acquire(context, stream);
    tyloi::cuda::DecodeWindow retained(stream);
    capture(retained, [&] {
        auto scratch = two + four;
        value.copy_(scratch);
    }, [] {});
    other.reset();
    if (!context->has_graph_pool(stream)) throw std::runtime_error("releasing another graph retired the live pool");
    retained.run();
    if (value.item<float>() != 6) throw std::runtime_error("retained graph lost its arithmetic workspace");
 }
 {
    tyloi::cuda::HostBuffer packet(sizeof(std::uint64_t), true);
    void* mapped = nullptr;
    if (cudaHostGetDevicePointer(&mapped, packet.data(), 0) != cudaSuccess)
        throw std::runtime_error("cannot map the graph payload fixture");
    auto output = tyloi::cuda::zeros({1}, options.dtype(tyloi::kInt64));
    tyloi::cuda::DecodeWindow window(stream);
    std::shared_ptr<tyloi::cuda::DecodeWindow::Signal> ready = window.signal();
    std::uint64_t value = 0;
    bool cancelled = false;
    capture(window, [&] {
        window.enroll({ready.get(), [ready] { ready->reset(); }, [&, ready] {
            ready->wait_route();
            *static_cast<std::uint64_t*>(packet.data()) = value;
            if (cancelled) ready->cancel();
            else ready->publish(true);
        }, [] {}, [ready] { ready->cancel(); }, [] {}, {}});
        cudaStreamCaptureStatus status;
        if (cudaStreamIsCapturing(stream, &status) != cudaSuccess)
            throw std::runtime_error("cannot query decode capture status");
        if (status == cudaStreamCaptureStatusActive) {
            ready->wait_device();
            ready->snapshot(mapped, output.data_ptr(), sizeof(std::uint64_t));
        } else output.zero_();
    }, [] {});
    value = 7;
    window.run();
    if (output.item<std::int64_t>() != 7) throw std::runtime_error("missing mapped payload");
    cancelled = true;
    window.run();
    if (output.item<std::int64_t>() != 0) throw std::runtime_error("cancelled payload reused stale data");
    value = 11;
    cancelled = false;
    window.run();
    if (output.item<std::int64_t>() != 11) throw std::runtime_error("mapped payload was not reset");
    if (window.segments() != 1) throw std::runtime_error("payload created an unexpected graph segment");
 }
 std::cout<<"Decode window graph, branch, and payload checks passed\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
