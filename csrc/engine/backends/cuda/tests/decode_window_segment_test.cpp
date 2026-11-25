
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include <iostream>
#include <stdexcept>

namespace {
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
            *static_cast<std::uint64_t*>(packet.data()) = value;
            if (cancelled) ready->cancel();
            else ready->publish(true);
        }, [] {}, [ready] { ready->cancel(); }, [] {}, {}});
        cudaStreamCaptureStatus status;
        if (cudaStreamIsCapturing(stream, &status) != cudaSuccess)
            throw std::runtime_error("cannot query decode capture status");
        if (status == cudaStreamCaptureStatusActive)
            ready->snapshot(mapped, output.data_ptr(), sizeof(std::uint64_t));
        else output.zero_();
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
