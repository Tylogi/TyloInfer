#include "routed_expert_cases.h"
#include "engine/backends/cuda/executor/tq/resources.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>


namespace tyloi::cuda::test {

void verify_routed_readback(Executor& executor) {
    auto& pool = executor.route_readbacks();
    pool.clear();
    const auto stream = current_stream();
    const auto options =
        tensor::TensorOptions{}.device(tensor::Device(tensor::kCUDA, stream.device_index())).dtype(tensor::kInt32);
    const std::vector<std::int32_t> selected{0, 7, 2, 7, 4, 1};
    auto ids = cuda::tensor(selected, options).reshape({3, 2});
    const auto require = [](bool value, const char* message) {
        if (!value)
            throw std::runtime_error(message);
    };
    auto deferred = pool.acquire(stream);
    const auto* identity = deferred.get();
    deferred->submit(ids, true);
    ids.fill_(5);
    const auto consumed = pool.read(ids, deferred.get());
    auto first = deferred->host_ids();
    for (std::size_t i = 0; i < selected.size(); ++i)
        require(consumed[i] == selected[i] && first.data_ptr<std::int32_t>()[i] == selected[i],
                "deferred routes were read more than once");
    auto simultaneous = pool.acquire(stream);
    require(simultaneous.get() != identity, "route packet was reused while leased");
    simultaneous->submit(ids);
    simultaneous->wait();
    const auto second = simultaneous->host_ids();
    for (std::size_t i = 0; i < selected.size(); ++i) {
        require(second.data_ptr<std::int32_t>()[i] == 5, "immediate route publication returned stale IDs");
        require(first.data_ptr<std::int32_t>()[i] == selected[i], "nested routes overwrote an active packet");
    }
    first = {};
    deferred.reset();
    auto reused = pool.acquire(stream);
    require(reused.get() == identity, "eager route consumers did not reuse the common packet");
    auto indices = reused->host_indices(selected.size());
    std::copy(selected.begin(), selected.end(), indices.data_ptr<std::int64_t>());
    auto target = cuda::empty({static_cast<std::int64_t>(selected.size())}, options.dtype(tensor::kInt64));
    reused->begin_use();
    auto values = indices.select(0, 0);
    cuda::copy_into(target, values, true);
    reused->record_use();
    reused.reset();
    auto after_upload = pool.acquire(stream);
    after_upload->submit(ids.to(tensor::kInt64));
    after_upload->wait();
    const auto copied = target.cpu();
    for (std::size_t i = 0; i < selected.size(); ++i)
        require(copied.data_ptr<std::int64_t>()[i] == selected[i], "route index upload outlived its staging lease");
    const auto wide = after_upload->host_ids();
    require(wide.scalar_type() == tensor::kInt64 && wide.data_ptr<std::int64_t>()[0] == 5,
            "I64 routes did not share the common readback");

    // Order the producer explicitly before another stream consumes its view.
    // submit must produce contiguous IDs on that consuming stream.
    auto stable = cuda::tensor(selected, options).reshape({3, 2});
    const auto alternate_stream = stream_from_pool(false, stream.device_index());
    Event source_ready;
    source_ready.record(stream.stream());
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(alternate_stream.stream(), source_ready.get(), 0));
    auto alternate = pool.acquire(alternate_stream);
    alternate->submit(stable.transpose(0, 1), true);
    alternate->wait();
    const auto transposed = alternate->host_ids();
    const std::array<std::int32_t, 6> transpose_expected{0, 2, 4, 7, 7, 1};
    require(std::equal(transpose_expected.begin(), transpose_expected.end(), transposed.data_ptr<std::int32_t>()),
            "route contiguous conversion used another stream");
    auto empty = pool.acquire(stream);
    empty->submit(cuda::empty({0, 2}, options));
    empty->wait();
    require(empty->host_ids().sizes() == tensor::IntArrayRef({0, 2}) && empty->host_ids().numel() == 0,
            "empty route submission lost its shape");
    std::weak_ptr<RouteReadback> lifetime = empty;
    auto retained = empty->host_ids();
    empty.reset();
    pool.clear();
    require(!lifetime.expired() && retained.numel() == 0, "route host view lost its readback owner");
    retained = {};
    require(lifetime.expired(), "route readback and host view formed an ownership cycle");
    std::cout << "Common route readback deferred/publication/I32/I64, stream ordering and leases PASS\n";

    // Operator resources can outlive several windows. Only the windows own
    // graph allocator leases, including variants that share captured buffers.
    const auto graph_stream_owner = std::make_shared<Stream>(stream.device_index());
    const StreamHandle graph_stream(stream.device_index(), graph_stream_owner->get(), graph_stream_owner);
    const StreamGuard graph_guard(graph_stream);
    const auto context = default_context(graph_stream.device_index());
    const auto math_resources = executor.tq()->get(graph_stream.device_index());
    require(!executor.prepare_routed_graph(tensor::Device(tensor::kCUDA, graph_stream.device_index())) &&
                !context->has_graph_pool(graph_stream.stream()),
            "operator resources retained a graph allocator pool");
    auto primary = std::make_unique<DecodeWindow>(graph_stream.stream());
    primary->prepare_pool();
    auto variant = std::make_unique<DecodeWindow>(graph_stream.stream());
    variant->share_pool(*primary);
    primary.reset();
    require(context->has_graph_pool(graph_stream.stream()), "shared graph pool outlived only its first window");
    variant.reset();
    require(!context->has_graph_pool(graph_stream.stream()), "last graph window did not release its pool lease");
    require(math_resources->device() == graph_stream.device_index(), "graph teardown invalidated operator resources");
    std::cout << "Common graph pool shared-window/last-lease release PASS\n";
}

} // namespace tyloi::cuda::test
