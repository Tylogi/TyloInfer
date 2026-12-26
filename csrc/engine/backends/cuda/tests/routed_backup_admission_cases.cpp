#include "routed_backup_fixture.h"
#include "engine/weights/cache/routed_admission.h"
#include "engine/memory/host.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"

namespace tyloi::cuda::test::routed_backup_detail {
void idle_packet_admission(Device device) {
    using Admission = weights::RoutedAdmission;
    Admission admission;
    auto small = host(4096, 0, true);
    auto small_alias = small;
    const std::weak_ptr<TensorStorage> small_owner = small.storage();
    require(admission.reuse_upload_packet(small), "idle fixture could not install its small packet");
    auto large = host(8192, 0, true);
    auto large_alias = large;
    const std::weak_ptr<TensorStorage> large_owner = large.storage();
    // The small alias sends this already paid allocation to another slot.
    require(admission.reuse_upload_packet(large), "idle fixture could not install its larger donor packet");
    require(!large.defined(), "installing an idle donor unexpectedly displaced the small packet");
    small_alias = {};
    const auto source = std::make_shared<DenseTensor>(host(8192, 73));
    std::vector<Admission::Change> published;
    std::size_t retained = 0;
    const auto submit = [&](std::size_t bytes) {
        std::array<Admission::Candidate, 1> candidates;
        candidates[0] = {0, bytes, 10.f, true, {}};
        candidates[0].images.push_back({bytes, bytes, bytes, true, false});
        return admission.admit(
            candidates, device, bytes, bytes, 0, 0,
            [&](const auto&) {
                ++retained;
                return Admission::Source{source->data_ptr<std::byte>(), nullptr, source};
            },
            [](const auto&) { return DenseTensor{}; }, [](const auto&) { return Admission::Backup{}; },
            [&](std::span<const Admission::Change> changes) { published.assign(changes.begin(), changes.end()); },
            [](auto) {}, 1, false, 0, 0, [](auto, const auto&) { return std::array<std::size_t, 3>{0, 0, 0}; },
            [](auto&) {});
    };
    // Initialize the selected slot's landing words independently of packet
    // reuse, so the following accounting check measures packet storage only.
    require(submit(4096) == 4096, "idle fixture could not warm its smaller upload slot");
    published.front().ready->wait();
    admission.collect([](const auto&) { return true; });
    const auto charged = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
    const auto old_retained = retained;
    require(submit(8192) == 0 && retained == old_retained, "an aliased idle donor bypassed zero host headroom");
    require(!large_owner.expired() && !small_owner.expired() &&
                cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
            "rejecting an aliased donor changed paid packet storage");
    large_alias = {};
    require(submit(8192) == 8192 && published.size() == 1,
            "planning rejected a larger idle packet despite zero additional host demand");
    published.front().ready->wait();
    require(all(published.front().target, 73) && !large_owner.expired() && !small_owner.expired() &&
                cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
            "idle packet admission allocated, repinned or lost one of its paid packets");
    admission.collect([](const auto&) { return true; });
    require(admission.reclaim_idle_packets(1) == 8192 && large_owner.expired() && !small_owner.expired(),
            "the reused large packet did not occupy the selected slot or its old packet left the donor");
    require(admission.reclaim_idle_packets(1) == 4096 && small_owner.expired(),
            "the donor did not retain the selected slot's old packet");
}

void reclaim_completed_upload_source(Device device, bool mapped) {
    using Admission = weights::RoutedAdmission;
    constexpr std::size_t bytes = 4096;
    constexpr std::array<std::uint64_t, 1> source_ids{1};
    Admission admission;
    auto source = std::make_shared<DenseTensor>(host(bytes, 73, mapped));
    const std::weak_ptr source_owner = source;
    void* mapped_source = nullptr;
    if (mapped)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped_source, source->data_ptr(), 0));
    DenseTensor target;
    WorkerGate gate;
    std::array<Admission::Candidate, 1> candidates;
    candidates[0] = {0, 0, 10.f, true, {}};
    candidates[0].images.push_back({source_ids[0] << 32, bytes, bytes, true, mapped});
    const auto uploaded = admission.admit(
        candidates, device, bytes, bytes, 0, mapped ? 0 : bytes,
        [&](const auto&) {
            return Admission::Source{source->data_ptr<std::byte>(), static_cast<const std::byte*>(mapped_source),
                                     source};
        },
        [](const auto&) { return DenseTensor{}; }, [](const auto&) { return Admission::Backup{}; },
        [&](auto changes) { target = changes.front().target; }, [](auto) {}, 1, false, 0, 0,
        [](auto, const auto&) { return std::array<std::size_t, 3>{}; }, [](auto&) {}, nullptr, nullptr, {}, true);
    require(uploaded == bytes, "pressure fixture did not submit its deferred upload");
    const auto graph_dependency = admission.graph_upload(device.index, source_ids);
    require(graph_dependency && !graph_dependency->ready(), "deferred upload was not available to Graph");
    source.reset();
    require(admission.reclaim_idle_packets(bytes) == 0 && !source_owner.expired(),
            "host pressure retired a source used by an in-flight upload");

    gate.open();
    graph_dependency->wait();
    DecodeWindow narrow(false), wide(false);
    auto first = cuda::empty({1, std::int64_t(bytes)}, target.options());
    auto expanded = cuda::empty({4, std::int64_t(bytes)}, target.options());
    const auto capture = [&](DecodeWindow& window, DenseTensor& output, bool pressure) {
        const auto required = std::size_t(output.size(0)) * bytes;
        DenseTensor warm;
        auto recording = record_forward(
            window, warm,
            [&] {
                auto scratch = cuda::empty_like(output);
                for (std::int64_t row = 0; row < output.size(0); ++row)
                    scratch.select(0, row).copy_(target);
                output.copy_(scratch);
            },
            [] {}, {}, {}, required);
        int pressure_calls = 0;
        while (auto step = recording.next()) {
            if (!pressure || !step.graph || step.graph->phase != GraphPhase::before_discovery)
                continue;
            require(std::ranges::any_of(
                        step.graph->growth,
                        [&](const auto& growth) { return growth.first.is_cpu() && growth.second == required; }),
                    "wider routed upload did not request CPU growth before discovery");
            ++pressure_calls;
            if (mapped) {
                require(admission.reclaim_idle_packets(required) == 0 && source_owner.expired(),
                        "graph growth retained a completed mapped source without a packet");
            } else {
                await([&] { return admission.reclaim_idle_packets(required) == bytes; },
                      "graph growth did not release a completed pageable upload packet");
                require(source_owner.expired(), "graph growth retained a completed pageable upload source");
            }
        }
        require(window.valid() && pressure_calls == int(pressure), "routed upload growth graph did not record");
    };
    capture(narrow, first, false);
    narrow.run();
    require(all(first, 73), "narrow graph did not use the uploaded bytes before growth");
    {
        const HostRegistrationBlock active_window;
        const auto charged = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
        require(admission.reclaim_idle_packets(bytes) == 0 && !source_owner.expired() &&
                    cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
                "host pressure changed upload ownership or its RAM charge during an active graph window");
    }
    wide.share_pool(narrow);
    capture(wide, expanded, true);
    wide.run();
    require(all(expanded, 73), "wider graph did not use the uploaded bytes after host reclamation");
    narrow.run();
    require(graph_dependency->ready() && all(first, 73),
            "host reclamation invalidated the existing graph or its upload dependency");
}
} // namespace tyloi::cuda::test::routed_backup_detail
