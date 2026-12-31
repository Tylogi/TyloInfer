#include "engine/weights/moe/lru.h"
#include "engine/ops/ffn.h"
#include "tq_cache_cases.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/admission_support.h"
#include "engine/backends/cuda/executor/residency/admission_exchange.h"
#include "engine/backends/cuda/executor/residency/admission_plan.h"
#include "engine/backends/cuda/executor/residency/host.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "gguf_storage_fixture.h"
#include "routed_graph_route_dtype_cases.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tyloi::cuda::test::tq_cache_cases {

namespace ops = ::tyloi::ops;

void resident_upload_signal_reuse() {
    using namespace tyloi;
    using namespace tyloi::weights;
    const auto index = mfq_current_cuda_device();
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, index));
    if (!mapped)
        return;
    const tensor::Device device(tensor::kCUDA, index);
    const auto stream = cuda::current_stream(index).stream();
    auto signals = std::make_shared<RoutedResidentSignals>(device, 2);
    signals->reset(2);
    RoutedResidentUpload previous(2, signals);
    previous.record(0, stream);
    previous.record(1, stream);
    previous.wait(1);
    signals->reset(2);
    check(previous.landed(0) && previous.landed(1), "upload slot reuse erased an earlier completion");
    RoutedResidentUpload next(2, signals);
    check(!next.landed(0) && !next.ready(1), "new upload used the previous completion");
    next.record(0, stream);
    next.record(1, stream);
    next.wait(1);
    check(next.landed(0) && next.ready(1), "new upload did not publish completion");
    check(signals->fits(device, 3), "resident signal storage did not retain rounded capacity");
    signals->reset(3);
    RoutedResidentUpload grown(3, signals);
    for (std::size_t group = 0; group < 3; ++group)
        grown.record(group, stream);
    grown.wait(2);
    check(signals->landed(0) && signals->landed(2), "reused signal capacity lost its completion value");

    const auto bytes = tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kUInt8);
    const auto packet = cuda::full({128}, 19, bytes.pinned_memory(true));
    const auto payload = cuda::full({64}, 73, bytes.device(device));
    const auto target = cuda::full({64}, 0, bytes);
    const auto staging = packet.narrow(0, 64, 64);
    const auto progress = std::make_shared<RoutedResidentUpload>(1);
    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaMemcpyAsync(staging.data_ptr(), payload.data_ptr(), payload.nbytes(), cudaMemcpyDeviceToHost, stream));
    progress->record(0, stream);
    const RoutedAdmission::Backup backup{
        1, target, {}, std::make_shared<RoutedLayerUpload>(RoutedLayerUpload{progress, 0}), false, staging};
    backup.publish_staged();
    check(!backup.staging.defined() && target.data_ptr<std::uint8_t>()[63] == 73 &&
              packet.data_ptr<std::uint8_t>()[63] == 19,
          "resident packet backup exposed an incomplete image or changed the upload range");
}

void resident_upload_orders_graph() {
    using namespace tyloi;
    using namespace tyloi::weights;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapped)
        return;
    const auto stream = cuda::current_stream(device.index).stream();
    cuda::Stream transfer(device.index);
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kInt32);
    auto source = cuda::zeros({1}, options);
    auto result = cuda::zeros({1}, options);
    cuda::DecodeWindow window(stream);
    auto& workspace = cuda::RoutedGraphWorkspace::of(window);
    cuda::RoutedGraphWait wait;
    auto capture = window.begin_capture();
    while (capture->next()) {
        cudaStreamCaptureStatus status;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        wait.record(window, workspace, status == cudaStreamCaptureStatusActive);
        result.copy_(source);
        if (capture->finish()) {
            capture->pause();
            capture->resume();
        }
    }
    capture->complete();
    capture.reset();
    const auto progress = std::make_shared<RoutedResidentUpload>(1);
    const auto upload = std::make_shared<RoutedLayerUpload>(RoutedLayerUpload{progress, 0});
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaLaunchHostFunc(
        transfer.get(), [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(40)); }, nullptr));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(source.data_ptr(), 1, source.nbytes(), transfer.get()));
    progress->record(0, transfer.get());
    wait.bind(window, workspace, upload);
    check(!upload->landed(), "binding incorrectly completed an upload");
    window.run();
    check(result.item<std::int32_t>() == 0x01010101, "captured resident read preceded its upload");
    wait.routes_published();
    check(upload->landed(), "completed graph wait did not publish upload readiness");
    transfer.synchronize();
    wait.bind(window, workspace, {});
    source.fill_(2);
    window.run();
    check(result.item<std::int32_t>() == 2, "graph retained a prior upload dependency");
}

void resident_upload_contiguous_ranges() {
    using namespace tyloi;
    using namespace tyloi::weights;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapped)
        return;
    constexpr int part = 256;
    const auto cpu = tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kUInt8);
    auto host = cuda::empty({8 * part}, cpu.pinned_memory(true));
    auto packet = cuda::empty({4 * part}, cpu.pinned_memory(true));
    auto ordinary = cuda::empty({8 * part}, cpu);
    auto output = cuda::full({9 * part}, 255, cpu.device(device));
    void* alias = nullptr;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&alias, host.data_ptr(), 0));
    std::vector<RoutedResidentCopy> copies;
    for (int index = 0; index < 8; ++index) {
        const bool direct = index % 4 >= 2;
        auto& source = direct ? host : ordinary;
        auto* bytes = source.data_ptr<std::byte>() + index * part;
        std::memset(bytes, index + 1, part);
        copies.push_back({output.narrow(0, index * part, part), bytes,
                          direct ? static_cast<const std::byte*>(alias) + index * part : nullptr});
    }
    RoutedResidentUpload progress(2);
    const std::array<std::size_t, 2> ends{4, 8};
    check(pack_routed_resident_copies(copies, packet) == 4 * part, "resident upload packed a directly mapped range");
    ordinary.fill_(0);
    queue_routed_resident_copies(copies, ends, packet, cuda::current_stream(device.index), progress);
    progress.wait(1);
    check(progress.ready(0), "resident upload lost the first layer's completion");
    const auto actual = output.cpu();
    for (int index = 0; index < 9 * part; ++index)
        check(actual.data_ptr<std::uint8_t>()[index] == (index / part < 8 ? index / part + 1 : 255),
              "coalesced resident copy corrupted a segment or canary");
}

void compact_pinned_sources() {
    using namespace tyloi::weights;
    constexpr std::size_t MiB = std::size_t(1) << 20;
    constexpr std::size_t budget = 128 * MiB;
    RoutedPinnedHost pool;
    auto first = pool.allocate(0, 8 * MiB, budget, 0, true);
    auto filler = pool.allocate(0, 56 * MiB, budget, 0, true);
    auto second = pool.allocate(0, 8 * MiB, budget, 0, true);
    if (!first || !filler || !second || first->allocation_id() == second->allocation_id()) {
        std::cout << "Pinned compaction requires two registered arenas\n";
        return;
    }
    auto final_fill = pool.allocate(0, 56 * MiB, budget, 0, false);
    std::array<std::uint8_t, 64> pageable{};
    pageable.fill(0x12);
    check(final_fill && !pool.repin(pageable.data(), pageable.size()), "repin grew a full locked-page pool");
    final_fill.reset();
    const auto pinned_bytes = pool.reserved_bytes();
    auto repinned = pool.repin(pageable.data(), pageable.size());
    check(repinned && pool.reserved_bytes() == pinned_bytes &&
              std::equal(pageable.begin(), pageable.end(), repinned->data()),
          "a released interval did not become reusable for pageable weights");
    repinned.reset();
    const auto lowered = pinned_bytes - MiB;
    auto reused = routed_host_backup(
        lowered, [&] { return pool.reserved_bytes(); },
        [&] { return pool.allocate(mfq_current_cuda_device(), MiB, lowered, 0, false); });
    check(reused && pool.reserved_bytes() == pinned_bytes,
          "over-limit pinned backing could not be reused without growth");
    reused.reset();
    Lru<int, std::shared_ptr<MoePinnedExpertArena::Block>> host(budget);
    std::memset(second->data(), 0x5a, second->bytes());
    host.put(1, first, first->bytes());
    const auto second_bytes = second->bytes();
    host.put(2, std::move(second), second_bytes);
    filler.reset();
    const auto* reader = first->data();
    const auto before = pool.reserved_bytes();
    const auto released = pool.compact(
        1, host,
        [](const auto& image) -> const MoePinnedExpertArena::Block* {
            return image.use_count() == 1 ? image.get() : nullptr;
        },
        [](auto& image, auto target) { image = std::move(target); });
    const auto& image = host.at(2);
    check(released > 0 && pool.reserved_bytes() == before - released, "compaction did not release pinned backing");
    check(first->data() == reader && image->allocation_id() == first->allocation_id(),
          "compaction moved a source with a live reader or failed to relocate the idle source");
    check(std::all_of(image->data(), image->data() + image->bytes(), [](auto value) { return value == 0x5a; }),
          "compaction changed packed expert bytes");
    std::cout << "Pinned compaction released backing and preserved an active reader and its neighbor\n";
}

void role_slot_graph(tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr int inputs = 512, hidden = 256, experts = 2;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    auto storage = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
    auto cache = std::make_shared<TqCache>(storage, executor.tq());
    const std::array tables{test_table({expert(2, inputs, hidden), expert(3, inputs, hidden)}, inputs),
                            test_table({expert(3, inputs, hidden), expert(4, inputs, hidden)}, inputs),
                            test_table({expert(4, hidden, inputs), expert(6, hidden, inputs)}, hidden)};
    const std::array<const char*, 3> names{"gate", "up", "down"};
    std::array<tensor::Tensor, 3> projections;
    std::array<std::uint64_t, 3> sources;
    std::array<const weights::RoutedExpertBank*, 3> banks;
    std::array<std::array<std::size_t, experts>, 3> capacity;
    std::size_t budget = 0;
    for (std::size_t role = 0; role < 3; ++role) {
        auto bank = std::make_shared<TqBank>();
        bank->cache = cache;
        bank->experts = experts;
        bank->input = role == 2 ? hidden : inputs;
        bank->out = role == 2 ? inputs : hidden;
        bank->source_id = cache->add(tables[role], bank->out, false,
                                     std::string("model.block.0.mlp.experts.") + names[role] + ".weight");
        projections[role] = tensor::Tensor(bank);
        sources[role] = bank->source_id;
        banks[role] = cache->expert_images(bank->source_id, device.index);
        for (int id = 0; id < experts; ++id)
            capacity[role][id] = weights::routed_upload_stride(banks[role]->bytes(id));
        budget += capacity[role][0];
    }
    check(capacity[0][1] == capacity[1][0] && capacity[1][1] == capacity[0][0] && capacity[2][1] == capacity[2][0] &&
              capacity[0][1] > capacity[2][0] && capacity[2][1] > capacity[0][0],
          "role permutation fixture no longer requires the unique {1,0,2} placement");
    std::vector<float> values(inputs);
    for (int i = 0; i < inputs; ++i)
        values[i] = .001f * std::sin(.071f * float(i + 1));
    auto input = cuda::tensor(values).reshape({1, inputs}).to(options);
    auto ids = cuda::full({1, 1}, 1, options.dtype(tensor::kInt32));
    auto scores = cuda::full({1, 1}, 1, options.dtype(tensor::kFloat32));
    auto output = cuda::empty_like(input);
    const std::array gate_up{projections[0], projections[1]};
    const auto run = [&] {
        weights::ExpertBatch batch(gate_up, projections[2], tensor::Tensor(ids), 0, 1,
                                   ::tyloi::ops::MlpActivation::silu_gated);
        output.copy_(::tyloi::ops::Ffn::combine(
                         ::tyloi::ops::Ffn::routed(tensor::Tensor(input), tensor::Tensor(scores), batch,
                                                   {.activation = ::tyloi::ops::MlpActivation::silu_gated}),
                         tensor::Tensor(scores), {})
                         .dense());
    };
    cuda::DecodeWindow window(mfq_current_cuda_stream());
    // Capture cold so the Graph keeps the mutable resident snapshot path.
    gguf_storage_test::capture_window(window, run);
    executor.drain();
    const auto& layers = cuda::RoutedGraphRegistry::of(window).layers;
    check(layers.size() == 1, "role permutation Graph did not create one shared stage");
    const auto stage = layers.begin()->second;
    stage->pcie_fraction = 1.0;
    check(stage->resident_table.has_value(), "role permutation Graph pinned a fixed resident table");
    const auto nodes = window.nodes();
    const auto fields = [](const TrellisProjectionView& view) {
        return std::tie(view.words, view.descriptors, view.scales, view.relative, view.bias, view.rows,
                        view.stored_columns, view.input_columns, view.gslog, view.columns);
    };
    const auto install = [&](std::int64_t id) {
        storage->resize(0);
        storage->resize(budget);
        std::array<const void*, 3> addresses{};
        for (std::size_t role = 0; role < 3; ++role) {
            auto prepared = storage->prepare(*banks[role], std::span{&id, 1});
            prepared.wait();
            addresses[role] = prepared.images.front().data_ptr();
            prepared.retire();
        }
        executor.drain();
        check(storage->resident_bytes() == budget, "role fixture did not fill exactly one complete expert");
        return addresses;
    };
    install(1);
    window.run();
    executor.drain();
    const auto expected = output.cpu().clone();
    const auto expected_float = expected.to(tensor::kFloat32);
    float peak = 0;
    for (int i = 0; i < inputs; ++i) {
        const auto value = expected_float.data_ptr<float>()[i];
        check(std::isfinite(value), "role permutation resident reference overflowed");
        peak = std::max(peak, std::abs(value));
    }
    check(peak > 0, "role permutation resident reference is trivial");
    check(stage->resident_routes == std::vector<std::int64_t>{1} && stage->selected.empty(),
          "role permutation reference did not use resident GPU arithmetic");
    std::array<tensor::DenseTensor, 3> projected;
    const auto down_input = cuda::full({1, hidden}, .001, options);
    const auto project = [&](std::size_t role) {
        auto projector = executor.projector(cuda::Executor::current_ffn());
        return projector.run(projections[role], role == 2 ? down_input : input, ids).cpu();
    };
    for (std::size_t role = 0; role < 3; ++role)
        projected[role] = project(role).clone();
    executor.drain();

    const auto old_slots = install(0);
    window.run();
    executor.drain();
    check(stage->resident_routes.empty() && stage->selected == std::vector<std::int64_t>{1},
          "role permutation Graph failed to refresh the old resident layout before exchange");
    // Populate ordinary route history. Admission itself remains the production
    // cache path; no direct publisher callback or synthetic slot is involved.
    std::array<std::int64_t, 16> hot;
    hot.fill(1);
    cache->observe_routes(sources, hot, int(hot.size()), 0, int(hot.size()), device.index, false);
    const auto reads = metric(*cache, "ssd_expert_read_count");
    const auto exchanged = metric(*cache, "gguf_graph_expert_exchange_bytes");
    storage->admit_routes(device, 0);
    check(metric(*cache, "gguf_graph_expert_exchange_bytes") > exchanged,
          "public admission did not perform the required role permutation");
    // Replay joins the real exchange ticket. Readback/assertions happen only
    // after Graph completion, not after CPU publication of the new keys.
    for (int replay = 0; replay < 2; ++replay) {
        window.run();
        executor.drain();
        const auto actual = output.cpu();
        check(actual.nbytes() == expected.nbytes() &&
                  !std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()),
              "role permutation changed the same resident Graph arithmetic bits");
        check(stage->resident_routes == std::vector<std::int64_t>{1} && stage->selected.empty(),
              "role permutation replay used stale resident expert keys");
    }
    const auto views = stage->resident_table->views<TrellisProjectionView>();
    const std::array<std::size_t, 3> mapping{1, 0, 2};
    for (std::size_t role = 0; role < 3; ++role) {
        const std::int64_t incoming = 1;
        const auto image = cache->get(sources[role], &incoming, 1, device.index).front();
        check(image.image().data_ptr() == old_slots[mapping[role]],
              "public cache did not map the incoming role to the expected victim slot");
        const auto wanted = cuda::tq::view(image);
        check(fields(views[role * experts + incoming]) == fields(wanted) && !views[role * experts].words,
              "Graph typed snapshot retained an outgoing role layout or address");
        const auto actual = project(role);
        check(actual.nbytes() == projected[role].nbytes() &&
                  !std::memcmp(actual.data_ptr(), projected[role].data_ptr(), actual.nbytes()),
              "role permutation changed an independent per-role projection");
    }
    check(window.nodes() == nodes && storage->resident_bytes() == budget &&
              metric(*cache, "ssd_expert_read_count") == reads,
          "role permutation changed slot accounting or reread a cached source");
    std::cout << "Public TQ role-slot permutation: same Graph, typed views, three projection oracles and repeat bit "
                 "parity PASS\n";
}

} // namespace tyloi::cuda::test::tq_cache_cases
