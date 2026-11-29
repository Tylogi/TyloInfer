#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/kernels/projection/dense.h"
#include "engine/weights/encoding/tq/table.h"
#include "engine/weights/moe/residency/prefill_routes.h"
#include "engine/weights/moe/residency/retention.h"
#include "engine/weights/moe/residency/startup_profile.h"
#include "engine/weights/tq/cache.h"
#include "engine/weights/tq/image.h"
#include "engine/weights/cache/routed_admission.h"
#include "engine/weights/cache/routed_host.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using Bytes = std::vector<std::uint8_t>;
void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void verify_prompt_routes() {
    using namespace tyloi;
    engine::RouteHistory history({{3, true}, {3, true}},
        engine::RouteHistory::HeatMode::count, engine::expert_usage_retention);
    const std::array rows{2, 3};
    weights::PrefillRouteJournal prompt(rows);
    const std::array<std::int32_t, 3> first{0, 0, 2};
    const std::array<std::int32_t, 2> last{2, 2};
    const std::array<std::int32_t, 5> repeated{1, 1, 2, 2, 2};
    prompt.observe(0, 3, first, 3, 0, 5, 0, 2);
    prompt.observe(0, 3, last, 2, 3, 5, 0, 2);
    prompt.observe(0, 3, repeated, 5, 0, 5, 1, 2);
    prompt.observe(1, 3, repeated, 5, 0, 5, 0, 2);
    const auto& complete = std::as_const(prompt);
    const auto counts = complete.refill_heat(0, false);
    const auto tail = complete.refill_heat(0, true);
    const auto newest_two = 1.f + engine::expert_usage_decay(1);
    const auto newest_three = newest_two + engine::expert_usage_decay(2);
    check(counts.scores == std::vector{engine::expert_prefill_usage(2, 5),
              engine::expert_prefill_usage(2, 5), engine::expert_prefill_usage(6, 5)} &&
        counts.margin == engine::expert_replacement_margin * engine::expert_prefill_usage(1, 5),
        "prompt refill scores did not combine every request and visit");
    check(tail.scores.size() == 3 && tail.margin == counts.margin &&
        std::abs(tail.scores[0] - counts.scores[0] - newest_two) < 1e-5f &&
        std::abs(tail.scores[1] - counts.scores[1] - newest_two) < 1e-5f &&
        std::abs(tail.scores[2] - counts.scores[2] - 2.f * newest_three) < 1e-5f,
        "cold refill did not use each request's own tail positions");
    check(complete.refill_heat(1, true).scores.empty() && complete.refill_heat(2, false).scores.empty(),
        "missing prompt visits contributed refill scores");
    const std::array<std::uint8_t, 2> accepted{0, 1};
    const std::array<std::int32_t, 1> decoded{1};
    history.seed(0, std::array{1.f, 2.f, 0.f});
    history.observe(0, decoded, 1);
    check(prompt.commit(history, accepted, false), "complete prompt routes were not published");
    check(history.heat(0, 1) == 2.f && history.total_heat(0, 1) == 3.f &&
        history.heat(0, 2) == 0.f, "warm prompt replaced decode observations");
    const auto warm_heat = engine::expert_prefill_usage(6, 3) + 2.f * newest_three;
    check(history.refill_heat(0, 0) == 1.f && history.refill_heat(0, 1) == 3.f &&
        std::abs(history.refill_heat(0, 2) - warm_heat) < 1e-5f,
        "cancelled packed lane affected expert heat");
    check(history.refill_heat(1, 2) == 0, "partial repeated visit affected expert heat");

    weights::PrefillRouteJournal cancelled(rows);
    cancelled.observe(0, 3, repeated, 5, 0, 5);
    const std::array<std::uint8_t, 2> rejected{0, 0};
    check(!cancelled.commit(history, rejected, true) &&
        std::abs(history.refill_heat(0, 2) - warm_heat) < 1e-5f, "cancelled prompt replaced refill heat");
    history.clear_refill_heat(0);
    check(history.refill_heat(0, 2) == 0.f && history.total_heat(0, 1) == 3.f,
        "finished refill changed decode observations");

    weights::PrefillRouteJournal cold(rows);
    const std::array<std::int32_t, 5> split{2, 2, 1, 1, 0};
    cold.observe(0, 3, std::span{split}.first(3), 3, 0, 5);
    cold.observe(0, 3, std::span{split}.last(2), 2, 3, 5);
    cold.displace(0, 1);
    check(cold.commit(history, accepted, true) && history.heat(0, 2) == 0 &&
        history.heat(0, 0) == engine::expert_prefill_usage(1, 3) + 1.f &&
        std::abs(history.heat(0, 1) - engine::expert_prefill_usage(2, 3) -
            engine::expert_usage_decay(1) - engine::expert_usage_decay(2)) < 1e-5f,
        "cold prompt did not preserve the accepted request's route positions");
    const auto displaced = cold.take_displacements();
    check(displaced.bundles.size() == 1 && displaced.bundles[0] &&
        history.refill_heat(0, 1) == history.heat(0, 1) && history.refill_margin(0) > 0.f,
        "cold prompt did not price its vacant expert slots using the accepted decode heat");
}

double metric(TqCache& cache, const char* name) {
    for (const auto& [key, value] : cache.metrics()) if (key == name) return value;
    throw std::runtime_error("missing cache metric");
}

void warm_refill_replacements() {
    using Admission = tyloi::weights::RoutedAdmission;
    Admission admission;
    std::vector<Admission::Candidate> candidates;
    const auto add = [&](std::size_t bundle, float heat, std::size_t bytes, bool mapped) {
        const auto index = candidates.size();
        Admission::Candidate entry{bundle, index, heat, false, {}};
        entry.refill_margin = .5f;
        for (std::uint64_t role = 1; role <= 3; ++role)
            entry.images.push_back({(role << 32) | index, bytes, 256, true, mapped});
        candidates.push_back(std::move(entry));
    };
    add(0, 1.f, 128, true);
    candidates[0].displaced = candidates[0].refill_slot = true;
    {
        auto refill = candidates[0];
        const auto headroom = [&](std::size_t available) {
            return Admission::device_headroom(std::span{&refill, 1}, available, [] {
                return std::size_t{2048};
            });
        };
        check(headroom(767) == 0 && headroom(768) == 768,
            "GPU headroom query must require space for the full missing expert");
        refill.images[0].resident = true;
        check(headroom(511) == 0 && headroom(512) == 512,
            "already-resident projections must not count against refill headroom");
        refill.images[1].source = false;
        check(headroom(512) == 0, "GPU headroom queried for an incomplete refill source");
    }
    add(1, 20.f, 128, true);
    add(0, 19.f, 160, true);
    add(0, 18.f, 128, false);
    add(0, 3.f, 128, true);
    add(0, 1.25f, 128, true);
    const auto plan = [&]() -> const auto& {
        return admission.plan(candidates, 3 * 256, 0, 4096, 0, 1, false, 0, [](auto&) {});
    };
    const auto& replacement = plan();
    check(replacement.size() == 1 && replacement[0].incoming == 4 && replacement[0].replaced == 0,
        "warm refill did not choose an equally sized RAM-ready expert from the same layer");
    candidates[0].images[0].recovery_bytes = 128;
    const auto& avoided_read = plan();
    check(avoided_read.size() == 1 && avoided_read[0].incoming == 4 && avoided_read[0].replaced == 0,
        "warm refill could not replace a displaced expert that would require a storage read");
    candidates[0].refill_slot = false;
    const auto& ordinary = plan();
    check(ordinary.size() == 1 && ordinary[0].incoming == 0 && !ordinary[0].replaced,
        "warm refill replaced an expert outside the current prompt journal");
    candidates[0].refill_slot = true;
    candidates[0].images[0].recovery_bytes = 0;
    candidates[4].images[0].source = false;
    const auto& missing_source = plan();
    check(missing_source.size() == 1 && missing_source[0].incoming == 0,
        "warm refill added a storage read or ignored the replacement margin");
}

void live_route_selection() {
    using namespace tyloi::weights;
    RoutedAdmission admission;
    ExpertRetentionIndex index;
    const std::array<std::uint64_t, 3> sources{1, 1, 2};
    index.reserve(sources);
    index.bind(sources, 0, 4);
    std::map<std::uint64_t, int> entries{{(1ULL << 32) | 1, 0}, {(2ULL << 32) | 1, 0},
                                        {(1ULL << 32) | 2, 0}, {(2ULL << 32) | 4, 0}};
    std::size_t inspected = 0;
    const auto census = [&](std::size_t revision) {
        return admission.resident_roles(index, revision, 4, entries,
            [&](auto key) { ++inspected; return std::optional{key}; },
            [](const auto& value) -> const auto& { return value; });
    };
    const auto resident = census(1);
    const auto required = RoutedAdmission::role_count(sources);
    ExpertRetention item{0, 0, 256, 1.f, false};
    check(required == 2 && resident[0].count == 0 && resident[1].count == 2 && resident[2].count == 1 &&
          resident[3].count == 0 && resident[1].slots[0] == &entries.at((1ULL << 32) | 1) &&
          resident[1].slots[1] == &entries.at((2ULL << 32) | 1) && resident[2].slots[1] == nullptr,
          "shared resident census miscounted merged roles or included an absent expert");
    const std::array<ExpertRetention, 4> experts{{
        {0, 0, 256, 2.5f, false}, {1, 0, 256, 1.f, true},
        {2, 0, 256, 20.f, false}, {3, 1, 256, 30.f, false}}};
    const auto challenger = RoutedAdmission::hottest_missing(experts, resident, 0);
    check(challenger == 2.5f, "resident and foreign experts inflated the incoming heat bound");
    check(!RoutedAdmission::live_candidate(item, resident[0].count, required, challenger) &&
          RoutedAdmission::live_candidate(item, resident[1].count, required, challenger) &&
          !RoutedAdmission::live_candidate(item, resident[2].count, required, challenger),
          "live selection inspected an ineligible expert or lost an exact-margin exchange");
    check(!RoutedAdmission::live_candidate(experts[1], resident[1].count, required, 2.49f),
          "unchallenged resident was included in the candidate snapshot");
    item.heat = tyloi::engine::expert_min_admission_heat;
    check(RoutedAdmission::live_candidate(item, resident[0].count, required, challenger),
          "live selection lost a candidate at the heat threshold");
    item.retained = true;
    item.heat = 0.f;
    check(RoutedAdmission::live_candidate(item, resident[2].count, required, challenger),
          "live selection lost a retained partial expert");
    const auto new_image = (2ULL << 32) | 2;
    entries.emplace(new_image, 0);
    admission.resident_changed(index, 2, new_image, [&] { return &entries.at(new_image); });
    check(census(2)[2].count == 2 && inspected == 4, "known slot mutation rebuilt the entire census");
    entries.erase(new_image);
    check(census(3)[2].count == 1 && inspected == 8, "untracked slot mutation kept a stale placement");

    std::vector<RoutedAdmission::Candidate> candidates;
    const auto add = [&](std::size_t capacity, float heat, bool resident, bool mapped) {
        const auto id = candidates.size();
        RoutedAdmission::Candidate entry{0, id, heat, false, {}};
        entry.images.push_back({id, 128, capacity, true, mapped, resident});
        candidates.push_back(std::move(entry));
    };
    add(512, 8.f, false, true);
    add(256, 8.f, false, false);
    add(512, 0.f, true, false);
    add(256, 0.f, true, false);
    const auto plan = [&](std::size_t room) -> const auto& {
        return admission.plan(candidates, 0, 0, room, 0, 1, true, 0, [](auto&) {});
    };
    const auto& with_room = plan(128);
    check(with_room.size() == 1 && with_room[0].incoming == 1 && with_room[0].outgoing == 3,
          "live ranking changed the capacity-class order for equal gains");
    const auto& without_room = plan(0);
    check(without_room.size() == 1 && without_room[0].incoming == 0 && without_room[0].outgoing == 2,
          "live ranking stopped at an exchange with insufficient packet space");
    candidates[0].heat = candidates[1].heat = 2.f;
    candidates[2].images[0].source = candidates[3].images[0].source = true;
    const auto& with_packing_cost = plan(128);
    check(with_packing_cost.size() == 1 && with_packing_cost[0].incoming == 0,
          "an exchange requiring host packing used the same margin as a mapped source");
    candidates[0].heat = candidates[1].heat = 8.f;
    candidates[2].images[0].capacity = 256;
    check(plan(0).empty(), "live ranking reused a stale slot capacity after relocation");

    RoutedAdmission::Candidate spare{0, 0, tyloi::engine::expert_min_admission_heat, false, {}};
    spare.images.push_back({1, 128, 256, true, true, false});
    check(!spare.select_for_refill(false) && !RoutedAdmission::fits_new_slots(spare, 256),
          "a non-prompt boundary admitted an unretained candidate");
    check(spare.select_for_refill(true) && RoutedAdmission::fits_new_slots(spare, 256),
          "prompt-hot RAM source did not use spare expert capacity");
    spare.images[0].source = false;
    check(!RoutedAdmission::fits_new_slots(spare, 256), "spare refill attempted a file read");
}

void resident_upload_signal_reuse() {
    using namespace tyloi;
    using namespace tyloi::weights;
    const auto index = mfq_current_cuda_device();
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, index));
    if (!mapped) return;
    const Device device(kCUDA, index);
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

    const auto bytes = TensorOptions{}.device(kCPU).dtype(kUInt8);
    const auto packet = cuda::full({128}, 19, bytes.pinned_memory(true));
    const auto payload = cuda::full({64}, 73, bytes.device(device));
    const auto target = cuda::full({64}, 0, bytes);
    const auto staging = packet.narrow(0, 64, 64);
    const auto progress = std::make_shared<RoutedResidentUpload>(1);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(staging.data_ptr(), payload.data_ptr(), payload.nbytes(),
        cudaMemcpyDeviceToHost, stream));
    progress->record(0, stream);
    const RoutedAdmission::Backup backup{1, target, {},
        std::make_shared<RoutedLayerUpload>(RoutedLayerUpload{progress, 0}), false, staging};
    backup.publish_staged();
    check(!backup.staging.defined() && target.data_ptr<std::uint8_t>()[63] == 73 &&
        packet.data_ptr<std::uint8_t>()[63] == 19, "resident packet backup exposed an incomplete image or changed the upload range");
}

void resident_upload_orders_graph() {
    using namespace tyloi;
    using namespace tyloi::weights;
    const Device device(kCUDA, mfq_current_cuda_device());
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapped) return;
    const auto stream = cuda::current_stream(device.index).stream();
    cuda::Stream transfer(device.index);
    const auto options = TensorOptions{}.device(device).dtype(kInt32);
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
    TYLOINFER_NATIVE_CUDA_CHECK(cudaLaunchHostFunc(transfer.get(), [](void*) {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }, nullptr));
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
    const Device device(kCUDA, mfq_current_cuda_device());
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapped) return;
    constexpr int part = 256;
    const auto cpu = TensorOptions{}.device(kCPU).dtype(kUInt8);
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
    check(pack_routed_resident_copies(copies, packet) == 4 * part,
        "resident upload packed a directly mapped range");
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
    check(final_fill && !pool.repin(pageable.data(), pageable.size()),
        "repin grew a full locked-page pool");
    final_fill.reset();
    const auto pinned_bytes = pool.reserved_bytes();
    auto repinned = pool.repin(pageable.data(), pageable.size());
    check(repinned && pool.reserved_bytes() == pinned_bytes &&
        std::equal(pageable.begin(), pageable.end(), repinned->data()),
        "a released interval did not become reusable for pageable weights");
    repinned.reset();
    const auto lowered = pinned_bytes - MiB;
    auto reused = routed_host_backup(lowered, [&] { return pool.reserved_bytes(); },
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
    const auto released = pool.compact(1, host, [](const auto& image) -> const MoePinnedExpertArena::Block* {
        return image.use_count() == 1 ? image.get() : nullptr;
    }, [](auto& image, auto target) { image = std::move(target); });
    const auto& image = host.at(2);
    check(released > 0 && pool.reserved_bytes() == before - released, "compaction did not release pinned backing");
    check(first->data() == reader && image->allocation_id() == first->allocation_id(),
        "compaction moved a source with a live reader or failed to relocate the idle source");
    check(std::all_of(image->data(), image->data() + image->bytes(), [](auto value) { return value == 0x5a; }),
        "compaction changed packed expert bytes");
    std::cout << "Pinned compaction released backing and preserved an active reader and its neighbor\n";
}
Bytes expert(unsigned salt, unsigned width = 256) {
    constexpr unsigned rows = 256, gs = 16;
    const unsigned bits = 3 + salt % 2;
    const unsigned scales = rows * (width / gs) / 2;
    const unsigned packed = rows * width * bits / 8;
    Bytes wire(64 + rows * 8 + scales + packed);
    std::memcpy(wire.data(), "RTRELL05", 8);
    for (const auto [offset, value] : std::vector<std::pair<unsigned, unsigned>>{
            {8, 5}, {12, rows}, {16, width}, {24, gs}, {28, packed}})
        tyloi::TqLayout::integer(wire.data() + offset, value, 4);
    for (unsigned row = 0; row < rows; ++row)
        tyloi::TqLayout::integer(wire.data() + 64 + row * 8,
            row * width * bits / 32 | (std::uint64_t(bits - 1) << 32) |
                (std::uint64_t(0x3c00) << 40), 8);
    std::fill(wire.begin() + 64 + rows * 8, wire.end(), std::uint8_t(salt));
    return wire;
}

void workspace_budget(const std::shared_ptr<tyloi::TqTable>& table,
        const std::vector<Bytes>& expected, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    struct BorrowOption {
        std::optional<std::string> previous = cuda::env_value("TYLOINFER_PREFILL_BORROW");
        BorrowOption() { cuda::env_set("TYLOINFER_PREFILL_BORROW", "1"); }
        ~BorrowOption() {
            if (previous) cuda::env_set("TYLOINFER_PREFILL_BORROW", previous->c_str());
            else cuda::env_clear("TYLOINFER_PREFILL_BORROW");
        }
    } borrow_option;
    constexpr std::size_t KiB = 1024;
    for (const std::size_t requested : {192 * KiB, 32 * KiB, std::size_t{0}}) {
        // One byte cannot retain an encoded expert. Recovery must therefore
        // tolerate the missing RAM copy and use the ordinary source path.
        TqCache cache(128 * KiB, 1, 0, false, executor.tq());
        const auto source = cache.add(table, 256);
        std::array<const void*, 2> addresses{};
        std::size_t workspace_bytes = 0;
        for (std::int64_t expert = 0; expert < 2; ++expert) {
            auto image = cache.get(source, &expert, 1, 0).front().image();
            addresses[expert] = image.data_ptr();
            workspace_bytes += image.storage()->bytes;
            auto host = image.cpu();
            check(host.nbytes() == expected[expert].size() &&
                !std::memcmp(host.data_ptr(), expected[expert].data(), host.nbytes()),
                "workspace fixture changed its initial expert");
        }
        check(metric(cache, "ram_expert_payload_bytes") == 0,
            "workspace fixture unexpectedly retained a RAM expert");
        {
            auto regions = cache.take_workspace(0, workspace_bytes);
            check(regions.size() == addresses.size(), "TQ could not borrow independent expert allocations together");
            cache.return_workspace(weights::WorkspaceRegions{});
            for (std::int64_t expert = 0; expert < 2; ++expert)
                check(cache.get(source, &expert, 1, 0).front().image().data_ptr() == addresses[expert],
                    "an untouched loan replaced its original expert allocation");
        }
        auto owners = cache.take_workspace(0, 1);
        check(owners.size() == 1, "TQ did not lend an independently owned expert backing");
        const auto& storage = owners.front();
        const std::int64_t borrowed = storage->base == addresses[0] ? 0 : 1;
        check(storage->base == addresses[borrowed], "TQ loan returned an unrelated backing");
        check(cache.take_workspace(0, 1).empty() && cache.lendable_bytes(0) == 0,
            "TQ lent expert storage twice during an active loan");
        const auto active_cap = metric(cache, "expert_cache_budget_bytes");
        check(active_cap == metric(cache, "resident_expert_cache_bytes"),
            "TQ loan left admission capacity for its borrowed bytes");
        cache.restore_decode(tyloi::Device(tyloi::kCUDA, 0), 0);
        check(metric(cache, "expert_cache_budget_bytes") == active_cap,
            "decode preparation reopened an active workspace loan");
        const auto remaining = cache.resident_bytes();
        cache.resize(requested);
        const auto resized_cap = std::min(requested, remaining);
        check(cache.budget() == requested &&
            metric(cache, "expert_cache_budget_bytes") == double(resized_cap),
            "active TQ loan lost the new cap or reopened its borrowed capacity");
        cache.restore_decode(tyloi::Device(tyloi::kCUDA, 0), 0);
        cache.admit_routes(tyloi::Device(tyloi::kCUDA, 0), 0);
        check(metric(cache, "expert_cache_budget_bytes") == double(resized_cap) &&
            cache.take_workspace(0, 1).empty(), "active TQ loan grew after resize");
        auto workspace = cuda::from_blob(storage->base,
            {static_cast<std::int64_t>(storage->bytes)},
            TensorOptions{}.device(kCUDA).dtype(kUInt8));
        workspace.fill_(0xa5);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
        workspace = {};
        owners.clear();
        cache.return_workspace();
        cache.return_workspace();
        check(cache.budget() == requested &&
            metric(cache, "expert_cache_budget_bytes") == double(requested),
            "TQ loan return restored an obsolete budget");
        const auto reads = metric(cache, "ssd_expert_read_count");
        auto recovered = cache.get(source, &borrowed, 1, 0).front().image().cpu();
        check(recovered.nbytes() == expected[borrowed].size() &&
            !std::memcmp(recovered.data_ptr(), expected[borrowed].data(), recovered.nbytes()),
            "overwritten TQ loan was returned as valid expert data");
        check(metric(cache, "ssd_expert_read_count") > reads &&
            metric(cache, "resident_expert_cache_bytes") <= double(requested),
            "TQ source recovery bypassed the restored cache cap");
    }
    std::cout << "TQ workspace duplicate loan, resized cap, decode freeze and source recovery passed\n";
}

void live_admission(const std::shared_ptr<tyloi::TqTable>& table,
        const std::vector<Bytes>& expected, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr std::size_t slot_bytes = 64 << 10;
    TqCache cache(slot_bytes, 1 << 20, 0, false, executor.tq());
    const auto source = cache.add(table, 256);
    std::int64_t old = 0, incoming = 1;
    const void* address = nullptr;
    {
        auto value = cache.get(source, &old, 1, 0).front();
        address = value.image().data_ptr();
        value.image().cpu();
    }
    check(metric(cache, "ram_expert_payload_bytes") == 0,
        "live admission fixture needs a GPU image without a RAM backup");
    TqCache::UploadArena arena{cuda::empty({static_cast<std::int64_t>(slot_bytes)},
        TensorOptions{}.device(kCUDA).dtype(kUInt8))};
    cache.get(source, &incoming, 1, 0, &arena).front().image().cpu();
    const auto reads = metric(cache, "ssd_expert_read_count");
    // Repeated logical roles share one physical slot. The incoming expert
    // has different packed bits but belongs to the same capacity class.
    const std::array banks{source, source, source};
    const std::array<std::int64_t, 3> selected{1, 1, 1};
    cache.observe_routes(banks, selected, 1, 0, 1, 0, false);
    cache.admit_routes(Device(kCUDA, 0), 0);
    auto promoted = cache.get(source, &incoming, 1, 0).front().image();
    check(promoted.data_ptr() == address && cache.resident_bytes() == slot_bytes,
        "live admission did not reuse the equal-capacity physical slot");
    auto actual = promoted.cpu();
    check(actual.nbytes() == expected[1].size() &&
        !std::memcmp(actual.data_ptr(), expected[1].data(), actual.nbytes()),
        "live admission retained the outgoing TQ view or changed its packed bytes");
    auto recovered = cache.get(source, &old, 1, 0).front().image().cpu();
    check(recovered.nbytes() == expected[0].size() &&
        !std::memcmp(recovered.data_ptr(), expected[0].data(), recovered.nbytes()),
        "live admission overwrote an expert before its RAM backup completed");
    check(metric(cache, "ssd_expert_read_count") == reads,
        "live admission or its pending RAM backup reread the source");
    check(cache.resident_bytes() <= slot_bytes,
        "live admission invented additional GPU capacity");
    std::cout << "Shared live admission capacity class, aliased roles and pending RAM backup passed\n";
}

void restore_displaced_routes(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor) {
    constexpr std::size_t group_bytes = 3 * (64 << 10);
    TqCache cache(group_bytes, 1 << 20, 0, false, executor.tq());
    const std::array banks{cache.add(table, 256), cache.add(table, 256), cache.add(table, 256)};
    cache.prime_sources(tyloi::Device(tyloi::kCUDA, 0), 0, {});
    check(cache.resident_bytes() == group_bytes, "TQ did not preload the first expert group");
    cache.resize(0, true);
    const auto device = tyloi::Device(tyloi::kCUDA, 0);
    const auto source_reads = metric(cache, "ssd_expert_read_count");
    const auto evictions = metric(cache, "expert_cache_evictions");
    cache.resize(2 * group_bytes);
    std::array<std::int64_t, 16> routes;
    routes.fill(1);
    cache.observe_routes(banks, routes, static_cast<int>(routes.size()), 0,
        static_cast<int>(routes.size()), 0, false);
    cache.resize(0);
    cache.restore_decode(device, 0, true);
    check(cache.resident_bytes() == 0, "TQ displacement consumed unavailable device capacity");
    cache.resize(2 * group_bytes);
    cache.restore_decode(device, 0, true);
    check(cache.resident_bytes() == 2 * group_bytes && metric(cache, "tq_route_admit_groups") == 2,
        ("TQ did not restore the displaced expert group without new route heat: bytes=" +
            std::to_string(cache.resident_bytes()) + " groups=" +
            std::to_string(metric(cache, "tq_route_admit_groups"))).c_str());
    check(metric(cache, "ssd_expert_read_count") == source_reads &&
        metric(cache, "expert_cache_evictions") == evictions,
        "TQ graph restore evicted residents or read uncached experts");
}

void restore_displaced_from_checkpoint(const std::shared_ptr<tyloi::TqTable>& table,
        tyloi::cuda::Executor& executor) {
    constexpr std::size_t group_bytes = 3 * (64 << 10);
    const auto device = tyloi::Device(tyloi::kCUDA, 0);
    TqCache cache(group_bytes, 1, 0, false, executor.tq());
    const std::array banks{
        cache.add(table, 256, false, "model.block.0.mlp.experts.gate.weight"),
        cache.add(table, 256, false, "model.block.0.mlp.experts.up.weight"),
        cache.add(table, 256, false, "model.block.0.mlp.experts.down.weight")};
    cache.prime_sources(device, 0, {});
    check(cache.resident_bytes() == group_bytes, "TQ checkpoint restore fixture did not fill a complete slot");
    const std::int64_t displaced = 0;
    const auto check_slot = [&] {
        const tyloi::TensorStorage* backing = nullptr;
        std::size_t offset = 0;
        for (const auto bank : banks) {
            const auto image = cache.get(bank, &displaced, 1, 0).front();
            if (!backing) {
                backing = image.storage().get();
                offset = image.byte_offset();
            }
            check(image.storage().get() == backing && image.byte_offset() == offset,
                "expert projections did not retain contiguous views of the same slot");
            offset += group_bytes / banks.size();
        }
    };
    check_slot();
    std::array<std::int64_t, 16> routes;
    routes.fill(1);
    cache.observe_routes(banks, routes, static_cast<int>(routes.size()), 0,
        static_cast<int>(routes.size()), 0, false);
    {
        const auto lease = cache.get(banks[0], &displaced, 1, 0).front();
        check(cache.take_workspace(device, group_bytes).empty(),
            "loan exposed a physical expert slot with a live projection lease");
    }
    auto borrowed = cache.take_workspace(device, group_bytes);
    check(borrowed.size() == 1 && borrowed.front()->bytes >= group_bytes && cache.resident_bytes() == 0,
        "expert slot loan did not reclaim the entire shared backing");
    borrowed.clear();
    cache.return_workspace();
    const auto before = metric(cache, "ssd_expert_read_count");
    cache.restore_decode(device, 0, true);
    check_slot();
    check(cache.resident_bytes() == group_bytes && metric(cache, "tq_route_admit_groups") == 1 &&
        metric(cache, "ssd_expert_read_count") == before + banks.size(),
        "checkpoint recovery did not restore all projections of the original slot");
}

void residual_epilogues(const tyloi::encoding::TqTensor& weight) {
    using namespace tyloi;
    constexpr std::int64_t streams = 4;
    const auto options = TensorOptions{}.device(weight.device()).dtype(kFloat32);
    const auto injection = cuda::full({streams, weight.size(1)}, 0.02, options.dtype(kBFloat16));
    TqProjectionGroup projection_group({weight});
    const auto close = [](const DenseTensor& result, const DenseTensor& reference) {
        check(result.defined() && result.sizes() == reference.sizes(), "TQ fused GR result has the wrong shape");
        auto actual = result.cpu(), expected = reference.cpu();
        for (std::int64_t i = 0; i < actual.numel(); ++i)
            check(std::abs(actual.data_ptr<float>()[i] - expected.data_ptr<float>()[i]) < 2e-6f,
                "TQ fused GR changed projection arithmetic");
    };
    for (int rows = 1; rows <= 4; ++rows) {
        const auto input = cuda::full({rows, weight.size(1)}, 0.015, options);
        const auto normalized = cuda::full({rows, weight.size(0)}, -0.125, options);
        const auto projected = cuda::tq::project(weight, nullptr, input);
        close(projected, projection_group.forward(nullptr, input).front());
        const auto down = mfq_qwen4_exp::gated_residual_bottleneck(projected, streams);
        close(cuda::tq::residual_epilogue(weight, input, {}, streams, false), down);
        close(cuda::tq::residual_epilogue(weight, input, {}, streams, true),
            mfq_qwen4_exp::gated_residual_injection(projected, streams));
        close(cuda::tq::residual_epilogue(weight, input, normalized, streams, false),
            mfq_qwen4_exp::gated_residual_mix(projected, normalized, streams));
        const auto combined = cuda::tq::residual_down(weight, input, injection, streams);
        check(combined.size() == 2, "TQ did not combine down and dense injection");
        close(combined[0], down);
        close(combined[1], try_gr_bf16_injection_cuda(input, injection, streams));
        check(!cuda::tq::residual_epilogue(weight, input.to(kFloat16), {}, streams, false).defined(),
            "TQ fused GR silently changed FP16 intermediate rounding");
    }
}

void long_residual_projection(tyloi::cuda::Executor& executor) {
    constexpr std::int64_t rows = 256, width = 4352;
    const auto wire = expert(3, width);
    auto source = std::make_shared<tyloi::TqRows>(wire.size(), [&](std::uint64_t offset, std::byte* target, std::size_t size) {
        check(offset <= wire.size() && size <= wire.size()-offset, "invalid long TQ test read");
        std::memcpy(target, wire.data()+offset, size);
    });
    const auto table = std::make_shared<tyloi::TqTable>(
        std::vector<std::shared_ptr<tyloi::TqRows>>{std::move(source)}, rows, rows, wire.size());
    TqCache cache(2 << 20, 2 << 20, 0, false, executor.tq());
    const auto id = cache.add(table, rows);
    const std::int64_t first = 0;
    residual_epilogues(cache.get(id, &first, 1, 0).front());
}

void routed_graph(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor, bool mixed = false) {
    using namespace tyloi;
    constexpr std::int64_t width = 256, experts = 8, routes = 2;
    constexpr std::size_t resident_group_bytes = 3 * (64 << 10);
    auto cache = std::make_shared<TqCache>(mixed ? resident_group_bytes : 0, 1 << 20, 0, false, executor.tq());
    const auto bank = [&] {
        auto value = std::make_shared<TqBank>();
        value->cache = cache;
        value->source_id = cache->add(table, width);
        value->experts = experts;
        value->out = value->input = width;
        return value;
    };
    const TqMoeBanks banks{bank(), bank(), bank(), {}};
    cache->prime_sources(tyloi::Device(tyloi::kCUDA, 0), 0, {});
    if (mixed) check(cache->resident_bytes() == resident_group_bytes, "TQ graph fixture needs one GPU expert group");
    const bool fixed_upload = cuda::default_context(0)->supports_async_allocations() &&
        cuda::env_flag("TYLOINFER_TQ_GRAPH_MAPPED_ROUTES", true) &&
        metric(*cache, "ram_expert_pinned_reserved_bytes") > 0;
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat32);
    std::int64_t resident_expert = 0;
    for (const auto rows : {1, 2, 4, 9}) {
        if (!tq_graph_supports_tokens(rows) || (rows == 9 && !mixed)) continue;
        const auto input = cuda::full({rows, width}, 0.0125, options.dtype(kFloat16));
        const auto weights = cuda::full({rows, routes}, 0.5, options);
        const auto ids_for = [&](int shift) {
            std::vector<std::int64_t> selected(rows * routes);
            for (int i = 0; i < rows * routes; ++i) selected[i] = shift < 0 ? 0 : (i + shift) % experts;
            return cuda::tensor(selected, options.dtype(kInt64)).reshape({rows, routes});
        };
        auto ids = ids_for(0);
        auto output = cuda::empty({rows, width}, input.options());
        cuda::DecodeWindow window(mfq_current_cuda_stream());
        const auto record = [&] {
            if (rows != 9) {
                output.copy_(banks.forward(*executor.tq(), input, ids, weights));
                return;
            }
            constexpr std::int64_t tile_rows = 8;
            for (std::int64_t start = 0; start < rows; start += tile_rows) {
                const auto count = std::min<std::int64_t>(tile_rows, rows - start);
                auto mode = cuda::Executor::current_ffn();
                mode.tile = static_cast<int>(start / tile_rows);
                mode.tiles = 2;
                const auto scope = executor.enter(mode);
                auto tile = banks.forward(*executor.tq(), input.narrow(0, start, count), ids.narrow(0, start, count),
                    weights.narrow(0, start, count), 0.f, nullptr, 0, -1, start, rows);
                output.narrow(0, start, count).copy_(tile);
            }
        };
        auto capture = window.begin_capture();
        while (capture->next()) {
            record();
            if (capture->finish()) {
                capture->pause();
                capture->resume();
            }
        }
        capture->complete();
        capture.reset();

        for (const auto shift : {0, 2, -1, 4, 0}) {
            if (mixed && shift == 4) {
                cache->resize(0);
                cache->resize(resident_group_bytes);
                resident_expert = shift;
                for (const auto& bank : {banks.gate, banks.up, banks.down})
                    check(cache->get(bank->source_id, &resident_expert, 1, 0).size() == 1,
                        "TQ graph fixture could not replace its resident group");
                executor.drain();
                check(cache->resident_bytes() == resident_group_bytes, "TQ graph fixture lost its resident group");
            }
            ids.copy_(ids_for(shift));
            const auto expected = [&] {
                const tyloi::weights::PrefillExpertResidency preserve(mixed);
                return banks.forward(*executor.tq(), input, ids, weights).to(kFloat32);
            }();
            const auto direct = metric(*cache, "ram_expert_direct_pcie_read_bytes");
            const auto transferred = metric(*cache, "ram_expert_pcie_read_bytes");
            const auto hits = metric(*cache, "expert_cache_hits");
            window.run();
            if (fixed_upload && mixed) {
                std::size_t cold_bytes = 0;
                bool routed_to_resident = false;
                std::array<bool, experts> seen{};
                for (int route = 0; route < (shift < 0 ? 1 : rows * routes); ++route) {
                    const auto expert = shift < 0 ? 0 : (shift + route) % experts;
                    if (std::exchange(seen[expert], true)) continue;
                    if (expert == resident_expert) routed_to_resident = true;
                    else
                        cold_bytes += 3 * table->expert_image_bytes(expert, width);
                }
                check(metric(*cache, "ram_expert_pcie_read_bytes") - transferred == double(cold_bytes),
                    "TQ mixed graph transferred a resident expert or lost a cold expert");
                if (rows != 9)
                    check(metric(*cache, "expert_cache_hits") - hits == (routed_to_resident ? 3. : 0.),
                        "TQ mixed graph did not account for its resident expert group");
            } else if (fixed_upload && !mixed) {
                check(metric(*cache, "ram_expert_direct_pcie_read_bytes") > direct,
                    "TQ fixed graph copied a pinned RAM expert through staging");
            }
            const auto error = (output.to(kFloat32) - expected).abs().max().item<float>();
            const auto magnitude = expected.abs().max().item<float>();
            check(std::isfinite(error) && error <= std::max(1e-5f, 0.0025f * magnitude),
                "routed TQ graph changed the output as experts moved");
        }
    }
}
}

int main() {
    try {
        verify_prompt_routes();
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
        std::vector<std::shared_ptr<tyloi::TqRows>> rows;
        std::vector<Bytes> expected;
        std::size_t payload = 0;
        for (unsigned i = 0; i < 8; ++i) {
            auto wire = std::make_shared<Bytes>(expert(i));
            payload += wire->size();
            expected.push_back(tq_image(*wire, tyloi::TqLayout(wire->data(), wire->size())));
            rows.push_back(std::make_shared<tyloi::TqRows>(wire->size(),
                [wire](std::uint64_t offset, std::byte* target, std::size_t size) {
                    if (offset > wire->size() || size > wire->size() - offset)
                        throw std::out_of_range("fixture read");
                    std::memcpy(target, wire->data() + offset, size);
                }));
        }
        auto table = std::make_shared<tyloi::TqTable>(std::move(rows), 256, 8 * 256, payload);
        tyloi::cuda::Executor executor({}, 0);
        auto scope = executor.enter();
        resident_upload_contiguous_ranges();
        compact_pinned_sources();
        TqCache cache(128 << 10, 320 << 10, 0, false, executor.tq());
        const auto id = cache.add(table, 256);
        cache.prime_sources(tyloi::Device(tyloi::kCUDA, 0), 0, {});
        cache.restore_decode(tyloi::Device(tyloi::kCUDA, 0), 0);
        const auto reads = metric(cache, "ssd_expert_read_count");
        const auto verify = [&](std::int64_t index) {
            auto value = cache.get(id, &index, 1, 0).front().image().cpu();
            check(value.nbytes() == expected[index].size(), "image size changed");
            check(!std::memcmp(value.data_ptr(), expected[index].data(), value.nbytes()), "image bytes changed");
            check(metric(cache, "ssd_expert_read_count") == reads, "resident expert was reread from SSD");
            check(metric(cache, "ssd_expert_payload_bytes") == 0, "exclusive tiers lost an expert");
            check(metric(cache, "resident_expert_cache_bytes") <= cache.budget(), "GPU budget exceeded");
            check(metric(cache, "ram_expert_payload_bytes") <= (320 << 10), "RAM budget exceeded");
        };
        for (int index : {0, 7, 2, 6, 1, 5, 3, 4, 0, 7}) verify(index);
        const std::int64_t first = 0;
        residual_epilogues(cache.get(id, &first, 1, 0).front());
        long_residual_projection(executor);
        cache.resize(0);
        check(metric(cache, "resident_expert_cache_bytes") == 0, "GPU shrink retained images");
        for (int index : {0, 7, 2}) verify(index);
        cache.resize(128 << 10);
        cache.restore_decode(tyloi::Device(tyloi::kCUDA, 0), 0);
        for (int index : {6, 1, 5}) verify(index);
        check(metric(cache, "expert_cache_evictions") > 0, "test did not exercise eviction");
        workspace_budget(table, expected, executor);
        warm_refill_replacements();
        live_route_selection();
        resident_upload_signal_reuse();
        resident_upload_orders_graph();
        live_admission(table, expected, executor);
        restore_displaced_routes(table, executor);
        restore_displaced_from_checkpoint(table, executor);
        routed_graph(table, executor);
        routed_graph(table, executor, true);
        executor.drain();
        std::cout << "TQ exclusive GPU/RAM residency, resize and packed-byte preservation passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
