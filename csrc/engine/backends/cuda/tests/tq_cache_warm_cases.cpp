#include "tq_cache_cases.h"
#include "engine/weights/moe/profile.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/weights/moe/metrics.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/admission_support.h"
#include "engine/backends/cuda/executor/residency/admission_exchange.h"
#include "engine/backends/cuda/executor/residency/admission_plan.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::cuda::test::tq_cache_cases {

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
            return Admission::device_headroom(std::span{&refill, 1}, available, [] { return std::size_t{2048}; });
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

void warm_refill_variable_roles() {
    using Admission = tyloi::weights::RoutedAdmission;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    Admission admission;
    const std::array<std::size_t, 3> previous_bytes{208, 720, 400}, previous_caps{256, 768, 512};
    const std::array<std::size_t, 3> bytes{192, 400, 224}, capacities{256, 512, 256};
    const auto make_candidate = [](std::size_t expert, float heat, const std::array<std::size_t, 3>& bytes,
                                   const std::array<std::size_t, 3>& capacities) {
        Admission::Candidate candidate{0, expert, heat, false, {}};
        candidate.refill_margin = .5f;
        for (std::size_t role = 0; role < bytes.size(); ++role)
            candidate.images.push_back(
                {(std::uint64_t(role + 1) << 32) | expert, bytes[role], capacities[role], true, false});
        return candidate;
    };
    std::vector<Admission::Candidate> candidates{
        make_candidate(0, 1, previous_bytes, previous_caps),
        make_candidate(1, 5, bytes, {512, 512, 256}),
        make_candidate(2, 4, bytes, capacities),
    };
    candidates[0].displaced = candidates[0].refill_slot = true;

    const auto planned = previous_caps[0] + previous_caps[1] + previous_caps[2];
    std::array<std::shared_ptr<std::vector<std::byte>>, 3> payloads;
    for (std::size_t role = 0; role < payloads.size(); ++role)
        payloads[role] = std::make_shared<std::vector<std::byte>>(previous_bytes[role],
                                                                  std::byte{static_cast<unsigned char>(0x11 + role)});

    std::vector<Admission::Change> changes;
    std::vector<std::uint64_t> replaced;
    const auto copied = admission.restore(
        candidates, device,
        [&] {
            const auto available = changes.empty() ? planned : 0;
            return std::array<std::size_t, 5>{available, available, 0, 4096, 0};
        },
        [&](const Admission::Image& image) {
            const auto role = std::size_t(image.key >> 32) - 1;
            return Admission::Source{payloads[role]->data(), nullptr, payloads[role]};
        },
        [](const Admission::Image&) { return tensor::DenseTensor{}; },
        [](const Admission::Image&) { return Admission::Backup{}; },
        [&](std::span<const Admission::Change> published) { changes.assign(published.begin(), published.end()); },
        [&](std::span<const Admission::Change>) { changes.clear(); },
        [&](std::span<const std::uint64_t> keys) { replaced.assign(keys.begin(), keys.end()); });
    check(copied == bytes[0] + bytes[1] + bytes[2] && changes.size() == 3 && replaced.size() == 3,
          "warm refill did not replace a complete expert with smaller independent roles");
    const auto base = reinterpret_cast<std::uintptr_t>(changes.front().target.data_ptr());
    std::size_t offset = 0;
    for (std::size_t role = 0; role < changes.size(); ++role) {
        const auto& change = changes[role];
        check(change.incoming == candidates[2].images[role].key && !change.outgoing &&
                  replaced[role] == candidates[0].images[role].key && change.capacity == previous_caps[role] &&
                  change.charge == previous_caps[role] && change.target.nbytes() == previous_caps[role] &&
                  change.target.storage() == changes.front().target.storage() &&
                  reinterpret_cast<std::uintptr_t>(change.target.data_ptr()) == base + offset,
              "warm refill changed a role's admitted capacity, charge or address boundary");
        check(bool(change.ready), "warm refill did not publish a completed transfer dependency");
        change.ready->wait();
        const auto actual = change.target.narrow(0, 0, bytes[role]).cpu();
        check(std::memcmp(actual.data_ptr(), payloads[role]->data(), bytes[role]) == 0,
              "warm refill copied the wrong bytes for a smaller independent role");
        offset += previous_caps[role];
    }
}

void return_workspace_variable_roles(tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    constexpr std::array<std::size_t, 3> previous_bytes{208, 720, 400}, next_bytes{192, 400, 224};
    constexpr std::array<const char*, 3> names{"gate", "up", "down"};
    std::size_t capacity = 0;
    for (const auto bytes : previous_bytes)
        capacity += weights::routed_upload_stride(bytes);
    auto cache = std::make_shared<weights::RoutedExpertCache>(capacity, 1 << 20, 0);
    std::array<std::shared_ptr<weights::RoutedExpertBank>, 3> banks;
    std::array<const weights::RoutedExpertBank*, 3> views;
    for (std::size_t role = 0; role < views.size(); ++role) {
        auto bank = std::make_shared<weights::RoutedExpertBank>();
        bank->cache = cache;
        bank->target = device;
        bank->name = std::string("model.block.0.mlp.experts.") + names[role] + ".weight";
        bank->experts = 2;
        bank->image_offsets = {0, previous_bytes[role], previous_bytes[role] + next_bytes[role]};
        bank->source_id = cache->register_source(
            bank,
            [role, split = previous_bytes[role]](std::uint64_t offset, std::byte* output, std::size_t bytes) {
                std::memset(output, offset < split ? 0x11 + int(role) : 0x51 + int(role), bytes);
            },
            {});
        views[role] = bank.get();
        banks[role] = std::move(bank);
    }
    cache->prime_sources(device, 0, {});
    executor.drain();

    std::array<std::uint64_t, 6> graph_addresses{};
    std::array<std::uint8_t, 2> graph_ready{};
    weights::RoutedResidentSnapshot graph;
    graph.bind_ready_map(graph_ready);
    cache->refresh_resident(views, graph_addresses, graph);
    const auto original = graph_addresses;
    check(graph_ready[0] && !graph_ready[1] && cache->resident_bytes() == capacity,
          "workspace return fixture must start with one complete resident expert");

    const std::array request_rows{8};
    weights::PrefillRouteJournal prompt(request_rows);
    const auto routes =
        cuda::full({request_rows[0], 1}, 1, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt32));
    cache->attach_prefill(prompt);
    try {
        cache->observe_routes(views, routes, 0, request_rows[0], true, 0, 1);
    } catch (...) {
        cache->detach_prefill(prompt);
        throw;
    }
    cache->detach_prefill(prompt);

    auto loan = cache->take_workspace(device, capacity);
    check(loan.size() == 1 && cache->resident_bytes() == 0,
          "workspace return fixture did not borrow the complete original expert slot");
    cache->refresh_resident(views, graph_addresses, graph);
    check(!graph_ready[0] && !graph_ready[1], "borrowed payload remained available to graph readers");
    const auto& backing = loan.front();
    const std::array<std::pair<void*, std::size_t>, 1> writes{{{backing->base, backing->bytes}}};
    TYLOINFER_CUDA_CHECK(cudaMemsetAsync(backing->base, 0xa5, backing->bytes, mfq_current_cuda_stream()));
    const auto transferred = cache->streamed_bytes();
    cache->return_workspace(weights::WorkspaceRegions{writes}, &prompt);
    loan.clear();

    cache->refresh_resident(views, graph_addresses, graph);
    check(!graph_ready[0] && graph_ready[1] && cache->resident_bytes() == capacity &&
              cache->streamed_bytes() - transferred == next_bytes[0] + next_bytes[1] + next_bytes[2],
          "workspace return changed the slot charge, copied padding, or failed to rebind the captured addresses");
    constexpr std::array<std::int64_t, 1> selected{1};
    for (std::size_t role = 0; role < views.size(); ++role) {
        check(!graph_addresses[2 * role] && graph_addresses[2 * role + 1] == original[2 * role],
              "workspace return did not preserve the physical address of each projection");
        auto prepared = cache->prepare(*views[role], selected);
        prepared.wait();
        const auto& image = prepared.images.front();
        check(image.nbytes() == next_bytes[role] &&
                  reinterpret_cast<std::uintptr_t>(image.data_ptr()) == graph_addresses[2 * role + 1],
              "the returned expert was not read from its new payload view");
        const auto host = image.cpu();
        check(std::ranges::all_of(std::span{host.data_ptr<std::uint8_t>(), host.nbytes()},
                                  [role](auto byte) { return byte == 0x51 + role; }),
              "workspace return copied incorrect contents for a smaller projection");
        prepared.retire();
    }
    check(cache->streamed_bytes() - transferred == next_bytes[0] + next_bytes[1] + next_bytes[2],
          "reading the returned expert caused a redundant transfer");
}

} // namespace tyloi::cuda::test::tq_cache_cases
