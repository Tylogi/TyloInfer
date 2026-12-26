#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/tq/prefill.h"
#include "tq_projection_scratch_test.h"
#include "tq_indexed_precision_test.h"
#include "routed_prefill_admission_test.h"
#include "routed_backup_host_copy_test.h"
#include "routed_prefill_sources_test.h"
#include "routed_host_lease_test.h"
#include "routed_mixed_representation_test.h"
#include "routed_loader_integration_test.h"
#include "glm5_next_ffn_test.h"
#include "routed_readback_test.h"
#include "routed_unique_coverage_test.h"
#include "routed_prompt_exchange_test.h"
#include "routed_host_execution_test.h"
#include "host_expert_math_test.h"
#include "tq_host_projection_test.h"
#include "tq_compact_tail_test.h"
#include "routed_event_retirement_test.h"
#include "routed_transfer_chain_test.h"
#include "routed_shared_stream_test.h"
#include "routed_transfer_phase_test.h"
#include "routed_pinned_reuse_test.h"
#include "routed_decode_budget_test.h"
#include "routed_full_resident_test.h"
#include "routed_graph_route_dtype_test.h"
#include "tq_native_route_ids_test.h"
#include "routed_failure_lifetime_test.h"
#include "target_mlp_loan_test.h"
#include "tq_weight_rebinding_test.h"
#include "session_capture_placement_test.h"
#include "gguf_routed_projection_contract_test.h"
#include "routed_host_interval_contract_test.h"
#include "routed_image_integration_contract_test.h"
#include "projection_input_scope_test.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/batch.h"
#include "engine/backends/cuda/ops/projection/tq/layout.h"
#include "engine/backends/cuda/executor/routed_prefill.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/kernels/moe/raw.h"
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
#include <tuple>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace {
using Bytes = std::vector<std::uint8_t>;
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

void verify_prompt_routes() {
    using namespace tyloi;
    engine::RouteHistory history({{3, true}, {3, true}}, engine::RouteHistory::HeatMode::count,
                                 engine::expert_usage_retention);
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
    check(counts.scores == std::vector{engine::expert_prefill_usage(2, 5), engine::expert_prefill_usage(2, 5),
                                       engine::expert_prefill_usage(6, 5)} &&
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
    check(history.heat(0, 1) == 2.f && history.total_heat(0, 1) == 3.f && history.heat(0, 2) == 0.f,
          "warm prompt replaced decode observations");
    const auto warm_heat = engine::expert_prefill_usage(6, 3) + 2.f * newest_three;
    check(history.refill_heat(0, 0) == 1.f && history.refill_heat(0, 1) == 3.f &&
              std::abs(history.refill_heat(0, 2) - warm_heat) < 1e-5f,
          "cancelled packed lane affected expert heat");
    check(history.refill_heat(1, 2) == 0, "partial repeated visit affected expert heat");

    weights::PrefillRouteJournal cancelled(rows);
    cancelled.observe(0, 3, repeated, 5, 0, 5);
    const std::array<std::uint8_t, 2> rejected{0, 0};
    check(!cancelled.commit(history, rejected, true) && std::abs(history.refill_heat(0, 2) - warm_heat) < 1e-5f,
          "cancelled prompt replaced refill heat");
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
              std::abs(history.heat(0, 1) - engine::expert_prefill_usage(2, 3) - engine::expert_usage_decay(1) -
                       engine::expert_usage_decay(2)) < 1e-5f,
          "cold prompt did not preserve the accepted request's route positions");
    const auto displaced = cold.take_displacements();
    check(displaced.bundles.size() == 1 && displaced.bundles[0] && history.refill_heat(0, 1) == history.heat(0, 1) &&
              history.refill_margin(0) > 0.f,
          "cold prompt did not price its vacant expert slots using the accepted decode heat");
}

double metric(TqCache& cache, const char* name) {
    for (const auto& [key, value] : cache.metrics())
        if (key == name)
            return value;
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
    const tyloi::Device device(tyloi::kCUDA, mfq_current_cuda_device());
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
        [](const Admission::Image&) { return tyloi::DenseTensor{}; },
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
    const Device device(kCUDA, mfq_current_cuda_device());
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
    const auto routes = cuda::full({request_rows[0], 1}, 1, TensorOptions{}.device(kCPU).dtype(kInt32));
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

void live_route_selection() {
    using namespace tyloi::weights;
    RoutedAdmission admission;
    {
        std::vector<RoutedAdmission::Candidate> candidates;
        for (std::size_t bundle = 0; bundle < 3; ++bundle) {
            for (std::size_t expert = 0; expert < 2; ++expert) {
                RoutedAdmission::Candidate candidate{bundle, expert, expert ? 0.f : 10.f, !expert, {}};
                for (std::size_t role = 0; role < 3; ++role)
                    candidate.images.push_back(
                        {100 * bundle + 10 * expert + role, 128, 128, !expert, !expert, bool(expert), true});
                candidates.push_back(std::move(candidate));
            }
        }
        const auto plan = [&]() -> const auto& {
            return admission.plan(candidates, 0, 4096, 4096, 512, 16, true, 0, [](auto&) {});
        };
        check(plan().size() == 1, "live exchanges exceeded the paid packet with reverse-copy staging");
        for (auto& candidate : candidates)
            for (auto& image : candidate.images)
                image.source = true;
        check(plan().size() == 3, "backed resident victims were charged for unnecessary reverse copies");
    }
    {
        std::array<RoutedAdmission::Candidate, 2> pair;
        pair[0] = {0, 0, 10.f, true, {}};
        pair[1] = {0, 1, 0.f, false, {}};
        constexpr std::array<std::size_t, 3> old_capacities{512, 1024, 768};
        constexpr std::array<std::size_t, 3> new_capacities{1024, 512, 768};
        for (std::size_t role = 0; role < 3; ++role) {
            pair[0].images.push_back({200 + role, new_capacities[role] - 1, new_capacities[role], true, true});
            pair[1].images.push_back(
                {100 + role, old_capacities[role] - 1, old_capacities[role], true, true, true, true});
        }
        const auto& planned = admission.plan(pair, 0, 0, 0, 0, 1, true, 0, [](auto&) {});
        check(planned.size() == 1 && planned[0].incoming == 0 && planned[0].outgoing == 1 &&
                  *RoutedAdmission::role_slot_mapping(pair[0], pair[1]) == std::array<std::size_t, 3>{1, 0, 2},
              "shared planner rejected a whole expert whose opaque slots admit a role bijection");
        pair[0].images = pair[1].images;
        check(*RoutedAdmission::role_slot_mapping(pair[0], pair[1]) == std::array<std::size_t, 3>{0, 1, 2},
              "shared role matching changed an existing identity-compatible layout");
        pair[0].images[0].capacity = 1280;
        check(!RoutedAdmission::role_slot_mapping(pair[0], pair[1]),
              "shared role matching invented capacity outside the paid victim slots");
    }
    ExpertRetentionIndex index;
    const std::array<std::uint64_t, 3> sources{1, 1, 2};
    index.reserve(sources);
    index.bind(sources, 0, 4);
    std::map<std::uint64_t, int> entries{
        {(1ULL << 32) | 1, 0}, {(2ULL << 32) | 1, 0}, {(1ULL << 32) | 2, 0}, {(2ULL << 32) | 4, 0}};
    std::size_t inspected = 0;
    const auto census = [&](std::size_t revision) {
        return admission.resident_roles(
            index, revision, 4, entries,
            [&](auto key) {
                ++inspected;
                return std::optional{key};
            },
            [](const auto& value) -> const auto& { return value; });
    };
    const auto resident = census(1);
    const auto required = RoutedAdmission::role_count(sources);
    ExpertRetention item{0, 0, 256, 1.f, false};
    check(required == 2 && resident[0].count == 0 && resident[1].count == 2 && resident[2].count == 1 &&
              resident[3].count == 0 && resident[1].slots[0] == &entries.at((1ULL << 32) | 1) &&
              resident[1].slots[1] == &entries.at((2ULL << 32) | 1) && resident[2].slots[1] == nullptr,
          "shared resident census miscounted merged roles or included an absent expert");
    const std::array<ExpertRetention, 4> experts{
        {{0, 0, 256, 2.5f, false}, {1, 0, 256, 1.f, true}, {2, 0, 256, 20.f, false}, {3, 1, 256, 30.f, false}}};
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
          "live ranking wasted a larger slot for equal gains");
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

    candidates.clear();
    add(256, 3.2f, false, false);
    add(256, 3.1f, false, false);
    add(256, 0.f, true, false);
    add(256, .2f, true, false);
    std::array<int, 4> donor_inspections{};
    bool first_backed = false;
    const auto cost_plan = [&](std::size_t host_room) -> const auto& {
        donor_inspections.fill(0);
        return admission.plan(candidates, 0, 256, host_room, 0, 2, true, 0, [&](auto& image) {
            ++donor_inspections.at(std::size_t(image.key));
            image.source = image.key == (first_backed ? 2u : 3u);
        });
    };
    const auto& alternate_donor = cost_plan(256);
    check(alternate_donor.size() == 1 && alternate_donor[0].incoming == 0 && alternate_donor[0].outgoing == 3,
          "live ranking discarded a hot incoming expert instead of trying a backed donor");
    check(donor_inspections == std::array<int, 4>{0, 0, 1, 1},
          "live ranking repeatedly inspected a rejected donor or inspected incoming sources");
    first_backed = true;
    const auto& changed_backing = cost_plan(256);
    check(changed_backing.size() == 1 && changed_backing[0].incoming == 0 && changed_backing[0].outgoing == 2 &&
              donor_inspections == std::array<int, 4>{0, 0, 1, 1},
          "live ranking reused donor backing state from a previous round");
    check(cost_plan(0).empty(), "cost-aware donor selection bypassed the final host workspace budget");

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
    if (!mapped)
        return;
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
    check(signals->fits(device, 3), "resident signal storage did not retain rounded capacity");
    signals->reset(3);
    RoutedResidentUpload grown(3, signals);
    for (std::size_t group = 0; group < 3; ++group)
        grown.record(group, stream);
    grown.wait(2);
    check(signals->landed(0) && signals->landed(2), "reused signal capacity lost its completion value");

    const auto bytes = TensorOptions{}.device(kCPU).dtype(kUInt8);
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
    const Device device(kCUDA, mfq_current_cuda_device());
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapped)
        return;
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
    const Device device(kCUDA, mfq_current_cuda_device());
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapped)
        return;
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
Bytes expert(unsigned salt, unsigned width = 256, unsigned rows = 256) {
    constexpr unsigned gs = 16;
    const unsigned bits = 3 + salt % 2;
    const unsigned scales = rows * (width / gs) / 2;
    const unsigned packed = rows * width * bits / 8;
    Bytes wire(64 + rows * 8 + scales + packed);
    std::memcpy(wire.data(), "RTRELL05", 8);
    for (const auto [offset, value] :
         std::vector<std::pair<unsigned, unsigned>>{{8, 5}, {12, rows}, {16, width}, {24, gs}, {28, packed}})
        tyloi::TqLayout::integer(wire.data() + offset, value, 4);
    for (unsigned row = 0; row < rows; ++row)
        tyloi::TqLayout::integer(
            wire.data() + 64 + row * 8,
            row * width * bits / 32 | (std::uint64_t(bits - 1) << 32) | (std::uint64_t(0x3c00) << 40), 8);
    std::fill(wire.begin() + 64 + rows * 8, wire.end(), std::uint8_t(salt));
    return wire;
}

std::shared_ptr<tyloi::TqTable> test_table(std::vector<Bytes> images, std::int64_t columns) {
    std::vector<std::shared_ptr<tyloi::TqRows>> rows;
    std::size_t payload = 0, count = 0;
    for (auto& image : images) {
        const tyloi::TqLayout layout(image.data(), image.size());
        count += layout.rows;
        payload += image.size();
        auto wire = std::make_shared<Bytes>(std::move(image));
        rows.push_back(std::make_shared<tyloi::TqRows>(
            wire->size(), [wire](std::uint64_t offset, std::byte* target, std::size_t size) {
                if (offset > wire->size() || size > wire->size() - offset)
                    throw std::out_of_range("TQ oracle source read");
                std::memcpy(target, wire->data() + offset, size);
            }));
    }
    return std::make_shared<tyloi::TqTable>(std::move(rows), columns, count, payload);
}

void role_slot_graph(tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    namespace settings = cuda::test::routed_graph_route_dtype_detail;
    const settings::Setting gpu_only("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
    const settings::Setting overlap("TYLOINFER_ROUTED_RESIDENT_OVERLAP", "1");
    constexpr int inputs = 512, hidden = 256, experts = 2;
    const Device device(kCUDA, mfq_current_cuda_device());
    const auto options = TensorOptions{}.device(device).dtype(kFloat16);
    auto storage = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
    auto cache = std::make_shared<TqCache>(storage, executor.tq());
    const std::array tables{test_table({expert(2, inputs, hidden), expert(3, inputs, hidden)}, inputs),
                            test_table({expert(3, inputs, hidden), expert(4, inputs, hidden)}, inputs),
                            test_table({expert(4, hidden, inputs), expert(6, hidden, inputs)}, hidden)};
    const std::array<const char*, 3> names{"gate", "up", "down"};
    std::array<Tensor, 3> projections;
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
        projections[role] = Tensor(bank);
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
    auto ids = cuda::full({1, 1}, 1, options.dtype(kInt32));
    auto scores = cuda::full({1, 1}, 1, options.dtype(kFloat32));
    auto output = cuda::empty_like(input);
    const std::array gate_up{projections[0], projections[1]};
    const auto run = [&] {
        weights::ExpertBatch batch(gate_up, projections[2], Tensor(ids), 0, 1, ::tyloi::ops::MlpActivation::silu_gated);
        output.copy_(::tyloi::ops::Ffn::combine(
                         ::tyloi::ops::Ffn::routed(Tensor(input), Tensor(scores), batch,
                                                   {.activation = ::tyloi::ops::MlpActivation::silu_gated}),
                         Tensor(scores), {})
                         .dense());
    };
    cuda::DecodeWindow window(mfq_current_cuda_stream());
    // Capture cold so the Graph keeps the mutable resident snapshot path.
    gguf_storage_test::capture_window(window, run);
    executor.drain();
    const auto& layers = cuda::RoutedGraphRegistry::of(window).layers;
    check(layers.size() == 1, "role permutation Graph did not create one shared stage");
    const auto stage = layers.begin()->second;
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
    const auto expected_float = expected.to(kFloat32);
    float peak = 0;
    for (int i = 0; i < inputs; ++i) {
        const auto value = expected_float.data_ptr<float>()[i];
        check(std::isfinite(value), "role permutation resident reference overflowed");
        peak = std::max(peak, std::abs(value));
    }
    check(peak > 0, "role permutation resident reference is trivial");
    check(stage->resident_routes == std::vector<std::int64_t>{1} && stage->selected.empty(),
          "role permutation reference did not use resident GPU arithmetic");
    std::array<DenseTensor, 3> projected;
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

void indexed_job_descriptors(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr int width = 256, routes = 3;
    TqCache cache(0, 1 << 20, 0, false, executor.tq());
    const auto source = cache.add(table, width);
    const auto fields = [](const TrellisProjectionView& view) {
        return std::tie(view.words, view.descriptors, view.scales, view.relative, view.bias, view.rows,
                        view.stored_columns, view.input_columns, view.gslog, view.columns);
    };
    std::array<std::array<encoding::TqTensor, routes>, 3> weights;
    std::array<std::array<TrellisProjectionView, routes>, 3> cached;
    for (std::size_t role = 0; role < weights.size(); ++role)
        for (int expert = 0; expert < routes; ++expert) {
            const auto wire = table->slice_rows(expert * width, (expert + 1) * width);
            const auto layout = table->expert_layout(expert, width);
            const auto payload = tq_image(wire, layout);
            const auto image =
                cuda::empty({static_cast<std::int64_t>(payload.size())}, TensorOptions{}.device(kCPU).dtype(kUInt8));
            std::memcpy(image.data_ptr(), payload.data(), payload.size());
            weights[role][expert] = tq_view(image, layout, table->width());
            cached[role][expert] = cuda::tq::view(cache.view_image(source, expert, image));
            check(fields(cached[role][expert]) == fields(cuda::tq::view(weights[role][expert])),
                  "cached TQ layout changed a bound descriptor field");
        }
    for (const int rows : {1, 4, 12})
        for (const bool gate_up : {false, true}) {
            std::vector<std::vector<std::int64_t>> slots(routes);
            for (int expert = 0; expert < routes; ++expert)
                for (int row = 0; row < std::max(1, rows - 3 * expert); ++row)
                    slots[expert].push_back(row * routes + expert);
            const auto expected = tq_ops::make_indexed_jobs(
                gate_up ? std::span<const encoding::TqTensor>(weights[0]) : std::span<const encoding::TqTensor>{},
                gate_up ? std::span<const encoding::TqTensor>(weights[1]) : std::span<const encoding::TqTensor>{},
                gate_up ? std::span<const encoding::TqTensor>{} : std::span<const encoding::TqTensor>(weights[2]),
                slots, 0, routes, width, width, width, true, rows);
            tq_ops::IndexedJobBuffers output;
            std::array<std::vector<std::byte>, 13> backing;
            const auto size_plane = [](auto& bytes, auto& plane, const auto& jobs) {
                if (jobs.empty())
                    return;
                bytes.assign((jobs.size() + 1) * sizeof(jobs[0]), std::byte{0xa5});
                plane.bytes = bytes;
            };
            for (std::size_t tile = 0; tile < 4; ++tile) {
                size_plane(backing[tile], output.gate_up[tile], expected.gate_up[tile]);
                size_plane(backing[tile + 4], output.down[tile], expected.down[tile]);
                size_plane(backing[tile + 8], output.wide[tile], expected.wide[tile]);
            }
            size_plane(backing.back(), output.wide_gate_up, expected.wide_gate_up);
            const auto bind = [&](tq_ops::IndexedJobBuffers& buffers) {
                tq_ops::write_indexed_jobs(buffers,
                                           gate_up ? std::span<const TrellisProjectionView>(cached[0])
                                                   : std::span<const TrellisProjectionView>{},
                                           gate_up ? std::span<const TrellisProjectionView>(cached[1])
                                                   : std::span<const TrellisProjectionView>{},
                                           gate_up ? std::span<const TrellisProjectionView>{}
                                                   : std::span<const TrellisProjectionView>(cached[2]),
                                           slots, 0, routes, width, width, width, true, rows);
            };
            bind(output);
            const auto equal_plane = [&]<class Job>(const tq_ops::IndexedJobBuffer& plane,
                                                    const std::vector<Job>& jobs) {
                check(plane.count == jobs.size(), "direct TQ job writer changed a plane count");
                for (std::size_t i = 0; i < jobs.size(); ++i) {
                    Job actual;
                    std::memcpy(&actual, plane.bytes.data() + i * sizeof(Job), sizeof(Job));
                    const auto& expected = jobs[i];
                    check(fields(actual.weight) == fields(expected.weight) && actual.count == expected.count &&
                              std::ranges::equal(actual.input_offsets, expected.input_offsets) &&
                              std::ranges::equal(actual.output_offsets, expected.output_offsets),
                          "direct TQ job writer changed a descriptor or route offset");
                    if constexpr (requires { actual.second; })
                        check(fields(actual.second) == fields(expected.second),
                              "direct TQ job writer changed the Up view");
                }
                check(std::ranges::all_of(plane.bytes.subspan(jobs.size() * sizeof(Job)),
                                          [](std::byte byte) { return byte == std::byte{}; }),
                      "direct TQ job writer retained stale jobs");
            };
            for (std::size_t tile = 0; tile < 4; ++tile) {
                equal_plane(output.gate_up[tile], expected.gate_up[tile]);
                equal_plane(output.down[tile], expected.down[tile]);
                equal_plane(output.wide[tile], expected.wide[tile]);
            }
            equal_plane(output.wide_gate_up, expected.wide_gate_up);
            tq_ops::IndexedJobBuffers too_small;
            bool rejected = false;
            try {
                bind(too_small);
            } catch (const std::overflow_error&) {
                rejected = true;
            }
            check(rejected, "direct TQ job writer exceeded an empty plan");
            tq_ops::write_indexed_jobs(output, {}, {}, {}, slots, 0, routes, width, width, width, true, rows);
            for (const auto& plane : backing)
                check(std::ranges::all_of(plane, [](std::byte byte) { return byte == std::byte{}; }),
                      "empty TQ replay left a previous job in the existing plan");
        }
}

Bytes column_expert(unsigned salt, unsigned stored = 288, unsigned rows = 256) {
    const unsigned bits = (stored / 32) % 2 ? 4 : 3 + salt % 2;
    const unsigned packed = rows * stored * bits / 8;
    Bytes wire(64 + rows * 8 + stored * 2 + packed);
    std::memcpy(wire.data(), "RTRELL06", 8);
    for (const auto [offset, value] :
         std::vector<std::pair<unsigned, unsigned>>{{8, 6}, {12, rows}, {16, stored}, {20, 1}, {28, packed}})
        tyloi::TqLayout::integer(wire.data() + offset, value, 4);
    for (unsigned row = 0; row < rows; ++row)
        tyloi::TqLayout::integer(
            wire.data() + 64 + row * 8,
            row * stored * bits / 32 | (std::uint64_t(bits - 1) << 32) | (std::uint64_t(0x3400) << 40), 8);
    for (unsigned column = 0; column < stored; ++column)
        tyloi::TqLayout::integer(wire.data() + 64 + rows * 8 + column * 2, 0x3c00, 2);
    std::fill(wire.end() - packed, wire.end(), static_cast<std::uint8_t>(salt));
    return wire;
}

void workspace_budget(const std::shared_ptr<tyloi::TqTable>& table, const std::vector<Bytes>& expected,
                      tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    struct BorrowOption {
        std::optional<std::string> previous = cuda::env_value("TYLOINFER_PREFILL_BORROW");
        BorrowOption() { cuda::env_set("TYLOINFER_PREFILL_BORROW", "1"); }
        ~BorrowOption() {
            if (previous)
                cuda::env_set("TYLOINFER_PREFILL_BORROW", previous->c_str());
            else
                cuda::env_clear("TYLOINFER_PREFILL_BORROW");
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
        check(metric(cache, "ram_expert_payload_bytes") == 0, "workspace fixture unexpectedly retained a RAM expert");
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
        check(cache.budget() == requested && metric(cache, "expert_cache_budget_bytes") == double(resized_cap),
              "active TQ loan lost the new cap or reopened its borrowed capacity");
        cache.restore_decode(tyloi::Device(tyloi::kCUDA, 0), 0);
        cache.admit_routes(tyloi::Device(tyloi::kCUDA, 0), 0);
        check(metric(cache, "expert_cache_budget_bytes") == double(resized_cap) && cache.take_workspace(0, 1).empty(),
              "active TQ loan grew after resize");
        auto workspace = cuda::from_blob(storage->base, {static_cast<std::int64_t>(storage->bytes)},
                                         TensorOptions{}.device(kCUDA).dtype(kUInt8));
        workspace.fill_(0xa5);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
        workspace = {};
        owners.clear();
        cache.return_workspace();
        cache.return_workspace();
        check(cache.budget() == requested && metric(cache, "expert_cache_budget_bytes") == double(requested),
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

void batched_host_sources(const std::shared_ptr<tyloi::TqTable>& table, const std::vector<Bytes>& expected,
                          tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    TqCache cache(0, 1 << 20, 0, false, executor.tq());
    const auto source = cache.add(table, 256);
    const std::array<std::int64_t, 3> ids{2, 5, 2};
    const auto verify = [&](const auto& weights) {
        check(weights.size() == ids.size(), "routed source batch has the wrong number of weights");
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto& reference = expected[ids[i]];
            const auto actual = weights[i].image().cpu();
            check(actual.nbytes() == reference.size() &&
                      !std::memcmp(actual.data_ptr(), reference.data(), reference.size()),
                  "routed source batch changed the expert image");
        }
    };
    {
        const weights::PrefillExpertResidency prefill;
        TqCache::UploadArena arena{cuda::empty({3 * (64 << 10)}, TensorOptions{}.device(kCUDA).dtype(kUInt8))};
        verify(cache.get(source, ids.data(), ids.size(), 0, &arena));
        check(metric(cache, "ssd_expert_read_count") == 2 &&
                  metric(cache, "ram_expert_payload_bytes") == double(expected[2].size() + expected[5].size()),
              "prefill did not retain each unique source within the available RAM budget");
    }
    verify(cache.get(source, ids.data(), ids.size(), 0));
    check(metric(cache, "ssd_expert_read_count") == 2, "decode reread a source retained during prefill");
    verify(cache.get(source, ids.data(), ids.size(), 0));
    check(metric(cache, "ssd_expert_read_count") == 2, "persistent source batch was not cached");
}

void live_admission(const std::shared_ptr<tyloi::TqTable>& table, const std::vector<Bytes>& expected,
                    tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    const auto slot_bytes = weights::routed_upload_stride(expected[1].size());
    TqCache cache(slot_bytes, 1 << 20, 0, false, executor.tq());
    const auto source = cache.add(table, 256);
    std::int64_t old = 1, incoming = 0;
    const void* address = nullptr;
    {
        auto value = cache.get(source, &old, 1, 0).front();
        address = value.image().data_ptr();
        value.image().cpu();
    }
    while (metric(cache, "ram_expert_payload_bytes") != 0)
        check(cache.reclaim_duplicates(slot_bytes) > 0, "live admission could not release its RAM mirror");
    check(metric(cache, "ram_expert_payload_bytes") == 0,
          "live admission fixture needs a GPU image without a RAM backup");
    cache.get(source, &incoming, 1, 0, nullptr, true).front().image().cpu();
    const auto reads = metric(cache, "ssd_expert_read_count");
    // Repeated logical roles share one physical slot. The incoming expert
    // has fewer packed bytes and fits the outgoing physical slot.
    const std::array banks{source, source, source};
    std::array<std::int64_t, 16> selected;
    selected.fill(incoming);
    cache.observe_routes(banks, selected, 16, 0, 16, 0, false);
    cache.admit_routes(Device(kCUDA, 0), 0);
    auto promoted = cache.get(source, &incoming, 1, 0).front().image();
    check(promoted.data_ptr() == address && cache.resident_bytes() == slot_bytes,
          "live admission did not reuse the larger physical slot");
    auto actual = promoted.cpu();
    check(actual.nbytes() == expected[incoming].size() &&
              !std::memcmp(actual.data_ptr(), expected[incoming].data(), actual.nbytes()),
          "live admission retained the outgoing TQ view or changed its packed bytes");
    auto recovered = cache.get(source, &old, 1, 0).front().image().cpu();
    check(recovered.nbytes() == expected[old].size() &&
              !std::memcmp(recovered.data_ptr(), expected[old].data(), recovered.nbytes()),
          "live admission overwrote an expert before its RAM backup completed");
    check(metric(cache, "ssd_expert_read_count") == reads,
          "live admission or its pending RAM backup reread the source");
    check(cache.resident_bytes() <= slot_bytes, "live admission invented additional GPU capacity");
    std::cout << "Shared live admission capacity class, aliased roles and pending RAM backup passed\n";
}

void restore_displaced_routes(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor) {
    const auto group_bytes = 3 * tyloi::weights::routed_upload_stride(table->expert_image_bytes(0, 256));
    const auto two_groups = group_bytes + 3 * tyloi::weights::routed_upload_stride(table->expert_image_bytes(1, 256));
    TqCache cache(group_bytes, 1 << 20, 0, false, executor.tq());
    const std::array banks{cache.add(table, 256, false, "block.0.experts.gate.weight"),
                           cache.add(table, 256, false, "block.0.experts.up.weight"),
                           cache.add(table, 256, false, "block.0.experts.down.weight")};
    cache.prime_sources(tyloi::Device(tyloi::kCUDA, 0), 0, {});
    check(cache.resident_bytes() == group_bytes, "TQ did not preload the first expert group");
    cache.resize(0, true);
    const auto device = tyloi::Device(tyloi::kCUDA, 0);
    const auto source_reads = metric(cache, "ssd_expert_read_count");
    const auto evictions = metric(cache, "expert_cache_evictions");
    cache.resize(two_groups);
    std::array<std::int64_t, 16> routes;
    routes.fill(1);
    cache.observe_routes(banks, routes, static_cast<int>(routes.size()), 0, static_cast<int>(routes.size()), 0, false);
    cache.resize(0);
    cache.restore_decode(device, 0, true);
    check(cache.resident_bytes() == 0, "TQ displacement consumed unavailable device capacity");
    cache.resize(two_groups);
    cache.restore_decode(device, 0, true);
    check(cache.resident_bytes() == two_groups,
          ("TQ did not restore the displaced expert group without new route heat: bytes=" +
           std::to_string(cache.resident_bytes()))
              .c_str());
    check(metric(cache, "ssd_expert_read_count") == source_reads &&
              metric(cache, "expert_cache_evictions") == evictions,
          "TQ graph restore evicted residents or read uncached experts");
}

void restore_displaced_from_checkpoint(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor) {
    const auto group_bytes = 3 * tyloi::weights::routed_upload_stride(table->expert_image_bytes(0, 256));
    const auto two_groups = group_bytes + 3 * tyloi::weights::routed_upload_stride(table->expert_image_bytes(1, 256));
    const auto device = tyloi::Device(tyloi::kCUDA, 0);
    TqCache cache(group_bytes, 1, 0, false, executor.tq());
    const std::array banks{cache.add(table, 256, false, "model.block.0.mlp.experts.gate.weight"),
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
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    std::array<std::int64_t, 16> routes;
    routes.fill(1);
    cache.observe_routes(banks, routes, static_cast<int>(routes.size()), 0, static_cast<int>(routes.size()), 0, false);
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
    check(cache.resident_bytes() == group_bytes && metric(cache, "ssd_expert_read_count") == before + banks.size(),
          "checkpoint recovery did not restore all projections of the original slot");
}

void permanent_expert_storage(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor,
                              int devices) {
    using namespace tyloi;
    auto storage = std::make_shared<weights::RoutedExpertCache>(0, 1 << 20, 0);
    TqCache cache(storage, executor.tq());
    const std::array ids{cache.add(table, 256, true), cache.add(table, 256, true), cache.add(table, 256, true)};
    const std::array banks{cache.expert_images(ids[0], 0), cache.expert_images(ids[1], 0),
                           cache.expert_images(ids[2], 0)};
    check(!storage->host_routes_required() && storage->cache_demand() == 0,
          "permanent expert storage requested host routes or cache capacity");
    for (const auto* bank : banks) {
        check(bank->resident_addresses.defined(), "permanent expert bank has no shared address table");
        const auto addresses = bank->resident_addresses.cpu();
        const auto base = reinterpret_cast<std::uintptr_t>(bank->resident.data_ptr());
        for (std::int64_t expert = 0; expert < bank->experts; ++expert)
            check(addresses.data_ptr<std::uint64_t>()[expert] == base + bank->offset(expert),
                  "permanent expert address ignored its variable byte extent");
    }
    {
        const auto fixed = storage->pin_resident_views(banks);
        check(bool(fixed.residency), "permanent banks could not pin common resident views");
    }
    const auto experts = banks[0]->experts;
    std::vector<std::uint64_t> addresses(3 * experts);
    weights::RoutedResidentSnapshot permanent;
    storage->refresh_resident(banks, addresses, permanent);
    for (std::int64_t expert = 0; expert < experts; ++expert)
        check(permanent.ready(expert), "permanent expert missing from the resident snapshot");

    const auto views = cache.resident_views(ids[0], 0);
    if (devices > 1) {
        const auto other = cache.resident_views(ids[0], 1);
        check(other.defined() && other.get_device() == 1,
              "permanent TQ views were not created on their requested device");
        check(cache.resident_views(ids[0], 0).data_ptr() == views.data_ptr() &&
                  cache.views(ids[0], nullptr, {}, 0).data_ptr() == views.data_ptr(),
              "another device replaced the permanent TQ view table");
    }

    const auto streamed = cache.add(table, 256);
    const auto* streamed_bank = cache.expert_images(streamed, 0);
    storage->resize(weights::routed_upload_stride(streamed_bank->peak_bytes()));
    const std::int64_t selected = 2;
    const auto image = cache.get(streamed, &selected, 1, 0).front();
    executor.drain();
    const std::array mixed{banks[0], streamed_bank, banks[2]};
    weights::RoutedResidentSnapshot snapshot;
    storage->refresh_resident(mixed, addresses, snapshot);
    check(snapshot.ready(selected) &&
              addresses[experts + selected] == reinterpret_cast<std::uintptr_t>(image.image().data_ptr()),
          "mixed permanent and streamed projections lost a resident expert");
    check(!snapshot.ready((selected + 1) % experts), "missing streamed projection became resident");
    const std::array pair{banks[0], streamed_bank};
    weights::RoutedResidentSnapshot paired;
    storage->refresh_resident(pair, std::span{addresses}.first(2 * experts), paired);
    check(paired.ready(selected), "two-projection resident snapshot lost a permanent bank");
    storage->resize(0);
    storage->refresh_resident(mixed, addresses, snapshot);
    check(!snapshot.ready(selected) && addresses[selected] == 0 && addresses[experts + selected] == 0 &&
              addresses[2 * experts + selected] == 0,
          "evicted streamed projection left its permanent partners marked ready");

    const std::array mixed_ids{ids[0], streamed, ids[2]};
    const std::array<std::int64_t, 2> selected_experts{2, 5};
    const auto upload_bytes = selected_experts.size() * weights::routed_upload_stride(streamed_bank->peak_bytes());
    weights::RoutedUploadPacket packet;
    packet.reserve(upload_bytes, TensorOptions{}.device(Device(kCUDA, 0)));
    for (const bool with_host : {false, true}) {
        TqCache::UploadArena arena{packet.device, 0, with_host ? packet.host : DenseTensor{}};
        std::array<std::vector<encoding::TqTensor>, 3> prepared;
        int phases = 0;
        cache.prepare_graph_layer(mixed_ids, selected_experts, 0, &arena, true, prepared,
                                  [&](weights::RoutedPhase phase) {
                                      const auto first = phase == weights::RoutedPhase::gate_up ? 0 : 2;
                                      const auto last = phase == weights::RoutedPhase::gate_up ? 2 : 3;
                                      for (int role = first; role < last; ++role)
                                          check(prepared[role].size() == selected_experts.size(),
                                                "mixed graph phase published before all projection views were ready");
                                      ++phases;
                                  });
        check(phases == 2 && arena.used <= upload_bytes,
              "permanent graph projections consumed the streamed upload arena");
        for (const auto role : {0, 2})
            for (std::size_t i = 0; i < selected_experts.size(); ++i)
                check(prepared[role][i].image().data_ptr() ==
                          banks[role]->resident.data_ptr<std::byte>() + banks[role]->offset(selected_experts[i]),
                      "permanent graph projection lost its existing expert image");
        executor.drain();
    }
}

void image_lease_outlives_cache(const std::shared_ptr<tyloi::TqTable>& table, const std::vector<Bytes>& expected,
                                tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    for (const bool permanent : {false, true}) {
        std::weak_ptr<weights::RoutedExpertCache> lifetime;
        DenseTensor retained;
        const std::int64_t selected = 3;
        {
            auto storage = std::make_shared<weights::RoutedExpertCache>(0, 1 << 20, 0);
            lifetime = storage;
            TqCache cache(storage, executor.tq());
            const auto id = cache.add(table, 256, permanent);
            retained = cache.get(id, &selected, 1, 0).front().image();
        }
        check(lifetime.expired(), "expert readers formed a cache ownership cycle");
        const auto host = retained.cpu();
        check(host.nbytes() >= expected[selected].size() &&
                  !std::memcmp(host.data_ptr(), expected[selected].data(), expected[selected].size()),
              "an expert image lease did not survive cache destruction");
    }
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
    auto source =
        std::make_shared<tyloi::TqRows>(wire.size(), [&](std::uint64_t offset, std::byte* target, std::size_t size) {
            check(offset <= wire.size() && size <= wire.size() - offset, "invalid long TQ test read");
            std::memcpy(target, wire.data() + offset, size);
        });
    const auto table = std::make_shared<tyloi::TqTable>(std::vector<std::shared_ptr<tyloi::TqRows>>{std::move(source)},
                                                        rows, rows, wire.size());
    TqCache cache(2 << 20, 2 << 20, 0, false, executor.tq());
    const auto id = cache.add(table, rows);
    const std::int64_t first = 0;
    residual_epilogues(cache.get(id, &first, 1, 0).front());
}

void routed_prefill(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr std::int64_t width = 256, experts = 8, routes = 3;
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat16);
    const auto close = [](const DenseTensor& result, const DenseTensor& reference) {
        const auto actual = result.to(kFloat32), expected = reference.to(kFloat32);
        const auto error = (actual - expected).abs().max().item<float>();
        const auto scale = expected.abs().max().item<float>();
        check(std::isfinite(error) && error <= std::max(1e-5f, 0.0025f * scale),
              "TQ shared prefill changed selected expert arithmetic");
    };
    for (const unsigned permanent_roles : {0u, 2u, 4u, 7u}) {
        auto cache = std::make_shared<TqCache>(0, 2 << 20, 0, false, executor.tq());
        const auto make_bank = [&](unsigned role) {
            auto value = std::make_shared<TqBank>();
            value->cache = cache;
            value->source_id = cache->add(table, width, (permanent_roles & (1u << role)) != 0);
            value->experts = experts;
            value->input = value->out = width;
            return value;
        };
        const TqMoeBanks banks{make_bank(0), make_bank(1), make_bank(2), {}};
        cache->prime_sources(Device(kCUDA, 0), 0, {});
        for (const auto tokens : {1, 32, 96, 385}) {
            std::vector<std::int64_t> selected(tokens * routes);
            for (int token = 0; token < tokens; ++token) {
                selected[token * routes] = 0;
                selected[token * routes + 1] = tokens <= 32 ? 0 : token < 180 ? 1 : 2 + token % 5;
                selected[token * routes + 2] = token < 5 ? 7 : 2 + token % 5;
            }
            if (tokens == 1)
                selected = {0, 4, 7};
            std::vector<float> values(tokens * width);
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = .015f * std::sin(float(i) * .017f) + .005f;
            const auto input = cuda::tensor(values).reshape({tokens, width}).to(options);
            const auto ids = cuda::tensor(selected, options.dtype(kInt64)).reshape({tokens, routes});
            const auto scores = cuda::full({tokens, routes}, 1.0 / routes, options.dtype(kFloat32));
            std::vector<std::int64_t> unique;
            std::vector<std::vector<std::int64_t>> slots;
            weights::group_routed_experts(selected, experts, unique, &slots);
            const auto reference_pairs = [&](ScalarType dtype, bool partitioned) {
                auto source = input.to(dtype);
                auto expected = cuda::zeros({tokens, routes, width}, source.options());
                auto activated = cuda::empty({tokens, routes, width}, source.options());
                auto* blas = &executor.tq()->get(0)->blas();
                for (std::size_t i = 0; i < unique.size(); ++i) {
                    if (partitioned && (unique[i] < 2 || unique[i] >= 7))
                        continue;
                    const auto g = cache->get(banks.gate->source_id, &unique[i], 1, 0);
                    const auto u = cache->get(banks.up->source_id, &unique[i], 1, 0);
                    const auto d = cache->get(banks.down->source_id, &unique[i], 1, 0);
                    if (slots[i].size() >= std::size_t(tq_detail::gemm_min_tokens(dtype)))
                        tq_ops::run_long_expert(g[0], u[0], d[0], slots[i], routes, source,
                                                expected.reshape({tokens * routes, width}), blas, .2f);
                    else
                        tq_ops::run_indexed(g, u, d, slots, i, routes, source, activated, expected, .2f,
                                            dtype == kFloat16 && executor.tq()->get(0)->indexed_mma());
                }
                return expected;
            };
            const auto expected_pairs = reference_pairs(kFloat16, false);
            if (tokens <= 32 && permanent_roles == 0) {
                const auto owners = cache->get(banks.up->source_id, selected.data(), selected.size(), 0);
                const auto project = executor.projector(cuda::Executor::current_ffn());
                std::vector<float> routed_values(tokens * routes * width);
                for (std::size_t i = 0; i < routed_values.size(); ++i)
                    routed_values[i] = .0125f * std::sin(float(i) * .031f);
                const auto routed = cuda::tensor(routed_values).reshape({tokens, routes, width}).to(options);
                for (const auto dtype : {kFloat16, kBFloat16, kFloat32})
                    for (const bool route_major : {false, true}) {
                        const auto source = (route_major ? routed : input).to(dtype);
                        auto expected = cuda::empty({tokens, routes, width}, source.options());
                        tq_ops::routed_projection(owners, source, expected);
                        close(project.run(Tensor(banks.up), source, ids), expected);
                    }
            }
            auto expected = cuda::empty({tokens, width}, options);
            tq_detail::status(mfq_tq_weighted_reduce(expected_pairs.data_ptr(), scores.data_ptr<float>(),
                                                     expected.data_ptr(), tokens, routes, width, 0,
                                                     mfq_current_cuda_stream()));
            close(banks.forward(*executor.tq(), input, ids, scores, .2f), expected);
            if (tokens == 385 && permanent_roles == 0) {
                // The same wave contains >256-token ordinary GEMM, compact
                // GEMM, and sparse indexed jobs. Owned experts still scatter
                // to the original router slots when other experts are absent.
                const auto partial_pairs = reference_pairs(kFloat16, true);
                auto partial = cuda::empty_like(expected);
                tq_detail::status(mfq_tq_weighted_reduce(partial_pairs.data_ptr(), scores.data_ptr<float>(),
                                                         partial.data_ptr(), tokens, routes, width, 0,
                                                         mfq_current_cuda_stream()));
                close(banks.forward(*executor.tq(), input, ids, scores, .2f, nullptr, 2, 7), partial);
                // Exercise the production EP entry with actual sliced bank
                // handles. Filtering IDs alone does not test its provider.
                const auto sliced_bank = [&](const std::shared_ptr<const TqBank>& bank) {
                    auto local = std::make_shared<TqBank>(*bank);
                    local->slices = {{0, 2, 7}};
                    return Tensor(std::move(local));
                };
                const auto sliced = tq_banks(sliced_bank(banks.gate), sliced_bank(banks.up), sliced_bank(banks.down));
                const auto project = executor.projector(cuda::Executor::current_ffn());
                close(project.run(sliced, input, ids, scores, .2f), partial);
                const auto foreign_ids = cuda::zeros({3, routes}, options.dtype(kInt64));
                const auto absent = project.run(sliced, input.narrow(0, 0, 3).contiguous(), foreign_ids,
                                                scores.narrow(0, 0, 3).contiguous(), .2f);
                check(absent.to(kFloat32).abs().max().item<float>() == 0.f,
                      "TQ sliced projection wrote routes outside its expert ownership");
                for (const auto dtype : {kBFloat16, kFloat32}) {
                    const auto expected = reference_pairs(dtype, false);
                    const auto actual = tq_ops::prefill_pairs(*executor.tq(), banks, input.to(dtype), ids, unique,
                                                              slots, .2f, false, nullptr);
                    close(actual, expected);
                }
            }
            if (tokens != 96 || permanent_roles == 4)
                continue;
            // A small live-memory allowance plus borrowed scratch forces
            // partial upload waves. The same check covers streamed, mixed,
            // and wholly permanent banks; permanent roles must not upload.
            const auto context = cuda::default_context(0);
            const auto prior_limit = context->memory_stats().limit;
            auto backing = cuda::empty({2 << 20}, options.dtype(kUInt8));
            executor.drain();
            context->reclaim_idle_memory();
            // Ordinary pool pages remain usable even when no new physical
            // memory is admitted. Hold that existing capacity explicitly,
            // then include the measured remainder in the test's allowance.
            std::vector<DenseTensor> occupied;
            constexpr std::size_t ordinary_allowance = 4 << 20;
            for (int attempt = 0; context->reusable_workspace_bytes() > ordinary_allowance && attempt < 8; ++attempt) {
                const auto idle = context->reusable_workspace_bytes();
                occupied.push_back(
                    cuda::empty({static_cast<std::int64_t>(idle - ordinary_allowance / 2)}, options.dtype(kUInt8)));
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            }
            const auto reusable = context->reusable_workspace_bytes();
            check(reusable <= ordinary_allowance, "TQ pressure fixture could not occupy existing idle workspace");
            const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
            const auto stream = mfq_current_cuda_stream();
            const auto before = metric(*cache, "ram_expert_pcie_read_bytes");
            bool borrowed = false;
            try {
                context->set_memory_limit(live + ordinary_allowance - reusable);
                context->begin_workspace_loan({{backing.data_ptr(), backing.nbytes()}}, stream);
                borrowed = true;
                cuda::RoutedPrefillStats stats;
                auto actual = tq_ops::prefill_pairs(*executor.tq(), banks, input, ids, unique, slots, .2f, false,
                                                    nullptr, &stats);
                check(stats.waves > 1 && (permanent_roles == 7 || stats.buffers > 0),
                      ("TQ pressure fixture did not execute shared partial upload waves: roles=" +
                       std::to_string(permanent_roles) + " waves=" + std::to_string(stats.waves) +
                       " buffers=" + std::to_string(stats.buffers) + " capacity=" + std::to_string(stats.capacity) +
                       " reusable=" + std::to_string(reusable))
                          .c_str());
                close(actual, expected_pairs);
                actual = {};
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                check(!context->workspace_touched_regions().empty(), "TQ prefill did not consume borrowed scratch");
                context->end_workspace_loan();
                borrowed = false;
                context->set_memory_limit(prior_limit);
            } catch (...) {
                if (borrowed)
                    context->retire_workspace_loan();
                context->set_memory_limit(prior_limit);
                throw;
            }
            std::size_t maximum_upload = 0;
            for (const auto expert : unique)
                for (unsigned role = 0; role < 3; ++role)
                    if (!(permanent_roles & (1u << role)))
                        maximum_upload += table->expert_image_bytes(expert, width);
            check(metric(*cache, "ram_expert_pcie_read_bytes") - before <= double(maximum_upload),
                  "TQ prefill uploaded a permanent role or repeated a selected expert");
        }
    }
    std::cout << "TQ shared eager prefill mixed precision, short/fused/GEMM, permanent roles, partial waves and borrow "
                 "PASS\n";
}

void asymmetric_prefill_oracle(tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr std::int64_t columns = 2560, hidden = 640, experts = 8, routes = 3;
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat16);
    auto cache = std::make_shared<TqCache>(0, 64 << 20, 0, false, executor.tq());
    std::array<std::shared_ptr<TqBank>, 3> projections;
    std::array<std::vector<DenseTensor>, 3> decoded;
    for (unsigned role = 0; role < 3; ++role) {
        const auto input = role == 2 ? hidden : columns, output = role == 2 ? columns : hidden;
        std::vector<Bytes> images;
        for (unsigned expert_id = 0; expert_id < experts; ++expert_id) {
            auto wire =
                role == 2 ? column_expert(expert_id + role, input, output) : expert(expert_id + role, input, output);
            const TqLayout layout(wire.data(), wire.size());
            std::uint32_t random = 0x1234567u + 101 * expert_id + 8191 * role;
            for (std::size_t i = layout.columns ? layout.packed : layout.scales; i < wire.size(); ++i) {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                wire[i] = static_cast<std::uint8_t>(random);
            }
            for (std::size_t row = 0; row < layout.rows; ++row) {
                auto value = TqLayout::integer(wire.data() + 64 + row * 8, 8);
                value = (value & ~(std::uint64_t{0xffff} << 40)) | ((std::uint64_t{0x3400} + (row % 8) * 0x80) << 40);
                TqLayout::integer(wire.data() + 64 + row * 8, value, 8);
            }
            images.push_back(std::move(wire));
        }
        auto bank = std::make_shared<TqBank>();
        bank->cache = cache;
        bank->source_id = cache->add(test_table(std::move(images), input), output);
        bank->experts = experts;
        bank->input = input;
        bank->out = output;
        projections[role] = std::move(bank);
        for (std::int64_t expert_id = 0; expert_id < experts; ++expert_id) {
            const auto image = cache->get(projections[role]->source_id, &expert_id, 1, 0)[0];
            auto dense = cuda::empty({output, input}, options);
            tq_detail::status(
                mfq_tq_decode_rows(cuda::tq::view(image), 0, output, dense.data_ptr(), mfq_current_cuda_stream()));
            decoded[role].push_back(dense.transpose(0, 1).contiguous().to(kFloat32));
        }
    }
    const TqMoeBanks banks{projections[0], projections[1], projections[2], {}};
    for (const int tokens : {32, 385}) {
        std::vector<std::int64_t> selected(tokens * routes);
        std::vector<float> values(tokens * columns);
        for (int row = 0; row < tokens; ++row) {
            selected[row * routes] = 0;
            selected[row * routes + 1] = tokens == 32 ? 0 : row < 180 ? 1 : 2 + row % 5;
            selected[row * routes + 2] = row < 5 ? 7 : 2 + row % 5;
        }
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = .0125f * std::sin(float(i % columns) * .013f + float(i / columns) * .071f);
        const auto input = cuda::tensor(values).reshape({tokens, columns}).to(options);
        const auto ids = cuda::tensor(selected, options.dtype(kInt64)).reshape({tokens, routes});
        const auto rows = weights::group_expert_rows(ids, experts);
        auto expected = cuda::empty({tokens * routes, columns}, options);
        for (const auto& group : rows.groups) {
            const auto gathered =
                input.index_select(0, rows.indices().inputs.narrow(0, group.begin, group.count)).to(kFloat32);
            // Independent dense FP32 products; only the representation's
            // decoder is shared. No routed or phase arithmetic enters here.
            const auto gate = cuda::matmul(gathered, decoded[0][group.expert]).to(kFloat16);
            const auto up = cuda::matmul(gathered, decoded[1][group.expert]).to(kFloat16);
            const auto activated = cuda::expert_activation(ops::MlpActivation::silu_gated, gate, up, .2).to(kFloat32);
            const auto down = cuda::matmul(activated, decoded[2][group.expert]).to(kFloat16);
            expected.index_copy_(0, rows.indices().slots.narrow(0, group.begin, group.count), down);
        }
        std::vector<std::int64_t> unique;
        std::vector<std::vector<std::int64_t>> slots;
        weights::group_routed_experts(selected, experts, unique, &slots);
        const auto context = cuda::default_context(0);
        const auto prior_limit = context->memory_stats().limit;
        std::vector<DenseTensor> occupied;
        DenseTensor backing;
        bool borrowed = false;
        try {
            if (tokens == 385) {
                backing = cuda::empty({8 << 20}, options.dtype(kUInt8));
                executor.drain();
                context->reclaim_idle_memory();
                // The 385-row group declares about 22 MiB of live arithmetic
                // plus 3 MiB of images. The common scheduler keeps 2x
                // headroom: 64 MiB ordinary + 8 MiB loan fits one group and
                // still forces several waves across these eight experts.
                constexpr std::size_t allowance = 64 << 20;
                for (int attempt = 0; context->reusable_workspace_bytes() > allowance && attempt < 8; ++attempt) {
                    occupied.push_back(
                        cuda::empty({static_cast<std::int64_t>(context->reusable_workspace_bytes() - allowance / 2)},
                                    options.dtype(kUInt8)));
                    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
                }
                const auto reusable = context->reusable_workspace_bytes();
                check(reusable <= allowance, "TQ asymmetric oracle could not occupy idle workspace");
                const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
                context->set_memory_limit(live + allowance - reusable);
                context->begin_workspace_loan({{backing.data_ptr(), backing.nbytes()}}, mfq_current_cuda_stream());
                borrowed = true;
            }
            cuda::RoutedPrefillStats stats;
            auto actual =
                tq_ops::prefill_pairs(*executor.tq(), banks, input, ids, unique, slots, .2f, false, nullptr, &stats);
            const auto result = actual.reshape(expected.sizes()).to(kFloat32).cpu(),
                       reference = expected.to(kFloat32).cpu();
            float peak = 0, error = 0;
            for (std::int64_t i = 0; i < result.numel(); ++i) {
                check(std::isfinite(result.data_ptr<float>()[i]), "TQ asymmetric prefill produced nonfinite output");
                peak = std::max(peak, std::abs(reference.data_ptr<float>()[i]));
                error = std::max(error, std::abs(result.data_ptr<float>()[i] - reference.data_ptr<float>()[i]));
            }
            check(error <= std::max(1e-5f, .0025f * peak),
                  "TQ 2560/640 prefill differs from independent dense FP32 products");
            if (tokens == 385)
                check(stats.waves > 1 && stats.buffers > 0,
                      "TQ 2560/640 oracle did not exercise multiple shared upload waves");
            actual = {};
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            if (borrowed) {
                context->end_workspace_loan();
                borrowed = false;
            }
            context->set_memory_limit(prior_limit);
            std::cout << "TQ independent dense oracle K=2560 H=640 M=" << tokens << " waves=" << stats.waves
                      << " max_error=" << error << " magnitude=" << peak << '\n';
        } catch (...) {
            if (borrowed)
                context->retire_workspace_loan();
            context->set_memory_limit(prior_limit);
            throw;
        }
    }
}

void batch_route_observation(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr int tokens = 3, routes = 3, width = 256, experts = 8;
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat16);
    const std::vector<std::int32_t> selected{0, 1, 0, 3, 1, 2, 7, 3, 0};
    const auto ids = cuda::tensor(selected, options.dtype(kInt32)).reshape({tokens, routes});
    const auto input = cuda::full({tokens, width}, .0125, options);
    const auto scores = cuda::full({tokens, routes}, 1.0 / routes, options.dtype(kFloat32));
    for (const bool split : {false, true})
        for (const bool independent : {false, true}) {
            auto mode = cuda::Executor::current_ffn();
            mode.batch_serial = independent;
            mode.independent = independent;
            auto mode_scope = executor.enter(mode);
            auto cache = std::make_shared<TqCache>(128 << 10, 4 << 20, 0, false, executor.tq());
            const auto make_bank = [&] {
                auto bank = std::make_shared<TqBank>();
                bank->cache = cache;
                bank->source_id = cache->add(table, width);
                bank->experts = experts;
                bank->input = bank->out = width;
                return Tensor(std::move(bank));
            };
            const std::array gate_up{make_bank(), make_bank()};
            const auto down = make_bank();
            const auto activation = split ? ops::MlpActivation::silu_gated : ops::MlpActivation::relu_squared;
            const auto execute = [&](bool prefill) {
                weights::ExpertBatch batch(std::span{gate_up}.first(split ? 2 : 1), down, Tensor(ids), 0, tokens,
                                           activation, prefill);
                const auto result = ops::Ffn::routed(Tensor(input), Tensor(scores), batch, {.activation = activation});
                return ops::Ffn::combine(result, Tensor(scores), {}).dense();
            };
            const auto verify = [&](auto work) {
                const auto request_rows = independent ? std::vector<int>{1, 1, 1} : std::vector<int>{tokens};
                weights::PrefillRouteJournal journal(request_rows);
                cache->attach_prefill(journal);
                try {
                    work();
                } catch (...) {
                    cache->detach_prefill(journal);
                    throw;
                }
                cache->detach_prefill(journal);
                const auto heat = journal.refill_heat(0, false);
                // A duplicate retirement repeats the covered interval and makes
                // this journal incomplete; a missing sample leaves it empty.
                check(heat.scores.size() == experts, "TQ batch route sample was missing or duplicated");
                for (int expert = 0; expert < experts; ++expert) {
                    const auto count = std::count(selected.begin(), selected.end(), expert);
                    check(std::abs(heat.scores[expert] - engine::expert_prefill_usage(count, tokens)) < 1e-6f,
                          "TQ batch route heat differs from its selected expert IDs");
                    if (independent) {
                        const auto with_tail = journal.refill_heat(0, true);
                        check(std::abs(with_tail.scores[expert] - heat.scores[expert] - float(count)) < 1e-6f,
                              "TQ independent requests did not receive equal recent-route weight");
                    }
                }
            };
            verify([&] { execute(false); });
            verify([&] { execute(true); });
            auto output = cuda::empty_like(input);
            cuda::DecodeWindow window(mfq_current_cuda_stream());
            auto capture = window.begin_capture();
            while (capture->next()) {
                bool warm;
                try {
                    output.copy_(execute(false));
                    warm = capture->finish();
                } catch (...) {
                    if (!capture->retry(std::current_exception()))
                        throw;
                    warm = true;
                }
                if (warm) {
                    capture->pause();
                    capture->resume();
                }
            }
            capture->complete();
            capture.reset();
            check(window.valid() && window.nodes(), "TQ batch route observation did not capture");
            verify([&] {
                window.run();
                executor.drain();
            });
        }
    std::cout << "TQ two/three-projection eager, prefill and Graph route samples recorded once; independent requests "
                 "balanced PASS\n";
}

void geglu_route_observation(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr int width = 256, experts = 8, routes = 3;
    std::vector<Bytes> joined;
    for (unsigned i = 0; i < experts; ++i)
        joined.push_back(join_rows({expert(i), expert(i + 1)}));
    const auto joined_table = test_table(std::move(joined), width);
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat16);
    for (const int tokens : {3, 64})
        for (const bool trace : {false, true}) {
            auto cache = std::make_shared<TqCache>(128 << 10, 4 << 20, 0, false, executor.tq());
            const auto make_bank = [&](const auto& source, int output) {
                auto bank = std::make_shared<TqBank>();
                bank->cache = cache;
                bank->source_id = cache->add(source, output);
                bank->experts = experts;
                bank->input = width;
                bank->out = output;
                return Tensor(std::move(bank));
            };
            const auto gate = make_bank(joined_table, 2 * width), down = make_bank(table, width);
            std::vector<std::int32_t> selected(tokens * routes);
            for (int i = 0; i < tokens * routes; ++i)
                selected[i] = (i + i / 2) % experts;
            const auto ids = cuda::tensor(selected, options.dtype(kInt32)).reshape({tokens, routes});
            const auto input = cuda::full({tokens, width}, .0125, options);
            const auto execute = [&] { return ops::routed_geglu(Tensor(input), Tensor(ids), gate, down, trace); };
            const auto verify = [&](auto work) {
                const std::array request_rows{tokens};
                weights::PrefillRouteJournal journal(request_rows);
                cache->attach_prefill(journal);
                try {
                    work();
                } catch (...) {
                    cache->detach_prefill(journal);
                    throw;
                }
                cache->detach_prefill(journal);
                const auto heat = journal.refill_heat(0, false);
                check(heat.scores.size() == experts, "GEGLU route sample was missing or duplicated");
                for (int expert = 0; expert < experts; ++expert)
                    check(std::abs(heat.scores[expert] -
                                   engine::expert_prefill_usage(std::count(selected.begin(), selected.end(), expert),
                                                                tokens)) < 1e-6f,
                          "GEGLU route heat differs between execution modes");
            };
            verify([&] {
                const auto value = execute();
                check(value.pairs.defined() && (!trace || (value.gate_up.defined() && value.hidden.defined())),
                      "GEGLU route observation lost its projection or trace result");
            });
            if (tokens > 3)
                continue;
            auto output = cuda::empty({tokens, routes, width}, options);
            cuda::DecodeWindow window(mfq_current_cuda_stream());
            auto capture = window.begin_capture();
            while (capture->next()) {
                bool warm;
                try {
                    output.copy_(execute().pairs.dense());
                    warm = capture->finish();
                } catch (...) {
                    if (!capture->retry(std::current_exception()))
                        throw;
                    warm = true;
                }
                if (warm) {
                    capture->pause();
                    capture->resume();
                }
            }
            capture->complete();
            capture.reset();
            check(window.valid() && window.nodes(), "GEGLU route observation did not capture");
            verify([&] {
                window.run();
                executor.drain();
            });
        }
    std::cout << "GEGLU trace/nontrace eager M3, prefill M64 and Graph route samples recorded once PASS\n";
}

void two_projection_graph(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr std::int64_t width = 256, experts = 8, routes = 3;
    std::vector<Bytes> joined_images;
    for (unsigned i = 0; i < experts; ++i)
        joined_images.push_back(i == experts - 1 ? join_rows({column_expert(i), column_expert(i + 1)})
                                                 : join_rows({expert(i), expert(i + 1)}));
    const auto joined_table = test_table(std::move(joined_images), width);
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat16);
    const auto close = [](const DenseTensor& result, const DenseTensor& reference) {
        const auto actual = result.to(kFloat32).cpu(), expected = reference.to(kFloat32).cpu();
        check(actual.sizes() == expected.sizes(), "TQ two-projection Graph shape changed");
        float maximum = 0, error = 0;
        for (std::int64_t i = 0; i < actual.numel(); ++i) {
            check(std::isfinite(actual.data_ptr<float>()[i]), "TQ two-projection Graph produced nonfinite values");
            maximum = std::max(maximum, std::abs(expected.data_ptr<float>()[i]));
            error = std::max(error, std::abs(actual.data_ptr<float>()[i] - expected.data_ptr<float>()[i]));
        }
        check(error <= std::max(1e-5f, 0.0025f * maximum), "TQ two-projection Graph changed routed arithmetic");
    };
    for (const unsigned permanent_roles : {0u, 1u, 3u})
        for (const bool joined : {false, true}) {
            const auto gate_table = joined ? joined_table : table;
            const auto gate_rows = joined ? 2 * width : width;
            const auto budget = weights::routed_upload_stride(gate_table->expert_image_bytes(0, gate_rows)) +
                                weights::routed_upload_stride(table->expert_image_bytes(0, width));
            auto cache = std::make_shared<TqCache>(budget, 4 << 20, 0, false, executor.tq());
            const auto make_bank = [&](const auto& source, std::int64_t output, unsigned role) {
                auto bank = std::make_shared<TqBank>();
                bank->cache = cache;
                bank->source_id = cache->add(source, output, (permanent_roles & (1u << role)) != 0);
                bank->experts = experts;
                bank->input = width;
                bank->out = output;
                return bank;
            };
            const auto gate = make_bank(gate_table, gate_rows, 0), down = make_bank(table, width, 1);
            cache->prime_sources(Device(kCUDA, 0), 0, {});
            const Tensor gate_weight(gate), down_weight(down);
            for (const int tokens : {1, 3, 9})
                for (const bool trace : {false, true}) {
                    if (!joined && trace)
                        continue;
                    auto input = cuda::full({tokens, width}, .0125, options);
                    const auto ids_for = [&](int shift) {
                        std::vector<std::int32_t> selected(tokens * routes);
                        for (int i = 0; i < tokens * routes; ++i)
                            selected[i] = (i + i / 2 + shift) % experts;
                        return cuda::tensor(selected, options.dtype(kInt32)).reshape({tokens, routes});
                    };
                    auto ids = ids_for(0);
                    const auto scores = cuda::full({tokens, routes}, 1.0 / routes, options.dtype(kFloat32));
                    const auto execute = [&] {
                        if (joined) {
                            const auto result =
                                ops::routed_geglu(Tensor(input), Tensor(ids), gate_weight, down_weight, trace);
                            return std::array{result.pairs.dense(), trace ? result.gate_up.dense() : DenseTensor{},
                                              trace ? result.hidden.dense() : DenseTensor{}};
                        }
                        weights::ExpertBatch batch(std::span{&gate_weight, 1}, down_weight, Tensor(ids), 0, tokens,
                                                   ops::MlpActivation::relu_squared);
                        const auto result = ops::Ffn::routed(Tensor(input), Tensor(scores), batch,
                                                             {.activation = ops::MlpActivation::relu_squared});
                        return std::array{ops::Ffn::combine(result, Tensor(scores), {}).dense(), DenseTensor{},
                                          DenseTensor{}};
                    };
                    const auto initial = execute();
                    std::array<DenseTensor, 3> outputs;
                    for (int role = 0; role < 3; ++role)
                        if (initial[role].defined())
                            outputs[role] = cuda::empty_like(initial[role]);
                    cuda::DecodeWindow window(mfq_current_cuda_stream());
                    auto capture = window.begin_capture();
                    while (capture->next()) {
                        bool warm;
                        try {
                            const auto values = execute();
                            for (int role = 0; role < 3; ++role)
                                if (outputs[role].defined())
                                    outputs[role].copy_(values[role]);
                            warm = capture->finish();
                        } catch (...) {
                            if (!capture->retry(std::current_exception()))
                                throw;
                            warm = true;
                        }
                        if (warm) {
                            capture->pause();
                            capture->resume();
                        }
                    }
                    capture->complete();
                    capture.reset();
                    check(window.valid() && window.nodes(), "TQ two-projection production path did not capture");
                    std::vector<DenseTensor> retired;
                    for (const int shift : {0, 3, 1}) {
                        if (shift == 3 && !permanent_roles) {
                            const std::int64_t expert = 0;
                            for (const auto& bank : {gate, down})
                                retired.push_back(cache->get(bank->source_id, &expert, 1, 0)[0].image());
                            executor.drain();
                            cache->resize(0);
                            cache->resize(budget);
                            for (std::size_t role = 0; role < 2; ++role) {
                                const auto& bank = role ? down : gate;
                                const auto moved = cache->get(bank->source_id, &expert, 1, 0)[0].image();
                                check(moved.data_ptr() != retired[role].data_ptr(),
                                      "TQ two-projection fixture did not relocate its image");
                            }
                        }
                        ids.copy_(ids_for(shift));
                        input.fill_(.0125 + .0025 * shift);
                        const auto expected = execute();
                        window.run();
                        for (int role = 0; role < 3; ++role)
                            if (outputs[role].defined())
                                close(outputs[role], expected[role]);
                    }
                }
            // The raw operator must preserve zero output for an expert omitted
            // from the common address table, including duplicate routed slots.
            auto input = cuda::full({3, width}, .0175, options);
            const auto ids = cuda::tensor(std::vector<std::int64_t>{0, 1, 0, 2, 0, 3, 4, 0, 1}, options.dtype(kInt64))
                                 .reshape({3, routes});
            const auto rows = weights::group_expert_rows(ids, experts, true);
            const std::int64_t expert = 0;
            const auto image = cache->get(gate->source_id, &expert, 1, 0)[0].image();
            auto host_addresses = cuda::zeros({experts}, TensorOptions{}.dtype(kInt64));
            host_addresses.data_ptr<std::uint64_t>()[0] = reinterpret_cast<std::uintptr_t>(image.data_ptr());
            auto expected =
                executor.projector(cuda::Executor::current_ffn()).run(gate_weight, input, ids).to(kFloat32).cpu();
            const auto host_ids = ids.cpu();
            for (std::int64_t slot = 0; slot < ids.numel(); ++slot)
                if (host_ids.data_ptr<std::int64_t>()[slot])
                    std::fill_n(expected.data_ptr<float>() + slot * gate_rows, gate_rows, 0.f);
            close(cuda::project_indexed_experts(gate_weight, host_addresses.to(kCUDA), rows, input), expected);
        }
    std::cout << "TQ joined GEGLU/ungated common Graph, trace, 1/3/9 rows, mixed permanence, relocation and missing "
                 "images PASS\n";
}

void routed_graph(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor, bool mixed = false,
                  unsigned permanent_roles = 0, bool public_phases = false) {
    using namespace tyloi;
    const cuda::test::gguf_cpu_expert_contract_detail::Environment environment;
    environment.fraction("1");
    constexpr std::int64_t width = 256, experts = 8, routes = 2;
    const auto resident_group_bytes = 3 * weights::routed_upload_stride(table->expert_image_bytes(0, width));
    auto cache = std::make_shared<TqCache>(mixed ? resident_group_bytes : 0, 1 << 20, 0, false, executor.tq());
    const auto bank = [&](const char* name, unsigned role) {
        auto value = std::make_shared<TqBank>();
        value->cache = cache;
        value->source_id = cache->add(table, width, (permanent_roles & (1u << role)) != 0, name);
        value->experts = experts;
        value->out = value->input = width;
        return value;
    };
    const TqMoeBanks banks{bank("block.0.experts.gate.weight", 0),
                           bank("block.0.experts.up.weight", 1),
                           bank("block.0.experts.down.weight", 2),
                           {}};
    cache->prime_sources(tyloi::Device(tyloi::kCUDA, 0), 0, {});
    if (mixed)
        check(cache->resident_bytes() == resident_group_bytes, "TQ graph fixture needs one GPU expert group");
    const std::array<Tensor, 2> gate_up{Tensor(banks.gate), Tensor(banks.up)};
    const Tensor down(banks.down);
    const bool fixed_upload = cuda::options::moe_direct_ram() && metric(*cache, "ram_expert_pinned_reserved_bytes") > 0;
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat32);
    std::int64_t resident_expert = 0;
    for (const auto rows : {1, 2, 4, 9, 17}) {
        if (public_phases && rows != 2)
            continue;
        if (!tq_graph_supports_tokens(rows) || (rows == 9 && !mixed && !permanent_roles))
            continue;
        const auto input_for = [&](int shift) {
            if (!public_phases)
                return cuda::full({rows, width}, 0.0125, options.dtype(kFloat16));
            std::vector<float> values(rows * width);
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = float(int((i * 7 + (shift + 1) * 5) % 31) - 15) / 1024;
            return cuda::tensor(values, options).reshape({rows, width}).to(kFloat16);
        };
        auto input = input_for(0);
        const auto weights = cuda::full({rows, routes}, 0.5, options);
        const auto ids_for = [&](int shift) {
            std::vector<std::int64_t> selected(rows * routes);
            for (int i = 0; i < rows * routes; ++i)
                selected[i] = shift < 0 ? 0 : (i + shift) % experts;
            auto values = cuda::tensor(selected, options.dtype(kInt64)).reshape({rows, routes});
            return public_phases ? values.to(kInt32) : values;
        };
        auto ids = ids_for(0);
        auto output = cuda::empty({rows, width}, input.options());
        cuda::DecodeWindow window(mfq_current_cuda_stream());
        cuda::RoutedGraphRequirements requirements;
        const auto device = input.device();
        if (public_phases)
            check(cuda::routed_graph_requirements(gate_up, down, ops::MlpActivation::silu_gated, device, rows, routes,
                                                  1, &requirements) &&
                      requirements.peak_images > resident_group_bytes,
                  "public TQ requirements did not plan streamed expert images");
        const auto forward = [&] {
            if (!public_phases)
                return banks.forward(*executor.tq(), input, ids, weights);
            weights::ExpertBatch batch(gate_up, down, Tensor(ids), 0, rows);
            const auto result = ops::Ffn::routed(Tensor(input), Tensor(weights), batch, {});
            check(result.reduced, "public TQ operator did not return the reduced output");
            return result.values.dense();
        };
        const auto record = [&] {
            if (rows != 9) {
                output.copy_(forward());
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
        if (public_phases) {
            const auto& upload = cuda::RoutedGraphWorkspace::of(window).upload;
            check(window.valid() && window.nodes() && upload->device.nbytes() == requirements.peak_images &&
                      upload->host.nbytes() == requirements.peak_images &&
                      cache->resident_bytes() == resident_group_bytes,
                  "public TQ Graph exceeded or bypassed the shared streamed image plan");
            const auto old_address = upload->device.data_ptr();
            const auto old_host = upload->host.data_ptr();
            cuda::DecodeWindow wider(mfq_current_cuda_stream());
            wider.share_pool(window);
            const auto& wider_upload = cuda::RoutedGraphWorkspace::of(wider).upload;
            check(wider_upload == upload && wider_upload->reserve(2 * requirements.peak_images, input.options()),
                  "routed Graph variants did not grow the same upload arena");
            check(upload->device.data_ptr() != old_address && upload->host.data_ptr() != old_host,
                  "routed upload growth did not replace the captured window's arena");
        }

        std::array<DenseTensor, 3> retired;
        for (const auto shift : {0, 2, -1, 4, 0}) {
            if (mixed && shift == (public_phases ? -1 : 4)) {
                const std::array projections{banks.gate, banks.up, banks.down};
                if (public_phases)
                    for (std::size_t role = 0; role < projections.size(); ++role)
                        retired[role] =
                            cache->get(projections[role]->source_id, &resident_expert, 1, device.index)[0].image();
                cache->resize(0);
                cache->resize(resident_group_bytes);
                if (!public_phases)
                    resident_expert = shift;
                for (std::size_t role = 0; role < projections.size(); ++role) {
                    const auto prepared = cache->get(projections[role]->source_id, &resident_expert, 1, device.index);
                    check(prepared.size() == 1, "TQ graph fixture could not replace its resident group");
                    if (public_phases)
                        check(prepared.front().image().device() == device &&
                                  prepared.front().image().data_ptr() != retired[role].data_ptr(),
                              "public TQ Graph fixture did not relocate a selected resident image");
                }
                executor.drain();
                check(cache->resident_bytes() == resident_group_bytes, "TQ graph fixture lost its resident group");
            }
            ids.copy_(ids_for(shift));
            if (public_phases)
                input.copy_(input_for(shift));
            const auto expected = [&] {
                const tyloi::weights::PrefillExpertResidency preserve(mixed);
                return forward().to(kFloat32);
            }();
            const auto direct = metric(*cache, "gguf_graph_pinned_source_bytes");
            const auto transferred = metric(*cache, "ram_expert_pcie_read_bytes");
            const auto hits = metric(*cache, "expert_cache_hits");
            window.run();
            if (permanent_roles) {
                std::size_t streamed_bytes = 0;
                const std::array projections{banks.gate, banks.up, banks.down};
                const auto tile_rows = rows == 9 ? 8 : rows;
                for (int start = 0; start < rows; start += tile_rows) {
                    std::array<bool, experts> seen{};
                    for (int route = start * routes; route < std::min(rows, start + tile_rows) * routes; ++route) {
                        const auto expert = shift < 0 ? 0 : (shift + route) % experts;
                        if (std::exchange(seen[expert], true))
                            continue;
                        for (unsigned role = 0; role < projections.size(); ++role)
                            if (!(permanent_roles & (1u << role)))
                                streamed_bytes += cache->expert_images(projections[role]->source_id, 0)->bytes(expert);
                    }
                }
                check(metric(*cache, "ram_expert_pcie_read_bytes") - transferred <= double(streamed_bytes),
                      "mixed TQ graph uploaded a permanently resident projection");
            }
            if (fixed_upload && mixed) {
                std::size_t cold_bytes = 0;
                bool routed_to_resident = false;
                std::array<bool, experts> seen{};
                for (int route = 0; route < (shift < 0 ? 1 : rows * routes); ++route) {
                    const auto expert = shift < 0 ? 0 : (shift + route) % experts;
                    if (std::exchange(seen[expert], true))
                        continue;
                    if (expert == resident_expert)
                        routed_to_resident = true;
                    else
                        cold_bytes += 3 * table->expert_image_bytes(expert, width);
                }
                // Replayed scratch slots may already contain selected cold images.
                // The numerical comparison below also checks those reused views.
                check(metric(*cache, "ram_expert_pcie_read_bytes") - transferred <= double(cold_bytes),
                      ("TQ mixed graph transfer mismatch: rows=" + std::to_string(rows) +
                       " shift=" + std::to_string(shift) +
                       " actual=" + std::to_string(metric(*cache, "ram_expert_pcie_read_bytes") - transferred) +
                       " maximum=" + std::to_string(cold_bytes))
                          .c_str());
                if (rows != 9)
                    check(metric(*cache, "expert_cache_hits") - hits == (routed_to_resident ? 3. : 0.),
                          "TQ mixed graph did not account for its resident expert group");
            } else if (fixed_upload && !mixed) {
                check(metric(*cache, "gguf_graph_pinned_source_bytes") > direct,
                      "TQ fixed graph copied a pinned RAM expert through staging");
            }
            const auto error = (output.to(kFloat32) - expected).abs().max().item<float>();
            const auto magnitude = expected.abs().max().item<float>();
            check(std::isfinite(error) && error <= std::max(1e-5f, 0.0025f * magnitude),
                  "routed TQ graph changed the output as experts moved");
        }
    }
    if (public_phases)
        std::cout << "Public TQ streamed Graph phases, bounded workspace, relocation and changed inputs PASS\n";
}

void rounded_host_reduce() {
    using namespace tyloi;
    const auto options = TensorOptions{}.device(Device(kCUDA, mfq_current_cuda_device()));
    const auto stream = mfq_current_cuda_stream();
    constexpr int width = 259;
    for (const int tokens : {1, 3}) {
        const int routes = tokens == 1 ? 3 : 35;
        const int words = (routes + 31) / 32;
        std::vector<float> pair_values(tokens * routes * width), score_values(tokens * routes);
        for (std::size_t i = 0; i < pair_values.size(); ++i)
            pair_values[i] = 0.4f * std::sin(float(i) * 0.077f);
        for (std::size_t i = 0; i < score_values.size(); ++i)
            score_values[i] = 1.f / float(1 + i % 13);
        // Separately rounded FP32 products cancel exactly in column zero.
        // FMA would leave a nonzero value even after storing FP16.
        for (int route = 0; route < routes; ++route)
            pair_values[route * width] = 0.f;
        pair_values[0] = -4.f;
        pair_values[width] = 6.f;
        score_values[0] = 1.f;
        score_values[1] = 2.f / 3.f;
        const auto scores = cuda::tensor(score_values).reshape({tokens, routes}).to(options);
        const auto values = cuda::tensor(pair_values).reshape({tokens, routes, width});
        const auto equal_bits = [](const DenseTensor& result, const DenseTensor& expected) {
            const auto host_result = result.cpu(), host_expected = expected.cpu();
            check(!std::memcmp(host_result.data_ptr(), host_expected.data_ptr(), host_expected.nbytes()),
                  "common routed reduction changed the reference output bits");
        };
        const std::array datatypes{kFloat16, kBFloat16, kFloat32};
        const std::array raw_types{cuda::NumericType::f16, cuda::NumericType::bf16, cuda::NumericType::f32};
        for (int type = 0; type < int(datatypes.size()); ++type) {
            const auto pairs = values.to(options.dtype(datatypes[type]));
            auto expected = cuda::empty({tokens, width}, pairs.options());
            auto actual = cuda::empty_like(expected);
            if (tokens == 1 && type == 0) {
                const auto rejects = [&](int count, int slots, int columns, cuda::NumericType dtype) {
                    bool rejected = false;
                    try {
                        cuda::moe_raw::reduce_rounded_pairs(pairs.data_ptr(), scores.data_ptr<float>(),
                                                            actual.data_ptr(), count, slots, columns, dtype, stream);
                    } catch (const std::invalid_argument&) {
                        rejected = true;
                    }
                    check(rejected, "routed reduction accepted invalid storage geometry");
                };
                rejects(tokens, routes, width, static_cast<cuda::NumericType>(255));
                rejects(65535, INT_MAX, INT_MAX, cuda::NumericType::f16);
            }
            tq_detail::status(mfq_tq_weighted_reduce(pairs.data_ptr(), scores.data_ptr<float>(), expected.data_ptr(),
                                                     tokens, routes, width, type, stream));
            cuda::moe_raw::reduce_rounded_pairs(pairs.data_ptr(), scores.data_ptr<float>(), actual.data_ptr(), tokens,
                                                routes, width, raw_types[type], stream);
            TYLOINFER_CUDA_CHECK(cudaGetLastError());
            equal_bits(actual, expected);
        }

        const auto pairs = values.to(options.dtype(kFloat16));
        auto expected = cuda::empty({tokens, width}, pairs.options());
        auto actual = cuda::empty_like(expected);
        cuda::RoutedHostBuffers host(tokens, routes, 1, width, pairs.device());
        auto* const host_values = host.values.data_ptr<float>();
        auto* const masks = host.masks.data_ptr<std::uint32_t>();
        for (std::size_t i = 0; i < pair_values.size(); ++i)
            host_values[i] = pair_values[i] * 1.11f;
        // This midpoint rounds to six when the CPU result enters an FP16 slot.
        host_values[width] = 6.001953125f;
        std::fill_n(masks, tokens * words, 0u);
        host.mark_host_routes(false);
        cuda::HostBuffer packet(4 * sizeof(std::uint64_t), true);
        std::memset(packet.data(), 0, packet.size());
        void* mapped = nullptr;
        TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, packet.data(), 0));
        const auto plan = cuda::empty({4}, options.dtype(kInt64));
        cuda::DecodeWindow window(stream);
        const auto down = window.signal(), ready = window.signal();
        const auto placement = host.placement();
        cuda::StreamPlanSnapshot snapshot;
        snapshot.ready = down->admission_flag();
        snapshot.mapped = mapped;
        snapshot.cancelled = static_cast<const std::uint32_t*>(mapped) + 4;
        snapshot.snapshot = plan.data_ptr();
        snapshot.cpu_slots = reinterpret_cast<const std::int32_t*>(placement.mapped);
        snapshot.device_slots = reinterpret_cast<std::int32_t*>(placement.device);
        snapshot.slots = placement.count;
        auto* clock = ready->mapped_timestamps();
        gguf_storage_test::capture_window(window, [&] {
            cuda::snapshot_stream_plan(snapshot, stream);
            cuda::wait_mapped_flag(ready->admission_flag(), stream, clock + 2, clock + 1, placement);
            cuda::moe_raw::reduce_rounded_pairs(pairs.data_ptr(), scores.data_ptr<float>(), actual.data_ptr(), tokens,
                                                routes, width, cuda::NumericType::f16, stream, host.mapped_values,
                                                host.joined_masks());
            TYLOINFER_CUDA_CHECK(cudaGetLastError());
        });
        enum class Selection { none, complete, cancel_math, cancel_down };
        for (const auto selection : {Selection::none, Selection::complete, Selection::none, Selection::cancel_math,
                                     Selection::cancel_down, Selection::complete}) {
            std::fill_n(masks, tokens * words, 0u);
            if (selection != Selection::none) {
                masks[0] = 1u << 1;
                if (words > 1)
                    for (int row = 1; row < tokens; ++row)
                        masks[row * words + 1] = 0b101u;
            }
            host.mark_host_routes(selection != Selection::none);
            down->reset();
            ready->reset();
            if (selection == Selection::cancel_down)
                down->cancel();
            else
                down->publish(true);
            if (selection == Selection::cancel_math)
                ready->cancel();
            else
                ready->publish(true);
            const auto merged = pairs.clone();
            if (selection == Selection::complete)
                cuda::moe_raw::merge_host_pairs(merged.data_ptr(), host.mapped_values, host.mapped_masks, tokens,
                                                routes, width, cuda::NumericType::f16, stream);
            tq_detail::status(mfq_tq_weighted_reduce(merged.data_ptr(), scores.data_ptr<float>(), expected.data_ptr(),
                                                     tokens, routes, width, 0, stream));
            window.run();
            equal_bits(actual, expected);
            check(actual.cpu().data_ptr<std::uint16_t>()[0] == 0, "routed rounding fixture lost exact cancellation");
            const auto times = ready->timestamps();
            check(times[1] && !times[2], "routed host join lost its arrival clock or recorded a spurious wait");
        }
    }
}

bool routed_host_tq(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    namespace fixture = cuda::test::gguf_cpu_expert_contract_detail;
    rounded_host_reduce();
    if (!cpu::packed_tq_rows_kernel(cpu::PackedTqMath::factored_f16)) {
        std::cout << "TQ routed host Graph skipped: factored CPU projection unavailable\n";
        return false;
    }
    const fixture::Environment environment;
    const cuda::test::routed_graph_route_dtype_detail::Setting host_budget("TYLOINFER_MOE_HOST_CACHE_BYTES", "1048576");
    constexpr int width = 256, experts = 8, routes = 3;
    const Device device(kCUDA, mfq_current_cuda_device());
    const auto budget = 3 * weights::routed_upload_stride(table->expert_image_bytes(0, width));
    cuda::test::RoutedLoaderSource source;
    const std::array names{"model.block.0.mlp.experts.gate.weight", "model.block.0.mlp.experts.up.weight",
                           "model.block.0.mlp.experts.down.weight"};
    const auto wire = table->slice_rows(0, experts * width);
    for (const auto* name : names)
        source.add(name, "TQ", {experts, width, width}, wire);
    weights::Cache owner;
    owner.begin_load();
    owner.configure(budget, {}, false, {});
    const auto loader = owner.loader(source, {}, {.target = device});
    const auto bank = [&](int role) { return loader.routed(names[role], 0, experts, width, width); };
    const std::array gate_up{bank(0), bank(1)};
    const auto down = bank(2);
    const auto cache = weights::expert_images(down, device)->cache;
    cache->prime_sources(device, 0, {});
    executor.drain();
    check(cache->resident_bytes() == budget, "TQ host Graph fixture needs one resident group");
    const auto options = TensorOptions{}.device(device);
    const auto half = [](float value) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(value)); };
    for (const auto [rows, native_dma] :
         {std::pair{1, false}, std::pair{3, false}, std::pair{1, true}, std::pair{3, true}}) {
        const cuda::test::routed_graph_route_dtype_detail::Setting transfer("TYLOINFER_ROUTED_GRAPH_DMA",
                                                                            native_dma ? "1" : "0");
        const ops::ExpertSpec spec{.swiglu_limit = rows == 1 ? 0. : .25};
        const auto input = fixture::input_for(rows, device);
        auto ids = cuda::zeros({rows, routes}, options.dtype(kInt32));
        auto scores = cuda::empty({rows, routes}, options.dtype(kFloat32));
        auto output = cuda::empty_like(input);
        const auto forward = [&] {
            weights::ExpertBatch batch(gate_up, down, Tensor(ids), 0, rows);
            const auto result = ops::Ffn::routed(Tensor(input), Tensor(scores), batch, spec);
            check(result.reduced, "TQ host Graph did not use the public packed routed operator");
            output.copy_(result.values.dense());
        };
        std::array replay_ids{fixture::pattern_ids(rows, 0), fixture::pattern_ids(rows, 2),
                              fixture::pattern_ids(rows, 0)};
        for (int row = 0; row < rows; ++row) {
            replay_ids[0][row * routes + row % routes] = 0;
            replay_ids[0][row * routes + (row + 1) % routes] = 1;
            replay_ids[0][row * routes + (row + 2) % routes] = 2;
            replay_ids[2][row * routes + row % routes] = 3;
            replay_ids[2][row * routes + (row + 1) % routes] = 2;
            replay_ids[2][row * routes + (row + 2) % routes] = 0;
        }
        fixture::write_ids(ids, replay_ids[0]);
        scores.fill_(.5);
        std::array<std::array<DenseTensor, routes>, 3> reference;
        environment.fraction("1");
        {
            cuda::DecodeWindow gpu(mfq_current_cuda_stream());
            gguf_storage_test::capture_window(gpu, forward);
            for (int replay = 0; replay < int(reference.size()); ++replay) {
                fixture::write_ids(ids, replay_ids[replay]);
                for (int slot = 0; slot < routes; ++slot) {
                    scores.zero_();
                    scores.select(1, slot).fill_(1.f);
                    gpu.run();
                    reference[replay][slot] = output.to(kFloat32).cpu();
                }
            }
        }
        environment.fraction("0.5");
        constexpr std::array<float, routes> coefficients{.25f, .5f, .75f};
        for (int slot = 0; slot < routes; ++slot)
            scores.select(1, slot).fill_(coefficients[slot]);
        cuda::DecodeWindow hybrid(mfq_current_cuda_stream());
        gguf_storage_test::capture_window(hybrid, forward);
        const auto& layers = cuda::RoutedGraphRegistry::of(hybrid).layers;
        check(layers.size() == 1 && layers.begin()->second->cpu_experts,
              "TQ Graph did not install the common host expert lane");
        const auto& stage = *layers.begin()->second;
        const auto& host = stage.cpu_experts->buffers;
        check(stage.workspace->copy->use_dma == native_dma && host.placement().device,
              "TQ host Graph did not use the requested transport and device mask");
        const std::array request_rows{rows};
        for (const int replay : {1, 0, 1, 2, 0}) {
            fixture::write_ids(ids, replay_ids[replay]);
            weights::PrefillRouteJournal journal(request_rows);
            cache->attach_prefill(journal);
            cuda::RoutedReplayProfile profile;
            try {
                const fixture::ProfileScope trace(profile);
                hybrid.run();
            } catch (...) {
                cache->detach_prefill(journal);
                throw;
            }
            cache->detach_prefill(journal);
            const auto heat = journal.refill_heat(0, false).scores;
            check(heat.size() == experts, "TQ mixed Graph did not publish exactly one whole route sample");
            for (int expert = 0; expert < experts; ++expert)
                check(heat[expert] ==
                          engine::expert_prefill_usage(std::ranges::count(replay_ids[replay], expert), rows),
                      "TQ mixed Graph route heat did not include all lanes exactly once");
            check(profile.cpu_experts == std::uint64_t(replay != 1) && profile.cpu_split_samples == 0 &&
                      stage.selected.size() == std::size_t(replay != 1),
                  "TQ mixed Graph did not split the two complete cold groups or cleared resident routes");
            const auto payload_bytes = [&](int expert) {
                std::uint64_t bytes = 0;
                for (std::size_t role = 0; role < stage.count; ++role)
                    bytes += stage.banks[role]->bytes(expert);
                return bytes;
            };
            std::uint64_t gpu_bytes = 0, cpu_bytes = 0, cpu_images = 0;
            for (const auto expert : stage.selected)
                gpu_bytes += payload_bytes(int(expert));
            for (int expert = 1; expert < experts; ++expert)
                if (std::ranges::find(replay_ids[replay], expert) != replay_ids[replay].end() &&
                    std::ranges::find(stage.selected, expert) == stage.selected.end()) {
                    cpu_bytes += payload_bytes(expert);
                    cpu_images += stage.count;
                }
            check(profile.device_hit_images == stage.count && profile.device_hit_bytes == payload_bytes(0),
                  "TQ resident payload diagnostics counted duplicate route slots or both cache lookup paths");
            check(profile.cpu_selected_images == cpu_images && profile.cpu_selected_bytes == cpu_bytes,
                  "TQ CPU payload diagnostics differ from the groups actually selected");
            check(profile.upload_images + profile.reused_payload_images == stage.selected.size() * stage.count &&
                      profile.upload_payload_bytes + profile.reused_payload_bytes == gpu_bytes &&
                      profile.upload_payload_bytes == profile.unique_upload_bytes + profile.repeated_payload_bytes &&
                      profile.unique_upload_images == profile.upload_images && profile.repeated_payload_bytes == 0 &&
                      profile.upload_bytes >= profile.upload_payload_bytes,
                  "TQ Graph payload diagnostics changed grouping, reuse or unique/upload accounting");
            const auto rendered = output.to(kFloat32).cpu();
            std::vector<std::uint32_t> device_mask(rows + 1);
            TYLOINFER_CUDA_CHECK(cudaMemcpy(device_mask.data(), host.placement().device,
                                            device_mask.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
            check(device_mask[0] == std::uint32_t(replay != 1), "TQ host Graph leaked its CPU selection on replay");
            float error = 0, peak = 0, pair_error = 0, pair_peak = 0;
            for (int row = 0; row < rows; ++row) {
                const auto mask = host.masks.data_ptr<std::int32_t>()[row];
                check(device_mask[1 + row] == std::uint32_t(mask), "TQ Down snapshot changed CPU route slot ownership");
                int cpu_slots = 0;
                for (int slot = 0; slot < routes; ++slot) {
                    const auto id = replay_ids[replay][row * routes + slot];
                    const bool selected = (mask & (1 << slot)) != 0;
                    check(selected == (id != 0 && std::ranges::find(stage.selected, id) == stage.selected.end()),
                          "TQ host lane used a resident or streamed slot, or lost a selected route");
                    cpu_slots += int(selected);
                }
                check(cpu_slots == int(replay != 1), "TQ host mask leaked between replays or lanes");
                for (int col = 0; col < width; ++col) {
                    float expected = 0;
                    for (int slot = 0; slot < routes; ++slot) {
                        const auto gpu = reference[replay][slot].data_ptr<float>()[row * width + col];
                        const bool selected = (mask & (1 << slot)) != 0;
                        const auto value =
                            selected ? host.values.data_ptr<float>()[(row * routes + slot) * width + col] : gpu;
                        if (selected) {
                            pair_error = std::max(pair_error, std::abs(value - gpu));
                            pair_peak = std::max(pair_peak, std::abs(gpu));
                        }
                        expected += coefficients[slot] * value;
                    }
                    const auto value = rendered.data_ptr<float>()[row * width + col];
                    check(std::isfinite(value) && std::isfinite(expected), "TQ CPU/GPU routed output was not finite");
                    error = std::max(error, std::abs(value - half(expected)));
                    peak = std::max(peak, std::abs(expected));
                }
            }
            check(error <= std::max(1e-5f, .001f * peak), "TQ hybrid output duplicated or lost a route slot");
            check(pair_error <= std::max(1e-5f, .003f * pair_peak),
                  "TQ factored CPU pair disagreed with its GPU projection and activation");
        }
        if (rows != 1)
            continue;

        // Hold completion until the actual GPU join has waited longer than
        // the published route-to-join interval. Quota feedback then has an
        // unambiguous overrun regardless of the CPU or GPU used by the test.
        struct DelayedWork final : cuda::RoutedHostWork {
            std::unique_ptr<cuda::RoutedHostWork> work;
            cuda::DecodeWindow::Signal& signal;
            DelayedWork(std::unique_ptr<cuda::RoutedHostWork> original, cuda::DecodeWindow::Signal& timing)
                : RoutedHostWork(original->buffers), work(std::move(original)), signal(timing) {}
            std::size_t select(std::span<const std::int64_t> ids, std::vector<std::int64_t>& missing, std::size_t quota,
                               std::vector<std::vector<std::int64_t>>* slots) override {
                return work->select(ids, missing, quota, slots);
            }
            DenseTensor prepare_input_export(const DenseTensor& input) const override {
                return work->prepare_input_export(input);
            }
            void prepare_workspace() override { work->prepare_workspace(); }
            void merge_pairs(DenseTensor& pairs) const override { work->merge_pairs(pairs); }
            void run() override {
                work->run();
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                do {
                    const auto times = signal.timestamps();
                    if (times[0] && times[2] > times[0]) {
                        std::this_thread::sleep_for(std::chrono::nanoseconds(3 * (times[2] - times[0])));
                        return;
                    }
                    std::this_thread::yield();
                } while (std::chrono::steady_clock::now() < deadline);
                throw std::runtime_error("GPU did not reach the routed host wait in the warmup fixture");
            }
        };
        environment.fraction(nullptr);
        fixture::write_ids(ids, replay_ids[0]);
        struct Interrupted {};
        try {
            weights::Cache::Warmup startup(owner, false);
            check(!cache->learning_enabled() && cache->cpu_cost_learning_enabled(),
                  "startup warmup disabled CPU cost learning with route heat");
            {
                weights::Cache::Warmup nested(owner, true);
                check(!cache->learning_enabled() && cache->cpu_cost_learning_enabled(),
                      "nested warmup changed the cost or route policy");
            }
            check(!cache->learning_enabled() && cache->cpu_cost_learning_enabled(),
                  "nested warmup re-enabled outer route heat");
            cuda::DecodeWindow warm(mfq_current_cuda_stream());
            gguf_storage_test::capture_window(warm, forward);
            const auto& warm_layers = cuda::RoutedGraphRegistry::of(warm).layers;
            check(warm_layers.size() == 1 && warm_layers.begin()->second->cpu_experts,
                  "startup fixture did not capture its automatic CPU lane");
            auto& warm_stage = *warm_layers.begin()->second;
            check(warm_stage.automatic_cpu_split.quota(2, false) == 1,
                  "Graph discovery changed the CPU split without a replay");
            warm_stage.cpu_experts =
                std::make_unique<DelayedWork>(std::move(warm_stage.cpu_experts), *warm_stage.cpu_ready);
            weights::PrefillRouteJournal journal(request_rows);
            cache->attach_prefill(journal);
            cuda::RoutedReplayProfile profile;
            try {
                const fixture::ProfileScope trace(profile);
                warm.run();
            } catch (...) {
                cache->detach_prefill(journal);
                throw;
            }
            cache->detach_prefill(journal);
            check(profile.cpu_experts == 1 && profile.cpu_split_samples == 1 &&
                      warm_stage.automatic_cpu_split.quota(2, false) == 0,
                  "one completed slow warmup replay did not lower the real CPU quota");
            warm.run();
            const auto times = warm_stage.cpu_ready->timestamps();
            check(times[0] && times[1] > times[0] && !times[2],
                  "automatic GPU-only reinstrumentation lost its CPU probe credit clock");
            check(journal.refill_heat(0, false).scores.empty(), "startup CPU calibration changed expert route heat");
            throw Interrupted{};
        } catch (const Interrupted&) {
        }
        cache->end_route_warmup();
        check(cache->learning_enabled() && cache->cpu_cost_learning_enabled(),
              "an interrupted warmup did not restore ordinary learning");
        cache->set_learning(false);
        {
            weights::Cache::Warmup explicitly_frozen(owner, false);
            check(!cache->learning_enabled() && !cache->cpu_cost_learning_enabled(),
                  "startup calibration overrode an explicit learning disable");
        }
        check(!cache->learning_enabled() && !cache->cpu_cost_learning_enabled(),
              "startup warmup overrode an external learning setting on exit");
        cache->set_learning(true);
    }
    {
        auto fixed_cache = std::make_shared<TqCache>(0, 0, 0, false, executor.tq());
        auto bank = std::make_shared<TqBank>();
        bank->cache = fixed_cache;
        bank->source_id = fixed_cache->add(table, width, true);
        bank->experts = experts;
        bank->input = bank->out = width;
        const auto weight = Tensor(bank);
        const std::array projections{weight, weight, weight};
        const cuda::HostExpertActivation activation{
            ops::MlpActivation::silu_gated, 0, cuda::SwiGluExpression::silu_product,
            cuda::HostExpertRounding::fused_f16, cuda::HostExpertProjectionMath::factored_f16};
        constexpr auto rows = TqMoeBanks::resident_view_rows + 1;
        auto ids = cuda::zeros({rows, routes}, options.dtype(kInt32));
        const auto input = fixture::input_for(rows, device);
        cuda::DecodeWindow window(mfq_current_cuda_stream());
        cuda::RoutedGraphStage staged;
        auto workspace = std::make_shared<cuda::RoutedImageWorkspace>();
        staged.initialize(window, projections, projections.size(), ids, 0, rows, 0, 1, 0, 1, std::move(workspace),
                          false, 3 * sizeof(TrellisProjectionView), false, false);
        check(staged.uses_staging() && staged.resident_table &&
                  cuda::HostExpertMath::plan(projections, kFloat16, activation),
              "fixed expert test must provide staging and supported CPU math");
        cuda::RoutedGraphRequirements requirements;
        cuda::HostExpertMath::graph_requirements(projections, device, rows, routes, 1, true, activation, requirements);
        cuda::HostExpertMath::attach(staged, window, input, activation);
        check(requirements.tables.empty() && !staged.cpu_experts && !staged.cpu_ready,
              "fully fixed expert roles allocated an unplanned host lane");
    }
    std::cout << "TQ M1/M3 mixed host Graph: arithmetic, slots, one route sample, repeated replay PASS\n";
    return true;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--pin-publication-check") {
            tyloi::cuda::test::verify_routed_pinned_publication();
            std::cout << "Shared pinned phase publication and failure contract passed\n";
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--live-route-selection") {
            live_route_selection();
            std::cout << "Shared live route selection and donor costs passed\n";
            return 0;
        }
        tyloi::cuda::test::verify_tq_projection_scratch();
        verify_prompt_routes();
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
            return 77;
        std::vector<std::shared_ptr<tyloi::TqRows>> rows;
        std::vector<Bytes> expected;
        std::size_t payload = 0;
        for (unsigned i = 0; i < 8; ++i) {
            auto wire = std::make_shared<Bytes>(expert(i));
            payload += wire->size();
            expected.push_back(tq_image(*wire, tyloi::TqLayout(wire->data(), wire->size())));
            rows.push_back(std::make_shared<tyloi::TqRows>(
                wire->size(), [wire](std::uint64_t offset, std::byte* target, std::size_t size) {
                    if (offset > wire->size() || size > wire->size() - offset)
                        throw std::out_of_range("fixture read");
                    std::memcpy(target, wire->data() + offset, size);
                }));
        }
        auto table = std::make_shared<tyloi::TqTable>(std::move(rows), 256, 8 * 256, payload);
        tyloi::cuda::Executor executor({}, 0);
        auto scope = executor.enter();
        if (argc == 2 && std::string_view(argv[1]) == "--tq-parallel-prefill-check") {
            tyloi::cuda::test::verify_tq_projection_scratch();
            tyloi::cuda::test::verify_tq_parallel_prefill();
            tyloi::cuda::test::verify_tq_parallel_prefill_budget();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--tq-indexed-precision-check") {
            tyloi::cuda::test::verify_tq_indexed_down_precision();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--tq-small-output-check") {
            tyloi::cuda::test::verify_tq_small_output_rows();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--backup-host-copy-check") {
            tyloi::cuda::test::verify_routed_backup_host_copy(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--role-slot-graph-check") {
            role_slot_graph(executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--tq-host-graph-check") {
            tyloi::cuda::test::verify_tq_host_projection(executor);
            return routed_host_tq(table, executor) ? 0 : 77;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--tq-native-route-ids-check") {
            tyloi::cuda::test::verify_tq_native_route_ids(table, executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--tq-tail-check") {
            tyloi::cuda::test::verify_tq_compact_tail();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--tq-host-math-check") {
            tyloi::cuda::test::verify_tq_host_projection(executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--session-capture-placement") {
            tyloi::cuda::test::verify_session_capture_placement();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--host-execution-check") {
            tyloi::cuda::test::verify_routed_host_execution(mfq_current_cuda_device());
            tyloi::cuda::test::host_expert_math::verify_gguf(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--routed-host-lease-check") {
            tyloi::cuda::test::verify_routed_host_leases(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--shared-stream-check") {
            tyloi::cuda::test::verify_routed_shared_stream(table);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--decode-budget-check") {
            tyloi::cuda::test::verify_routed_decode_budget(executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--pinned-reuse-check") {
            tyloi::cuda::test::verify_routed_pinned_reuse(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--full-resident-check") {
            tyloi::cuda::test::verify_routed_full_resident(table, executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--tq-staged-phase-check") {
            indexed_job_descriptors(table, executor);
            routed_graph(table, executor, true, 0, true);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--route-dtype-check") {
            tyloi::cuda::test::verify_routed_graph_route_dtypes(table, executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--event-retirement-check") {
            tyloi::cuda::test::verify_routed_event_retirement(executor);
            tyloi::cuda::test::verify_routed_failure_lifetimes(executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--target-mlp-loan") {
            tyloi::cuda::test::verify_target_mlp_loan();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--weight-rebinding-check") {
            tyloi::cuda::test::verify_tq_weight_rebinding(*table, executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--routed-storage-contract") {
            tyloi::cuda::test::verify_gguf_routed_projection_contract(executor);
            tyloi::cuda::test::verify_routed_host_interval_contract(
                tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--routed-image-integration-check") {
            tyloi::cuda::test::verify_routed_image_integration_contract(executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--routed-loader-check") {
            tyloi::cuda::test::verify_routed_loader_integration(table, executor);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--routed-prompt-exchange-check") {
            tyloi::cuda::test::verify_accepted_prompt_exchange(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--projection-input-scope-check") {
            tyloi::cuda::test::verify_projection_input_scope(table, executor);
            return 0;
        }
        tyloi::cuda::test::verify_routed_host_execution(mfq_current_cuda_device());
        tyloi::cuda::test::host_expert_math::verify_gguf(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
        tyloi::cuda::test::verify_routed_event_retirement(executor);
        tyloi::cuda::test::verify_tq_host_projection(executor);
        routed_host_tq(table, executor);
        tyloi::cuda::test::verify_tq_native_route_ids(table, executor);
        tyloi::cuda::test::verify_tq_compact_tail();
        tyloi::cuda::test::verify_routed_failure_lifetimes(executor);
        tyloi::cuda::test::verify_routed_transfer_phases(executor);
        tyloi::cuda::test::verify_routed_pinned_reuse(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
        tyloi::cuda::test::verify_routed_transfer_chain(table, executor);
        tyloi::cuda::test::verify_routed_shared_stream(table);
        tyloi::cuda::test::verify_routed_full_resident(table, executor);
        indexed_job_descriptors(table, executor);
        routed_graph(table, executor, true, 0, true);
        tyloi::cuda::test::verify_routed_graph_route_dtypes(table, executor);
        tyloi::cuda::test::verify_routed_readback(executor);
        tyloi::cuda::test::verify_routed_prefill_sources(tyloi::Device(tyloi::kCUDA, 0));
        tyloi::cuda::test::verify_routed_host_leases(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
        tyloi::cuda::test::verify_routed_prefill_admission(tyloi::Device(tyloi::kCUDA, 0));
        tyloi::cuda::test::verify_routed_unique_coverage(tyloi::Device(tyloi::kCUDA, 0));
        tyloi::cuda::test::verify_accepted_prompt_exchange(tyloi::Device(tyloi::kCUDA, 0));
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
        for (int index : {0, 7, 2, 6, 1, 5, 3, 4, 0, 7})
            verify(index);
        const std::int64_t first = 0;
        residual_epilogues(cache.get(id, &first, 1, 0).front());
        long_residual_projection(executor);
        cache.resize(0);
        check(metric(cache, "resident_expert_cache_bytes") == 0, "GPU shrink retained images");
        for (int index : {0, 7, 2})
            verify(index);
        cache.resize(128 << 10);
        cache.restore_decode(tyloi::Device(tyloi::kCUDA, 0), 0);
        for (int index : {6, 1, 5})
            verify(index);
        check(metric(cache, "expert_cache_evictions") > 0, "test did not exercise eviction");
        workspace_budget(table, expected, executor);
        warm_refill_replacements();
        warm_refill_variable_roles();
        return_workspace_variable_roles(executor);
        live_route_selection();
        role_slot_graph(executor);
        resident_upload_signal_reuse();
        tyloi::cuda::test::verify_routed_backup_host_copy(tyloi::Device(tyloi::kCUDA, mfq_current_cuda_device()));
        resident_upload_orders_graph();
        batched_host_sources(table, expected, executor);
        live_admission(table, expected, executor);
        restore_displaced_routes(table, executor);
        restore_displaced_from_checkpoint(table, executor);
        permanent_expert_storage(table, executor, devices);
        image_lease_outlives_cache(table, expected, executor);
        routed_prefill(table, executor);
        asymmetric_prefill_oracle(executor);
        batch_route_observation(table, executor);
        tyloi::cuda::test::verify_routed_mixed_representations(table, executor);
        tyloi::cuda::test::verify_routed_loader_integration(table, executor);
        tyloi::cuda::test::verify_glm5_next_routed_ffn(table, executor);
        geglu_route_observation(table, executor);
        two_projection_graph(table, executor);
        routed_graph(table, executor);
        routed_graph(table, executor, true);
        for (const auto permanent_roles : {1u, 2u, 4u, 5u})
            routed_graph(table, executor, false, permanent_roles);
        executor.drain();
        std::cout << "TQ exclusive GPU/RAM residency, resize and packed-byte preservation passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
