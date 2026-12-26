#include "tq_cache_cases.h"
#include "engine/weights/moe/routed_groups.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/moe/residency/startup_profile.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/weights/encoding/tq/table.h"
#include "engine/weights/moe/residency/retention.h"
#include "engine/weights/tq/cache.h"
#include "engine/weights/tq/image.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_images.h"
#include "engine/weights/moe/ggml_bank.h"
#include "engine/weights/moe/prepare/projection.h"
#include "gguf_cpu_expert_contract_cases.h"
#include "gguf_storage_fixture.h"
#include "routed_graph_route_dtype_cases.h"
#include "routed_loader_integration_cases.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::cuda::test::tq_cache_cases {

namespace ops = ::tyloi::ops;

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

} // namespace tyloi::cuda::test::tq_cache_cases
