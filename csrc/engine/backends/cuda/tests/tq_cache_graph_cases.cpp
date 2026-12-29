#include "engine/ops/ffn.h"
#include "engine/weights/loader.h"
#include "tq_cache_cases.h"
#include "engine/weights/moe/profile.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/projection/tq/layout.h"
#include "engine/backends/cuda/kernels/moe/raw.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/moe/metrics.h"
#include "engine/weights/moe/cost.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/ops/host_projection.h"
#include "gguf_cpu_expert_contract_cases.h"
#include "gguf_storage_fixture.h"
#include "routed_graph_route_dtype_cases.h"
#include "routed_loader_integration_cases.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tyloi::cuda::test::tq_cache_cases {

namespace ops = ::tyloi::ops;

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
    Residency owner;
    owner.begin_load();
    owner.configure(budget, {}, false, {});
    const auto loader = tyloi::weights::Loader(source, owner, {}, {.target = device});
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
            Residency::Warmup startup(owner, false);
            check(!cache->learning_enabled() && cache->cpu_cost_learning_enabled(),
                  "startup warmup disabled CPU cost learning with route heat");
            {
                Residency::Warmup nested(owner, true);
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
            Residency::Warmup explicitly_frozen(owner, false);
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

void routed_graph(const std::shared_ptr<tyloi::TqTable>& table, tyloi::cuda::Executor& executor, bool mixed,
                  unsigned permanent_roles, bool public_phases) {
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

} // namespace tyloi::cuda::test::tq_cache_cases
