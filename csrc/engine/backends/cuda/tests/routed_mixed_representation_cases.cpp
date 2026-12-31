#include "routed_expert_cases.h"
#include "engine/weights/moe/profile.h"

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/moe/metrics.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/ops/ffn.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"

#include <memory>

#include "routed_resident_overlap_cases.h"

namespace tyloi::cuda::test {

void verify_routed_mixed_representations(const std::shared_ptr<encoding::TqTable>& table, Executor& executor) {
    constexpr int width = 256, experts = 8, routes = 3;
    const tensor::Device device(tensor::kCUDA, 0);
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    const auto require = [](bool value, const char* message) {
        if (!value)
            throw std::runtime_error(message);
    };
    const auto close = [&](const tensor::DenseTensor& actual, const tensor::DenseTensor& expected) {
        const auto a = actual.to(tensor::kFloat32).cpu(), b = expected.to(tensor::kFloat32).cpu();
        require(a.sizes() == b.sizes(), "mixed representation FFN shape changed");
        float magnitude = 0, error = 0;
        for (std::int64_t i = 0; i < a.numel(); ++i) {
            require(std::isfinite(a.data_ptr<float>()[i]), "mixed representation FFN produced nonfinite output");
            magnitude = std::max(magnitude, std::abs(b.data_ptr<float>()[i]));
            error = std::max(error, std::abs(a.data_ptr<float>()[i] - b.data_ptr<float>()[i]));
        }
        require(error <= std::max(1e-5f, magnitude * .02f), "mixed representation FFN arithmetic differs");
    };
    std::vector<std::array<int, 3>> combinations{{0, 1, 0}, {1, 0, 1}, {1, 1, 1}};
    for (const auto combination : combinations) {
        auto storage = std::make_shared<weights::RoutedExpertCache>(256 << 10, 8 << 20, 0);
        auto tq = std::make_shared<TqCache>(storage, executor.tq());
        const auto make_bank = [&](int kind, int role) -> tensor::Tensor {
            const auto name =
                std::string("model.block.0.mlp.experts.") + std::array{"gate.weight", "up.weight", "down.weight"}[role];
            if (kind == 1) {
                auto bank = std::make_shared<TqBank>();
                bank->cache = tq;
                bank->source_id = tq->add(table, width, false, name);
                bank->experts = experts;
                bank->input = bank->out = width;
                return tensor::Tensor(std::move(bank));
            }
            auto bank = std::make_shared<GgmlExpertBank>();
            bank->cache = storage;
            bank->target = device;
            bank->experts = experts;
            bank->name = name;
            bank->image.type = GGML_TYPE_Q8_0;
            bank->image.out = width;
            bank->image.neuron_len = width;
            bank->image.row_bytes = ggml_row_size(bank->image.type, width);
            bank->expert_bytes = width * bank->image.row_bytes;
            auto bytes = std::make_shared<std::vector<std::byte>>(experts * bank->expert_bytes);
            std::array<float, width> row;
            for (int expert = 0; expert < experts; ++expert)
                for (int out = 0; out < width; ++out) {
                    for (int column = 0; column < width; ++column)
                        row[column] = .015f + .001f * ((expert * 3 + out + column) % 11);
                    quantize_row_q8_0_ref(row.data(),
                                          reinterpret_cast<block_q8_0*>(bytes->data() + expert * bank->expert_bytes +
                                                                        out * bank->image.row_bytes),
                                          width);
                }
            bank->source_id =
                storage->register_source(bank,
                                         [bytes](std::uint64_t offset, std::byte* destination, std::size_t size) {
                                             if (offset > bytes->size() || size > bytes->size() - offset)
                                                 throw std::out_of_range("mixed representation fixture read");
                                             std::memcpy(destination, bytes->data() + offset, size);
                                         },
                                         {});
            return tensor::Tensor(std::move(bank));
        };
        const std::array gate_up{make_bank(combination[0], 0), make_bank(combination[1], 1)};
        const auto down = make_bank(combination[2], 2);
        const std::array banks{weights::expert_images(gate_up[0], device), weights::expert_images(gate_up[1], device),
                               weights::expert_images(down, device)};
        for (const auto* bank : banks)
            require(bank && bank->cache == storage, "mixed representation fixture did not share its cache");
        storage->prime_sources(device, 0, {});
        const auto tiled_tokens = static_cast<int>(routed_graph_tile_rows(down)) + 3;
        const bool all_trellis = combination == std::array{1, 1, 1};
        for (const int tokens : {1, 3, 64, tiled_tokens}) {
            if (tokens == 1 && !all_trellis)
                continue;
            const bool shared = tokens == 1 || tokens == tiled_tokens;
            auto mode = Executor::current_ffn();
            mode.batch_serial = tokens == tiled_tokens;
            auto mode_scope = executor.enter(mode);
            auto input = cuda::full({tokens, width}, .0125, options);
            const std::array shared_gate_up{tensor::Tensor(cuda::full({width, width}, .01, options)),
                                            tensor::Tensor(cuda::full({width, width}, .015, options))};
            const tensor::Tensor shared_down(cuda::full({width, width}, .005, options));
            const tensor::Tensor shared_gate(cuda::full({1, width}, .01, options));
            const auto ids_for = [&](int shift) {
                std::vector<std::int32_t> selected(tokens * routes);
                for (int slot = 0; slot < tokens * routes; ++slot)
                    selected[slot] = (slot + slot / 2 + shift) % experts;
                return cuda::tensor(selected, options.dtype(tensor::kInt32)).reshape({tokens, routes});
            };
            auto ids = ids_for(0);
            auto scores = cuda::full({tokens, routes}, 1.0 / routes, options.dtype(tensor::kFloat32));
            const auto reference = [&] {
                // Separate projection calls bypass ExpertBatch and the fused
                // three-role dispatcher being tested.
                auto project = executor.projector(Executor::current_ffn());
                const auto gate = project.run(gate_up[0], input, ids);
                const auto up = project.run(gate_up[1], input, ids);
                const auto hidden = moe_swiglu_split_cuda(cuda::cat({gate, up}, -1).contiguous());
                auto result = moe_weighted_reduce_cuda(project.run(down, hidden, ids), scores);
                if (shared) {
                    const auto shared_value = tyloi::ops::Ffn::dense(tensor::Tensor(input), shared_gate_up, shared_down,
                                                                     tyloi::ops::MlpActivation::silu_gated, 0)
                                                  .dense();
                    result = result + shared_value * cuda::sigmoid(project.run(shared_gate, input));
                }
                return result;
            };
            const auto execute = [&] {
                weights::ExpertBatch batch(gate_up, down, tensor::Tensor(ids), 0, tokens,
                                           tyloi::ops::MlpActivation::silu_gated, tokens > 32);
                if (shared)
                    return tyloi::ops::Ffn::routed_shared(tensor::Tensor(input), tensor::Tensor(scores), batch,
                                                          shared_gate_up, shared_down, tensor::Tensor(input),
                                                          shared_gate,
                                                          {.activation = tyloi::ops::MlpActivation::silu_gated})
                        .dense();
                return tyloi::ops::Ffn::combine(
                           tyloi::ops::Ffn::routed(tensor::Tensor(input), tensor::Tensor(scores), batch,
                                                   {.activation = tyloi::ops::MlpActivation::silu_gated}),
                           tensor::Tensor(scores), {})
                    .dense();
            };
            const auto observe_once = [&](auto work) {
                const std::array request_rows{tokens};
                weights::PrefillRouteJournal journal(request_rows);
                storage->attach_prefill(journal);
                try {
                    work();
                    executor.drain();
                } catch (...) {
                    storage->detach_prefill(journal);
                    throw;
                }
                storage->detach_prefill(journal);
                const auto heat = journal.refill_heat(0, false);
                require(heat.scores.size() == experts, "mixed representation routes were missing or duplicated");
                const auto host = ids.cpu();
                const auto* first = host.data_ptr<std::int32_t>();
                for (int expert = 0; expert < experts; ++expert)
                    require(std::abs(heat.scores[expert] -
                                     weights::expert_prefill_usage(std::count(first, first + host.numel(), expert),
                                                                   tokens)) < 1e-6f,
                            "mixed representation route heat differs");
            };
            const auto expected = reference();
            observe_once([&] { close(execute(), expected); });
            if (tokens > 32)
                continue;
            RoutedGraphRequirements requirements;
            require(routed_graph_requirements(gate_up, down, ::tyloi::ops::MlpActivation::silu_gated, device, tokens,
                                              routes, 1, &requirements),
                    "mixed representation Graph capability was rejected");
            auto output = cuda::empty_like(input);
            DecodeWindow window(mfq_current_cuda_stream());
            auto capture = window.begin_capture();
            while (capture->next()) {
                bool warm;
                try {
                    output.copy_(execute());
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
            require(window.valid() && window.nodes(), "mixed representation Graph was not captured");
            if (all_trellis) {
                const auto& layers = RoutedGraphRegistry::of(window).layers;
                require(!layers.empty(), "Trellis did not prepare a routed Graph stage");
                for (const auto& [_, stage] : layers) {
                    require(stage->uses_staging() && !stage->paired_address_table,
                            "Trellis Graph did not use descriptor staging");
                    for (std::size_t role = 0; role < stage->count; ++role)
                        require(stage->host_addresses[role].defined() && !stage->host_addresses[role].is_pinned() &&
                                    !stage->addresses[role].defined() && !stage->mapped_addresses[role],
                                "Trellis Graph materialized an unused device address table");
                }
            }
            for (const int shift : {0, 3}) {
                ids.copy_(ids_for(shift));
                input.fill_(.0125 + .0025 * shift);
                const auto next = reference();
                executor.drain();
                storage->resize(0);
                storage->resize(256 << 10);
                observe_once([&] { window.run(); });
                close(output, next);
            }
        }
    }
    std::cout << "Mixed GGUF/TQ"
                 " projection ownership, eager M3, prefill M64, shared tile boundary, Graph misses and one route "
                 "sample PASS\n";
    verify_routed_resident_overlap(table, executor);
}

} // namespace tyloi::cuda::test
