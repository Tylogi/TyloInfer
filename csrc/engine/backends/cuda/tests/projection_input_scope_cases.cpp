#include "engine/residency.h"
#include "tq_projection_cases.h"

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/moe/cost.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/tq/device.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gguf_storage_fixture.h"
#include "routed_resident_overlap_cases.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/ops/projection/input_scope.h"
#include "engine/ops/ffn.h"

namespace tyloi::cuda::test {
namespace projection_input_scope_detail {
using resident_overlap_detail::close;
using resident_overlap_detail::require;
constexpr int width = 256, experts = 4, routes = 3;

struct Setting {
    const char* name;
    std::optional<std::string> previous;
    Setting(const char* key, const char* value) : name(key), previous(env_value(key)) { env_set(name, value); }
    ~Setting() {
        if (previous)
            env_set(name, previous->c_str());
        else
            env_clear(name);
    }
};

DenseTensor input(Device device, int rows, int step = 0, ScalarType type = kFloat16) {
    std::vector<float> values(rows * width);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = .015f * std::sin(float(i * 7 + step * 13)) + .003f * step;
    return cuda::tensor(values, TensorOptions{}.device(device).dtype(kFloat32)).to(type).reshape({rows, width});
}

GgmlInputRotation rotation(Device device, bool different = false) {
    GgmlInputRotation result;
    result.block = 32;
    result.signs_cpu.resize(width);
    for (int i = 0; i < width; ++i)
        result.signs_cpu[i] = (i % 3 == 0) ? -1 : 1;
    if (different)
        result.signs_cpu[1] = -result.signs_cpu[1];
    result.signs_device = cuda::tensor(result.signs_cpu, TensorOptions{}.device(device).dtype(kInt8));
    return result;
}

std::shared_ptr<GgmlExpertBank> bank(const std::shared_ptr<weights::RoutedExpertCache>& cache, Device device,
                                     const char* role, std::optional<GgmlInputRotation> basis = {}) {
    auto result = std::make_shared<GgmlExpertBank>();
    result->cache = cache;
    result->target = device;
    result->experts = experts;
    result->name = std::string("model.block.0.mlp.experts.") + role + ".weight";
    auto& image = result->image;
    image.type = GGML_TYPE_Q8_0;
    image.out = image.neuron_len = width;
    image.row_bytes = ggml_row_size(image.type, width);
    image.rotation = std::move(basis);
    result->expert_bytes = width * image.row_bytes;
    auto bytes = std::make_shared<std::vector<std::byte>>(result->total_bytes());
    std::array<float, width> row;
    for (int expert = 0; expert < experts; ++expert)
        for (int output = 0; output < width; ++output) {
            for (int column = 0; column < width; ++column)
                row[column] = .015f + .001f * ((expert * 3 + output + column) % 11);
            quantize_row_q8_0_ref(
                row.data(),
                reinterpret_cast<block_q8_0*>(bytes->data() + expert * result->expert_bytes + output * image.row_bytes),
                width);
        }
    result->source_id = cache->register_source(result,
                                               [bytes](std::uint64_t offset, std::byte* output, std::size_t count) {
                                                   if (offset > bytes->size() || count > bytes->size() - offset)
                                                       throw std::out_of_range("input scope source read");
                                                   std::memcpy(output, bytes->data() + offset, count);
                                               },
                                               {});
    return result;
}

void basis_and_lifetime(Device device, const GgmlQuantizedTensor& image) {
    auto source = input(device, 3);
    auto first = image, equal = image, different = image;
    first.rotation = rotation(device);
    equal.rotation = rotation(device);
    different.rotation = rotation(device, true);
    std::weak_ptr<void> storage;
    {
        const ProjectionInputScope scope(source);
        const auto native = gguf::prepare_indexed_input(image, source);
        storage = native.storage();
        require(native.data_ptr() == gguf::prepare_indexed_input(image, source).data_ptr() && scope.packets() == 1,
                "unrotated indexed projections did not share their prepared input");
        const auto rotated = gguf::prepare_indexed_input(first, source);
        require(rotated.data_ptr() != native.data_ptr() &&
                    rotated.data_ptr() == gguf::prepare_indexed_input(equal, source).data_ptr() && scope.packets() == 2,
                "equal numerical rotation bases did not share their prepared input");
        const auto changed = gguf::prepare_indexed_input(different, source);
        require(changed.data_ptr() != rotated.data_ptr() && scope.packets() == 3,
                "different rotation signs reused an incompatible packet");
        auto block = first;
        block.rotation->block = 64;
        const auto blocked = gguf::prepare_indexed_input(block, source);
        require(blocked.data_ptr() != rotated.data_ptr() && scope.packets() == 4,
                "different rotation block reused an incompatible packet");
        close(gguf::project_q8(image, native, 3, kFloat16, false), gguf::project(image, source));
        close(gguf::project_q8(image, rotated, 3, kFloat16, false), gguf::project(first, source));
        close(gguf::project_q8(image, changed, 3, kFloat16, false), gguf::project(different, source));
        close(gguf::project_q8(image, blocked, 3, kFloat16, false), gguf::project(block, source));
        // Source identity, dtype, and row boundaries are part of the numerical input.
        require(!ProjectionInputScope::accepts(source.clone()) && !ProjectionInputScope::accepts(source.to(kFloat32)) &&
                    !ProjectionInputScope::accepts(source.narrow(0, 1, 2)),
                "input scope accepted another source, precision, or row interval");
        const auto shape = source.reshape({1, 3, width});
        require(ProjectionInputScope::accepts(shape), "equivalent contiguous row view lost input identity");
    }
    require(storage.expired() && !ProjectionInputScope::accepts(source),
            "projection input packet retained serving state after its scope ended");
}

void cross_stream_graph(Device device, const GgmlQuantizedTensor& image) {
    for (const bool upgrade_before_prepare : {true, false}) {
        auto source = input(device, 3);
        auto primary = cuda::empty({3, width}, source.options());
        auto secondary = cuda::empty_like(primary);
        SideBranch branch(device.index);
        DecodeWindow window(mfq_current_cuda_stream());
        const auto forward = [&] {
            const ProjectionInputScope outer(source, false);
            // Both nesting orders are valid. A packet made before the upgrade
            // has no producer event and must be re-prepared on the other stream.
            if (upgrade_before_prepare) {
                const ProjectionInputScope nested(source, true);
            }
            const auto packet = gguf::prepare_indexed_input(image, source);
            if (!upgrade_before_prepare) {
                const ProjectionInputScope nested(source, true);
            }
            primary.copy_(gguf::project_q8(image, packet, 3, kFloat16, false));
            auto pool = branch.pool();
            window.prepare_branch_stream(branch.stream(), pool);
            branch.retain_pool(pool);
            SideBranch::Scope fork(branch, current_stream(device.index));
            auto output = fork.submit([&](const StreamHandle&) {
                const auto shared = gguf::prepare_indexed_input(image, source);
                require((shared.data_ptr() == packet.data_ptr()) == upgrade_before_prepare &&
                            outer.packets() == (upgrade_before_prepare ? 1 : 2),
                        "cross-stream input reuse ignored its producer event or nested scope capability");
                return gguf::project_q8(image, shared, 3, kFloat16, false);
            });
            fork.join(output);
            secondary.copy_(output);
        };
        gguf_storage_test::capture_window(window, forward);
        require(window.valid() && window.nodes(), "input scope cross-stream Graph was not captured");
        require(!ProjectionInputScope::accepts(source), "captured Graph left its input scope active");
        // Every producer scope (and its local Event handle) has now been destroyed.
        for (int step = 1; step <= 3; ++step) {
            source.copy_(input(device, 3, step));
            window.run();
            const auto expected = gguf::project(image, source);
            close(primary, expected);
            close(secondary, expected);
        }
    }
}

void routed_graph(const std::shared_ptr<TqTable>& table, Executor& executor, Device device,
                  const std::array<Tensor, 2>& shared_gate_up, std::optional<bool> split = {}) {
    std::optional<Setting> fraction;
    if (split)
        fraction.emplace("TYLOINFER_MOE_RAM_PCIE_FRACTION", *split ? "0.5" : "1");
    const Setting overlap("TYLOINFER_ROUTED_RESIDENT_OVERLAP", "1");
    const Setting direct("TYLOINFER_MOE_DIRECT_RAM", "0");
    const auto options = TensorOptions{}.device(device).dtype(kFloat16);
    const Tensor shared_down(cuda::full({width, width}, .005, options));
    const Tensor shared_gate(cuda::full({1, width}, .01, options));
    const MoeSharedExpert shared(shared_gate_up[0], shared_gate_up[1], shared_down, shared_gate);
    for (const auto variant : {0, 1, 2, 3}) {
        const int tokens = variant == 0 ? 1 : 3;
        const bool compatible = variant == 0 || variant == 3;
        auto cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
        auto tq = std::make_shared<TqCache>(cache, executor.tq());
        const auto basis = compatible ? std::nullopt : std::optional(rotation(device));
        const std::array gate_up{
            Tensor(bank(cache, device, "gate", basis)),
            Tensor(bank(cache, device, "up", variant == 2 ? std::optional(rotation(device, true)) : basis))};
        const auto down = resident_overlap_detail::bank(cache, tq, table, device, 1, width, false, "down");
        const std::array banks{weights::expert_images(gate_up[0], device), weights::expert_images(gate_up[1], device),
                               weights::expert_images(down, device)};
        auto source = input(device, tokens);
        auto ids = cuda::empty({tokens, routes}, source.options().dtype(kInt32));
        const auto scores = cuda::full({tokens, routes}, 1.0 / routes, source.options().dtype(kFloat32));
        const auto update = [&](int step) {
            std::vector<std::int32_t> values(tokens * routes);
            for (int row = 0; row < tokens; ++row) {
                values[row * routes] = 1;
                values[row * routes + 1] = (step + 2) % experts;
                values[row * routes + 2] = step % experts;
            }
            ids.copy_(cuda::tensor(values, source.options().dtype(kInt32)).reshape({tokens, routes}));
            source.copy_(input(device, tokens, step));
        };
        const auto activate = [](const DenseTensor& gate, const DenseTensor& up) {
            return expert_activation(tyloi::ops::MlpActivation::silu_gated, gate, up, 0,
                                     SwiGluExpression::sigmoid_product);
        };
        const auto reference = [&] {
            const auto pairs = ::tyloi::ops::routed_activated_pairs(gate_up, down, ids, source, activate, 0, tokens);
            return (moe_weighted_reduce_cuda(pairs, scores) + shared.forward(source, 0)).contiguous();
        };
        update(0);
        {
            const ProjectionInputScope scope(source);
            const auto& image = gate_up[0].representation<GgmlExpertBank>()->image;
            const auto packet = gguf::prepare_indexed_input(image, source);
            const auto reused = shared.prepare_indexed_input(gate_up, source, 0);
            require(reused.defined() == compatible, "shared expert accepted an incompatible input basis");
            if (compatible)
                require(reused.data_ptr() == packet.data_ptr() && scope.packets() == 1,
                        "shared expert did not consume the routed Q8 packet at the same address");
        }
        auto output = cuda::empty_like(source);
        DecodeWindow window(mfq_current_cuda_stream());
        gguf_storage_test::capture_window(window, [&] {
            const ProjectionInputScope scope(source);
            weights::ExpertBatch batch(gate_up, down, Tensor(ids), 0, tokens);
            output.copy_(::tyloi::ops::Ffn::routed_shared(Tensor(source), Tensor(scores), batch, shared_gate_up,
                                                          shared_down, Tensor(source), shared_gate, {})
                             .dense());
            require(scope.packets() == (variant == 2 ? 2 : 1),
                    "resident/streamed Gate and Up did not share exactly one packet per numerical basis");
        });
        const auto& layers = RoutedGraphRegistry::of(window).layers;
        require(layers.size() == 1 && layers.begin()->second->resident_table.has_value(),
                "shared-input fixture did not capture resident/streamed overlap");
        std::size_t budget = 0;
        for (const auto* bank : banks)
            for (int expert = 0; expert < experts; ++expert)
                budget += weights::routed_upload_stride(bank->bytes(expert));
        for (int step = 0; step < 3; ++step) {
            update(step);
            const auto expected = reference();
            executor.drain();
            cache->resize(0);
            cache->resize(budget);
            const std::array<std::int64_t, 1> selected{1};
            for (const auto* bank : banks) {
                const weights::PrefillExpertResidency keep;
                auto upload = cache->prepare(*bank, selected);
                upload.wait_for_uploads();
                upload.retire();
            }
            executor.drain();
            window.run();
            executor.drain();
            close(output, expected);
            const auto& stage = *layers.begin()->second;
            const auto on_host = stage.cpu_experts && stage.cpu_experts->buffers.masks.data_ptr<std::int32_t>()[0] != 0;
            require(stage.resident_routes == std::vector<std::int64_t>{1} && (on_host || !stage.selected.empty()),
                    "shared-input replay lost a routed expert");
            if (split && stage.cpu_experts)
                require(on_host == *split, "shared-input replay did not honor CPU placement");
        }
    }
}

void mixed_tq_projection(const TqTable& table, Executor& executor, Device device) {
    const auto packed = [&](int first, int rows) {
        return Tensor(std::make_shared<encoding::TqTensor>(
            to_device_tq(table.slice_rows(first, first + rows), width, device.index)));
    };
    const std::array weights{packed(0, 192), packed(256, 128), Tensor(input(device, 7, 1).to(kBFloat16)),
                             Tensor(input(device, 13, 2).to(kBFloat16))};
    executor.drain();
    const auto run = [&](Executor& owner, FfnMode mode, ScalarType dtype, int rows, std::size_t prefix,
                         std::size_t count, bool expect_branch) {
        owner.branches().drain();
        owner.branches().clear();
        auto policy = owner.enter(mode);
        const auto group = std::span{weights}.first(count);
        DecodeStream stream;
        auto scope = stream.enter();
        auto source = input(device, rows, 0, dtype);
        DecodeWindow window(false);
        std::vector<DenseTensor> output;
        bool captured_body = false;
        auto recording = record_batch_forward(
            window, stream, scope, output,
            [&] {
                require(Executor::current_ffn().serial, "recording released unregistered branch serialization");
                const auto projections = ::tyloi::ops::project_group(Tensor(source), group, prefix);
                cudaStreamCaptureStatus status{};
                TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(current_stream().stream(), &status));
                if (status == cudaStreamCaptureStatusActive) {
                    captured_body = true;
                    require(owner.branches().empty() != expect_branch, "mixed projection recorded on the wrong stream");
                }
                std::vector<DenseTensor> parts;
                for (const auto& value : projections)
                    parts.push_back(value.dense().clone());
                return parts;
            },
            [] {});
        while (recording.next()) {
        }
        require(captured_body && window.can_enqueue_device_only(), "mixed projection was not recorded device-only");
        require(Executor::current_ffn().serial == mode.serial &&
                    Executor::current_ffn().batch_serial == mode.batch_serial,
                "capture did not restore the caller's branch policy");
        if (expect_branch) {
            const auto branch = owner.branches().side(device.index).stream().weak_owner();
            owner.branches().drain();
            owner.branches().clear();
            require(!branch.expired(), "mixed projection Graph lost its side-stream owner");
        }
        for (int step = 1; step <= 3; ++step) {
            source.copy_(input(device, rows, step, dtype));
            const auto expected = ::tyloi::ops::project_group(Tensor(source), group, prefix);
            window.run();
            require(expected.size() == count - prefix + 1 && output.size() == expected.size(),
                    "mixed projection changed its prefix boundaries");
            for (std::size_t i = 0; i < output.size(); ++i) {
                const auto actual_cpu = output[i].cpu().contiguous();
                const auto expected_cpu = expected[i].dense().cpu().contiguous();
                require(actual_cpu.sizes() == expected_cpu.sizes() && actual_cpu.scalar_type() == dtype &&
                            expected_cpu.scalar_type() == dtype &&
                            std::memcmp(actual_cpu.data_ptr(), expected_cpu.data_ptr(), actual_cpu.nbytes()) == 0,
                        "mixed projection Graph changed output bytes");
            }
        }
    };
    auto mode = Executor::current_ffn();
    mode.serial = mode.batch_serial = false;
    for (const auto dtype : {kFloat16, kFloat32})
        for (int rows : {1, 3})
            for (const std::size_t prefix : {1, 2})
                for (const std::size_t count : {3, 4})
                    run(executor, mode, dtype, rows, prefix, count, rows == 1 && count == weights.size());
    auto serial = mode;
    serial.serial = true;
    run(executor, serial, kFloat16, 1, 2, weights.size(), false);
    auto batch_serial = mode;
    batch_serial.batch_serial = true;
    run(executor, batch_serial, kFloat16, 1, 2, weights.size(), false);
    auto options = executor.options();
    options.projection.parallel = false;
    Executor disabled(std::move(options), device.index);
    auto disabled_scope = disabled.enter();
    run(disabled, mode, kFloat16, 1, 2, weights.size(), false);
}

void tq_group(const std::shared_ptr<TqTable>& table, Executor& executor, Device device) {
    if (!gguf::grouped_f16_available(device.index))
        return;
    const Setting scaled("TYLOINFER_PREFILL_TENSORCORE", "1");
    auto cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
    auto tq = std::make_shared<TqCache>(cache, executor.tq());
    const auto weight = resident_overlap_detail::bank(cache, tq, table, device, 1, width, false, "gate");
    const auto* bank = weights::expert_images(weight, device);
    const auto* representation = weight.representation<TqBank>();
    const std::array<std::int64_t, 2> ids{0, 1};
    auto prepared = cache->prepare(*bank, ids);
    prepared.wait();
    std::vector<Tensor> projections;
    for (int i = 0; i < 2; ++i)
        projections.emplace_back(std::make_shared<encoding::TqTensor>(
            tq->view_image(representation->source_id, ids[i], prepared.images[i])));
    const auto projector = executor.projector(Executor::current_ffn());
    const auto group = projector.group(projections);
    auto source = input(device, 512, 1, kFloat32);
    std::vector<DenseTensor> actual;
    std::weak_ptr<void> storage;
    {
        const ProjectionInputScope scope(source);
        actual = projector.run(group, source);
        require(scope.packets() == 1, "ordinary TQ projection group did not reuse its scaled-FP16 input");
        DenseTensor half, exponents;
        require(gguf::GgufPrefillInputScope::lookup(source, half, exponents) && scope.packets() == 1,
                "TQ and GGUF scaled-FP16 operators did not consume the same public input owner");
        storage = half.storage();
    }
    require(storage.expired(), "TQ projection group retained its prepared input after scope exit");
    require(actual.size() == projections.size(), "TQ shared-input group changed its projection count");
    for (std::size_t i = 0; i < actual.size(); ++i)
        close(actual[i], projector.run(projections[i], source));
    prepared.retire();
}
} // namespace projection_input_scope_detail

void verify_projection_input_scope(const std::shared_ptr<TqTable>& table, Executor& executor) {
    using namespace projection_input_scope_detail;
    const Device device(kCUDA, mfq_current_cuda_device());
    auto mode = Executor::current_ffn();
    mode.batch_serial = false;
    auto execution = executor.enter(mode);
    mixed_tq_projection(*table, executor, device);
    auto cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
    const auto weight = bank(cache, device, "gate");
    const std::array<std::int64_t, 2> ids{0, 1};
    auto prepared = cache->prepare(*weight, ids);
    prepared.wait();
    auto image = weight->image;
    image.packed = prepared.images[0];
    auto second = weight->image;
    second.packed = prepared.images[1];
    basis_and_lifetime(device, image);
    cross_stream_graph(device, image);
    prepared.retire();
    const std::array shared_gate_up{Tensor(std::make_shared<GgmlQuantizedTensor>(image)),
                                    Tensor(std::make_shared<GgmlQuantizedTensor>(second))};
    routed_graph(table, executor, device, shared_gate_up);
    routed_graph(table, executor, device, shared_gate_up, false);
    routed_graph(table, executor, device, shared_gate_up, true);
    tq_group(table, executor, device);
    executor.drain();
    std::cout
        << "Projection input scope: basis, release, cross-stream Graph, mixed-bank shared Q8, mixed TQ and BF16 PASS\n";
}
} // namespace tyloi::cuda::test
