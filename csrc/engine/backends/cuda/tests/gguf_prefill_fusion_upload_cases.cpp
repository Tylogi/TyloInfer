#include "gguf_prefill_fusion_cases.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/working_set.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/generation/sequence.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/executor/residency/startup.h"
#include "engine/backends/cuda/executor/residency/prepare/prefill_uploads.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstring>
#include <cmath>
#include <iostream>
#include <stdexcept>

using tyloi::encoding::GgmlQuantizedTensor;
using tyloi::tensor::DenseTensor;
using tyloi::tensor::Tensor;

namespace gguf_prefill {
void test_prefill_uploads() {
    using namespace tyloi;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    constexpr std::size_t image_bytes = 4096;
    weights::PrefillExpertUploads transfers(cuda::current_stream(device.index));
    const auto waves = transfers.reserve_waves(
        5, 4, image_bytes, 4 * image_bytes, tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kUInt8));
    require(waves.buffers == 2 && waves.experts == 2,
            "prefill upload blocked overlap despite room for two smaller waves");
    weights::PrefillExpertUploads near_limit(cuda::current_stream(device.index));
    const auto fitted =
        near_limit.reserve_waves(9, 8, image_bytes, 14 * image_bytes,
                                 tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kUInt8));
    require(fitted.buffers == 2 && fitted.experts == 7,
            "prefill upload halved a wave when both buffers could fit seven experts");
    weights::PrefillHostPackets packets;
    auto first = packets.acquire(), second = packets.acquire();
    require(first && second && !packets.acquire(), "prefill host packet ownership is not bounded");
    auto bytes =
        std::make_shared<std::array<std::byte, 4>>(std::array{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}});
    require(first->issue(6, 6, {{bytes, bytes->data(), 0, 2}, {bytes, bytes->data() + 2, 4, 2}}),
            "failed to allocate prefill host packet");
    bytes.reset();
    const auto& target = transfers.begin(0);
    const auto ready = first->upload(target, 6, transfers.stream());
    require(packets.reclaim(6) == 0, "a leased prefill host packet was reclaimed");
    ready->synchronize();
    const auto actual = target.narrow(0, 0, 6).to(tyloi::tensor::kCPU);
    const std::array expected{std::byte{1}, std::byte{2}, std::byte{0}, std::byte{0}, std::byte{3}, std::byte{4}};
    require(std::equal(expected.begin(), expected.end(), actual.data_ptr<std::byte>()),
            "an asynchronous prefill upload changed packet bytes");
    first.reset();
    {
        const cuda::HostRegistrationBlock replay;
        require(packets.reclaim(6) == 0, "a CUDA graph allowed an idle pinned packet to be freed");
    }
    require(packets.reclaim(6) == 6, "an unused prefill host packet was not released");
    auto rounded = packets.acquire();
    auto payload = std::make_shared<std::array<std::byte, 8>>();
    require(rounded->issue(7, 8, {{payload, payload->data(), 0, 7}}) && rounded->capacity() == 8,
            "prefill host packet did not retain affordable growth capacity");
    rounded->upload(target, 7, transfers.stream())->synchronize();
    require(rounded->issue(8, 0, {{payload, payload->data(), 0, 8}}),
            "prefill host packet reallocated within retained capacity");
    rounded->upload(target, 8, transfers.stream())->synchronize();
}

void test_pinned_startup_priority() {
    using namespace tyloi;
    using namespace tyloi::weights;
    std::array<RoutedStartupSource, 6> sources{{
        {1, "model.block.0.mlp.experts.gate.weight", {}},
        {2, "model.block.0.mlp.experts.up.weight", {}},
        {3, "model.block.0.mlp.experts.down.weight", {}},
        {4, "model.block.1.mlp.experts.gate.weight", {}},
        {5, "model.block.1.mlp.experts.up.weight", {}},
        {6, "model.block.1.mlp.experts.down.weight", {}},
    }};
    for (auto& source : sources)
        source.images.resize(2, {128, 256, false, false});
    const std::array<std::uint16_t, 4> rank{3, 0, 1, 2};
    const ExpertStartupProfile profile{2, rank};
    RoutedStartup plan(sources, profile);
    std::size_t room = 12 * 128;
    int passes = 0, pinned_roles = 0;
    plan.warm(
        tyloi::tensor::Device(tyloi::tensor::kCUDA, 0), 0, [] { return std::size_t{0}; },
        [&] {
            ++passes;
            return RoutedStartupHostSpace{room, 0};
        },
        [] { return std::size_t{3 * 128}; },
        [&](RoutedStartupTier tier, std::uint64_t bank, std::span<const std::int64_t> experts,
            std::span<const tyloi::tensor::DenseTensor>) {
            require(tier == RoutedStartupTier::host, "zero device budget loaded a device expert");
            for (auto expert : experts) {
                auto& image = sources[bank - 1].images[expert];
                require(!image.in_host, "startup loaded the same expert role twice");
                if (passes == 1) {
                    require(bank >= 4 && expert == 1, "pinned startup ignored the hottest complete expert");
                    ++pinned_roles;
                }
                image.in_host = true;
                room -= image.host_bytes;
            }
        },
        0, [](auto) { throw std::logic_error("fully covered startup reclaimed a host mirror"); });
    require(pinned_roles == 3 && room == 0, "startup lost a pinned role or a pageable expert");

    for (const auto spare : {0u, 128u, 384u}) {
        std::array<RoutedStartupSource, 1> pending{{
            {1, "pending", {{384, 384, false, false}}},
        }};
        RoutedStartup startup(pending, {});
        std::size_t freed = 0;
        bool loaded = false;
        startup.warm(
            tyloi::tensor::Device(tyloi::tensor::kCUDA, 0), 0, [] { return std::size_t{0}; },
            [&] { return RoutedStartupHostSpace{384 + freed, 0, 512 - freed, spare + freed}; },
            [&] {
                require(freed == std::min(256u, 384u - spare), "pinned growth ran before mirror release");
                return std::size_t{0};
            },
            [&](auto tier, auto, auto, auto) {
                require(tier == RoutedStartupTier::host && !loaded, "startup lost a distinct RAM source");
                pending[0].images[0].in_host = loaded = true;
            },
            256,
            [&](auto bytes) {
                require(!loaded && !freed && bytes <= 256, "startup released prefill backing");
                freed = bytes;
            });
        require(loaded, "optional margin displaced a distinct RAM source");
    }

    for (const auto [protected_mirrors, partial] :
         {std::pair{256, false}, std::pair{384, false}, std::pair{256, true}}) {
        for (std::size_t bank = 0; bank < sources.size(); ++bank) {
            auto& images = sources[bank].images;
            images[0] = {128, 256, !partial || bank < 3, bank < 3};
            images[1] = {128, 256, bank < 3, bank < 3};
        }
        std::size_t reclaimed = 0;
        room = 0;
        plan.warm(
            tyloi::tensor::Device(tyloi::tensor::kCUDA, 0), 0, [] { return std::size_t{0}; },
            [&] { return RoutedStartupHostSpace{room, reclaimed ? 0u : 128u}; }, [] { return std::size_t{0}; },
            [&](RoutedStartupTier tier, std::uint64_t bank, std::span<const std::int64_t> experts,
                std::span<const tyloi::tensor::DenseTensor>) {
                require(tier == RoutedStartupTier::host && bank >= 4, "startup moved a resident expert");
                for (auto expert : experts) {
                    auto& image = sources[bank - 1].images[expert];
                    require(!image.in_host && (partial || expert == 1) && room >= image.host_bytes,
                            "startup overfilled RAM");
                    image.in_host = true;
                    room -= image.host_bytes;
                }
            },
            protected_mirrors,
            [&](auto bytes) {
                require(bytes == 512, "startup did not account for the host reserve shortfall");
                reclaimed = bytes;
                room = bytes - 128;
            });
        require((reclaimed != 0) == (protected_mirrors == 256) && room == 0,
                "startup consumed mirrors reserved for the prefill workspace");
        if (partial)
            for (const auto& source : std::span(sources).subspan(3))
                require(source.images[0].in_host != source.images[1].in_host,
                        "startup failed to place one complete expert under partial RAM coverage");
    }

    // A second registration contains no mirrors itself. Older banks may
    // still own reclaimable backing, including fragmented pinned intervals.
    // Only the measured result of reclamation may fund a complete new group.
    for (const std::size_t physical_release : {0u, 256u, 512u}) {
        std::array<RoutedStartupSource, 3> late{{
            {7, "late.gate.weight", {{128, 256, false, false}}},
            {8, "late.up.weight", {{128, 256, false, false}}},
            {9, "late.down.weight", {{128, 256, false, false}}},
        }};
        RoutedStartup late_plan(late, {});
        std::size_t reclaimed = 0, loaded = 0;
        room = 0;
        late_plan.warm(
            tyloi::tensor::Device(tyloi::tensor::kCUDA, 0), 0, [] { return std::size_t{0}; },
            [&] { return RoutedStartupHostSpace{room, reclaimed ? 0u : 128u, 768}; }, [] { return std::size_t{0}; },
            [&](RoutedStartupTier tier, std::uint64_t bank, std::span<const std::int64_t> experts,
                std::span<const tyloi::tensor::DenseTensor> slots) {
                require(tier == RoutedStartupTier::host && slots.empty(),
                        "late source reclamation allocated device storage");
                for (const auto expert : experts) {
                    auto& image = late.at(bank - 7).images.at(expert);
                    require(!image.in_host && room >= image.host_bytes,
                            "late source used quoted backing before its physical release");
                    image.in_host = true;
                    room -= image.host_bytes;
                    ++loaded;
                }
            },
            256,
            [&](std::size_t bytes) {
                require(bytes == 512 && reclaimed == 0,
                        "late source reclamation lost the workspace or physical reserve");
                reclaimed = bytes;
                room = physical_release - std::min<std::size_t>(physical_release, 128);
            });
        require(reclaimed == 512 && loaded == (physical_release == 512 ? 3 : 0),
                "late source ignored old backing or spent fragmented/leased physical capacity");
    }
}

void test_expert_staging_reclaim(int device_index) {
    using namespace tyloi;
    // Keep the source image pageable so the pinned accounting below isolates
    // the rounded upload packet rather than a host-cache arena.
    auto cache = std::make_shared<weights::RoutedExpertCache>(0, 1, 0);

    auto bank = std::make_shared<GgmlExpertBank>();
    bank->cache = cache;
    bank->target = tyloi::tensor::Device(tyloi::tensor::kCUDA, device_index);
    bank->experts = 1;
    bank->image.type = GGML_TYPE_Q8_0;
    bank->image.out = 32;
    bank->image.neuron_len = 256;
    bank->image.row_bytes = ggml_row_size(bank->image.type, bank->image.neuron_len);
    bank->expert_bytes = bank->image.out * bank->image.row_bytes;
    bank->source_id = cache->register_source(
        bank, [](std::uint64_t, std::byte* target, std::size_t count) { std::memset(target, 0, count); }, {});
    const auto before = cuda::tensor_host_bytes.load();
    const auto pinned_before = cuda::pinned_memory_budget_stats().live_bytes;
    const std::array<std::int64_t, 1> expert{0};
    auto prepared = cache->prepare(*bank, expert, nullptr, false);
    prepared.wait();
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(cuda::current_stream(device_index).stream()));
    const auto staged = cuda::tensor_host_bytes.load();
    require(staged > before, "expert fixture did not allocate a pinned upload packet");
    const auto bytes = std::size_t(bank->expert_bytes);
    // The upload packet grows by capacity, not by the logical expert image.
    // This Q8_0 image is 8704 bytes and therefore retains a 16384-byte packet.
    const auto capacity = std::bit_ceil(bytes);
    require(cuda::pinned_memory_budget_stats().live_bytes == pinned_before + capacity,
            "expert staging did not charge its rounded pinned capacity");
    {
        const cuda::HostRegistrationBlock replay;
        require(cache->reclaim(2 * bytes) <= bytes, "live replay reclaimed pinned expert staging");
        require(cuda::pinned_memory_budget_stats().live_bytes == pinned_before + capacity,
                "live replay released expert staging pinned storage");
    }
    const auto retained = cuda::tensor_host_bytes.load();
    const auto released = cache->reclaim(1);
    const auto host_released = retained - cuda::tensor_host_bytes.load();
    std::cout << "Expert staging reclaim image_bytes=" << bytes << " capacity=" << capacity << " released=" << released
              << " host_released=" << host_released << '\n';
    require(released == capacity && host_released == capacity &&
                cuda::pinned_memory_budget_stats().live_bytes == pinned_before,
            "idle expert staging did not release its pinned bytes");
}

void test_mixed_projection_inputs(tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr std::int64_t columns = 256, rows = 32;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    const auto cpu = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU);
    const auto gpu = tyloi::tensor::TensorOptions{}.device(device).dtype(tyloi::tensor::kFloat16);
    const auto encoded = [&](float phase) {
        auto weight = std::make_shared<tyloi::encoding::GgmlQuantizedTensor>();
        weight->type = GGML_TYPE_Q4_K;
        weight->out = rows;
        weight->neuron_len = columns;
        weight->row_bytes = ggml_row_size(weight->type, columns);
        auto bytes =
            cuda::empty({rows * static_cast<std::int64_t>(weight->row_bytes)}, cpu.dtype(tyloi::tensor::kUInt8));
        std::array<float, columns> values{};
        for (std::int64_t row = 0; row < rows; ++row) {
            for (std::int64_t column = 0; column < columns; ++column)
                values[column] = .125f * float(std::cos(phase + row * .11 + column * .07));
            quantize_row_q4_K_ref(values.data(),
                                  reinterpret_cast<block_q4_K*>(bytes.data_ptr<std::byte>() + row * weight->row_bytes),
                                  columns);
        }
        weight->packed = bytes.to(device);
        return tyloi::tensor::Tensor(weight);
    };
    const auto first = encoded(.3f), second = encoded(1.7f);
    const tyloi::tensor::Tensor dense = cuda::full({7, columns}, .0625, gpu);
    const auto input = cuda::full({1, 1, columns}, .125, gpu);
    const std::array weights{dense, first, second};
    auto project = executor.projector(cuda::Executor::current_ffn());
    require(project.grouped(weights), "mixed pair did not enable shared input projection");
    auto output = project.run(weights, input, 2);
    require(output.size() == 2 && output[0].size(-1) == 7 + rows && output[1].size(-1) == rows,
            "mixed projection order or joined prefix changed");
    const std::array values{output[0].narrow(-1, 0, 7), output[0].narrow(-1, 7, rows), output[1]};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto expected = project.run(weights[i], input).to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
        const auto actual = values[i].to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
        require(actual.sizes() == expected.sizes(), "mixed projection shape differs");
        for (std::int64_t item = 0; item < actual.numel(); ++item)
            require(std::abs(actual.data_ptr<float>()[item] - expected.data_ptr<float>()[item]) < 1e-3f,
                    "mixed projection differs from the independent projections");
    }
    const std::vector encoded_pair{*first.representation<tyloi::encoding::GgmlQuantizedTensor>(),
                                   *second.representation<tyloi::encoding::GgmlQuantizedTensor>()};
    for (const auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32}) {
        const auto typed_input = input.to(dtype);
        tyloi::tensor::DenseTensor joined;
        const auto packed_parts = cuda::gguf::project_group(encoded_pair, typed_input, &joined);
        const auto reference_parts = cuda::gguf::project_group(encoded_pair, typed_input);
        require(joined.defined() && joined.size(-1) == 2 * rows && joined.scalar_type() == dtype,
                "compatible projections did not produce a contiguous joined output");
        require(packed_parts[0].data_ptr() == joined.data_ptr() &&
                    packed_parts[1].data_ptr() == joined.narrow(-1, rows, rows).data_ptr(),
                "projection outputs do not alias their slices of the joined output");
        const auto actual = joined.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
        const auto expected = cuda::cat(reference_parts, -1).to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
        require(
            std::equal(actual.data_ptr<float>(), actual.data_ptr<float>() + actual.numel(), expected.data_ptr<float>()),
            "joined projection changed numerical results");
    }
    const cuda::MoeSharedExpert shared(first, second, cuda::full({columns, rows}, .03125, gpu),
                                       cuda::full({1, columns}, .0625, gpu));
    const auto matrix = input.reshape({1, columns});
    require(shared.accepts_indexed_input(encoded_pair[0], matrix, 1),
            "compatible shared expert rejected native routed input");
    auto rotated = encoded_pair[0];
    rotated.rotation.emplace();
    require(!shared.accepts_indexed_input(rotated, matrix, 1), "shared expert accepted a different input basis");
    const auto packet = cuda::gguf::prepare_indexed_input(encoded_pair[0], matrix);
    const auto reused = shared.forward(project, matrix, 1, packet).to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
    const auto reference = shared.forward(project, matrix, 1).to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
    require(
        std::equal(reused.data_ptr<float>(), reused.data_ptr<float>() + reused.numel(), reference.data_ptr<float>()),
        "shared expert output changed when reusing the routed packet");
    for (const int tokens : {1, 2, 3, 4, 5, 8, 32}) {
        auto host = cuda::empty({tokens, 2 * columns}, cpu.dtype(tyloi::tensor::kFloat32));
        for (std::int64_t i = 0; i < host.numel(); ++i)
            host.data_ptr<float>()[i] = float(.5 * std::sin(i * .031));
        const auto gate_up = host.to(device, tyloi::tensor::kFloat16);
        const auto gate = gate_up.narrow(-1, 0, columns);
        const auto up = gate_up.narrow(-1, columns, columns);
        const auto expected =
            project.run(first, (gate * cuda::sigmoid(gate)) * up).to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
        const auto actual =
            cuda::gguf::project_swiglu(*first.representation<tyloi::encoding::GgmlQuantizedTensor>(), gate_up)
                .to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
        for (const bool separate : {false, true}) {
            const auto g = separate ? gate.contiguous() : gate;
            const auto u = separate ? up.contiguous() : up;
            const auto split =
                cuda::gguf::project_swiglu(*first.representation<tyloi::encoding::GgmlQuantizedTensor>(), g, u)
                    .to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
            require(std::memcmp(split.data_ptr(), actual.data_ptr(), actual.nbytes()) == 0,
                    "split or strided SwiGLU changed the joined projection result");
        }
        require(actual.sizes() == expected.sizes(), "shared SwiGLU projection shape differs");
        for (std::int64_t i = 0; i < actual.numel(); ++i)
            require(std::abs(actual.data_ptr<float>()[i] - expected.data_ptr<float>()[i]) < 1e-3f,
                    "shared SwiGLU projection differs from separate activation and projection");
    }
}
} // namespace gguf_prefill
