#include "gguf_mmq_schedule_contract_test.h"
#include "engine/backends/cuda/kernels/moe/routed_snapshot.h"
#include "engine/weights/moe/ggml_bank.h"
#include "components/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/executor/working_set.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/gguf/input.h"
#include "engine/backends/cuda/kernels/projection/gguf/mmq/mmq.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/models/qwen35/batch.h"
#include "engine/ops/ffn.h"
#include "engine/generation/sequence.h"
#include "engine/weights/encoding/rows.h"
#include "engine/weights/encoding/gguf/decode.h"
#include "engine/weights/cache/cache.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/cache/routed_startup.h"
#include "engine/backends/cuda/native/vmm.h"
#include "engine/weights/fields.h"
#include "engine/weights/moe/prepare/prefill_uploads.h"
#include "engine/weights/moe/prepare/projection.h"
#include "engine/weights/prefetch.h"
#include "engine/weights/rows/gguf.h"
#include "engine/weights/rows/stage.h"
#include "engine/weights/source/source.h"
#include "gguf_gated_input_test.h"
#include "gguf_routed_reduce_test.h"
#include "gguf_mmq_swiglu_test.h"
#include "routed_ssd_policy_test.h"
#include "row_prefetch_contract_test.h"
#include "prefix_dense_loan_test.h"
#include "engine/backends/cuda/kernels/elementwise/activation_raw.h"
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstring>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

using tyloi::DenseTensor;
using tyloi::GgmlQuantizedTensor;
using tyloi::Tensor;
using tyloi::cuda::gguf::gguf_prefill_acc_rms;
using tyloi::cuda::gguf::gguf_prefill_materialize;
using tyloi::cuda::gguf::gguf_prefill_product;
using tyloi::cuda::gguf::gguf_rms_gated_product;
using tyloi::cuda::gguf::GgufPrefillInputScope;
using tyloi::cuda::gguf::GgufPrefillProduct;

void require(bool p, const char* message) {
    if (!p)
        throw std::runtime_error(message);
}

namespace {
void test_prefill_uploads() {
    using namespace tyloi;
    const Device device(kCUDA, 0);
    constexpr std::size_t image_bytes = 4096;
    weights::PrefillExpertUploads transfers(cuda::current_stream(device.index));
    const auto waves =
        transfers.reserve_waves(5, 4, image_bytes, 4 * image_bytes, TensorOptions{}.device(device).dtype(kUInt8));
    require(waves.buffers == 2 && waves.experts == 2,
            "prefill upload blocked overlap despite room for two smaller waves");
    weights::PrefillExpertUploads near_limit(cuda::current_stream(device.index));
    const auto fitted =
        near_limit.reserve_waves(9, 8, image_bytes, 14 * image_bytes, TensorOptions{}.device(device).dtype(kUInt8));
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
    const auto actual = target.narrow(0, 0, 6).to(kCPU);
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
        Device(kCUDA, 0), 0, [] { return std::size_t{0}; },
        [&] {
            ++passes;
            return RoutedStartupHostSpace{room, 0};
        },
        [] { return std::size_t{3 * 128}; },
        [&](RoutedStartupTier tier, std::uint64_t bank, std::span<const std::int64_t> experts,
            std::span<const DenseTensor>) {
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
            Device(kCUDA, 0), 0, [] { return std::size_t{0}; },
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
            Device(kCUDA, 0), 0, [] { return std::size_t{0}; },
            [&] { return RoutedStartupHostSpace{room, reclaimed ? 0u : 128u}; }, [] { return std::size_t{0}; },
            [&](RoutedStartupTier tier, std::uint64_t bank, std::span<const std::int64_t> experts,
                std::span<const DenseTensor>) {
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
            Device(kCUDA, 0), 0, [] { return std::size_t{0}; },
            [&] { return RoutedStartupHostSpace{room, reclaimed ? 0u : 128u, 768}; }, [] { return std::size_t{0}; },
            [&](RoutedStartupTier tier, std::uint64_t bank, std::span<const std::int64_t> experts,
                std::span<const DenseTensor> slots) {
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
    constexpr auto direct = "TYLOINFER_MOE_DIRECT_RAM";
    const auto saved = cuda::env_value(direct);
    cuda::env_set(direct, "0");
    auto cache = std::make_shared<weights::RoutedExpertCache>(0, 1u << 20, 0);
    if (saved)
        cuda::env_set(direct, saved->c_str());
    else
        cuda::env_clear(direct);

    auto bank = std::make_shared<GgmlExpertBank>();
    bank->cache = cache;
    bank->target = Device(kCUDA, device_index);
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
    auto prepared = cache->prepare(*bank, expert);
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
    const Device device(kCUDA, 0);
    const auto cpu = TensorOptions{}.device(kCPU);
    const auto gpu = TensorOptions{}.device(device).dtype(kFloat16);
    const auto encoded = [&](float phase) {
        auto weight = std::make_shared<GgmlQuantizedTensor>();
        weight->type = GGML_TYPE_Q4_K;
        weight->out = rows;
        weight->neuron_len = columns;
        weight->row_bytes = ggml_row_size(weight->type, columns);
        auto bytes = cuda::empty({rows * static_cast<std::int64_t>(weight->row_bytes)}, cpu.dtype(kUInt8));
        std::array<float, columns> values{};
        for (std::int64_t row = 0; row < rows; ++row) {
            for (std::int64_t column = 0; column < columns; ++column)
                values[column] = .125f * float(std::cos(phase + row * .11 + column * .07));
            quantize_row_q4_K_ref(values.data(),
                                  reinterpret_cast<block_q4_K*>(bytes.data_ptr<std::byte>() + row * weight->row_bytes),
                                  columns);
        }
        weight->packed = bytes.to(device);
        return Tensor(weight);
    };
    const auto first = encoded(.3f), second = encoded(1.7f);
    const Tensor dense = cuda::full({7, columns}, .0625, gpu);
    const auto input = cuda::full({1, 1, columns}, .125, gpu);
    const std::array weights{dense, first, second};
    auto project = executor.projector(cuda::Executor::current_ffn());
    require(project.grouped(weights), "mixed pair did not enable shared input projection");
    auto output = project.run(weights, input, 2);
    require(output.size() == 2 && output[0].size(-1) == 7 + rows && output[1].size(-1) == rows,
            "mixed projection order or joined prefix changed");
    const std::array values{output[0].narrow(-1, 0, 7), output[0].narrow(-1, 7, rows), output[1]};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto expected = project.run(weights[i], input).to(kCPU, kFloat32);
        const auto actual = values[i].to(kCPU, kFloat32);
        require(actual.sizes() == expected.sizes(), "mixed projection shape differs");
        for (std::int64_t item = 0; item < actual.numel(); ++item)
            require(std::abs(actual.data_ptr<float>()[item] - expected.data_ptr<float>()[item]) < 1e-3f,
                    "mixed projection differs from the independent projections");
    }
    const std::vector encoded_pair{*first.representation<GgmlQuantizedTensor>(),
                                   *second.representation<GgmlQuantizedTensor>()};
    for (const auto dtype : {kFloat16, kFloat32}) {
        const auto typed_input = input.to(dtype);
        DenseTensor joined;
        const auto packed_parts = cuda::gguf::project_group(encoded_pair, typed_input, &joined);
        const auto reference_parts = cuda::gguf::project_group(encoded_pair, typed_input);
        require(joined.defined() && joined.size(-1) == 2 * rows && joined.scalar_type() == dtype,
                "compatible projections did not produce a contiguous joined output");
        require(packed_parts[0].data_ptr() == joined.data_ptr() &&
                    packed_parts[1].data_ptr() == joined.narrow(-1, rows, rows).data_ptr(),
                "projection outputs do not alias their slices of the joined output");
        const auto actual = joined.to(kCPU, kFloat32);
        const auto expected = cuda::cat(reference_parts, -1).to(kCPU, kFloat32);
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
    const auto reused = shared.forward(project, matrix, 1, packet).to(kCPU, kFloat32);
    const auto reference = shared.forward(project, matrix, 1).to(kCPU, kFloat32);
    require(
        std::equal(reused.data_ptr<float>(), reused.data_ptr<float>() + reused.numel(), reference.data_ptr<float>()),
        "shared expert output changed when reusing the routed packet");
    for (const int tokens : {1, 2, 3, 4, 5, 8, 32}) {
        auto host = cuda::empty({tokens, 2 * columns}, cpu.dtype(kFloat32));
        for (std::int64_t i = 0; i < host.numel(); ++i)
            host.data_ptr<float>()[i] = float(.5 * std::sin(i * .031));
        const auto gate_up = host.to(device, kFloat16);
        const auto gate = gate_up.narrow(-1, 0, columns);
        const auto up = gate_up.narrow(-1, columns, columns);
        const auto expected = project.run(first, (gate * cuda::sigmoid(gate)) * up).to(kCPU, kFloat32);
        const auto actual =
            cuda::gguf::project_swiglu(*first.representation<GgmlQuantizedTensor>(), gate_up).to(kCPU, kFloat32);
        for (const bool separate : {false, true}) {
            const auto g = separate ? gate.contiguous() : gate;
            const auto u = separate ? up.contiguous() : up;
            const auto split =
                cuda::gguf::project_swiglu(*first.representation<GgmlQuantizedTensor>(), g, u).to(kCPU, kFloat32);
            require(std::memcmp(split.data_ptr(), actual.data_ptr(), actual.nbytes()) == 0,
                    "split or strided SwiGLU changed the joined projection result");
        }
        require(actual.sizes() == expected.sizes(), "shared SwiGLU projection shape differs");
        for (std::int64_t i = 0; i < actual.numel(); ++i)
            require(std::abs(actual.data_ptr<float>()[i] - expected.data_ptr<float>()[i]) < 1e-3f,
                    "shared SwiGLU projection differs from separate activation and projection");
    }
}

void check_joint_batch_growth() {
    using namespace tyloi;
    using namespace tyloi::models;
    const Device gpu{DeviceType::cuda, mfq_current_cuda_device()};
    qwen35::Model model;
    model.device = gpu;
    model.metadata.max_position_embeddings = 2048;
    const auto add_full = [&] {
        qwen35::Full full;
        full.attention.kv_heads = 1;
        full.attention.attention_head_dim = 64;
        full.attention.max_position_embeddings = 2048;
        model.layers.push_back({std::move(full), gpu, {}});
    };
    add_full();
    BatchConfig config;
    config.slots = 2;
    config.paged = true;
    for (const auto right_position : {496, 512}) {
        qwen35::Batch batch(model, config);
        batch.initialize();
        auto first = batch.make_state(512);
        auto second = batch.make_state(right_position);
        first->initialize();
        second->initialize();
        auto& left = static_cast<qwen35::State&>(*first->target());
        auto& right = static_cast<qwen35::State&>(*second->target());
        left.prepare_pages(512);
        right.prepare_pages(right_position);
        left.advance(512);
        right.advance(right_position);
        const std::array rows{BatchRow{first.get(), 0, 512, 1, true, false},
                              BatchRow{second.get(), 0, right_position, 1, true, false}};
        const auto growth = batch.decode_growth(rows);
        const auto expected = state::kv_bytes(1, 1, 1024, 64, false, kFloat16, {});
        require(growth.size() == 1 && growth[0] == std::pair{gpu, expected},
                "simultaneous decode page growth did not reserve exactly one physical chunk");
        const std::array prompt_spans{BatchGrowthRow{first.get(), 1}, BatchGrowthRow{second.get(), 1}};
        require(batch.step_growth(prompt_spans, {}) == growth,
                "packed prefill did not share the decode page growth estimate");
        const auto host_ids = ops::zeros({1, 2}, TensorOptions{}.dtype(kInt64).device(kCPU));
        const std::array verification{BatchGrowthRow{first.get(), 2, &host_ids, 1},
                                      BatchGrowthRow{second.get(), 2, &host_ids, 1}};
        const auto target = batch.step_growth(verification, {});
        const auto scratch = state::kv_bytes(1, 1, 514, 64, false, kFloat16, {}) +
                             state::kv_bytes(1, 1, right_position + 2, 64, false, kFloat16, {});
        require(target.size() == 1 && target[0] == std::pair{gpu, expected + scratch},
                "batched verification did not share the pool or preserve target scratch");
        batch.prepare_decode(rows);
        require(batch.decode_growth(rows).empty(), "prepared batch still predicts KV growth");
    }

    add_full();
    auto request = model.make_state();
    request->reset(1);
    constexpr std::int64_t tokens = 96;
    Input input;
    input.ids = ops::zeros({1, tokens}, TensorOptions{}.dtype(kInt64).device(kCPU));
    input.bidirectional_prefix = tokens;
    const auto retained = request->growth(input, {});
    input.discard_history = true;
    const auto temporary = request->growth(input, {});
    input.bidirectional_prefix = tokens - 1;
    const auto prefix_and_suffix = request->growth(input, {});
    const auto full_kv = state::kv_bytes(1, 1, 2048, 64, false, kFloat16, {});
    const auto layer_kv = state::kv_bytes(1, 1, tokens, 64, false, kFloat16, {});
    require(retained == decltype(retained){{gpu, 2 * full_kv}} && temporary == decltype(temporary){{gpu, layer_kv}} &&
                temporary == prefix_and_suffix,
            "disposable history did not reserve only one layer at the actual length");
    require(
        model
            .prefill_plan(*request, {.tokens = tokens, .compute = tokens, .transformed = true, .discard_history = true})
            .discard_history,
        "Qwen3.5 did not admit complete disposable history");
}

void test_dense_projection_borrow() {
    using namespace tyloi;
    const Device device(kCUDA, 0);
    int can_map = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device.index));
    if (!can_map)
        return;
    const auto context = cuda::default_context(device.index);
    const auto prior_limit = context->memory_stats().limit;
    const auto cpu = TensorOptions{}.device(kCPU);
    const auto gpu = cpu.device(device);
    constexpr int columns = 1024, rows = 4096;
    auto weight = std::make_shared<GgmlQuantizedTensor>();
    weight->type = GGML_TYPE_Q4_0;
    weight->out = rows;
    weight->neuron_len = columns;
    weight->row_bytes = ggml_row_size(weight->type, columns);
    const auto bytes = rows * weight->row_bytes;
    auto encoded = cuda::empty({static_cast<std::int64_t>(bytes)}, cpu.dtype(kUInt8));
    std::vector<float> values(columns, .125f);
    for (int row = 0; row < rows; ++row)
        quantize_row_q4_0_ref(values.data(),
                              reinterpret_cast<block_q4_0*>(encoded.data_ptr<std::byte>() + row * weight->row_bytes),
                              columns);
    weight->packed = encoded.to(device);

    auto projections = std::make_shared<weights::DenseProjections>();
    projections->down = std::move(weight);
    weights::Cache cache;
    cache.register_dense(projections);
    const auto input = cuda::full({1, columns}, .25f, gpu.dtype(kFloat16));
    const auto forward = [&] { return ops::linear(input, projections->down).dense().to(kCPU, kFloat32); };
    const auto reference = forward();
    context->reclaim_idle_memory();
    try {
        const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
        const auto limited = live + bytes / 2;
        context->set_memory_limit(limited);
        cache.borrow_dense(device, context->available_memory() + bytes / 2, 0, [](std::size_t) {});
        require(cache.has_borrowed_dense(), "dense projection did not lend its device backing");
        require(cache.borrowed_dense_bytes(device) == std::size_t(bytes) &&
                    cache.borrowed_dense_bytes(Device(kCPU)) == 0,
                "pending dense recovery accounted bytes on the wrong device");
        require(projections->down.is_cuda() && projections->down.buffers().front()->storage()->device.is_cpu(),
                "borrowed dense backing did not keep a mapped CUDA view");
        cache.restore_dense(device, limited + 1);
        require(cache.has_borrowed_dense(), "dense weights returned with unavailable workspace reserved");
        context->set_memory_limit(prior_limit);
        const auto mapped = forward();
        require(std::equal(mapped.data_ptr<float>(), mapped.data_ptr<float>() + rows, reference.data_ptr<float>()),
                "mapped dense weights changed projection output");
        context->set_memory_limit(limited);
        const auto reserve = context->available_memory();
        require(reserve != 0, "dense projection fixture has no workspace to reserve");
        cache.restore_dense(device, reserve);
        require(context->available_memory() >= reserve, "dense weights spent space reserved for working storage");
        {
            auto workspace = cuda::empty({static_cast<std::int64_t>(reserve)}, gpu.dtype(kUInt8));
            const auto stream = cuda::current_stream(device.index).stream();
            TYLOINFER_CUDA_CHECK(cudaMemsetAsync(workspace.data_ptr(), 0, workspace.nbytes(), stream));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        context->set_memory_limit(prior_limit);
        cache.restore_dense(device, 0);
        require(!cache.has_borrowed_dense() && cache.borrowed_dense_bytes(device) == 0 &&
                    projections->down.buffers().front()->storage()->device.is_cuda(),
                "dense projection was not returned to device backing");
        const auto restored = forward();
        require(std::equal(restored.data_ptr<float>(), restored.data_ptr<float>() + rows, reference.data_ptr<float>()),
                "restored dense weights changed projection output");
    } catch (...) {
        context->set_memory_limit(prior_limit);
        throw;
    }
}

void test_single_row_partition() {
    using namespace tyloi;
    namespace gguf = cuda::gguf;
    const Device device(kCUDA, 0);
    const auto host = TensorOptions{}.device(kCPU);
    const auto gpu = host.device(device);
    constexpr int rows = 16;
    const auto stream = cuda::current_stream(device.index).stream();
    for (const int columns : {256, 4096}) {
        GgmlQuantizedTensor weight;
        weight.type = GGML_TYPE_Q4_0;
        weight.out = rows;
        weight.neuron_len = columns;
        weight.row_bytes = ggml_row_size(weight.type, columns);
        auto encoded = cuda::empty({static_cast<std::int64_t>(rows * weight.row_bytes)}, host.dtype(kUInt8));
        std::vector<float> row(columns, 0.125f);
        for (int i = 0; i < rows; ++i)
            quantize_row_q4_0_ref(row.data(),
                                  reinterpret_cast<block_q4_0*>(encoded.data_ptr<std::byte>() + i * weight.row_bytes),
                                  columns);
        weight.packed = encoded.to(device);

        const auto address = reinterpret_cast<std::intptr_t>(weight.packed.data_ptr());
        const auto tables = cuda::tensor(std::vector<std::int64_t>{address, address}, gpu.dtype(kInt64));
        const auto ids = cuda::tensor(std::vector<std::int64_t>{0, 1}, gpu.dtype(kInt64));
        const auto input = cuda::full({1, columns}, 0.25, gpu.dtype(kFloat16));
        const auto activation = gguf::prepare_indexed_input(weight, input);
        auto reference = cuda::empty({2, rows}, gpu.dtype(kFloat32));
        auto actual = cuda::full({2, rows}, -1, gpu.dtype(kFloat32));
        std::array<gguf::RouteGroup, 2> partition{};
        partition[0].count = 1;
        partition[1].expert = 1;
        partition[1].slots[0] = 1;
        partition[1].count = 1;
        auto groups = cuda::empty({static_cast<std::int64_t>(sizeof(partition))}, host.dtype(kUInt8));
        std::memcpy(groups.data_ptr(), partition.data(), sizeof(partition));
        groups = groups.to(device);
        const auto project = [&](const gguf::RouteGroup* selected, DenseTensor& output) {
            gguf::grouped_routed_matvec_q8(weight.type, tables.data_ptr<std::uint64_t>(), weight.row_bytes, 2, rows,
                                           columns, ids.data_ptr<std::int64_t>(), selected, 1, 2, activation.data_ptr(),
                                           false, output.data_ptr<float>(), stream, true);
        };
        project(nullptr, reference);
        project(groups.data_ptr<gguf::RouteGroup>(), actual);
        const auto result = actual.to(kCPU);
        const auto expected = reference.to(kCPU);
        for (int i = 0; i < rows; ++i) {
            require(result.data_ptr<float>()[i] == -1, "single-row partition rewrote an unselected route");
            require(result.data_ptr<float>()[rows + i] == expected.data_ptr<float>()[rows + i],
                    "single-row partition changed the original route result");
        }

        const auto all_ids = cuda::tensor(std::vector<std::int64_t>{0, 1, -1}, gpu.dtype(kInt64));
        const auto mapped = cuda::tensor(std::vector<std::int64_t>(6, address), gpu.dtype(kInt64));
        auto resident = mapped.clone();
        auto ready = cuda::zeros({2}, gpu.dtype(kUInt8));
        ready.select(0, 1).fill_(1);
        auto groups_a = cuda::empty({4 * sizeof(gguf::RouteGroup)}, gpu.dtype(kUInt8));
        auto groups_b = cuda::empty_like(groups_a);
        auto masks = cuda::empty({2}, gpu.dtype(kInt32));
        tyloi::cuda::split_resident_routes_m1(
            mapped.data_ptr<std::uint64_t>(), ready.data_ptr<std::uint8_t>(), resident.data_ptr<std::uint64_t>(),
            all_ids.data_ptr<std::int64_t>(), 3, 2, groups_a.data_ptr<gguf::RouteGroup>(),
            groups_b.data_ptr<gguf::RouteGroup>(), static_cast<std::uint32_t*>(masks.data_ptr()), stream);
        auto initialized = cuda::full({3, rows}, -1, gpu.dtype(kFloat32));
        gguf::grouped_routed_matvec_q8(weight.type, resident.data_ptr<std::uint64_t>(), weight.row_bytes, 2, rows,
                                       columns, all_ids.data_ptr<std::int64_t>(), nullptr, 1, 3, activation.data_ptr(),
                                       false, initialized.data_ptr<float>(), stream, false);
        const auto fresh = initialized.to(kCPU);
        for (int i = 0; i < rows; ++i) {
            require(fresh.data_ptr<float>()[i] == 0, "a streamed route kept its stale resident address");
            require(fresh.data_ptr<float>()[rows + i] == expected.data_ptr<float>()[rows + i],
                    "resident Down initialization changed a valid route");
            require(fresh.data_ptr<float>()[2 * rows + i] == 0, "an invalid route left uninitialized output");
        }
    }
}

void test_resident_snapshot_updates() {
    using namespace tyloi;
    std::array<std::uint64_t, 3> revisions{1, 0, 0};
    const std::array<std::span<const std::uint64_t>, 1> banks{revisions};
    std::array<std::uint8_t, 3> ready{};
    weights::RoutedResidentSnapshot snapshot;
    snapshot.bind_ready_map(ready);
    std::vector<std::size_t> visits;
    bool upload_ready = false;
    const auto publish = [&](std::size_t expert) {
        using State = weights::RoutedResidentSnapshot::State;
        visits.push_back(expert);
        if (expert == 2)
            return State::absent;
        if (expert == 1 && !upload_ready)
            return State::pending;
        return State::ready;
    };
    snapshot.refresh(1, banks, publish);
    require(visits == std::vector<std::size_t>{0, 1, 2}, "initial snapshot did not publish all addresses");
    require(snapshot.ready(0) && !snapshot.ready(1) && !snapshot.ready(2),
            "resident snapshot exposed a missing or pending image");
    require(ready == std::array<std::uint8_t, 3>{1, 0, 0}, "device-ready bytes differ from the first host snapshot");
    visits.clear();
    revisions[2] = 2;
    upload_ready = true;
    snapshot.refresh(2, banks, publish);
    require(visits == std::vector<std::size_t>{1, 2}, "snapshot skipped pending or changed addresses");
    require(snapshot.ready(1) && !snapshot.ready(2), "resident snapshot did not acknowledge a completed upload");
    require(ready == std::array<std::uint8_t, 3>{1, 1, 0}, "device-ready bytes did not follow upload completion");
    visits.clear();
    snapshot.refresh(2, banks, publish);
    require(visits.empty(), "snapshot republished unchanged ready addresses");
}

void test_resident_slot_exchange() {
    using namespace tyloi;
    const Device device(kCUDA, 0);
    constexpr int experts = 2, bytes = 4096, layers = 2, projections = 3;
    constexpr std::int64_t previous = 0, incoming = 1;
    auto cache = std::make_shared<weights::RoutedExpertCache>(layers * projections * bytes,
                                                              layers * projections * experts * bytes, 0);
    std::array<std::shared_ptr<GgmlExpertBank>, layers * projections> banks;
    std::array<const GgmlExpertBank*, layers * projections> topology{};
    std::array<const void*, layers * projections> previous_addresses{};
    auto staging = cuda::empty({bytes}, TensorOptions{}.device(device).dtype(kUInt8));
    std::array<std::byte, bytes> pinned_packet{};
    for (std::size_t role = 0; role < banks.size(); ++role) {
        auto bank = std::make_shared<GgmlExpertBank>();
        bank->cache = cache;
        bank->target = device;
        bank->experts = experts;
        bank->expert_bytes = bytes;
        bank->source_id =
            cache->register_source(bank,
                                   [role](std::uint64_t offset, std::byte* output, std::size_t size) {
                                       std::memset(output, static_cast<int>(1 + role + 3 * (offset / bytes)), size);
                                   },
                                   {});
        auto current = cache->prepare(*bank, {&previous, 1});
        current.wait();
        previous_addresses[role] = current.images.front().data_ptr();
        current.retire();

        std::array<std::uint64_t, experts> addresses{};
        std::vector<HostCopy> packing;
        auto* destination = staging.data_ptr<std::byte>();
        const weights::RoutedUpload graph{pinned_packet, {destination, bytes}, addresses, nullptr, packing};
        auto streamed = cache->prepare(*bank, {&incoming, 1}, &graph);
        require(streamed.upload_bytes == bytes, "new expert unexpectedly resident before its slot exchange");
        topology[role] = bank.get();
        banks[role] = std::move(bank);
    }
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(cuda::current_stream(0).stream()));

    const auto layer_banks = [&](int layer) { return std::span{topology}.subspan(layer * projections, projections); };
    std::array<std::uint64_t, layers * projections * experts> refreshed{};
    const auto layer_table = [&](int layer) {
        return std::span{refreshed}.subspan(layer * projections * experts, projections * experts);
    };
    std::array<weights::RoutedResidentSnapshot, layers> snapshots;
    for (int layer = 0; layer < layers; ++layer)
        cache->refresh_resident(layer_banks(layer), layer_table(layer), snapshots[layer]);
    for (std::size_t role = 0; role < banks.size(); ++role)
        require(refreshed[2 * role] == reinterpret_cast<std::uintptr_t>(previous_addresses[role]) &&
                    refreshed[2 * role + 1] == 0,
                "initial resident snapshot does not match the current expert");

    auto observed = cuda::empty({4, 1}, TensorOptions{}.device(kCPU).dtype(kInt32));
    observed.fill_(incoming);
    for (int layer = 0; layer < layers; ++layer)
        cache->observe_routes(layer_banks(layer), observed, 0, 4, false, 0, 1);
    cache->admit_routes(device, SIZE_MAX);
    require(cache->resident_bytes() == layers * projections * bytes, "slot exchange changed the resident byte budget");
    std::array<const void*, layers * projections> assigned{};
    for (std::size_t role = 0; role < banks.size(); ++role) {
        auto current = cache->prepare(*banks[role], {&incoming, 1});
        current.wait();
        const auto& packed = current.images.front();
        assigned[role] = packed.data_ptr();
        const auto host = packed.cpu();
        const auto* values = host.data_ptr<std::byte>();
        require(std::all_of(values, values + bytes, [&](std::byte value) { return value == std::byte(4 + role); }),
                "expert exchange published incomplete or wrong bytes");
        current.retire();
    }
    // Equal-capacity slots can move across layers, but every paid slot must
    // be reused exactly once and mapped to the image it actually received.
    require(std::is_permutation(assigned.begin(), assigned.end(), previous_addresses.begin()),
            "expert exchange duplicated a slot or allocated a new one");
    for (int layer = 0; layer < layers; ++layer)
        cache->refresh_resident(layer_banks(layer), layer_table(layer), snapshots[layer]);
    for (std::size_t role = 0; role < banks.size(); ++role)
        require(refreshed[2 * role] == 0 && refreshed[2 * role + 1] == reinterpret_cast<std::uintptr_t>(assigned[role]),
                "address table contains a stale expert after slot reuse");
}

void test_verification_resident_recency() {
    using namespace tyloi;
    constexpr int experts = 3, projections = 3, bytes = 4096;
    const Device device(kCUDA, 0);
    const auto cpu = TensorOptions{}.device(kCPU).dtype(kInt32);
    enum class Resolution { cancelled, rejected, single, batched, ordinary };
    for (const auto resolution :
         {Resolution::cancelled, Resolution::rejected, Resolution::single, Resolution::batched, Resolution::ordinary}) {
        auto cache = std::make_shared<weights::RoutedExpertCache>(experts * projections * bytes,
                                                                  experts * projections * bytes, 0);
        std::array<std::shared_ptr<GgmlExpertBank>, projections> banks;
        std::array<const GgmlExpertBank*, projections> topology;
        for (std::size_t role = 0; role < banks.size(); ++role) {
            auto bank = std::make_shared<GgmlExpertBank>();
            bank->cache = cache;
            bank->target = device;
            bank->experts = experts;
            bank->expert_bytes = bytes;
            bank->source_id = cache->register_source(bank,
                                                     [](std::uint64_t offset, std::byte* out, std::size_t size) {
                                                         std::memset(out, int(1 + offset / bytes), size);
                                                     },
                                                     {});
            topology[role] = bank.get();
            banks[role] = std::move(bank);
        }
        for (std::int64_t expert = 0; expert < experts; ++expert)
            for (const auto& bank : banks) {
                auto initial = cache->prepare(*bank, {&expert, 1});
                initial.wait();
                initial.retire();
            }
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(cuda::current_stream(device.index).stream()));
        require(cache->resident_bytes() == experts * projections * bytes, "failed to seed resident experts");

        if (resolution != Resolution::ordinary)
            cache->begin_routes(2);
        const std::array<std::int64_t, 1> first{2}, last{0};
        const auto first_ids = cuda::full({1, 1}, first.front(), cpu);
        const auto last_ids = cuda::full({1, 1}, last.front(), cpu);
        cache->observe_routes(topology, first_ids, 0, 2, false, 0, 1);
        cache->observe_routes(topology, last_ids, 1, 2, false, 0, 1);
        {
            std::array<weights::RoutedImages, projections> prepared;
            std::array<std::array<std::uint64_t, experts>, projections> table{};
            std::array<std::span<std::uint64_t>, projections> rows{table[0], table[1], table[2]};
            require(cache->prepare_resident_batch(topology, first, rows, prepared),
                    "first verification row did not use resident experts");
            const std::array<const weights::RoutedUpload*, projections> uploads{};
            cache->prepare_graph_layer(topology, {}, last, uploads, prepared, [](auto) {});
        }
        if (resolution == Resolution::cancelled)
            cache->discard_routes();
        else if (resolution != Resolution::ordinary) {
            const std::array<std::uint8_t, 2> keep{std::uint8_t(resolution != Resolution::rejected), 0};
            cache->commit_routes(keep, resolution == Resolution::single);
        }

        cache->resize((experts - 1) * projections * bytes);
        std::array<std::uint64_t, projections * experts> table{};
        weights::RoutedResidentSnapshot snapshot;
        cache->refresh_resident(topology, table, snapshot);
        const auto victim = resolution == Resolution::single || resolution == Resolution::ordinary ? 1 : 0;
        for (std::size_t role = 0; role < banks.size(); ++role)
            for (int expert = 0; expert < experts; ++expert)
                if (bool(table[role * experts + expert]) != (expert != victim)) {
                    std::cerr << "resolution=" << int(resolution) << " role=" << role << " expert=" << expert
                              << " resident=" << bool(table[role * experts + expert]) << " victim=" << victim << "\n";
                    throw std::runtime_error("speculative recency changed the wrong eviction victim");
                }
    }
    std::cout << "Resident expert recency across ordinary, committed and cancelled verification PASS\n";
}

void test_shared_mmq_input() {
    using namespace tyloi;
    namespace mmq = cuda::gguf::mmq;
    using cuda::gguf::GgufPrefillInputScope;
    constexpr auto first_type = GGML_TYPE_IQ2_XS;
    constexpr auto shared_type = GGML_TYPE_IQ3_XXS;
    constexpr auto other_type = GGML_TYPE_Q4_K;
    if (!mmq::same_activation_layout(first_type, shared_type) || !mmq::fits(other_type, 128, 0))
        return;
    const auto values = cuda::full({65, 256}, 0.375f, TensorOptions{}.device(kCUDA).dtype(kFloat32));
    const auto input = values.narrow(0, 0, 64);
    const auto reference = GgufPrefillInputScope::prepare_mmq(input, first_type);
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(cuda::current_stream(input.get_device()).stream()));
    GgufPrefillInputScope scope(input);
    const auto first = GgufPrefillInputScope::prepare_mmq(input, first_type);
    const auto shared = GgufPrefillInputScope::prepare_mmq(input.reshape({1, 64, 256}), shared_type);
    require(first.activation.data_ptr() == shared.activation.data_ptr() &&
                first.exponents.data_ptr() == shared.exponents.data_ptr(),
            "compatible MMQ projections duplicated their input");
    const auto packed = first.activation.cpu(), unpacked = reference.activation.cpu();
    require(std::memcmp(packed.data_ptr(), unpacked.data_ptr(), packed.nbytes()) == 0,
            "shared MMQ activation differs from a standalone pack");
    const auto offset = GgufPrefillInputScope::prepare_mmq(values.narrow(0, 1, 64), first_type);
    require(first.activation.data_ptr() != offset.activation.data_ptr(), "MMQ shared different views of one storage");
    {
        const auto stream = cuda::stream_from_pool(false, input.get_device());
        const cuda::StreamGuard branch(stream);
        const auto separate = GgufPrefillInputScope::prepare_mmq(input, first_type);
        require(first.activation.data_ptr() == separate.activation.data_ptr() &&
                    first.exponents.data_ptr() == separate.exponents.data_ptr(),
                "MMQ duplicated a compatible packet across streams");
        const auto consumed = separate.activation.clone().cpu();
        require(consumed.nbytes() == unpacked.nbytes() &&
                    !std::memcmp(consumed.data_ptr(), unpacked.data_ptr(), unpacked.nbytes()),
                "cross-stream MMQ packet changed encoded activation bytes");
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    }
    const auto other = GgufPrefillInputScope::prepare_mmq(input, other_type);
    require(first.activation.data_ptr() != other.activation.data_ptr(), "MMQ shared incompatible layouts");
    const auto half = cuda::sin(cuda::arange(64 * 256, values.options()) * .03).reshape({64, 256}).to(kFloat16);
    const auto fp32 = half.to(kFloat32);
    const auto stream = cuda::current_stream(input.get_device());
    for (const auto type : {first_type, other_type, GGML_TYPE_Q2_K}) {
        const auto direct = GgufPrefillInputScope::prepare_mmq(half, type);
        auto prior = cuda::empty_like(direct.activation);
        mmq::quantize(fp32.data_ptr<float>(), nullptr, prior.data_ptr(), type, 256, 64, stream.stream());
        const auto actual = direct.activation.cpu(), expected = prior.cpu();
        require(!direct.exponents.defined() &&
                    std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()) == 0,
                "direct FP16 MMQ packing changed quantized values or guard bytes");
    }
}

bool test_routed_mmq_prefill() {
    using namespace tyloi;
    namespace gguf = tyloi::cuda::gguf;
    constexpr int tokens = 67, experts = 5, routes = 2, width = 512;
    if (!gguf::mmq::direct_fits(GGML_TYPE_Q2_K, width, width, 0) ||
        !gguf::mmq::direct_fits(GGML_TYPE_Q4_K, width, width, 0))
        return false;

    const Device device(kCUDA, 0);
    const auto host = TensorOptions{}.device(kCPU);
    auto cache = std::make_shared<weights::RoutedExpertCache>(32 * 1024 * 1024, 32 * 1024 * 1024, 0);
    const auto bank = [&](ggml_type type, double phase, int out) {
        auto result = std::make_shared<GgmlExpertBank>();
        result->cache = cache;
        result->target = device;
        result->experts = experts;
        auto& image = result->image;
        image.type = type;
        image.out = out;
        image.neuron_len = width;
        image.row_bytes = ggml_row_size(type, width);
        result->expert_bytes = image.out * image.row_bytes;
        auto packed = cuda::empty({experts * result->expert_bytes}, host.dtype(kUInt8));
        std::array<float, width> row{};
        for (int i = 0; i < experts * out; ++i) {
            for (int j = 0; j < width; ++j)
                row[j] = float(std::cos(i * .007 + j * .11 + phase) * .2 + std::sin((i + 13) * (j + 1) * .0019) * .07);
            auto* output = packed.data_ptr<std::uint8_t>() + i * image.row_bytes;
            if (type == GGML_TYPE_Q2_K)
                quantize_row_q2_K_ref(row.data(), reinterpret_cast<block_q2_K*>(output), width);
            else
                quantize_row_q4_K_ref(row.data(), reinterpret_cast<block_q4_K*>(output), width);
        }
        result->resident = packed.to(device);
        image.packed = result->resident;
        result->source_id = cache->register_source(result, {}, {});
        return result;
    };
    auto gate = bank(GGML_TYPE_Q4_K, .13, width);
    auto same_layout_up = bank(GGML_TYPE_Q4_K, 1.57, width);
    auto different_layout_up = bank(GGML_TYPE_Q2_K, -.72, width);
    auto down = bank(GGML_TYPE_Q4_K, 2.19, width);
    require(!gguf::mmq::same_activation_layout(gate->image.type, different_layout_up->image.type),
            "MMQ mixed-layout fixture uses a single activation layout");

    auto route_ids = cuda::empty({tokens, routes}, host.dtype(kInt64));
    auto x = cuda::empty({tokens, width}, host.dtype(kFloat32));
    for (int row = 0; row < tokens; ++row) {
        const int first = row % 3 == 0 ? 0 : (row * 3) % experts;
        route_ids.data_ptr<std::int64_t>()[row * routes] = first;
        route_ids.data_ptr<std::int64_t>()[row * routes + 1] = (first + 1 + row % (experts - 1)) % experts;
        for (int col = 0; col < width; ++col)
            x.data_ptr<float>()[row * width + col] = float(.25 * std::sin(row * .23 + col * .11));
    }
    const auto input = x.to(kFloat16).to(device);
    const auto rows = weights::group_expert_rows(route_ids.to(device), experts);
    std::vector<std::int64_t> ordered_ids;
    for (const auto& group : rows.groups)
        ordered_ids.push_back(group.expert);

    const auto project = [&](const GgmlExpertBank& weight, const DenseTensor& values) {
        auto prepared = weights::prepare_indexed_projection(weight, ordered_ids);
        prepared.wait();
        auto output = cuda::empty({tokens * routes, weight.image.out}, values.options());
        gguf::project_routed(prepared.ggml, rows, 0, values, output);
        prepared.retire();
        return output;
    };
    constexpr auto* direct = "TYLOINFER_GGUF_PREFILL_DIRECT";
    const auto previous = cuda::env_value(direct);
    const auto input_f32 = x.to(device);
    cuda::env_set(direct, "0");
    const auto reference_f32 = project(*gate, input_f32).to(kCPU);
    cuda::env_set(direct, "1");
    const auto actual_f32 = project(*gate, input_f32).to(kCPU);
    double error_f32 = 0, energy_f32 = 0;
    for (std::int64_t i = 0; i < reference_f32.numel(); ++i) {
        const double reference = reference_f32.data_ptr<float>()[i];
        const double difference = actual_f32.data_ptr<float>()[i] - reference;
        error_f32 += difference * difference;
        energy_f32 += reference * reference;
    }
    require(energy_f32 > 1e-6 && error_f32 < energy_f32 * 2e-4,
            "routed FP32 MMQ output diverged from separate FP32 projections");
    const auto g = project(*gate, input);
    const auto projector = cuda::Executor::current().projector(cuda::FfnMode{});
    for (const auto& values : {input, input_f32, input.unsqueeze(1).expand({tokens, routes, width}).contiguous()}) {
        const auto expected = project(*gate, values).cpu();
        const auto check = [&](const std::shared_ptr<GgmlExpertBank>& weight) {
            const auto actual = projector.run(Tensor(weight), values, rows).reshape({tokens * routes, width}).cpu();
            require(actual.nbytes() == expected.nbytes() &&
                        std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()) == 0,
                    "shared single-projection pipeline changed routed MMQ arithmetic");
        };
        check(gate);
        auto streamed = std::make_shared<GgmlExpertBank>();
        streamed->cache = std::make_shared<weights::RoutedExpertCache>(1, gate->image.packed.nbytes(), 0);
        streamed->target = device;
        streamed->experts = experts;
        streamed->expert_bytes = gate->expert_bytes;
        streamed->image = gate->image;
        const auto backing = streamed->image.packed.cpu();
        streamed->image.packed = {};
        streamed->source_id = streamed->cache->register_source(
            streamed,
            [backing](std::uint64_t offset, std::byte* destination, std::size_t count) {
                if (offset > backing.nbytes() || count > backing.nbytes() - offset)
                    throw std::out_of_range("single-projection fixture read exceeds backing");
                std::memcpy(destination, backing.data_ptr<std::byte>() + offset, count);
            },
            {});
        check(streamed);
    }
    for (const auto& up : {same_layout_up, different_layout_up}) {
        const auto u = project(*up, input);
        for (const auto limit : {std::optional<double>{}, std::optional<double>{0.0}, std::optional<double>{1.5}}) {
            const auto hidden = limit ? cuda::expert_activation(ops::MlpActivation::silu_gated, g, u, *limit)
                                      : (g * cuda::sigmoid(g)) * u;
            const auto expected = project(*down, hidden.reshape({tokens, routes, width})).to(kCPU, kFloat32);
            for (const auto* mode : {"1", "0"}) {
                cuda::env_set(direct, mode);
                const auto output = gguf::project_prefill_moe(*gate, *up, *down, rows, input, limit);
                require(output.defined(), "routed MMQ prefill did not accept eligible expert matrices");
                const auto actual = output.to(kCPU, kFloat32);
                double error = 0, energy = 0;
                for (std::int64_t i = 0; i < expected.numel(); ++i) {
                    const double reference = expected.data_ptr<float>()[i];
                    const double difference = actual.data_ptr<float>()[i] - reference;
                    error += difference * difference;
                    energy += reference * reference;
                }
                require(energy > 1e-6 && error < energy * 2e-4,
                        "routed MMQ prefill diverged from three separate projections");
            }
            cuda::env_set(direct, "1");
        }
    }
    auto joined = bank(GGML_TYPE_Q4_K, .73, 2 * width);
    const auto activate = [&](const DenseTensor& values) {
        const auto g = values.narrow(1, 0, width);
        const auto u = values.narrow(1, width, width);
        return (g * cuda::sigmoid(g)) * u;
    };
    const auto hidden = activate(project(*joined, input_f32));
    const auto reference_joined = project(*down, hidden.reshape({tokens, routes, width})).to(kCPU);
    for (const auto* mode : {"1", "0"}) {
        cuda::env_set(direct, mode);
        const auto output = gguf::project_prefill_moe(*joined, *down, rows, input_f32, activate);
        require(output.defined() && output.scalar_type() == kFloat32,
                "joined routed MMQ prefill did not produce FP32 output");
        const auto actual = output.to(kCPU);
        double error = 0, energy = 0;
        for (std::int64_t i = 0; i < reference_joined.numel(); ++i) {
            const double ref = reference_joined.data_ptr<float>()[i];
            const double diff = ref - actual.data_ptr<float>()[i];
            error += diff * diff;
            energy += ref * ref;
        }
        require(energy > 1e-6 && error < energy * 2e-4,
                "joined routed MMQ prefill differs from separate FP32 projections");
    }
    if (previous)
        cuda::env_set(direct, previous->c_str());
    else
        cuda::env_clear(direct);
    return true;
}

// Independent Q8 activation reference for the MMQ readout.
bool test_routed_mmq_schedule(int device_index) {
    return tyloi::cuda::test::gguf_mmq_schedule_contract::verify_mmq_schedule(device_index);
}

class RowTableSource final : public tyloi::source::Source {
  public:
    static constexpr int rows = 8, width = 512;
    static constexpr int experts = 2, expert_rows = 128, expert_width = 256;
    explicit RowTableSource(float base, bool quantized = false)
        : tensors_{{"rows", quantized ? "GGUF_Q6_K" : "F16", quantized ? "GGUF_Q6_K" : "F16",
                    std::vector<std::int64_t>{rows, width},
                    rows * ggml_row_size(quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F16, width)}},
          data_(std::make_shared<std::vector<ggml_fp16_t>>(tensors_.front().nbytes / sizeof(ggml_fp16_t))) {
        const auto stride = data_->size() / rows;
        for (int row = 0; row < rows; ++row) {
            auto* target = data_->data() + row * stride;
            if (quantized) {
                std::array<float, width> values;
                for (int col = 0; col < width; ++col)
                    values[col] = base + row + (col % 19 - 9) * .25f;
                quantize_row_q6_K_ref(values.data(), reinterpret_cast<block_q6_K*>(target), width);
            } else
                std::fill_n(target, width, ggml_fp32_to_fp16(base + row));
        }
    }
    RowTableSource(std::string name = "rows", std::string dtype = "GGUF_Q4_K", ggml_type type = GGML_TYPE_Q4_K)
        : tensors_{{std::move(name), dtype, dtype, std::vector<std::int64_t>{experts, expert_rows, expert_width},
                    experts * expert_rows * ggml_row_size(type, expert_width)}},
          data_(std::make_shared<std::vector<ggml_fp16_t>>(tensors_.front().nbytes / sizeof(ggml_fp16_t))) {}
    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> empty;
        return empty;
    }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override {
        static const std::unordered_map<std::string, std::string> empty;
        return empty;
    }
    const std::vector<tyloi::TensorMetadata>& tensors() const noexcept override { return tensors_; }
    const tyloi::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        return name == tensors_.front().name ? &tensors_.front() : nullptr;
    }
    bool supports_parallel_tensor_reads() const noexcept override { return true; }
    TensorReader tensor_reader(std::string_view) const override {
        return [data = data_](std::uint64_t offset, std::byte* output, std::size_t size) {
            const auto bytes = data->size() * sizeof(ggml_fp16_t);
            if (offset > bytes || size > bytes - offset)
                throw std::out_of_range("row fixture range");
            std::memcpy(output, reinterpret_cast<const std::byte*>(data->data()) + offset, size);
        };
    }
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                         std::size_t size) const override {
        tensor_reader(name)(offset, output, size);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> empty;
        return empty;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override {
        throw std::out_of_range("row fixture has no asset");
    }

  private:
    const std::vector<tyloi::TensorMetadata> tensors_;
    std::shared_ptr<std::vector<ggml_fp16_t>> data_;
};

void test_admitted_decode_residency() {
    using namespace tyloi;
    using Stage = weights::Cache::Stage;
    const Device device(kCUDA, 0);
    constexpr auto* workspace = "TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB";
    const auto previous = cuda::env_value(workspace);
    cuda::env_set(workspace, "0");
    RowTableSource source;
    weights::Cache cache;
    cache.begin_load();
    auto loader = cache.loader(source, {}, {.target = device});
    auto expert = loader.routed("rows", 0, source.experts, source.expert_rows, source.expert_width);
    require(expert.defined(), "decode admission fixture did not load routed weights");
    cache.finalize(SIZE_MAX);
    require(cache.budget() == 0, "startup reserve did not shrink the automatic expert budget");
    cache.prepare(Stage::decode, device, nullptr);
    require(cache.budget() == 0, "unknown decode admission changed the startup expert budget");
    cache.prepare(Stage::decode, device, nullptr, SIZE_MAX);
    require(cache.budget() == 0, "unmaterialized workspace was counted as cache capacity");
    cache.prepare(Stage::decode, device, nullptr, 0);
    require(cache.budget() == source.tensors().front().nbytes,
            "admitted decode did not return spare capacity to the expert cache");
    cache.resize(0);
    cache.prepare(Stage::decode, device, nullptr, 0);
    require(cache.budget() == 0, "decode admission overrode the explicit expert budget");
    if (previous)
        cuda::env_set(workspace, previous->c_str());
    else
        cuda::env_clear(workspace);
}

void test_resident_compact_expert_bank() {
    using namespace tyloi;
    const Device device(kCUDA, 0);
    const std::string name = "predictor.experts.weight";
    RowTableSource source(name, "GGUF_TQK6", GGML_TYPE_TQK6);
    weights::Cache cache;
    cache.begin_load();
    auto loader = cache.loader(source, {}, {.target = device});
    const auto loaded = loader.routed(name, 0, source.experts, source.expert_rows, source.expert_width);
    const auto paired = loader.routed(name, 0, source.experts, source.expert_rows, source.expert_width);
    const auto& bank = *loaded.representation<GgmlExpertBank>();
    const std::array<const weights::RoutedExpertBank*, 2> banks{&bank, paired.representation<GgmlExpertBank>()};
    require(!bank.resident.defined(), "predictor bank bypassed the shared expert cache");
    cache.resize(bank.cache->cache_demand());
    bank.cache->prime_sources(device, 0, {});
    cuda::Executor::current().drain();
    const auto views = bank.cache->pin_resident_views(banks);
    require(views.residency != nullptr && views.images[0].size() == std::size_t(source.experts),
            "automatic compact expert images do not support stable device views");
    const auto table = views.addresses[0].to(kCPU);
    for (std::int64_t expert = 0; expert < source.experts; ++expert)
        require(table.data_ptr<std::uint64_t>()[expert] ==
                    reinterpret_cast<std::uintptr_t>(views.images[0][expert].data_ptr()),
                "resident compact expert table does not address its pinned image");

    const auto ids = cuda::empty({2, 1}, TensorOptions{}.device(kCPU).dtype(kInt64));
    ids.data_ptr<std::int64_t>()[0] = 1;
    ids.data_ptr<std::int64_t>()[1] = 0;
    const auto rows = weights::group_expert_rows(ids.to(device), source.experts, true);
    const auto input = cuda::zeros({2, source.expert_width}, TensorOptions{}.device(device).dtype(kFloat16));
    const auto output = cuda::gguf::project_indexed(bank.image, views.addresses[0], rows, input).to(kFloat32).to(kCPU);
    require(output.numel() == 2 * source.expert_rows, "resident compact projection geometry differs");
    require(std::all_of(output.data_ptr<float>(), output.data_ptr<float>() + output.numel(),
                        [](float value) { return value == 0.f; }),
            "resident compact projection produced a nonzero value");
}

void test_workspace_loan_lifetime() {
    using namespace tyloi;
    const Device device(kCUDA, 0);
    RowTableSource source;
    weights::Cache cache;
    cache.begin_load();
    auto loader = cache.loader(source, {}, {.target = device});
    const auto loaded = loader.routed("rows", 0, source.experts, source.expert_rows, source.expert_width);
    const auto& bank = *loaded.representation<GgmlExpertBank>();
    cache.finalize(static_cast<std::size_t>(source.tensors().front().nbytes));
    cache.resize(static_cast<std::size_t>(source.tensors().front().nbytes));
    for (std::int64_t expert = 0; expert < source.experts; ++expert) {
        auto prepared = bank.cache->prepare(bank, {&expert, 1});
        prepared.wait();
        prepared.retire();
    }
    const auto context = cuda::default_context(device.index);
    const auto previous = cuda::env_value("TYLOINFER_PREFILL_BORROW");
    cuda::env_set("TYLOINFER_PREFILL_BORROW", "force");
    DenseTensor live;
    {
        weights::Loan loan(cache);
        require(loan.begin(1) >= 256, "common workspace loan did not borrow a resident image");
        loan.suspend();
        require(!context->workspace_available() && loan.resume() && context->workspace_available() >= 256,
                "common workspace loan did not reuse its backing after suspension");
        live = cuda::empty({256}, TensorOptions{}.device(device).dtype(kUInt8));
        require(!context->workspace_touched_regions().empty(), "test allocation did not use the borrowed backing");
        loan.suspend();
        require(!loan.resume(), "common workspace loan resumed while a workspace tensor was live");
    }
    if (previous)
        cuda::env_set("TYLOINFER_PREFILL_BORROW", previous->c_str());
    else
        cuda::env_clear("TYLOINFER_PREFILL_BORROW");
    require(context->workspace_loan_active() && bank.cache->lendable_bytes(device) == 0,
            "the retiring loan released its capacity while a workspace tensor was live");
    live = {};
    require(!context->workspace_loan_active() && bank.cache->lendable_bytes(device) > 0,
            "the final workspace tensor did not restore expert admission");

    using Image = weights::RoutedWorkspaceImage<int, DenseTensor>;
    const auto options = TensorOptions{}.device(device).dtype(kUInt8);
    weights::Lru<int, DenseTensor> loan_choices(512);
    loan_choices.put(1, cuda::empty({256}, options), 256);
    loan_choices.put(2, cuda::empty({256}, options), 256);
    {
        const auto pinned_owner = *loan_choices.find(1);
        std::size_t capacity = 0;
        weights::find_routed_workspace(
            loan_choices, device, 0, 1, [](const auto& image) -> const auto& { return image.storage(); },
            [](const auto&) { return true; }, [](int) { return false; }, [](int) { return true; }, &capacity);
        require(capacity == (loan_choices.find(2)->storage()->bytes & ~std::size_t(255)),
                "workspace sizing counted an externally retained backing");
    }
    const auto choice = weights::find_routed_workspace(
        loan_choices, device, 256, 1, [](const auto& image) -> const auto& { return image.storage(); },
        [](const auto&) { return true; }, [](int) { return false; }, [](int key) { return key == 2; });
    require(choice.size() == 1 && choice.front().images.front() == 2,
            "workspace loan selected an unbacked image when a recoverable image was available");
    require(weights::reclaim_routed_backing(
                loan_choices, device, 256, 1, [](const DenseTensor& tensor) -> const auto& { return tensor.storage(); },
                [](int) { return false; }, [](int key) { return key == 2; },
                [&](int key) { loan_choices.evict(key); }) &&
                loan_choices.find(1) && !loan_choices.find(2),
            "workspace pressure discarded an SSD-only image before a RAM-backed image");
    auto changed = cuda::full({256}, 12, options);
    auto untouched = cuda::full({256}, 34, options);
    auto original = std::make_shared<DenseTensor>(changed.cpu());
    const std::array<std::pair<void*, std::size_t>, 2> writes{
        {{changed.data_ptr<std::byte>() + 7, 41}, {changed.data_ptr<std::byte>() + 129, 27}}};
    changed.narrow(0, 7, 41).fill_(99);
    changed.narrow(0, 129, 27).fill_(99);
    std::vector<Image> images{{1, changed, changed, 256, 0, true, {original, original->data_ptr<std::byte>(), nullptr}},
                              {2, untouched, untouched, 256, 1, true, {}}};
    weights::Lru<int, DenseTensor> slots(0);
    std::size_t copied_bytes = 0;
    weights::return_routed_workspace(
        slots, 512, std::move(images), weights::WorkspaceRegions{writes}, [](int) {},
        [&](std::size_t bytes) { copied_bytes = bytes; });
    require(slots.at(1).data_ptr() == changed.data_ptr() && slots.at(2).data_ptr() == untouched.data_ptr(),
            "working-set return changed a stable allocation");
    require(copied_bytes == 68, "working-set return recopied unchanged bytes");
    const auto restored = slots.at(1).cpu(), retained = slots.at(2).cpu();
    require(std::ranges::all_of(std::span{restored.data_ptr<std::uint8_t>(), restored.nbytes()},
                                [](auto value) { return value == 12; }) &&
                retained.data_ptr<std::uint8_t>()[0] == 34,
            "working-set return lost a touched or untouched expert image");

    {
        const auto key = [](std::uint64_t source, std::uint32_t expert) { return (source << 32) | expert; };
        const auto backup = [](const DenseTensor& tensor, bool pinned) {
            void* alias = nullptr;
            auto host = std::make_shared<DenseTensor>(
                pinned ? cuda::empty({256}, TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true))
                       : tensor.cpu());
            if (pinned) {
                cuda::copy_into(*host, tensor, false);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&alias, host->data_ptr(), 0));
            }
            return weights::RoutedWorkspaceSource{host, host->data_ptr<std::byte>(),
                                                  static_cast<const std::byte*>(alias)};
        };
        std::vector<weights::RoutedWorkspaceImage<std::uint64_t, DenseTensor>> borrowed;
        std::vector<std::pair<void*, std::size_t>> touched;
        for (std::uint32_t expert = 0; expert < 2; ++expert) {
            const auto group = borrowed.size();
            for (std::uint64_t role = 1; role <= 3; ++role) {
                auto image = cuda::full({256}, 21 + expert, options);
                borrowed.push_back({key(role, expert), image, image, 256, group, true, backup(image, role == 1)});
                if (!expert || role == 1) {
                    image.fill_(0);
                    touched.emplace_back(image.data_ptr(), 256);
                }
            }
        }
        std::ranges::sort(touched, {},
                          [](const auto& region) { return reinterpret_cast<std::uintptr_t>(region.first); });
        weights::Lru<std::uint64_t, DenseTensor> placed(0);
        const std::array layers{weights::RoutedWorkspaceLayerHeat{{1, 2, 3}, {1.f, 0.f, 10.f, 5.f}, .5f}};
        const auto source = backup(cuda::full({256}, 91, options), true);
        const auto slower = backup(cuda::full({256}, 34, options), false);
        const auto identity = [](auto image) { return image; };
        const auto replaced = weights::refine_routed_workspace(
            placed, borrowed, touched, layers, identity, identity,
            [&](std::uint64_t incoming,
                const auto& old) -> std::optional<weights::RoutedWorkspaceReplacement<DenseTensor>> {
                return weights::RoutedWorkspaceReplacement<DenseTensor>{old.image, old.view,
                                                                        std::uint32_t(incoming) == 3 ? source : slower};
            });
        require(replaced.size() == 3, "workspace return replaced an incomplete expert or skipped a compatible group");
        std::size_t bytes = 0;
        weights::return_routed_workspace(
            placed, 1536, std::move(borrowed), weights::WorkspaceRegions{touched}, [](auto) {},
            [&](auto copied) { bytes = copied; });
        require(bytes == 1024, "workspace replacement increased the number of bytes copied");
        for (std::uint64_t role = 1; role <= 3; ++role) {
            auto incoming = placed.at(key(role, 3)).cpu();
            auto partial = placed.at(key(role, 1)).cpu();
            require(!placed.find(key(role, 0)) && incoming.data_ptr<std::uint8_t>()[0] == 91 &&
                        partial.data_ptr<std::uint8_t>()[0] == 22,
                    "workspace return published wrong expert contents");
        }
    }

    const auto page = cuda::vmm::vmm_granularity();
    if (!page)
        return;
    {
        weights::Lru<int, DenseTensor> mapped_choices(2 * page + 256);
        mapped_choices.put(1, cuda::empty({256}, options), 256);
        mapped_choices.put(2, cuda::allocate_routed_segment(device, page), page);
        mapped_choices.put(3, cuda::allocate_routed_segment(device, page), page);
        if (context->routed_segment_bytes(mapped_choices.at(2).storage()->base) == page &&
            context->routed_segment_bytes(mapped_choices.at(3).storage()->base) == page) {
            const auto chosen = weights::find_routed_workspace(
                mapped_choices, device, page + 256, 1, [](const auto& image) -> const auto& { return image.storage(); },
                [](const auto&) { return true; }, [](int key) { return key != 1; }, [](int) { return true; });
            require(chosen.size() == 2 && std::ranges::all_of(chosen,
                                                              [page](const auto& backing) {
                                                                  return backing.bytes == page &&
                                                                         backing.images.front() != 1;
                                                              }),
                    "workspace loan did not prioritize joinable mappings over a smaller allocation");
            const auto with_backup = weights::find_routed_workspace(
                mapped_choices, device, page + 256, 1, [](const auto& image) -> const auto& { return image.storage(); },
                [](const auto&) { return true; }, [](int) { return false; }, [](int key) { return key != 3; }, nullptr,
                nullptr, true);
            require(with_backup.size() == 2 && std::ranges::all_of(with_backup,
                                                                   [page](const auto& backing) {
                                                                       return backing.bytes == page &&
                                                                              backing.images.front() != 1;
                                                                   }),
                    "workspace loan skipped a joinable mapping that could be backed up");
            const auto borrowed = mapped_choices.at(2);
            require(weights::reclaim_routed_backing(
                        mapped_choices, device, 256, 1,
                        [](const auto& image) -> const auto& { return image.storage(); },
                        [](int key) { return key != 1; }, [](int) { return true; },
                        [&](int key) { mapped_choices.evict(key); }) &&
                        mapped_choices.find(1) && mapped_choices.find(2) && !mapped_choices.find(3),
                    "workspace reclaim evicted an image without releasing its physical backing");
        }
    }
    auto segments = std::make_shared<std::array<DenseTensor, 2>>();
    for (auto& segment : *segments) {
        segment = cuda::allocate_routed_segment(device, page);
        segment.fill_(11);
    }
    const auto stream = cuda::current_stream(device.index).stream();
    std::vector<std::pair<void*, std::size_t>> regions;
    for (const auto& segment : *segments)
        regions.emplace_back(segment.data_ptr(), segment.nbytes());
    std::ranges::sort(regions, {}, [](const auto& region) { return reinterpret_cast<std::uintptr_t>(region.first); });
    const auto owned = context->memory_stats().allocated;
    context->begin_workspace_loan(regions, stream, segments);
    if (context->workspace_largest_available(stream) != 2 * page) {
        require(context->workspace_largest_available(stream) <= page,
                "workspace joined independent non-VMM allocations");
        context->end_workspace_loan();
        return;
    }
    auto cross_page = cuda::empty({static_cast<std::int64_t>(page + 256)}, options);
    require(context->owns_workspace_allocation(cross_page.storage()->base) &&
                context->memory_stats().allocated == owned,
            "contiguous loan allocated new physical backing");
    cross_page.fill_(73);
    context->suspend_workspace_loan();
    const auto touched = context->workspace_touched_regions();
    const auto covers = [&](void* base, std::size_t count) {
        const auto address = reinterpret_cast<std::uintptr_t>(base);
        return std::ranges::any_of(touched, [&](const auto& range) {
            const auto begin = reinterpret_cast<std::uintptr_t>(range.first);
            return address >= begin && address - begin < range.second && count <= range.second - (address - begin);
        });
    };
    require(covers(regions[0].first, page) && covers(regions[1].first, 256) && !covers(regions[1].first, 257),
            "workspace alias reported incorrect original write ranges");
    cross_page = {};
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
    context->end_workspace_loan();
    for (const auto& segment : *segments) {
        const auto host = segment.cpu();
        const auto* bytes = host.data_ptr<std::uint8_t>();
        const auto limit = segment.data_ptr() == regions[0].first ? page : 256;
        require(bytes[0] == 73 && bytes[limit - 1] == 73 && (limit == page || bytes[limit] == 11),
                "workspace alias lost original mapping or wrote outside the loan");
    }
}

void test_tq_prefill_plan_lifetime() {
    using namespace tyloi;
    const Device device(kCUDA, 0);
    const auto context = cuda::default_context(device.index);
    const auto stream = cuda::current_stream(device.index).stream();
    auto backing = cuda::empty({16384}, TensorOptions{}.device(device).dtype(kUInt8));
    TqGemmResources resources(device.index);
    context->begin_workspace_loan({{backing.data_ptr(), backing.nbytes()}}, stream);
    void* address = nullptr;
    {
        TqPrefillPlanLease lease{resources.prefill_plan(4096), stream};
        address = lease.plan->device.data_ptr();
        require(!context->owns_workspace_allocation(lease.plan->device.storage()->base),
                "the reusable TQ prefill plan allocated from the workspace loan");
    }
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
    context->end_workspace_loan();
    TqPrefillPlanLease reused{resources.prefill_plan(4096), stream};
    require(reused.plan->device.data_ptr() == address, "returning the loan discarded the TQ prefill plan");
}

void test_row_workspace(tyloi::cuda::Executor& executor) {
    using tyloi::LayerEvent;
    using tyloi::weights::RowReader;
    const tyloi::Device device(tyloi::kCUDA, 0);
    RowTableSource first(1.f), second(33.f);
    const auto make_reader = [](const auto& source) {
        auto table = std::make_shared<tyloi::weights::GgufRows>(source, "rows");
        Tensor tensor(std::make_shared<tyloi::weights::Rows>(table));
        return RowReader::source({tensor}, RowTableSource::rows);
    };
    RowReader first_reader(make_reader(first)), second_reader(make_reader(second));
    const std::vector<std::int64_t> warm_ids{0, 1, 2, 3, 4, 5, 6, 7};
    first_reader.collect(warm_ids, {1, RowTableSource::rows, 1}, tyloi::Device(tyloi::kCPU));
    second_reader.collect(warm_ids, {1, RowTableSource::rows, 1}, tyloi::Device(tyloi::kCPU));
    const auto host_before = tyloi::cuda::tensor_host_bytes.load();
    auto work = executor.work();
    tyloi::cuda::gguf::EagerRowPacket* packet = nullptr;
    const auto lookup = [&](RowReader& reader, std::int64_t count, int shift) {
        std::vector<std::int64_t> ids(std::size_t(count), 0);
        for (std::int64_t i = 0; i < count; ++i)
            ids[i] = (5 * i + shift) % RowTableSource::rows;
        const std::vector<std::int64_t> shape{1, count, 1};
        require(reader.prefetch(ids, shape, false), "row prefetch did not start");
        work->step({LayerEvent::Phase::begin, LayerEvent::Mode::single});
        Tensor output;
        {
            auto active = work->enter();
            auto* current = tyloi::cuda::eager_gguf_row_packet();
            require(current && (!packet || current == packet), "eager row packet owner changed between lookups");
            packet = current;
            output = reader.collect(ids, shape, device);
        }
        work->step({LayerEvent::Phase::end});
        return output;
    };
    const auto left = lookup(first_reader, 33, 0);
    const auto host_with_packet = tyloi::cuda::tensor_host_bytes.load();
    require(host_with_packet ==
                host_before + 33 * (RowTableSource::width * sizeof(ggml_fp16_t) + sizeof(tyloi::cuda::gguf::StagedRow)),
            "eager row packet did not retain one pinned slot");
    const auto tail = lookup(second_reader, 17, 1);
    const auto right = lookup(first_reader, 33, 2);
    require(tyloi::cuda::tensor_host_bytes.load() == host_with_packet,
            "eager row packet changed the pinned footprint across layers");
    work->finish();
    require(tyloi::cuda::tensor_host_bytes.load() == host_before, "eager row packet did not retire");
    const auto check = [](const Tensor& output, float base, int shift) {
        auto host = output.dense().to(tyloi::kCPU, tyloi::kFloat32);
        for (int row = 0; row < host.size(1); ++row)
            for (int col = 0; col < RowTableSource::width; ++col)
                require(host.data_ptr<float>()[row * RowTableSource::width + col] ==
                            base + (5 * row + shift) % RowTableSource::rows,
                        "eager row packet changed a retained output");
    };
    check(left, 1.f, 0);
    check(tail, 33.f, 1);
    check(right, 1.f, 2);

    const std::vector<std::int64_t> shape{1, 2, 1}, first_ids{3, 0}, second_ids{6, 3};
    auto retired = first_reader.stage(shape, device);
    tyloi::weights::RowPrefetchGroup group;
    require(first_reader.prefetch(first_ids, shape, false, &group), "the first reader did not prefetch");
    require(first_reader.prefetch(first_ids, shape, false, &group), "an identical read did not match");
    bool conflict = false;
    try {
        first_reader.prefetch(second_ids, shape, false, &group);
    } catch (const std::logic_error&) {
        conflict = true;
    }
    require(conflict, "replacing an unsubmitted read must fail without waiting for its future");
    require(second_reader.prefetch(second_ids, shape, false, &group) && group.submit() == 2,
            "each reader should contribute one job to a shared submission");
    retired.reset();
    require(first_reader.prefetch(first_ids, shape, false, &group) && group.submit() == 0,
            "retiring a Graph stage must preserve the current reader result");
    check(second_reader.collect(second_ids, shape, device), 33.f, 6);
    check(first_reader.collect(first_ids, shape, device), 1.f, 3);
}

void test_batch_graph_inputs() {
    using namespace tyloi;
    const auto consumer = cuda::current_stream();
    for (const bool host_served : {false, true}) {
        cuda::DecodeStream producer;
        const auto scope = producer.enter();
        cuda::DecodeWindow window(false);
        cuda::BatchDecodeInputs inputs;
        inputs.allocate(window, Device(kCUDA, 0), 2);
        auto output = cuda::empty({3, 2}, inputs.tensor().dense().options());
        inputs.set(0, 1, 2, 3);
        inputs.set(1, 4, 5, 6);
        inputs.upload();
        auto recording = window.begin_capture();
        while (recording->next()) {
            if (host_served)
                window.enroll({&inputs, [] {}, [] {}, {}, {}});
            cuda::copy_into(output, inputs.tensor().dense(), true);
            if (recording->finish()) {
                recording->pause();
                recording->resume();
            }
        }
        recording->complete();
        for (const std::int64_t revision : {10, 20, 50}) {
            inputs.set(0, revision, revision + 1, revision + 2);
            inputs.set(1, revision + 3, revision + 4, revision + 5);
            inputs.upload();
            window.replay_to(producer, consumer);
            const auto host = output.to(kCPU);
            const std::array expected{revision, revision + 3, revision + 1, revision + 4, revision + 2, revision + 5};
            require(std::equal(expected.begin(), expected.end(), host.data_ptr<std::int64_t>()),
                    "graph replay read a stale batch input packet");
        }
    }
}

void test_row_graph_upload() {
    using namespace tyloi;
    const auto stream = cuda::stream_from_pool(false, 0);
    const cuda::StreamGuard guard(stream);
    RowTableSource source(1.f, true);
    auto table = std::make_shared<weights::GgufRows>(source, "rows");
    weights::RowReader reader(
        weights::RowReader::source({Tensor(std::make_shared<weights::Rows>(table))}, RowTableSource::rows));
    for (const auto [count, preload] : {std::pair{4, false}, {4, true}, {64, false}}) {
        const std::vector<std::int64_t> shape{count};
        auto stage = reader.stage(shape, Device(kCUDA, 0));
        require(stage->mapped_rows() == (count == 4), "row fixture did not cover both upload types");
        std::vector<std::int64_t> ids(count);
        auto* address = stage->output().dense().data_ptr();
        const auto verify = [&] {
            const auto host = stage->output().dense().to(kCPU);
            const auto expected = reader.collect(ids, shape, Device(kCPU)).dense().to(kFloat16);
            require(host.nbytes() == expected.nbytes() &&
                        std::memcmp(host.data_ptr(), expected.data_ptr(), host.nbytes()) == 0,
                    "graph row upload changed the input order or values");
            require(stage->output().dense().data_ptr() == address, "graph row output moved");
        };
        stage->upload(ids, shape);
        stage->decode();
        verify();
        {
            cuda::DecodeWindow window(stream.stream());
            std::shared_ptr<cuda::DecodeWindow::Signal> ready = window.signal();
            window.prepare_pool();
            auto recording = window.begin_capture();
            while (recording->next()) {
                window.enroll({stage.get(),
                               [&, ready] {
                                   ready->reset();
                                   if (preload)
                                       stage->upload_graph(ids, shape);
                               },
                               [&, ready] {
                                   if (preload)
                                       return;
                                   ready->wait_route();
                                   auto transfer = window.transfer_scope();
                                   stage->upload_graph(ids, shape);
                                   ready->publish(stage->mapped_rows());
                               },
                               {},
                               [ready] { ready->cancel(); }});
                if (!preload)
                    ready->wait_device();
                stage->decode();
                if (recording->finish()) {
                    recording->pause();
                    recording->resume();
                }
            }
            recording->complete();
            for (int revision = 1; revision <= 6; ++revision) {
                for (int row = 0; row < count; ++row)
                    ids[row] = (5 * row + revision) % source.rows;
                window.run();
                verify();
            }
            ids[0] = -1;
            bool rejected = false;
            try {
                window.run();
            } catch (const std::out_of_range&) {
                rejected = true;
            }
            require(rejected, "invalid graph row was accepted");
        }
        ids[0] = source.rows - 1;
        stage->upload(ids, shape);
        stage->decode();
        verify();
    }
}
} // namespace

int main(int argc, char** argv) try {
    const auto option = argc == 2 ? std::string_view(argv[1]) : std::string_view{};
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || !device_count)
        return 77;
    const bool row_workspace = option == "--row-workspace-check";
    const bool verification_recency = option == "--speculative-journal-check";
    const bool row_graph = option == "--row-graph-check";
    const bool row_prefetch = option == "--row-prefetch-check";
    const bool prefix_loan = option == "--prefix-dense-loan-check";
    const bool routed_mmq = option == "--routed-mmq-check";
    const bool routed_reduce = option == "--routed-reduce-check";
    const bool mmq_schedule = option == "--mmq-schedule-check";
    const bool mmq_swiglu = option == "--mmq-swiglu-check";
    const bool decode_residency = option == "--admitted-decode-check";
    const bool gated_input = option == "--gated-input-check";
    if (!verification_recency && !row_workspace && !row_graph && !row_prefetch && !prefix_loan && !routed_mmq &&
        !routed_reduce && !mmq_schedule && !mmq_swiglu && !decode_residency && !gated_input &&
        !tyloi::cuda::gguf::grouped_f16_available(0))
        return 77;
    const MfqCudaGuard guard(0);
    tyloi::cuda::Executor executor({}, 0);
    auto execution = executor.enter();
    if (prefix_loan) {
        tyloi::cuda::test::verify_prefix_dense_loan();
        return 0;
    }
    if (row_prefetch) {
        tyloi::cuda::test::verify_row_prefetch_contract();
        return 0;
    }
    if (option.empty()) {
        RowTableSource source;
        tyloi::cuda::test::verify_routed_ssd_policy(tyloi::Device(tyloi::kCUDA, 0), source);
        std::cout << "Shared SSD expert policy and initial reads PASS\n";
    }
    if (routed_reduce) {
        gguf_routed_reduce_test::run_fused_expert_reduce();
        std::cout << "GGUF routed CPU merge PASS\n";
        return 0;
    }
    if (verification_recency) {
        test_verification_resident_recency();
        return 0;
    }
    if (row_graph) {
        int can_map = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0));
        if (!can_map)
            return 77;
        test_batch_graph_inputs();
        test_row_graph_upload();
        return 0;
    }
    if (gated_input) {
        gguf_gated_input_test::check();
        return 0;
    }
    if (decode_residency) {
        test_admitted_decode_residency();
        check_joint_batch_growth();
        test_dense_projection_borrow();
        test_single_row_partition();
        test_resident_compact_expert_bank();
        test_workspace_loan_lifetime();
        test_tq_prefill_plan_lifetime();
        std::cout << "GGUF admitted decode residency PASS\n";
        return 0;
    }
    if (mmq_swiglu) {
        run_mmq_swiglu_quantize();
        return 0;
    }
    if (mmq_schedule) {
        if (!test_routed_mmq_schedule(mfq_current_cuda_device()))
            return 77;
        std::cout << "GGUF streamed MMQ scheduling and separate projection reference PASS\n";
        return 0;
    }
    if (routed_mmq) {
        test_prefill_uploads();
        test_expert_staging_reclaim(mfq_current_cuda_device());
        test_resident_snapshot_updates();
        test_resident_slot_exchange();
        test_pinned_startup_priority();
        test_mixed_projection_inputs(executor);
        test_shared_mmq_input();
        if (!test_routed_mmq_prefill())
            return 77;
        std::cout << "GGUF routed MMQ prefill PASS\n";
        return 0;
    }
    if (row_workspace) {
        test_row_workspace(executor);
        std::cout << "GGUF eager row workspace PASS\n";
        return 0;
    }
    const auto stream = mfq_get_current_cuda_stream(0);
    const bool elementwise_only = argc == 2 && std::string_view(argv[1]) == "--elementwise-check";
    if (argc == 2 && std::string_view(argv[1]) == "--disabled-path-check") {
        auto input =
            ::tyloi::cuda::zeros({512, 32}, ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat32).device(::tyloi::kCUDA));
        GgufPrefillInputScope scope(input);
        ::tyloi::DenseTensor half, exponents;
        require(!GgufPrefillInputScope::lookup(input, half, exponents),
                "explicitly disabled prefill still packed the input");
        require(!gguf_prefill_product(GgmlQuantizedTensor{}, input).defined(),
                "explicitly disabled prefill produced a scaled GEMM");
        auto weight = ::tyloi::cuda::ones({32}, input.options());
        ::tyloi::DenseTensor normalized;
        require(!GgufPrefillInputScope::prepare_rms(input, weight, 1e-6, 0, normalized) && !normalized.defined(),
                "explicitly disabled prefill still fused RMSNorm");
        GgmlQuantizedTensor projection;
        projection.packed = input.to(::tyloi::kUInt8);
        projection.out = 32;
        projection.neuron_len = 32;
        require(!tyloi::cuda::gguf::can_prefill_residual(projection, 512, input.to(::tyloi::kFloat16)),
                "explicitly disabled prefill still fused the residual");
        std::cout << "Explicit prefill disable PASS" << std::endl;
        return 0;
    }
    int residual_cases = 0;
    for (int rows : {17, 33, 128})
        for (int tokens : {3, 17, 512}) {
            const int columns = 128, stride = rows + 7;
            auto host = ::tyloi::cuda::empty({tokens, columns},
                                             ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat32).device(::tyloi::kCPU));
            auto weights = ::tyloi::cuda::empty({rows, columns}, host.options()),
                 residual = ::tyloi::cuda::empty({tokens, stride}, host.options());
            for (int64_t i = 0; i < host.numel(); ++i)
                host.data_ptr<float>()[i] = float(std::sin(i * .17) * .12);
            for (int64_t i = 0; i < weights.numel(); ++i)
                weights.data_ptr<float>()[i] = float(std::cos(i * .13) * .08);
            for (int64_t i = 0; i < residual.numel(); ++i)
                residual.data_ptr<float>()[i] = float(std::sin(i * .07) * .3);
            auto x = host.to(::tyloi::kFloat16).to(::tyloi::kCUDA),
                 w = weights.to(::tyloi::kFloat16).to(::tyloi::kCUDA),
                 r = residual.to(::tyloi::kFloat16).to(::tyloi::kCUDA);
            auto output = ::tyloi::cuda::empty_like(r);
            output.fill_(.4375);
            auto dot = ::tyloi::cuda::empty_like(r);
            const auto context = tyloi::cuda::default_context(0);
            auto& blas = context->blas(stream.stream());
            tyloi::cuda::gguf::prefill_gemm_f16_accum(x.data_ptr(), w.data_ptr(), nullptr, dot.data_ptr(), true,
                                                      nullptr, nullptr, tokens, rows, columns, stride, blas.get(),
                                                      stream.stream());
            auto baseline = acc_cuda(dot.narrow(1, 0, rows).contiguous(), r.narrow(1, 0, rows).contiguous())
                                .to(::tyloi::kCPU, ::tyloi::kFloat32);
            auto plan = tyloi::cuda::gguf::prepare_prefill_residual_gemm(x.data_ptr(), w.data_ptr(), r.data_ptr(),
                                                                         output.data_ptr(), tokens, rows, columns,
                                                                         stride, stream.stream());
            ::tyloi::DenseTensor workspace;
            if (plan.workspace_bytes)
                workspace = ::tyloi::cuda::empty({int64_t(plan.workspace_bytes)}, x.options().dtype(::tyloi::kUInt8));
            tyloi::cuda::gguf::prefill_gemm_f16_residual(
                x.data_ptr(), w.data_ptr(), r.data_ptr(), output.data_ptr(), tokens, rows, columns, stride, plan,
                workspace.defined() ? workspace.data_ptr() : nullptr, workspace.defined() ? workspace.nbytes() : 0,
                blas.get(), stream.stream());
            auto actual = output.to(::tyloi::kCPU, ::tyloi::kFloat32), original = r.to(::tyloi::kCPU),
                 expected_original = residual.to(::tyloi::kFloat16);
            require(std::memcmp(original.data_ptr(), expected_original.data_ptr(), original.nbytes()) == 0,
                    "residual GEMM changed its immutable C input");
            auto hx = x.to(::tyloi::kCPU, ::tyloi::kFloat32), hw = w.to(::tyloi::kCPU, ::tyloi::kFloat32),
                 hr = r.to(::tyloi::kCPU, ::tyloi::kFloat32);
            double old_sse = 0, new_sse = 0, energy = 0;
            for (int t = 0; t < tokens; ++t)
                for (int row = 0; row < stride; ++row) {
                    if (row >= rows) {
                        require(actual.data_ptr<float>()[t * stride + row] == .4375f,
                                "residual GEMM wrote beyond its output tile");
                        continue;
                    }
                    double truth = hr.data_ptr<float>()[t * stride + row];
                    for (int k = 0; k < columns; ++k)
                        truth +=
                            double(hx.data_ptr<float>()[t * columns + k]) * hw.data_ptr<float>()[row * columns + k];
                    const double a = actual.data_ptr<float>()[t * stride + row],
                                 b = baseline.data_ptr<float>()[t * rows + row];
                    require(std::isfinite(a), "residual GEMM produced nonfinite output");
                    new_sse += (a - truth) * (a - truth);
                    old_sse += (b - truth) * (b - truth);
                    energy += truth * truth;
                }
            require(new_sse <= old_sse * 1.05 + energy * 1e-7,
                    "residual GEMM worsened error against independent FP64 dot products");
            output.fill_(.4375);
            tyloi::cuda::gguf::prefill_gemm_f16_residual(x.data_ptr(), w.data_ptr(), r.data_ptr(), output.data_ptr(),
                                                         tokens, rows, columns, stride, {}, nullptr, 0, blas.get(),
                                                         stream.stream());
            auto fallback = output.to(::tyloi::kCPU, ::tyloi::kFloat32);
            for (int t = 0; t < tokens; ++t)
                for (int row = 0; row < stride; ++row)
                    require(fallback.data_ptr<float>()[t * stride + row] ==
                                (row < rows ? baseline.data_ptr<float>()[t * rows + row] : .4375f),
                            "residual GEMM scratch fallback changed the ordinary result or output tail");
            bool rejected = false;
            try {
                tyloi::cuda::gguf::prepare_prefill_residual_gemm(x.data_ptr(), w.data_ptr(), r.data_ptr(), r.data_ptr(),
                                                                 tokens, rows, columns, stride, stream.stream());
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "residual GEMM accepted an aliased immutable input");
            if (plan) {
                rejected = false;
                try {
                    tyloi::cuda::gguf::prefill_gemm_f16_residual(
                        x.data_ptr(), w.data_ptr(), r.data_ptr(), output.data_ptr(), tokens + 1, rows, columns, stride,
                        plan, workspace.defined() ? workspace.data_ptr() : nullptr,
                        workspace.defined() ? workspace.nbytes() : 0, blas.get(), stream.stream());
                } catch (const std::invalid_argument&) {
                    rejected = true;
                }
                require(rejected, "residual GEMM accepted a plan for another geometry");
            }
            ++residual_cases;
        }
    {
        const int input_width = 64, hidden = 128, tokens = 512;
        auto make_weight = [&](int rows, int columns, int seed, ggml_type type = GGML_TYPE_Q8_0) {
            auto host = ::tyloi::cuda::empty({rows, columns},
                                             ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat32).device(::tyloi::kCPU));
            for (int64_t i = 0; i < host.numel(); ++i)
                host.data_ptr<float>()[i] = float(std::sin(i * .031 + seed) * .03);
            const auto row_bytes = ggml_row_size(type, columns);
            auto packed = ::tyloi::cuda::empty({int64_t(rows * row_bytes)}, host.options().dtype(::tyloi::kUInt8));
            for (int row = 0; row < rows; ++row) {
                const auto* values = host.data_ptr<float>() + row * columns;
                auto* bytes = packed.data_ptr<uint8_t>() + row * row_bytes;
                if (type == GGML_TYPE_Q4_K)
                    quantize_row_q4_K_ref(values, reinterpret_cast<block_q4_K*>(bytes), columns);
                else
                    quantize_row_q8_0_ref(values, reinterpret_cast<block_q8_0*>(bytes), columns);
            }
            auto result = std::make_shared<GgmlQuantizedTensor>();
            result->type = type;
            result->out = rows;
            result->neuron_len = columns;
            result->row_bytes = row_bytes;
            result->packed = packed.to(::tyloi::kCUDA);
            return result;
        };
        const std::array<Tensor, 2> gate_up{make_weight(hidden, input_width, 1), make_weight(hidden, input_width, 2)};
        const auto down = make_weight(input_width, hidden, 3);
        constexpr auto activation = tyloi::ops::MlpActivation::silu_gated;
        auto input = ::tyloi::cuda::empty({tokens, input_width},
                                          ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat32).device(::tyloi::kCPU));
        for (int64_t i = 0; i < input.numel(); ++i)
            input.data_ptr<float>()[i] = float(std::sin(i * .047) * .4);
        auto gpu = input.to(::tyloi::kFloat16).to(::tyloi::kCUDA),
             residual = (input.to(::tyloi::kCUDA) * .25).to(::tyloi::kFloat16);
        const auto fused = [&](const DenseTensor& x, const DenseTensor& skip) {
            return tyloi::ops::Ffn::residual(x, skip, gate_up, down, activation, 0);
        };
        auto expected = acc_cuda(residual, tyloi::ops::Ffn::dense(gpu, gate_up, down, activation, 0).dense())
                            .to(::tyloi::kCPU, ::tyloi::kFloat32);
        auto result = fused(gpu, residual);
        require(result.has_value(), "FFN did not select the residual prefill path");
        auto actual = result->dense().to(::tyloi::kCPU, ::tyloi::kFloat32);
        double error = 0, energy = 0;
        for (int64_t i = 0; i < actual.numel(); ++i) {
            const double a = actual.data_ptr<float>()[i], r = expected.data_ptr<float>()[i];
            error += (a - r) * (a - r);
            energy += r * r;
        }
        require(error < energy * 4e-6 + 1e-12, "fused FFN differs excessively from the ordinary quantized FFN");
        require(!fused(gpu.narrow(0, 0, 4), residual.narrow(0, 0, 4)),
                "MTP small M entered prefill residual projection");
        auto side = tyloi::cuda::stream_from_pool(false, 0);
        {
            tyloi::cuda::StreamGuard use(side);
            tyloi::cuda::Graph graph;
            graph.prepare_memory();
            {
                auto warm = fused(gpu, residual);
                require(warm.has_value(), "residual FFN graph warmup missing");
            }
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(side.stream()));
            graph.capture_begin();
            auto replayed = fused(gpu, residual);
            graph.capture_end();
            require(replayed.has_value(), "residual FFN graph did not capture the fused path");
            for (float value : {.125f, -.75f, 1.5f}) {
                gpu.fill_(value);
                residual.fill_(value * .2f);
                graph.replay();
                auto reference = fused(gpu, residual);
                require(reference.has_value(), "residual FFN reference did not dispatch");
                auto a = replayed->dense().cpu(), r = reference->dense().cpu();
                require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                        "residual FFN graph kept stale inputs or residuals");
            }
        }
        auto corrected = std::make_shared<GgmlQuantizedTensor>(*down);
        corrected->correction.emplace();
        require(!tyloi::ops::Ffn::residual(gpu, residual, gate_up, corrected, activation, 0),
                "projection correction was applied in the wrong residual order");

        const int decode_hidden = 256;
        const std::array<Tensor, 2> decode_gate_up{make_weight(decode_hidden, input_width, 4),
                                                   make_weight(decode_hidden, input_width, 5)};
        const Tensor decode_down = make_weight(input_width, decode_hidden, 6, GGML_TYPE_Q4_K);
        auto skip = residual.narrow(0, 0, 1).reshape({1, 1, input_width});
        auto norm = ::tyloi::cuda::empty({input_width}, gpu.options().dtype(::tyloi::kFloat32));
        norm.fill_(.75);
        const auto decode_rms = [&](const DenseTensor& added, const std::array<Tensor, 2>& weights, double offset) {
            return tyloi::ops::Ffn::residual_rms(skip, added, norm, 1e-5, offset, weights, decode_down, activation, 0);
        };
        const auto reference_rms = [&](const DenseTensor& added, double offset) {
            const auto parts = tyloi::ops::residual_norm(skip, added, norm, 1e-5, offset, false);
            return tyloi::ops::Ffn::residual(tyloi::ops::reshape(parts[1], {1, input_width}),
                                             tyloi::ops::reshape(parts[0], {1, input_width}), decode_gate_up,
                                             decode_down, activation, 0);
        };
        const auto same_rms = [&](const Tensor& fused, const Tensor& separate) {
            const auto actual = fused.dense().cpu();
            const auto expected = separate.dense().cpu();
            require(actual.nbytes() == expected.nbytes() &&
                        std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()) == 0,
                    "fused FFN residual RMS changed the rounded result");
        };
        for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32})
            for (double offset : {0., 1.}) {
                auto added = gpu.narrow(0, 0, 1).reshape({1, 1, input_width}).to(dtype);
                const auto fused = decode_rms(added, decode_gate_up, offset);
                const auto separate = reference_rms(added, offset);
                require(fused && separate, "single-row FFN residual RMS did not dispatch");
                same_rms(*fused, *separate);
            }
        auto correction =
            std::make_shared<GgmlQuantizedTensor>(*decode_gate_up[0].representation<GgmlQuantizedTensor>());
        correction->correction.emplace();
        require(!decode_rms(skip, {Tensor(correction), decode_gate_up[1]}, 0),
                "fused FFN residual RMS bypassed the original-input weight correction");
        {
            tyloi::cuda::StreamGuard use(side);
            auto added = ::tyloi::cuda::empty({1, 1, input_width}, norm.options());
            added.fill_(.5);
            tyloi::cuda::Graph graph;
            graph.prepare_memory();
            require(decode_rms(added, decode_gate_up, 0).has_value(), "FFN residual RMS graph warmup missing");
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(side.stream()));
            graph.capture_begin();
            auto replayed = decode_rms(added, decode_gate_up, 0);
            graph.capture_end();
            require(replayed.has_value(), "FFN residual RMS graph did not capture the fused path");
            for (float value : {.125f, -.75f}) {
                added.fill_(value);
                skip.fill_(value * .2f);
                graph.replay();
                const auto separate = reference_rms(added, 0);
                require(separate.has_value(), "FFN residual RMS reference did not dispatch");
                same_rms(*replayed, *separate);
            }
        }
    }
    std::cout
        << "Prefill residual GEMM independent FP64 reference PASS cases=" << residual_cases
        << "; immutable input, output tails, scratch fallback, FFN Graph replay and correction/small-M fallback PASS"
        << std::endl;
    if (argc == 2 && std::string_view(argv[1]) == "--prefill-residual-check")
        return 0;
    int input_cases = 0;
    for (const auto dtype : {::tyloi::kFloat32, ::tyloi::kFloat16, ::tyloi::kBFloat16})
        for (int width : {17, 257, 2048, 4097, 5120})
            for (double offset : {0., 1.}) {
                const char* phase = "fused RMS preparation";
                try {
                    auto host = ::tyloi::cuda::empty(
                        {2, 257, width}, ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat32).device(::tyloi::kCPU));
                    auto weight = ::tyloi::cuda::empty({width}, host.options());
                    for (int64_t i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = float(std::sin(i * .013) * 3. + std::cos(i * .017));
                    for (int i = 0; i < width; ++i)
                        weight.data_ptr<float>()[i] = float(.7 + .3 * std::cos(i * .037));
                    auto input = host.to(dtype).to(::tyloi::kCUDA), norm = weight.to(::tyloi::kCUDA);
                    ::tyloi::DenseTensor normalized, packed, exponents;
                    auto scope = GgufPrefillInputScope::prepare_rms(input, norm, 1e-6, offset, normalized);
                    if (!tyloi::cuda::gguf::rms_prefill_available(514, width, 0)) {
                        require(!scope && !normalized.defined(), "RMS resource fallback materialized an unused input");
                        continue;
                    }
                    require(bool(scope) && normalized.sizes() == input.sizes(), "prefill RMS input was not prepared");
                    require(GgufPrefillInputScope::lookup(normalized, packed, exponents),
                            "prefill RMS packet was not reused");
                    phase = "standalone RMS and packet";
                    auto reference =
                        rms_norm_offset_cuda(input.reshape({514, width}), norm, 1e-6, offset).reshape_as(input);
                    auto expected_pack = ::tyloi::cuda::empty_like(packed),
                         expected_exp = ::tyloi::cuda::empty_like(exponents);
                    tyloi::cuda::gguf::pack_scaled_f16_unit(reference.data_ptr<float>(), expected_pack.data_ptr(),
                                                            expected_exp.data_ptr<int32_t>(), 514, width,
                                                            stream.stream());
                    for (auto pair : {std::pair{normalized, reference}, std::pair{packed, expected_pack},
                                      std::pair{exponents, expected_exp}}) {
                        auto a = pair.first.to(::tyloi::kCPU), r = pair.second.to(::tyloi::kCPU);
                        require(a.nbytes() == r.nbytes() && std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                                "fused RMS/scaled-F16 packet changed ordinary arithmetic");
                    }
                    phase = "cross-stream packet";
                    auto branch = tyloi::cuda::stream_from_pool(false, 0);
                    {
                        tyloi::cuda::StreamGuard use(branch);
                        ::tyloi::DenseTensor shared, scales;
                        require(GgufPrefillInputScope::lookup(normalized, shared, scales),
                                "fused RMS packet could not cross streams");
                        auto a = shared.to(::tyloi::kCPU), r = expected_pack.to(::tyloi::kCPU);
                        require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                                "cross-stream RMS packet raced its producer");
                    }
                    scope.reset();
                    require(!GgufPrefillInputScope::lookup(normalized, packed, exponents),
                            "released RMS packet remained visible");
                    ++input_cases;
                } catch (const std::exception& error) {
                    throw std::runtime_error(std::string(phase) + " width=" + std::to_string(width) +
                                             " offset=" + std::to_string(offset) +
                                             " dtype=" + std::to_string(int(dtype)) + ": " + error.what());
                }
            }
    {
        auto input =
            ::tyloi::cuda::ones({3, 2048}, ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat16).device(::tyloi::kCUDA));
        auto weight = ::tyloi::cuda::ones({2048}, input.options().dtype(::tyloi::kFloat32));
        ::tyloi::DenseTensor normalized;
        require(!GgufPrefillInputScope::prepare_rms(input, weight, 1e-6, 0, normalized) && !normalized.defined(),
                "small-M path prepared an unused prefill packet");
        const std::array<Tensor, 1> dense{::tyloi::cuda::ones({3, 2048}, input.options())};
        auto large = ::tyloi::cuda::ones({512, 2048}, input.options());
        Tensor normalized_group;
        require(tyloi::ops::project_group_rms(large, weight, dense, 1e-6, 0, normalized_group).empty() &&
                    !normalized_group,
                "dense projection prepared an unused GGUF packet");
        require(!tyloi::cuda::gguf::rms_prefill_available(512, INT_MAX, 0),
                "impossible RMS shared memory request was accepted");
    }
    {
        auto graph_stream = tyloi::cuda::stream_from_pool(false, 0);
        tyloi::cuda::StreamGuard use(graph_stream);
        auto input =
            ::tyloi::cuda::ones({512, 257}, ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat32).device(::tyloi::kCUDA));
        auto weight = ::tyloi::cuda::ones({257}, input.options());
        ::tyloi::DenseTensor normalized, packed, exponents;
        tyloi::cuda::Graph graph;
        graph.prepare_memory();
        {
            auto warm = GgufPrefillInputScope::prepare_rms(input, weight, 1e-6, 1, normalized);
            require(bool(warm), "graph RMS warmup missing");
        }
        normalized = {};
        auto graph_check = [](cudaError_t e, const char* phase) {
            if (e != cudaSuccess)
                throw std::runtime_error(std::string(phase) + ": " + cudaGetErrorString(e));
        };
        graph_check(cudaStreamSynchronize(graph_stream.stream()), "RMS graph warmup sync");
        graph.capture_begin();
        try {
            auto scope = GgufPrefillInputScope::prepare_rms(input, weight, 1e-6, 1, normalized);
            require(bool(scope) && GgufPrefillInputScope::lookup(normalized, packed, exponents),
                    "graph RMS packet missing");
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("RMS capture producer: ") + e.what());
        }
        graph.capture_end();
        for (float value : {.125f, -.375f, 1.5f}) {
            input.fill_(value);
            graph.replay();
            auto reference = rms_norm_offset_cuda(input, weight, 1e-6, 1);
            auto expected_pack = ::tyloi::cuda::empty_like(packed), expected_exp = ::tyloi::cuda::empty_like(exponents);
            tyloi::cuda::gguf::pack_scaled_f16_unit(reference.data_ptr<float>(), expected_pack.data_ptr(),
                                                    expected_exp.data_ptr<int32_t>(), 512, 257, graph_stream.stream());
            for (auto pair : {std::pair{normalized, reference}, std::pair{packed, expected_pack},
                              std::pair{exponents, expected_exp}}) {
                auto a = pair.first.to(::tyloi::kCPU), r = pair.second.to(::tyloi::kCPU);
                require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                        "RMS Graph replay kept stale input data or scales");
            }
        }
    }
    std::cout << "Prefill RMS/scaled input exact checks PASS cases=" << input_cases
              << "; cross-stream reuse and small-M fallback PASS" << std::endl;
    std::cout << "Prefill RMS changing-input Graph replay, dense projection fallback and resource checks PASS"
              << std::endl;
    if (argc == 2 && std::string_view(argv[1]) == "--rms-input-check")
        return 0;
    int cases = 0, skipped = 0;
    double worst = 0;
    for (int heads : {3, 7, 48})
        for (int width : {17, 32, 64, 128, 192, 320})
            for (bool silu : {false, true}) {
                const int batch = 2, tokens = 19, cols = heads * width, stride = cols + 11;
                auto x = ::tyloi::cuda::empty({batch, heads, tokens, width},
                                              ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat32).device(::tyloi::kCPU));
                auto g = ::tyloi::cuda::empty({batch, tokens, stride}, x.options());
                auto norm = ::tyloi::cuda::empty({width}, x.options());
                for (int64_t i = 0; i < x.numel(); ++i)
                    x.data_ptr<float>()[i] = float(std::sin(i * .017) * 3 + std::cos(i * .13));
                for (int64_t i = 0; i < g.numel(); ++i)
                    g.data_ptr<float>()[i] = float(4 * std::sin(i * .023));
                for (int i = 0; i < width; ++i)
                    norm.data_ptr<float>()[i] = float(.7 + .5 * std::cos(i * .31));
                for (int h = 0; h < heads; ++h)
                    for (int d = 0; d < width; ++d)
                        x.data_ptr<float>()[h * tokens * width + d] = 0;
                auto gpu = x.to(::tyloi::kCUDA), gate = g.to(::tyloi::kCUDA).narrow(2, 0, cols),
                     weight = norm.to(::tyloi::kCUDA);
                auto packed = ::tyloi::cuda::empty({batch * tokens, cols}, gpu.options().dtype(::tyloi::kFloat16));
                auto exp = ::tyloi::cuda::empty({batch * tokens}, gpu.options().dtype(::tyloi::kInt32));
                if (!tyloi::cuda::gguf::rms_gated_prefill_available(cols, 0)) {
                    ++skipped;
                    continue;
                }
                tyloi::cuda::gguf::pack_rms_gated_prefill(gpu.data_ptr<float>(), gate.data_ptr<float>(),
                                                          weight.data_ptr<float>(), batch, heads, tokens, width,
                                                          gate.stride(0), gate.stride(1), 1e-5f, silu,
                                                          packed.data_ptr(), exp.data_ptr<int32_t>(), stream.stream());
                auto normalized = rms_norm_cuda(gpu.reshape({-1, width}), weight, 1e-5)
                                      .reshape_as(gpu)
                                      .transpose(1, 2)
                                      .contiguous()
                                      .reshape({batch * tokens, cols});
                auto gated = ::tyloi::cuda::empty_like(normalized);
                auto reference = ::tyloi::cuda::empty_like(packed), reference_exp = ::tyloi::cuda::empty_like(exp);
                auto contiguous_gate = gate.contiguous();
                tyloi::cuda::activation_raw::gated_input(normalized.data_ptr(), contiguous_gate.data_ptr(), false,
                                                         normalized.numel(), silu, gated.data_ptr(), stream.stream());
                tyloi::cuda::gguf::pack_scaled_f16_unit(gated.data_ptr<float>(), reference.data_ptr(),
                                                        reference_exp.data_ptr<int32_t>(), batch * tokens, cols,
                                                        stream.stream());
                if (width % 32 == 0) {
                    auto q8 = ::tyloi::cuda::empty({int64_t(batch * tokens * tyloi::cuda::gguf::q8_row_bytes(cols))},
                                                   gpu.options().dtype(::tyloi::kUInt8)),
                         expected = ::tyloi::cuda::empty_like(q8);
                    tyloi::cuda::gguf::quantize_rms_gated_input(
                        gpu.data_ptr<float>(), gate.data_ptr<float>(), weight.data_ptr<float>(), batch, heads, tokens,
                        width, gate.stride(0), gate.stride(1), 1e-5f, silu, q8.data_ptr(), stream.stream());
                    tyloi::cuda::gguf::quantize_input(gated.data_ptr<float>(), batch * tokens, cols,
                                                      expected.data_ptr(), stream.stream());
                    auto a = q8.to(::tyloi::kCPU), r = expected.to(::tyloi::kCPU);
                    require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                            "Sigmoid/SiLU RMS Q8 packet differs from reference");
                }
                auto packed_cpu = packed.to(::tyloi::kCPU), reference_cpu = reference.to(::tyloi::kCPU),
                     reference_exp_cpu = reference_exp.to(::tyloi::kCPU);
                auto actual = packed.to(::tyloi::kFloat32).to(::tyloi::kCPU), exps = exp.to(::tyloi::kCPU);
                require(std::memcmp(packed_cpu.data_ptr(), reference_cpu.data_ptr(), packed_cpu.nbytes()) == 0 &&
                            std::memcmp(exps.data_ptr(), reference_exp_cpu.data_ptr(), exps.nbytes()) == 0,
                        "fused prefill differs from ordinary RMS/layout/gate/scale arithmetic");
                double error = 0, energy = 0, maxerr = 0, peak = 0;
                // Restore a scaled gate at consumption and preserve every FP32 operation
                // used by the ordinary gate path, including padded batch/token strides.
                auto gate_half = g.to(::tyloi::kFloat16), decoded_gate = gate_half.to(::tyloi::kFloat32);
                auto gr = ::tyloi::cuda::empty({batch * tokens}, x.options().dtype(::tyloi::kInt32));
                auto gc = ::tyloi::cuda::empty({cols}, gr.options());
                for (int r = 0; r < batch * tokens; ++r)
                    gr.data_ptr<int32_t>()[r] = r % 5 - 2;
                for (int c = 0; c < cols; ++c)
                    gc.data_ptr<int32_t>()[c] = c % 7 - 3;
                for (int r = 0; r < batch * tokens; ++r)
                    for (int c = 0; c < cols; ++c)
                        decoded_gate.data_ptr<float>()[r * stride + c] =
                            std::ldexp(decoded_gate.data_ptr<float>()[r * stride + c],
                                       gr.data_ptr<int32_t>()[r] + gc.data_ptr<int32_t>()[c]);
                auto encoded_gpu = gate_half.to(::tyloi::kCUDA), decoded_gpu = decoded_gate.to(::tyloi::kCUDA);
                auto gr_gpu = gr.to(::tyloi::kCUDA), gc_gpu = gc.to(::tyloi::kCUDA);
                tyloi::cuda::gguf::pack_rms_gated_prefill(gpu.data_ptr<float>(), decoded_gpu.data_ptr<float>(),
                                                          weight.data_ptr<float>(), batch, heads, tokens, width,
                                                          tokens * stride, stride, 1e-5f, silu, reference.data_ptr(),
                                                          reference_exp.data_ptr<int32_t>(), stream.stream());
                tyloi::cuda::gguf::pack_rms_scaled_gate_prefill(
                    gpu.data_ptr<float>(), encoded_gpu.data_ptr(), weight.data_ptr<float>(), gr_gpu.data_ptr<int32_t>(),
                    gc_gpu.data_ptr<int32_t>(), batch, heads, tokens, width, tokens * stride, stride, 1e-5f, silu,
                    packed.data_ptr(), exp.data_ptr<int32_t>(), stream.stream());
                auto encoded_result = packed.to(::tyloi::kCPU), decoded_result = reference.to(::tyloi::kCPU);
                auto encoded_exp = exp.to(::tyloi::kCPU), decoded_exp = reference_exp.to(::tyloi::kCPU);
                require(std::memcmp(encoded_result.data_ptr(), decoded_result.data_ptr(), encoded_result.nbytes()) ==
                                0 &&
                            std::memcmp(encoded_exp.data_ptr(), decoded_exp.data_ptr(), encoded_exp.nbytes()) == 0,
                        "scaled gate consumption changed RMS/gate/scale arithmetic");
                for (int b = 0; b < batch; ++b)
                    for (int t = 0; t < tokens; ++t)
                        for (int h = 0; h < heads; ++h) {
                            double square = 0;
                            for (int d = 0; d < width; ++d) {
                                const double v = x.data_ptr<float>()[((b * heads + h) * tokens + t) * width + d];
                                square += v * v;
                            }
                            const double inv = 1 / std::sqrt(square / width + 1e-5);
                            for (int d = 0; d < width; ++d) {
                                const int col = h * width + d, row = b * tokens + t;
                                const double gv = g.data_ptr<float>()[row * stride + col];
                                const double expected =
                                    x.data_ptr<float>()[((b * heads + h) * tokens + t) * width + d] * inv *
                                    norm.data_ptr<float>()[d] * (silu ? gv : 1) / (1 + std::exp(-gv));
                                const double got = std::ldexp(double(actual.data_ptr<float>()[row * cols + col]),
                                                              exps.data_ptr<int32_t>()[row]);
                                error += (got - expected) * (got - expected);
                                energy += expected * expected;
                                maxerr = std::max(maxerr, std::abs(got - expected));
                                peak = std::max(peak, std::abs(expected));
                            }
                        }
                const double relative = std::sqrt(error / std::max(energy, 1e-30));
                worst = std::max(worst, relative);
                require(relative < .0005 && maxerr < std::max(.0006 * peak, 1e-7),
                        "fused RMS/layout/gate/scale result differs from analytic reference");
                ++cases;
            }
    auto x =
        ::tyloi::cuda::empty({2, 512, 127}, ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat32).device(::tyloi::kCUDA));
    x.fill_(.375);
    ::tyloi::DenseTensor half, exp;
    {
        GgufPrefillInputScope scope(x);
        require(GgufPrefillInputScope::lookup(x, half, exp), "scaled group input was not shared");
        auto y = ::tyloi::cuda::empty_like(x);
        y.fill_(.75);
        {
            GgufPrefillInputScope nested(y);
            require(!GgufPrefillInputScope::lookup(x, half, exp), "nested scope incorrectly matched an older tensor");
            require(GgufPrefillInputScope::lookup(y, half, exp), "nested input was not prepared");
        }
        require(GgufPrefillInputScope::lookup(x, half, exp), "nested scope did not restore its parent");
        const auto other = tyloi::cuda::stream_from_pool(false, 0);
        {
            tyloi::cuda::StreamGuard use(other);
            require(GgufPrefillInputScope::lookup(x, half, exp), "cross-stream reuse failed");
            auto actual = half.to(::tyloi::kFloat32).to(::tyloi::kCPU), exps = exp.to(::tyloi::kCPU);
            for (int64_t i = 0; i < actual.numel(); ++i)
                require(std::ldexp(actual.data_ptr<float>()[i], exps.data_ptr<int32_t>()[i / 127]) == .375f,
                        "shared input changed values");
        }
    }
    require(!GgufPrefillInputScope::lookup(x, half, exp), "destroyed scope remained visible");
    if (!elementwise_only)
        for (int columns : {128, 256})
            for (int rows : {9, 33}) {
                auto weights = ::tyloi::cuda::empty(
                    {rows, columns}, ::tyloi::TensorOptions{}.device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
                for (int64_t i = 0; i < weights.numel(); ++i)
                    weights.data_ptr<float>()[i] = float(std::sin(i * .013) * .4);
                const auto row_bytes = ggml_row_size(GGML_TYPE_Q8_0, columns);
                auto bytes =
                    ::tyloi::cuda::empty({int64_t(rows * row_bytes)}, weights.options().dtype(::tyloi::kUInt8));
                for (int row = 0; row < rows; ++row)
                    quantize_row_q8_0_ref(weights.data_ptr<float>() + row * columns,
                                          reinterpret_cast<block_q8_0*>(bytes.data_ptr<uint8_t>() + row * row_bytes),
                                          columns);
                GgmlQuantizedTensor w;
                w.type = GGML_TYPE_Q8_0;
                w.out = rows;
                w.neuron_len = columns;
                w.row_bytes = row_bytes;
                w.packed = bytes.to(::tyloi::kCUDA);
                auto values = ::tyloi::cuda::empty({512, columns}, weights.options());
                for (int64_t i = 0; i < values.numel(); ++i)
                    values.data_ptr<float>()[i] = float(std::cos(i * .071) * 3.);
                auto input = values.to(::tyloi::kCUDA);
                GgufPrefillInputScope scope(input);
                const auto product = gguf_prefill_product(w, input);
                require(product.defined(), "normalized FP16 prefill product missing");
                const auto raw = product.values.to(::tyloi::kCPU, ::tyloi::kFloat32),
                           re = product.row_exponents.to(::tyloi::kCPU),
                           ce = product.column_exponents.to(::tyloi::kCPU);
                const auto reference = tyloi::cuda::gguf::project(w, input).to(::tyloi::kCPU, ::tyloi::kFloat32);
                for (int64_t i = 0; i < reference.numel(); ++i)
                    require(std::ldexp(raw.data_ptr<float>()[i],
                                       re.data_ptr<int32_t>()[i / rows] + ce.data_ptr<int32_t>()[i % rows]) ==
                                reference.data_ptr<float>()[i],
                            "scaled GEMM product reconstruction changed values");
                auto attended = input.reshape({1, 512, 4, columns / 4}).permute({0, 2, 1, 3}).contiguous();
                auto norm = ::tyloi::cuda::empty({columns / 4}, input.options());
                norm.fill_(.75);
                GgufPrefillProduct scaled_gate{input.to(::tyloi::kFloat16),
                                               ::tyloi::cuda::zeros({512}, input.options().dtype(::tyloi::kInt32)),
                                               ::tyloi::cuda::zeros({columns}, input.options().dtype(::tyloi::kInt32))};
                auto restored_gate = gguf_prefill_materialize(scaled_gate).reshape({1, 512, columns});
                for (bool silu : {false, true}) {
                    auto direct = gguf_rms_gated_product(w, attended, scaled_gate, norm, 1e-5, silu);
                    auto restored = gguf_rms_gated_product(w, attended, restored_gate, norm, 1e-5, silu);
                    require(direct.defined() && restored.defined(), "scaled gate product did not dispatch");
                    for (auto pair : {std::pair{direct.values, restored.values},
                                      std::pair{direct.row_exponents, restored.row_exponents},
                                      std::pair{direct.column_exponents, restored.column_exponents}}) {
                        auto a = pair.first.cpu(), b = pair.second.cpu();
                        require(std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0,
                                "scaled gate projection changed product values or exponents");
                    }
                }
            }
    for (int columns : {17, 127, 2048, 4096, 4097, 5120})
        for (float offset : {0.f, 1.f}) {
            const int tokens = 3;
            auto host = ::tyloi::cuda::empty({tokens, columns},
                                             ::tyloi::TensorOptions{}.dtype(::tyloi::kFloat32).device(::tyloi::kCPU));
            auto residual = ::tyloi::cuda::empty_like(host), weight = ::tyloi::cuda::empty({columns}, host.options());
            auto re = ::tyloi::cuda::empty({tokens}, host.options().dtype(::tyloi::kInt32)),
                 ce = ::tyloi::cuda::empty({columns}, re.options());
            for (int r = 0; r < tokens; ++r)
                re.data_ptr<int32_t>()[r] = r - 1;
            for (int c = 0; c < columns; ++c) {
                ce.data_ptr<int32_t>()[c] = (c % 7) - 3;
                weight.data_ptr<float>()[c] = float(std::cos(c * .17) * .4);
            }
            for (int64_t i = 0; i < host.numel(); ++i) {
                host.data_ptr<float>()[i] = float(std::sin(i * .03) * .2);
                residual.data_ptr<float>()[i] = float(std::cos(i * .07) * .3);
            }
            auto raw = host.to(::tyloi::kFloat16);
            auto restored = raw.to(::tyloi::kFloat32);
            for (int64_t i = 0; i < host.numel(); ++i)
                restored.data_ptr<float>()[i] =
                    std::ldexp(restored.data_ptr<float>()[i],
                               re.data_ptr<int32_t>()[i / columns] + ce.data_ptr<int32_t>()[i % columns]);
            const GgufPrefillProduct product{raw.to(::tyloi::kCUDA), re.to(::tyloi::kCUDA), ce.to(::tyloi::kCUDA)};
            auto gpu_residual = residual.to(::tyloi::kFloat16).to(::tyloi::kCUDA),
                 gpu_weight = weight.to(::tyloi::kCUDA);
            const auto expected =
                acc_rms_norm_f16_cuda(gpu_residual, restored.to(::tyloi::kCUDA), gpu_weight, 1e-5, offset);
            const auto actual = gguf_prefill_acc_rms(product, gpu_residual, gpu_weight, 1e-5, offset);
            for (int i = 0; i < 2; ++i) {
                auto a = actual[i].to(::tyloi::kCPU), r = expected[i].to(::tyloi::kCPU);
                require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                        "fused product restoration/residual/RMS changed FP16 rounding or reduction");
            }
        }
    TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << "Fused prefill RMS/layout/Sigmoid/SiLU/scale PASS cases=" << cases << " resource_skips=" << skipped
              << " worst_relative=" << worst << "; nested and cross-stream input sharing PASS\n";
    std::cout << "Scaled GEMM and fused restore/residual/RMS exact checks PASS" << std::endl;
    std::cout << "Scaled Sigmoid/SiLU gate restoration, padded strides and projected product exact checks PASS"
              << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
