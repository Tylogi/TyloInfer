#include "gguf_prefill_fusion_cases.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/working_set.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/kernels/projection/gguf/mmq/mmq.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/generation/sequence.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <cmath>
#include <iostream>
#include <stdexcept>

using tyloi::DenseTensor;
using tyloi::Tensor;
using tyloi::cuda::gguf::GgufPrefillInputScope;

namespace gguf_prefill {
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
} // namespace gguf_prefill
