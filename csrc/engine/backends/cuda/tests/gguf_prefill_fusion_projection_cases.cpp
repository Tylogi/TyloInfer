#include "gguf_prefill_fusion_cases.h"
#include "engine/backends/cuda/kernels/moe/routed_snapshot.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/models/qwen35/batch.h"
#include "engine/generation/sequence.h"
#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/weights/loader.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <cmath>

using tyloi::encoding::GgmlQuantizedTensor;
using tyloi::tensor::DenseTensor;

namespace gguf_prefill {
void check_joint_batch_growth() {
    using namespace tyloi;
    using namespace tyloi::models;
    const tyloi::tensor::Device gpu{tyloi::tensor::DeviceType::cuda, mfq_current_cuda_device()};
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
        const auto expected = state::kv_bytes(1, 1, 1024, 64, false, tyloi::tensor::kFloat16, {});
        require(growth.size() == 1 && growth[0] == std::pair{gpu, expected},
                "simultaneous decode page growth did not reserve exactly one physical chunk");
        const std::array prompt_spans{BatchGrowthRow{first.get(), 1}, BatchGrowthRow{second.get(), 1}};
        require(batch.step_growth(prompt_spans, {}) == growth,
                "packed prefill did not share the decode page growth estimate");
        const auto host_ids =
            ops::zeros({1, 2}, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kInt64).device(tyloi::tensor::kCPU));
        const std::array verification{BatchGrowthRow{first.get(), 2, &host_ids, 1},
                                      BatchGrowthRow{second.get(), 2, &host_ids, 1}};
        const auto target = batch.step_growth(verification, {});
        const auto scratch = state::kv_bytes(1, 1, 514, 64, false, tyloi::tensor::kFloat16, {}) +
                             state::kv_bytes(1, 1, right_position + 2, 64, false, tyloi::tensor::kFloat16, {});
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
    input.ids = ops::zeros({1, tokens},
                           tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kInt64).device(tyloi::tensor::kCPU));
    input.bidirectional_prefix = tokens;
    const auto retained = request->growth(input, {});
    input.discard_history = true;
    const auto temporary = request->growth(input, {});
    input.bidirectional_prefix = tokens - 1;
    const auto prefix_and_suffix = request->growth(input, {});
    const auto full_kv = state::kv_bytes(1, 1, 2048, 64, false, tyloi::tensor::kFloat16, {});
    const auto layer_kv = state::kv_bytes(1, 1, tokens, 64, false, tyloi::tensor::kFloat16, {});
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
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    int can_map = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device.index));
    if (!can_map)
        return;
    const auto context = cuda::default_context(device.index);
    const auto prior_limit = context->memory_stats().limit;
    const auto cpu = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU);
    const auto gpu = cpu.device(device);
    constexpr int columns = 1024, rows = 4096;
    auto weight = std::make_shared<tyloi::encoding::GgmlQuantizedTensor>();
    weight->type = GGML_TYPE_Q4_0;
    weight->out = rows;
    weight->neuron_len = columns;
    weight->row_bytes = ggml_row_size(weight->type, columns);
    const auto bytes = rows * weight->row_bytes;
    auto encoded = cuda::empty({static_cast<std::int64_t>(bytes)}, cpu.dtype(tyloi::tensor::kUInt8));
    std::vector<float> values(columns, .125f);
    for (int row = 0; row < rows; ++row)
        quantize_row_q4_0_ref(values.data(),
                              reinterpret_cast<block_q4_0*>(encoded.data_ptr<std::byte>() + row * weight->row_bytes),
                              columns);
    weight->packed = encoded.to(device);

    auto projections = std::make_shared<weights::DenseProjections>();
    projections->down = std::move(weight);
    Residency cache;
    cache.register_dense(projections);
    const auto input = cuda::full({1, columns}, .25f, gpu.dtype(tyloi::tensor::kFloat16));
    const auto forward = [&] {
        return ops::linear(input, projections->down).dense().to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
    };
    const auto reference = forward();
    context->reclaim_idle_memory();
    try {
        const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
        const auto limited = live + bytes / 2;
        context->set_memory_limit(limited);
        cache.borrow_dense(device, context->available_memory() + bytes / 2, 0, [](std::size_t) {});
        require(cache.has_borrowed_dense(), "dense projection did not lend its device backing");
        require(cache.borrowed_dense_bytes(device) == std::size_t(bytes) &&
                    cache.borrowed_dense_bytes(tyloi::tensor::Device(tyloi::tensor::kCPU)) == 0,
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
            auto workspace = cuda::empty({static_cast<std::int64_t>(reserve)}, gpu.dtype(tyloi::tensor::kUInt8));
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
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    const auto host = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU);
    const auto gpu = host.device(device);
    constexpr int rows = 16;
    const auto stream = cuda::current_stream(device.index).stream();
    for (const int columns : {256, 4096}) {
        tyloi::encoding::GgmlQuantizedTensor weight;
        weight.type = GGML_TYPE_Q4_0;
        weight.out = rows;
        weight.neuron_len = columns;
        weight.row_bytes = ggml_row_size(weight.type, columns);
        auto encoded =
            cuda::empty({static_cast<std::int64_t>(rows * weight.row_bytes)}, host.dtype(tyloi::tensor::kUInt8));
        std::vector<float> row(columns, 0.125f);
        for (int i = 0; i < rows; ++i)
            quantize_row_q4_0_ref(row.data(),
                                  reinterpret_cast<block_q4_0*>(encoded.data_ptr<std::byte>() + i * weight.row_bytes),
                                  columns);
        weight.packed = encoded.to(device);

        const auto address = reinterpret_cast<std::intptr_t>(weight.packed.data_ptr());
        const auto tables = cuda::tensor(std::vector<std::int64_t>{address, address}, gpu.dtype(tyloi::tensor::kInt64));
        const auto ids = cuda::tensor(std::vector<std::int64_t>{0, 1}, gpu.dtype(tyloi::tensor::kInt64));
        const auto input = cuda::full({1, columns}, 0.25, gpu.dtype(tyloi::tensor::kFloat16));
        const auto activation = gguf::prepare_indexed_input(weight, input);
        auto reference = cuda::empty({2, rows}, gpu.dtype(tyloi::tensor::kFloat32));
        auto actual = cuda::full({2, rows}, -1, gpu.dtype(tyloi::tensor::kFloat32));
        std::array<gguf::RouteGroup, 2> partition{};
        partition[0].count = 1;
        partition[1].expert = 1;
        partition[1].slots[0] = 1;
        partition[1].count = 1;
        auto groups = cuda::empty({static_cast<std::int64_t>(sizeof(partition))}, host.dtype(tyloi::tensor::kUInt8));
        std::memcpy(groups.data_ptr(), partition.data(), sizeof(partition));
        groups = groups.to(device);
        const auto project = [&](const gguf::RouteGroup* selected, tyloi::tensor::DenseTensor& output) {
            gguf::grouped_routed_matvec_q8(weight.type, tables.data_ptr<std::uint64_t>(), weight.row_bytes, 2, rows,
                                           columns, ids.data_ptr<std::int64_t>(), selected, 1, 2, activation.data_ptr(),
                                           false, output.data_ptr<float>(), stream, true);
        };
        project(nullptr, reference);
        project(groups.data_ptr<gguf::RouteGroup>(), actual);
        const auto result = actual.to(tyloi::tensor::kCPU);
        const auto expected = reference.to(tyloi::tensor::kCPU);
        for (int i = 0; i < rows; ++i) {
            require(result.data_ptr<float>()[i] == -1, "single-row partition rewrote an unselected route");
            require(result.data_ptr<float>()[rows + i] == expected.data_ptr<float>()[rows + i],
                    "single-row partition changed the original route result");
        }

        const auto all_ids = cuda::tensor(std::vector<std::int64_t>{0, 1, -1}, gpu.dtype(tyloi::tensor::kInt64));
        const auto mapped = cuda::tensor(std::vector<std::int64_t>(6, address), gpu.dtype(tyloi::tensor::kInt64));
        auto resident = mapped.clone();
        auto ready = cuda::zeros({2}, gpu.dtype(tyloi::tensor::kUInt8));
        ready.select(0, 1).fill_(1);
        auto groups_a = cuda::empty({4 * sizeof(gguf::RouteGroup)}, gpu.dtype(tyloi::tensor::kUInt8));
        auto groups_b = cuda::empty_like(groups_a);
        auto masks = cuda::empty({2}, gpu.dtype(tyloi::tensor::kInt32));
        tyloi::cuda::split_resident_routes_m1(
            mapped.data_ptr<std::uint64_t>(), ready.data_ptr<std::uint8_t>(), resident.data_ptr<std::uint64_t>(),
            all_ids.data_ptr<std::int64_t>(), 3, 2, groups_a.data_ptr<gguf::RouteGroup>(),
            groups_b.data_ptr<gguf::RouteGroup>(), static_cast<std::uint32_t*>(masks.data_ptr()), stream);
        auto initialized = cuda::full({3, rows}, -1, gpu.dtype(tyloi::tensor::kFloat32));
        gguf::grouped_routed_matvec_q8(weight.type, resident.data_ptr<std::uint64_t>(), weight.row_bytes, 2, rows,
                                       columns, all_ids.data_ptr<std::int64_t>(), nullptr, 1, 3, activation.data_ptr(),
                                       false, initialized.data_ptr<float>(), stream, false);
        const auto fresh = initialized.to(tyloi::tensor::kCPU);
        for (int i = 0; i < rows; ++i) {
            require(fresh.data_ptr<float>()[i] == 0, "a streamed route kept its stale resident address");
            require(fresh.data_ptr<float>()[rows + i] == expected.data_ptr<float>()[rows + i],
                    "resident Down initialization changed a valid route");
            require(fresh.data_ptr<float>()[2 * rows + i] == 0, "an invalid route left uninitialized output");
        }
    }
}
} // namespace gguf_prefill
