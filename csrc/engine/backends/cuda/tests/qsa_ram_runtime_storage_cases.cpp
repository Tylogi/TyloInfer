#include "qsa_ram_runtime_cases.h"
#include "tensor_comparison.h"
#include "engine/ops/host_attention.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/ops/attention/kv/quantization.h"
#include "engine/state/kv/offload.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace qsa_ram_runtime {

void cpu_indexer_prefill() {
    constexpr int history = 2049, rows = 48, heads = 4, kv_heads = 1;
    constexpr int width = 64, index_width = 16, budget = 32, index_heads = 1;
    constexpr int capacity = history + rows;
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    const auto pool = [](const auto& raw, const auto&) { return raw.slice(1, 0, raw.size(1), 4).contiguous(); };
    tyloi::cuda::QsaTqCache reference(capacity, heads, kv_heads, width, index_heads, index_width, budget, f, false, 8,
                                      {}, true);

    std::vector<float> indexed(history * index_width), values(history * width);
    for (int row = 0; row < budget; ++row) {
        indexed[row * index_width] = 2.f;
        indexed[(row + budget) * index_width + 1] = 2.f;
        for (int column = 0; column < width; ++column) {
            values[row * width + column] = .25f;
            values[(row + budget) * width + column] = -.25f;
        }
    }
    {
        auto query = tyloi::cuda::zeros({1, heads, history, width}, f);
        auto keys = tyloi::cuda::zeros({1, history, kv_heads, width}, f);
        auto index_query = tyloi::cuda::zeros({1, history, index_heads, index_width}, f);
        auto raw = tyloi::cuda::tensor(indexed, f).reshape({1, history, index_width});
        auto positions = tyloi::cuda::arange(history, f.dtype(tyloi::tensor::kInt64)).reshape({1, history});
        auto value = tyloi::cuda::tensor(values, f).reshape(keys.sizes());
        reference.forward(query, keys, value, index_query, raw, positions, pool, true);
        reference.wait();
    }
    const auto prefix = reference.capture_session(history);
    const auto cache = std::make_shared<tyloi::cuda::QsaTqCache>(capacity, heads, kv_heads, width, index_heads,
                                                                 index_width, budget, f, false, 8, std::string{}, true);
    auto& actual = *cache;
    const auto index_bytes = std::size_t((capacity + 3) / 4) * (index_width + 2) * sizeof(std::int16_t);
    actual.restore_session(*prefix, false);
    const auto restore_growth = actual.fresh_session_growth();
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    tyloi::cuda::KvMemoryManager placement;
    const auto slot = placement.register_compact_index(device, index_bytes);
    slot->cache = cache;
    if (placement.spill_compact_indexes(device, index_bytes) != index_bytes)
        throw std::runtime_error("KV manager did not release the registered Indexer capacity");
    for (const auto& [name, bytes] : placement.metrics()) {
        if ((name == "kv_memory_gpu_bytes" && bytes != 0) || (name == "qsa_indexer_ram_bytes" && bytes != index_bytes))
            throw std::runtime_error("Indexer relocation was counted in the wrong tier");
    }
    if (reference.host_indexer_bytes() || actual.host_indexer_bytes() != index_bytes)
        throw std::runtime_error("QSA prefill test did not separate CPU and CUDA Indexer storage");
    if (actual.fresh_session_growth() != restore_growth)
        throw std::runtime_error("QSA restore lost the original device allocation requirement");

    std::vector<float> probes(rows * index_width);
    for (int row = 0; row < rows; ++row)
        probes[row * index_width + row % 2] = 1.f;
    const auto query = tyloi::cuda::zeros({1, heads, rows, width}, f);
    const auto kv = tyloi::cuda::zeros({1, rows, kv_heads, width}, f);
    const auto index_query = tyloi::cuda::tensor(probes, f).reshape({1, rows, index_heads, index_width});
    const auto raw = tyloi::cuda::zeros({1, rows, index_width}, f);
    const auto positions = tyloi::cuda::arange(history, capacity, f.dtype(tyloi::tensor::kInt64)).reshape({1, rows});
    const auto run = [&](tyloi::cuda::QsaTqCache& cache) {
        auto output =
            cache.forward(query, kv, kv, index_query, raw, positions, pool, false).to(tyloi::tensor::kCPU).contiguous();
        cache.wait();
        return output.reshape({rows, heads * width});
    };
    const auto expected = run(reference);
    const auto result = run(actual);
    for (int row = 0; row < rows; ++row) {
        const float sign = row % 2 == 0 ? 1.f : -1.f;
        for (int column = 0; column < heads * width; ++column) {
            const auto offset = row * heads * width + column;
            const auto a = result.data_ptr<float>()[offset], b = expected.data_ptr<float>()[offset];
            if (!(sign * a > .15f && std::abs(a - b) < 2e-4f))
                throw std::runtime_error("RAM Indexer prefill selected the wrong blocks at query " +
                                         std::to_string(row));
        }
    }
    if (actual.host_indexer_bytes() != index_bytes || actual.position() != capacity)
        throw std::runtime_error("QSA prefill failed to retain the host Indexer or commit the token range");
    actual.truncate(history);
    actual.relocate_indexer(false);
    const auto round_trip = run(actual);
    if (actual.host_indexer_bytes() || actual.position() != capacity ||
        std::memcmp(expected.data_ptr(), round_trip.data_ptr(), expected.nbytes()))
        throw std::runtime_error("Round-trip QSA Indexer relocation changed the CUDA result");
    std::cout << "RAM Affine16 Indexer relocation and multi-tile prefill match the VRAM Indexer PASS\n";
}

void offload_ram_lru(const std::string& directory) {
    using namespace tyloi;
    constexpr int width = 128, block_rows = 2;
    memory::KvOffloadConfig config;
    config.device = tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    config.preallocate = true;
    config.gpu_budget_bytes = config.buffer_bytes = 4096;
    config.ram_budget_bytes = 3 * block_rows * width * sizeof(std::uint16_t);
    config.directory = directory;
    auto store = std::make_shared<state::KvOffloadStore>(config);
    const auto source =
        tyloi::cuda::arange(8 * width,
                            tyloi::tensor::TensorOptions().device(config.device).dtype(tyloi::tensor::kInt64))
            .to(tyloi::tensor::kFloat16)
            .reshape({8, width});
    const auto metric = [&](const char* key) {
        for (const auto& [name, value] : store->metrics())
            if (name == key)
                return value;
        throw std::runtime_error(std::string("missing KV metric ") + key);
    };
    const auto expect = [&](const tyloi::tensor::DenseTensor& output, int begin, int count) {
        const auto actual = output.cpu().contiguous();
        const auto expected = source.narrow(0, begin, count).cpu().contiguous();
        if (actual.nbytes() != expected.nbytes() ||
            std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()))
            throw std::runtime_error("RAM KV LRU changed block data");
    };

    state::KvOffloadSequence sequence(store, width, block_rows);
    sequence.append(source.narrow(0, 0, 4));
    {
        state::KvOffloadSequence detached(store, width, block_rows);
        detached.append(source.narrow(0, 6, 2));
    }
    auto workspace = sequence.gather_workspace(1);
    sequence.gather_into({0}, *workspace);
    expect(workspace->rows.dense(), 0, 1);
    if (metric("qsa_kv_ram_hits") != 1)
        throw std::runtime_error("RAM KV gather missed its resident block");

    sequence.append(source.narrow(0, 4, 4));
    store->flush();
    expect(sequence.range(0, 2).dense(), 0, 2);
    if (metric("qsa_kv_ram_hits") != 2)
        throw std::runtime_error("RAM KV gather promotion failed to protect the selected block");
    expect(sequence.range(2, 2).dense(), 2, 2);
    if (metric("qsa_kv_ram_hits") != 2 || metric("qsa_kv_ssd_reads") != 1)
        throw std::runtime_error("RAM KV reclaimed the wrong block");

    sequence.reset();
    sequence.append(source.narrow(0, 0, 6));
    expect(sequence.range(0, 2).dense(), 0, 2);
    if (metric("qsa_kv_ram_hits") != 3)
        throw std::runtime_error("RAM KV released blocks did not return their slots");
    std::cout << "Streamed KV RAM LRU promotion, spill and slot reuse PASS\n";
}

void packed_latent_offload() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    constexpr int latent = 37, rotary = 20, rows = 11;
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, mfq_current_cuda_device());
    const auto source = ((gpu::arange(rows * (latent + rotary),
                                      tyloi::tensor::TensorOptions().device(device).dtype(tyloi::tensor::kInt64))
                              .remainder(127)
                              .to(tyloi::tensor::kFloat32) -
                          63.0) /
                         64.0)
                            .to(tyloi::tensor::kFloat16)
                            .reshape({rows, latent + rotary});
    const auto equal = [](const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b) {
        const auto x = a.cpu().contiguous(), y = b.cpu().contiguous();
        if (!tyloi::cuda::test::same_host_tensor(x, y))
            throw std::runtime_error("packed latent KV changed cached rows");
    };
    for (int bits : {4, 8}) {
        const auto lhs = gpu::cuda_kv_encode(source.narrow(1, 0, latent), bits, false);
        const auto rhs = gpu::cuda_kv_encode(source.narrow(1, latent, rotary), bits, false);
        const auto encoded = gpu::cuda_kv_encode_latent(source, latent, rotary, bits);
        equal(encoded, gpu::cat({lhs, rhs}, 1));
        equal(gpu::cuda_kv_decode_latent(encoded, latent, rotary, bits),
              gpu::cat({gpu::cuda_kv_decode(lhs, latent, bits, false), gpu::cuda_kv_decode(rhs, rotary, bits, false)},
                       1));
        const auto bounded = encoded.narrow(0, 0, 6).reshape({2, 3, encoded.size(1)});
        const auto lengths = gpu::tensor(std::vector<std::int64_t>{2, 1}).to(device, tyloi::tensor::kInt32);
        const auto decoded = gpu::cuda_kv_decode_latent(bounded, latent, rotary, bits, lengths);
        for (int lane = 0; lane < 2; ++lane)
            equal(decoded.select(0, lane).narrow(0, 0, 2 - lane),
                  gpu::cuda_kv_decode_latent(bounded.select(0, lane).narrow(0, 0, 2 - lane), latent, rotary, bits));
        const auto empty_lane = gpu::tensor(std::vector<std::int64_t>{2, 0}).to(device, tyloi::tensor::kInt32);
        const auto padded = gpu::cuda_kv_decode_latent(bounded, latent, rotary, bits, empty_lane);
        equal(padded.select(0, 1).select(0, 0), gpu::zeros({latent + rotary}, padded.options()));

        memory::KvOffloadConfig config;
        config.device = device;
        config.preallocate = true;
        config.ssd_enabled = false;
        config.gpu_budget_bytes = config.buffer_bytes = 4096;
        config.ram_budget_bytes = encoded.nbytes();
        auto store = std::make_shared<state::KvOffloadStore>(config);
        state::KvOffloadSequence sequence(store, encoded.size(1), 4, tyloi::tensor::kInt32);
        sequence.append(encoded.narrow(0, 0, 3));
        sequence.append(encoded.narrow(0, 3, 6));
        const auto bookmark = sequence.bookmark();
        const auto prefix = sequence.range_host(0, 9);
        sequence.append(encoded.narrow(0, 9, rows - 9));
        {
            state::KvOffloadSequence restored(store, encoded.size(1), 4, tyloi::tensor::kInt32);
            // The prior partial tail expired when the live sequence grew.
            // Sharing the complete prefix avoids storing two copies in this arena.
            restored.restore_host(prefix, bookmark);
            equal(restored.range_host(0, 9).dense(), encoded.narrow(0, 0, 9));
            equal(sequence.range_host(0, rows).dense(), encoded);
        }
        const auto snapshot = sequence.range_host(0, rows);
        equal(snapshot.dense(), encoded);
        sequence.reset();
        sequence.append_host(snapshot);
        sequence.truncate(5);
        sequence.append(encoded.narrow(0, 5, rows - 5));
        equal(sequence.range_host(0, rows).dense(), encoded);

        const auto selected = gpu::tensor(std::vector<std::int64_t>{7, 1, 7, -1, 10})
                                  .to(device, tyloi::tensor::kInt32)
                                  .reshape({1, 1, 5});
        const auto [got, remapped] =
            sequence.gather_selected(selected, reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream()));
        equal(got.dense(), encoded.index_select(0, gpu::tensor(std::vector<std::int64_t>{7, 1, 10}).to(device)));
        equal(remapped.dense(), gpu::tensor(std::vector<std::int64_t>{0, 1, 0, -1, 2})
                                    .to(device, tyloi::tensor::kInt32)
                                    .reshape({1, 1, 5}));

        const auto windows = gpu::tensor(std::vector<std::int64_t>{7, 1, -1, 10, 1, 10, 0, 2, -1, 0, 3, 3})
                                 .to(device, tyloi::tensor::kInt32)
                                 .reshape({1, 4, 3});
        constexpr auto header = 4 * sizeof(std::int64_t);
        const auto per_row =
            state::KvOffloadStore::gather_layout(1, encoded.size(1), tyloi::tensor::kInt32).gpu_bytes() - header;
        const auto extra = (config.buffer_bytes - header) / 3 - per_row;
        std::vector<std::pair<tyloi::tensor::DenseTensor, tyloi::tensor::DenseTensor>> gathered;
        sequence.gather_selected_windows(
            windows, reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream()), extra,
            [&](tyloi::tensor::Tensor payload, tyloi::tensor::Tensor indices, int64_t first) {
                if (first != int64_t(gathered.size()) * 2 || indices.size(1) != 2)
                    throw std::runtime_error(
                        "Streamed KV did not group overlapping queries within its staging reservation");
                gathered.emplace_back(payload.dense().clone(), indices.dense().clone());
            });
        if (gathered.size() != 2)
            throw std::runtime_error("Streamed KV ignored its admitted gather workspace");
        for (std::size_t blocks = 0; blocks < gathered.size(); ++blocks) {
            const auto& [payload, indices] = gathered[blocks];
            const auto source_ids =
                blocks == 0 ? std::vector<std::int64_t>{7, 1, 10} : std::vector<std::int64_t>{0, 2, 3};
            const auto remap = blocks == 0 ? std::vector<std::int64_t>{0, 1, -1, 2, 1, 2}
                                           : std::vector<std::int64_t>{0, 1, -1, 0, 2, 2};
            equal(payload, encoded.index_select(0, gpu::tensor(source_ids).to(device)));
            equal(indices, gpu::tensor(remap).to(device, tyloi::tensor::kInt32).reshape({1, 2, 3}));
        }
    }
    std::cout << "Packed latent KV codec, host snapshots, rollback and selected gather PASS\n";
}

void weighted_indexer_parity() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    const auto options =
        tyloi::tensor::TensorOptions().device(tyloi::tensor::Device(tyloi::tensor::kCUDA, mfq_current_cuda_device()));
    constexpr int heads = 2, queries = 3, pools = 4, group = 4, top = 2;
    const std::vector<std::int64_t> positions{3, 15, 15};
    const auto offsets = gpu::tensor(positions, options.dtype(tyloi::tensor::kInt64));
    for (int width : {8, 13}) {
        std::vector<std::int16_t> records(std::size_t(pools) * (width + 2));
        const int first[]{3, 10, 6, 7}, second[]{0, 20, 2, 0};
        for (int i = 0; i < pools; ++i) {
            auto* record = records.data() + i * (width + 2);
            record[0] = std::int16_t(first[i] + 1);
            record[1] = std::int16_t(second[i] + 1);
            record[width] = 0x3c00;
            record[width + 1] = 1;
        }
        std::vector<float> q(queries * heads * width), weights(queries * heads);
        for (int i = 0; i < queries; ++i) {
            q[(i * heads) * width] = 1;
            q[(i * heads + 1) * width + 1] = 1;
            weights[i * heads] = 1;
            weights[i * heads + 1] = -.5f;
        }
        auto keys =
            gpu::tensor(std::vector<std::int64_t>(records.begin(), records.end()), options.dtype(tyloi::tensor::kInt64))
                .to(tyloi::tensor::kInt16);
        auto query = gpu::tensor(q, options.dtype(tyloi::tensor::kFloat32));
        auto learned = gpu::tensor(weights, options.dtype(tyloi::tensor::kFloat32));
        auto output = gpu::empty({queries, pools}, options.dtype(tyloi::tensor::kFloat32));
        for (bool keep : {false, true}) {
            std::vector<std::int32_t> selected(queries * top);
            cpu::weighted_indexer_topk(q.data(), weights.data(), positions.data(), queries, heads, width,
                                       records.data(), pools, group, keep, top, 2, selected.data());
            TYLOINFER_CUDA_CHECK(static_cast<cudaError_t>(tyloinfer::qsa::index_pool_affine16_scores(
                query.data_ptr<float>(), keys.data_ptr<std::int16_t>(), learned.data_ptr<float>(),
                offsets.data_ptr<std::int64_t>(), output.data_ptr<float>(), queries, heads, width, pools, group, keep,
                mfq_current_cuda_stream(), nullptr, 0, 1)));
            const auto scores = output.cpu();
            for (int row = 0; row < queries; ++row) {
                const auto* values = scores.data_ptr<float>() + row * pools;
                std::vector<int> ranked;
                for (int pool = 0; pool < pools; ++pool)
                    if (std::isfinite(values[pool]))
                        ranked.push_back(pool);
                std::sort(ranked.begin(), ranked.end(),
                          [&](int a, int b) { return values[a] == values[b] ? a < b : values[a] > values[b]; });
                for (int i = 0; i < top; ++i) {
                    const auto expected = i < int(ranked.size()) ? ranked[i] : -1;
                    if (selected[row * top + i] != expected)
                        throw std::runtime_error("Weighted CPU Affine16 Indexer disagrees with CUDA selection");
                }
            }
            if (selected[2] != (keep ? 2 : 3) || selected[3] != (keep ? 0 : 2))
                throw std::runtime_error("IndexPool lost the signed head weights or causal tail mask");
        }
    }
    std::cout << "Weighted CPU/CUDA Affine16 IndexPool parity PASS\n";
}

} // namespace qsa_ram_runtime
