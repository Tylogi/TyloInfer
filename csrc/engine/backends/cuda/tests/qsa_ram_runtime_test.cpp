#include "tests/support/check.h"
#include "qsa_ram_runtime_cases.h"
#include "tensor_comparison.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/qsa_indexer.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/rope/rope.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check_rotary_yarn_fusion() {
    using namespace tyloi;
    using namespace tyloi::cuda;
    const auto exact = [](const tyloi::tensor::DenseTensor& actual, const tyloi::tensor::DenseTensor& expected,
                          const char* label) {
        const auto a = actual.contiguous().cpu(), b = expected.contiguous().cpu();
        if (!tyloi::cuda::test::same_host_tensor(a, b))
            throw std::runtime_error(std::string("YaRN rotary bytes differ: ") + label);
    };
    int cases = 0;
    for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32})
        for (int tokens : {1, 4, 9})
            for (int mode = 0; mode < 3; ++mode) {
                const int width = 128, rotary = 64, heads = 3;
                tyloi::ops::YarnScaling yarn;
                yarn.factor = 8;
                yarn.original_context = 131072;
                std::vector<int64_t> sections = mode ? std::vector<int64_t>{10, 11, 11} : std::vector<int64_t>{};
                RotaryEmbedding reference(rotary, 1048576, 1e7, sections, mode == 2, false, yarn);
                RotaryEmbedding fused(rotary, 1048576, 1e7, sections, mode == 2, true, yarn);
                if (!fused.fused())
                    throw std::runtime_error("YaRN disabled requested rotary fusion");
                std::vector<float> values(tokens * heads * 2 * width), weight(width);
                for (size_t i = 0; i < values.size(); ++i)
                    values[i] = float(std::sin(double(i) * .019) * .7);
                for (int i = 0; i < width; ++i)
                    weight[i] = float(std::cos(i * .031) * .17);
                auto x = tyloi::cuda::tensor(values)
                             .reshape({1, tokens, heads, 2 * width})
                             .to(tyloi::tensor::kCUDA, dtype)
                             .narrow(-1, 0, width);
                auto w = tyloi::cuda::tensor(weight).to(tyloi::tensor::kCUDA);
                std::vector<int64_t> ids(3 * tokens);
                const std::array<int64_t, 5> choices{-5, 131073, 524287, 1047553, 1048583};
                for (size_t i = 0; i < ids.size(); ++i)
                    ids[i] = choices[i % choices.size()];
                auto positions = tyloi::cuda::tensor(ids).reshape({3, 1, tokens}).to(tyloi::tensor::kCUDA);
                auto input = x.permute({0, 2, 1, 3}).contiguous();
                exact(fused.forward(input, positions), reference.forward(input, positions), "ordinary");
                ++cases;
                const auto expected = [&] {
                    auto norm = grouped_rms_norm_cuda(x.contiguous(), w, width, 1e-6, 1.0);
                    return reference.forward(norm.permute({0, 2, 1, 3}), positions);
                };
                exact(fused.forward_normalized(x, w, positions, 1e-6), expected(), "normalized");
                ++cases;
                auto grouped = fused.forward_normalized_grouped({x, x}, {w, w}, positions, 1e-6);
                exact(grouped[0], expected(), "grouped first");
                exact(grouped[1], expected(), "grouped second");
                ++cases;
                if (tokens == 4) {
                    auto raw = x.select(2, 0).contiguous();
                    auto starts = positions.narrow(-1, 0, 1).contiguous();
                    auto pooled = raw.reshape({1, 1, 4, width}).to(tyloi::tensor::kFloat32).mean(2).to(dtype);
                    auto norm = grouped_rms_norm_cuda(pooled, w, width, 1e-6, 1.0);
                    const auto expected_pool = reference.forward(norm.unsqueeze(1), starts).squeeze(1);
                    exact(fused.pool_normalized(raw, w, starts, 4, 1e-6), expected_pool, "pooled");
                    ++cases;
                    if (dtype == tyloi::tensor::kFloat32) {
                        const auto packed = qsa_indexer::encode(raw), decoded = qsa_indexer::decode(packed);
                        auto mean = decoded.reshape({1, 1, 4, width}).mean(2);
                        auto normalized = grouped_rms_norm_cuda(mean, w, width, 1e-6, 1.0);
                        const auto expected_packed =
                            qsa_indexer::encode(reference.forward(normalized.unsqueeze(1), starts).squeeze(1));
                        exact(fused.pool_normalized(packed, w, starts, 4, 1e-6), expected_packed, "INT16 pooled");
                        ++cases;
                    }
                }
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
                std::array<StreamHandle, 2> streams{stream_from_pool(false), stream_from_pool(false)};
                std::array<Graph, 2> graphs;
                std::array<tyloi::tensor::DenseTensor, 2> outputs;
                for (int kind = 0; kind < 2; ++kind) {
                    StreamGuard guard(streams[kind]);
                    graphs[kind].prepare_memory();
                    outputs[kind] = kind ? fused.forward_normalized(x, w, positions, 1e-6) : expected();
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
                    outputs[kind] = tyloi::tensor::DenseTensor{};
                    graphs[kind].capture_begin();
                    outputs[kind] = kind ? fused.forward_normalized(x, w, positions, 1e-6) : expected();
                    graphs[kind].capture_end();
                }
                for (int replay = 0; replay < 3; ++replay) {
                    for (auto& id : ids)
                        id += 17;
                    positions.copy_(tyloi::cuda::tensor(ids).reshape(positions.sizes()).to(tyloi::tensor::kCUDA));
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
                    for (int kind = 0; kind < 2; ++kind) {
                        StreamGuard guard(streams[kind]);
                        graphs[kind].replay();
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(streams[kind].stream()));
                    }
                    try {
                        exact(outputs[0], expected(), "reference graph");
                        exact(outputs[1], outputs[0], "changing graph");
                    } catch (...) {
                        auto actual = outputs[1].to(tyloi::tensor::kFloat32).contiguous().cpu(),
                             wanted = outputs[0].to(tyloi::tensor::kFloat32).contiguous().cpu();
                        for (int64_t i = 0; i < actual.numel(); ++i)
                            if (actual.data_ptr<float>()[i] != wanted.data_ptr<float>()[i]) {
                                std::cerr << "YaRN first difference index=" << i
                                          << " actual=" << actual.data_ptr<float>()[i]
                                          << " expected=" << wanted.data_ptr<float>()[i] << '\n';
                                break;
                            }
                        exact(fused.forward_normalized(x, w, positions, 1e-6), expected(), "updated eager");
                        std::cerr << "YaRN graph dtype=" << int(dtype) << " tokens=" << tokens << " mode=" << mode
                                  << " replay=" << replay << '\n';
                        throw;
                    }
                    ++cases;
                }
                fused.set_fused(false);
                if (fused.fused())
                    throw std::runtime_error("YaRN rotary disable ignored");
                exact(fused.forward(input, positions), reference.forward(input, positions), "disabled");
                fused.set_fused(true);
                if (!fused.fused())
                    throw std::runtime_error("YaRN rotary enable ignored");
                exact(fused.forward(input, positions), reference.forward(input, positions), "reenabled");
                ++cases;
            }
    std::cout << "YaRN partial/full axes FP16/FP32 normalized/grouped/pooling and changing graph exact cases=" << cases
              << " PASS\n";
}
} // namespace

int main(int argc, char** argv) try {
    using namespace qsa_ram_runtime;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::cout << "SKIP: CUDA unavailable\n";
        return 77;
    }
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    if (argc == 2 && std::string(argv[1]) == "--rotary-yarn-check") {
        check_rotary_yarn_fusion();
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "--cpu-indexer") {
        int mapped = 0, unified = 0;
        TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, mfq_current_cuda_device()));
        TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, mfq_current_cuda_device()));
        if (!mapped || !unified)
            return 77;
        const auto directory = std::filesystem::path(argv[1]);
        mixed_prefix_graph((directory / "simd").string(), 8, true);
        mixed_prefix_graph((directory / "scalar").string(), 8, true, true);
        cpu_indexer_prefill();
        return 0;
    }
    check_batch_plan_reuse();
    if (argc > 2 && std::string(argv[2]) == "--fixed") {
        const std::filesystem::path directory = argv[1];
        for (int bits : {8, 4})
            mixed_prefix_graph((directory / "fixed" / std::to_string(bits)).string(), bits);
        mixed_prefix_graph((directory / "device-metadata").string(), 8);
        return 0;
    }
    prefill_pinning();
    offload_ram_lru(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "offload-lru").string());
    packed_latent_offload();
    weighted_indexer_parity();
    reclaimer_lifetime();
    restore_reservation_and_idle_release();
    ssd_kv_preserves_expert_ram(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "expert-priority").string());
    for (bool foreground : {true, false})
        fragmented_ram_capacity((std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") /
                                 (foreground ? "fragmented-foreground" : "fragmented-capacity"))
                                    .string(),
                                foreground);
    prefill_loan_lifetime();
    if (!prefill_allocation_plan_regression())
        return tyloi::test::skip_test("QSA allocation plan requires 512 MiB available device memory");
    long_prefill_operand_reuse();
    prefill_layer_bytes(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "prefill-layer").string());
    prefill_ssd_recall(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "prefill-pressure").string());
    prefill_recall_arena();
    shared_cache_late_session();
    const auto graph_pool = tyloi::cuda::GraphPoolLease::acquire(
        tyloi::cuda::default_context(mfq_current_cuda_device()), mfq_current_cuda_stream());
    graph_capability_is_read_only(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "capability").string());
    shared_stage_admission_lifetime(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "shared-stage").string());
    mixed_prefix_graph(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "mixed-prefix").string());
    graph_source_transaction();
    check_qsa_publication_batch();
    for (int bits : {16, 8, 4})
        for (std::size_t bytes : {std::size_t(0), std::size_t(1) << 20}) {
            run(bits, 6, 63, bytes);
            run(bits, 24, 256, bytes);
            run(bits, 12, 257, bytes);
        }
    for (std::size_t bytes : {std::size_t(96) << 10, std::size_t(1) << 20})
        run(8, 16, 256, bytes, true);
    for (int bits : {16, 8, 4})
        snapshot_roundtrip(bits);
    ram_pressure_retained_graph();
    pressure(argc > 1 ? argv[1] : (std::filesystem::current_path() / "qsa-ram-runtime-ssd-test-data").string());
    explicit_ram_cap(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "combined-caps").string());
    failed_ssd_copy((std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "failure").string());
    packed_spill_cache(
        (std::filesystem::path(argc > 1 ? argv[1] : "qsa-ram-runtime-ssd-test-data") / "packed-spill").string());
    std::cout << "QSA RAM runtime integration checks PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
