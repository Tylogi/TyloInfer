#include "model_optimization_cases.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "capture_fixture.h"
#include "plugins/cuda/qwen4/gate_up.h"
#include "plugins/cuda/qwen4/down.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "tests/packed_tq_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/tensor/encoding/ggml/tensor.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace model_optimization {
void test_down(const models::qwen4::Layer& layer) {
    ops::ExpertSpec spec;
    layer.configure_experts(spec);
    require(spec.down != nullptr, "Down optimization was not installed");
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0})
        for (auto shape : {std::array<int, 2>{2048, 512}, {71, 256}, {1024, 1024}, {257, 2048}}) {
            const auto rows = shape[0], columns = shape[1];
            const int routes = 8, experts = rows == 71 ? 4 * routes : 16;
            auto tensor = quantized_residual_weight(experts * rows, columns, type, 27);
            const auto& weight = *tensor.representation<tyloi::encoding::GgmlQuantizedTensor>();
            for (int tokens : {1, 2, 3, 4, 5, 7, 8, 9, 16, 32})
                for (bool masked : {false, true})
                    try {
                        auto ids_host = cuda::empty(
                            {tokens, routes},
                            tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt64));
                        for (int i = 0; i < tokens * routes; ++i)
                            ids_host.data_ptr<int64_t>()[i] =
                                (i % routes + (rows == 71 ? routes : 3) * (i / routes)) % experts;
                        if (masked) {
                            ids_host.data_ptr<int64_t>()[0] = -1;
                            ids_host.data_ptr<int64_t>()[1] = experts;
                        }
                        auto ids = ids_host.to(tyloi::tensor::kCUDA);
                        auto host = cuda::empty({experts}, ids_host.options());
                        for (int i = 0; i < experts; ++i)
                            host.data_ptr<uint64_t>()[i] = masked && i % 3 == 0
                                                               ? 0
                                                               : reinterpret_cast<uint64_t>(weight.packed.data_ptr()) +
                                                                     std::uint64_t(i) * rows * weight.row_bytes;
                        auto addresses = host.to(tyloi::tensor::kCUDA);
                        auto groups = cuda::empty({int64_t((tokens * routes + 1) * sizeof(cuda::RouteGroup))},
                                                  ids.options().dtype(tyloi::tensor::kUInt8));
                        const auto stream = mfq_current_cuda_stream();
                        cuda::prepare_route_groups(ids.data_ptr<int64_t>(), tokens * routes, tokens,
                                                   groups.data_ptr<cuda::RouteGroup>(), stream);
                        auto source = random_values({tokens * routes, columns}, tyloi::tensor::kFloat32, 83);
                        auto input = cuda::empty({int64_t(tokens * routes * cuda::gguf::q8_row_bytes(columns))},
                                                 groups.options());
                        cuda::gguf::quantize_input(source.dense().data_ptr<float>(), tokens * routes, columns,
                                                   input.data_ptr(), stream);
                        auto output = random_values({tokens, routes, rows}, tyloi::tensor::kFloat32, 54).dense();
                        auto expected = output.clone();
                        auto single = output.clone();
                        const auto optimized = [&](int) {
                            require(optimizations::qwen4::down_cuda(
                                        type, addresses.data_ptr<uint64_t>(), weight.row_bytes, experts, rows, columns,
                                        ids.data_ptr<int64_t>(), groups.data_ptr<cuda::RouteGroup>(), tokens, routes,
                                        input.data_ptr(), output.data_ptr<float>(), masked, stream),
                                    "supported Down shape was rejected");
                            TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
                        };
                        const auto reference = [&] {
                            reference_routed_q8(type, addresses.data_ptr<uint64_t>(), weight.row_bytes, experts, rows,
                                                columns, ids, groups, tokens, routes, input, true, expected, stream,
                                                masked);
                        };
                        const auto compare = [&] {
                            if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K)
                                close_affine_projection(output, expected);
                            else
                                same(output, expected);
                        };
                        reference();
                        optimized(0);
                        if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
                            for (int t = 0; t < tokens; ++t) {
                                const auto* x = static_cast<const std::uint8_t*>(input.data_ptr()) +
                                                t * routes * cuda::gguf::q8_row_bytes(columns);
                                require(optimizations::qwen4::down_cuda(
                                            type, addresses.data_ptr<uint64_t>(), weight.row_bytes, experts, rows,
                                            columns, ids.data_ptr<int64_t>() + t * routes, nullptr, 1, routes, x,
                                            single.data_ptr<float>() + t * routes * rows, masked, stream),
                                        "single-token Down projection rejected");
                            }
                            same(output, single);
                        }
                        try {
                            compare();
                        } catch (...) {
                            std::cerr << "down type=" << int(type) << " N=" << rows << " K=" << columns
                                      << " M=" << tokens << '\n';
                            throw;
                        }
                        auto bank = std::make_shared<GgmlExpertBank>();
                        bank->image = weight;
                        bank->image.out = rows;
                        bank->source_id = 1;
                        bank->experts = experts;
                        bank->target = tyloi::tensor::Device(tyloi::tensor::kCUDA, 0);
                        weights::ExpertRows route_rows{};
                        route_rows.tokens = tokens;
                        route_rows.routes = routes;
                        route_rows.experts = experts;
                        route_rows.device_ids = ids;
                        route_rows.device_groups = groups;
                        const auto integrated = [&] {
                            return spec.down(bank, addresses, route_rows, input, output, masked);
                        };
                        if (type == GGML_TYPE_Q8_0 && tokens > 4 && tokens <= 8)
                            require(!integrated(), "preferred generic Down tile was replaced");
                        else {
                            require(integrated(), "supported Down operator was rejected");
                            compare();
                            if (rows == 71 && !masked) {
                                cuda::DecodeWindow graph(stream);
                                cuda::test::capture_test_window(
                                    graph, [&] { require(integrated(), "Down capture rejected"); }, [] {}, [] {});
                                require(graph.valid(), "Down operator did not capture");
                                graph.run();
                                compare();
                                std::swap(host.data_ptr<uint64_t>()[0], host.data_ptr<uint64_t>()[1]);
                                host.data_ptr<uint64_t>()[2] = 0;
                                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(addresses.data_ptr(), host.data_ptr(),
                                                                            host.nbytes(), cudaMemcpyHostToDevice,
                                                                            stream));
                                std::swap(ids_host.data_ptr<int64_t>()[0], ids_host.data_ptr<int64_t>()[routes - 1]);
                                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(
                                    ids.data_ptr(), ids_host.data_ptr(), ids.nbytes(), cudaMemcpyHostToDevice, stream));
                                cuda::prepare_route_groups(ids.data_ptr<int64_t>(), tokens * routes, tokens,
                                                           groups.data_ptr<cuda::RouteGroup>(), stream);
                                reference();
                                graph.run();
                                compare();
                                if (tokens == 1) {
                                    route_rows.device_groups = {};
                                    require(integrated(), "single Down route rejected");
                                    compare();
                                }
                                route_rows.tokens = 33;
                                require(!integrated(), "unsupported Down window was accepted");
                                route_rows.tokens = 0;
                                require(!integrated(), "unsupported Down window was accepted");
                            }
                        }
                    } catch (...) {
                        std::cerr << "Down check failed type=" << int(type) << " N=" << rows << " K=" << columns
                                  << " M=" << tokens << " masked=" << masked << '\n';
                        throw;
                    }
        }
}

void test_gate_up(const models::qwen4::Layer& layer) {
    ops::ExpertSpec spec;
    layer.configure_experts(spec);
    require(spec.gate_up != nullptr, "expert optimization was not installed");
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU);
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS})
        for (auto shape : {std::array<int, 2>{512, 2048}, {96, 256}, {37, 768}}) {
            const auto rows = shape[0], columns = shape[1];
            const int routes = 8, experts = rows == 96 ? 4 * routes : 16;
            auto wg = quantized_residual_weight(experts * rows, columns, type, 11);
            auto wu = quantized_residual_weight(experts * rows, columns, type, 37);
            const auto& gate_weight = *wg.representation<tyloi::encoding::GgmlQuantizedTensor>();
            const auto& up_weight = *wu.representation<tyloi::encoding::GgmlQuantizedTensor>();
            for (int tokens : {1, 2, 3, 4, 5, 7, 8, 12, 16, 32})
                for (bool masked : {false, true}) {
                    auto ids_host = cuda::empty({tokens, routes}, options.dtype(tyloi::tensor::kInt64));
                    for (int i = 0; i < tokens * routes; ++i)
                        ids_host.data_ptr<int64_t>()[i] =
                            (i % routes + (rows == 96 ? routes : 3) * (i / routes)) % experts;
                    if (masked) {
                        ids_host.data_ptr<int64_t>()[0] = -1;
                        ids_host.data_ptr<int64_t>()[1] = experts;
                    }
                    auto ids = ids_host.to(tyloi::tensor::kCUDA);
                    auto ga_host = cuda::empty({experts}, options.dtype(tyloi::tensor::kInt64));
                    auto ua_host = cuda::empty_like(ga_host);
                    for (int i = 0; i < experts; ++i) {
                        ga_host.data_ptr<uint64_t>()[i] =
                            masked && i % 3 == 0 ? 0
                                                 : reinterpret_cast<uint64_t>(gate_weight.packed.data_ptr()) +
                                                       i * rows * gate_weight.row_bytes;
                        ua_host.data_ptr<uint64_t>()[i] =
                            masked && i % 4 == 1 ? 0
                                                 : reinterpret_cast<uint64_t>(up_weight.packed.data_ptr()) +
                                                       i * rows * up_weight.row_bytes;
                    }
                    auto ga = ga_host.to(tyloi::tensor::kCUDA), ua = ua_host.to(tyloi::tensor::kCUDA);
                    auto groups = cuda::empty({int64_t((tokens * routes + 1) * sizeof(cuda::RouteGroup))},
                                              options.dtype(tyloi::tensor::kUInt8).device(tyloi::tensor::kCUDA));
                    const auto stream = mfq_current_cuda_stream();
                    cuda::prepare_route_groups(ids.data_ptr<int64_t>(), tokens * routes, tokens,
                                               groups.data_ptr<cuda::RouteGroup>(), stream);
                    auto source = random_values({tokens, columns}, tyloi::tensor::kFloat32, 46);
                    auto input = cuda::empty({int64_t(tokens * cuda::gguf::q8_row_bytes(columns))}, groups.options());
                    cuda::gguf::quantize_input(source.dense().data_ptr<float>(), tokens, columns, input.data_ptr(),
                                               stream);
                    auto gate = cuda::empty({tokens, routes, rows}, source.options()), up = cuda::empty_like(gate);
                    auto gate_expected = cuda::empty_like(gate), up_expected = cuda::empty_like(gate);
                    auto hidden =
                        cuda::empty({int64_t(tokens * routes * (rows % 32 == 0 ? cuda::gguf::q8_row_bytes(rows) : 1))},
                                    groups.options());
                    auto hidden_expected = cuda::empty_like(hidden);
                    const auto optimized = [&](int, bool fused) {
                        require(optimizations::qwen4::gate_up_cuda(
                                    type, ga.data_ptr<uint64_t>(), ua.data_ptr<uint64_t>(), gate_weight.row_bytes,
                                    up_weight.row_bytes, experts, rows, columns, ids.data_ptr<int64_t>(),
                                    groups.data_ptr<cuda::RouteGroup>(), tokens, routes, input.data_ptr(),
                                    gate.data_ptr<float>(), up.data_ptr<float>(), fused ? hidden.data_ptr() : nullptr,
                                    stream),
                                "supported expert pair was rejected");
                        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
                        if (!fused && rows % 32 == 0)
                            cuda::gguf::quantize_moe_hidden(gate.data_ptr<float>(), up.data_ptr<float>(),
                                                            tokens * routes, rows, true, 0, hidden.data_ptr(), stream);
                    };
                    const auto reference = [&] {
                        reference_routed_q8(type, ga.data_ptr<uint64_t>(), gate_weight.row_bytes, experts, rows,
                                            columns, ids, groups, tokens, routes, input, false, gate_expected, stream);
                        reference_routed_q8(type, ua.data_ptr<uint64_t>(), up_weight.row_bytes, experts, rows, columns,
                                            ids, groups, tokens, routes, input, false, up_expected, stream);
                        if (rows % 32 == 0)
                            cuda::gguf::quantize_moe_hidden(gate_expected.data_ptr<float>(),
                                                            up_expected.data_ptr<float>(), tokens * routes, rows, true,
                                                            0, hidden_expected.data_ptr(), stream);
                    };
                    reference();
                    optimized(0, false);
                    if (tokens == 1 && !masked) {
                        const auto* unaligned =
                            static_cast<const std::uint8_t*>(input.data_ptr()) + sizeof(std::uint32_t);
                        require(!optimizations::qwen4::gate_up_cuda(
                                    type, ga.data_ptr<uint64_t>(), ua.data_ptr<uint64_t>(), gate_weight.row_bytes,
                                    up_weight.row_bytes, experts, rows, columns, ids.data_ptr<int64_t>(),
                                    groups.data_ptr<cuda::RouteGroup>(), tokens, routes, unaligned,
                                    gate.data_ptr<float>(), up.data_ptr<float>(), nullptr, stream),
                                "unaligned Gate/Up packet accepted vector loads");
                    }
                    const auto same_projection = [&](const tyloi::tensor::Tensor& actual,
                                                     const tyloi::tensor::Tensor& expected) {
                        if (type == GGML_TYPE_IQ4_XS)
                            same(actual, expected);
                        else
                            close_affine_projection(actual, expected);
                    };
                    const auto same_hidden = [&](const tyloi::tensor::Tensor& actual,
                                                 const tyloi::tensor::Tensor& expected) {
                        if (type == GGML_TYPE_IQ4_XS)
                            same(actual, expected);
                        else
                            close_gate_hidden(actual, expected);
                    };
                    try {
                        same_projection(gate, gate_expected);
                        same_projection(up, up_expected);
                    } catch (...) {
                        std::cerr << "pair type=" << int(type) << " rows=" << rows << " K=" << columns
                                  << " M=" << tokens << " masked=" << masked << '\n';
                        throw;
                    }
                    if (rows % 32 == 0) {
                        same_hidden(hidden, hidden_expected);
                        optimized(0, true);
                        same_hidden(hidden, hidden_expected);
                    }
                    // MTP verification must match separate one-token projections exactly,
                    // including missing roles, padding and the fused Q8 packet boundary.
                    auto single_gate = cuda::empty_like(gate), single_up = cuda::empty_like(up);
                    auto single_hidden = cuda::empty_like(hidden);
                    const auto input_bytes = cuda::gguf::q8_row_bytes(columns);
                    for (int t = 0; t < tokens; ++t) {
                        const auto* x = static_cast<const std::uint8_t*>(input.data_ptr()) + t * input_bytes;
                        const auto* selected = ids.data_ptr<int64_t>() + t * routes;
                        require(optimizations::qwen4::gate_up_cuda(
                                    type, ga.data_ptr<uint64_t>(), ua.data_ptr<uint64_t>(), gate_weight.row_bytes,
                                    up_weight.row_bytes, experts, rows, columns, selected, nullptr, 1, routes, x,
                                    single_gate.data_ptr<float>() + t * routes * rows,
                                    single_up.data_ptr<float>() + t * routes * rows, nullptr, stream),
                                "single-token projection rejected");
                        if (rows % 32 == 0)
                            require(optimizations::qwen4::gate_up_cuda(
                                        type, ga.data_ptr<uint64_t>(), ua.data_ptr<uint64_t>(), gate_weight.row_bytes,
                                        up_weight.row_bytes, experts, rows, columns, selected, nullptr, 1, routes, x,
                                        nullptr, nullptr,
                                        static_cast<std::uint8_t*>(single_hidden.data_ptr()) +
                                            t * routes * cuda::gguf::q8_row_bytes(rows),
                                        stream),
                                    "single-token hidden projection rejected");
                    }
                    same(gate, single_gate);
                    same(up, single_up);
                    if (rows % 32 == 0)
                        same(hidden, single_hidden);
                    auto make_bank = [&](const tyloi::encoding::GgmlQuantizedTensor& image) {
                        auto bank = std::make_shared<GgmlExpertBank>();
                        bank->image = image;
                        bank->image.out = rows;
                        bank->source_id = 1;
                        bank->experts = experts;
                        bank->target = tyloi::tensor::Device(tyloi::tensor::kCUDA, 0);
                        return bank;
                    };
                    const tyloi::tensor::Tensor gate_bank = make_bank(gate_weight), up_bank = make_bank(up_weight);
                    auto down_bank = make_bank(up_weight);
                    down_bank->image.neuron_len = rows;
                    down_bank->image.out = columns;
                    weights::ExpertRows route_rows{};
                    route_rows.tokens = tokens;
                    route_rows.routes = routes;
                    route_rows.experts = experts;
                    route_rows.device_ids = ids;
                    route_rows.device_groups = groups;
                    const auto integrated = [&] {
                        return spec.gate_up(gate_bank, up_bank, down_bank, ga, ua, route_rows, input, input);
                    };
                    auto result = integrated();
                    if (rows % 32 == 0)
                        same_hidden(result, hidden_expected);
                    else
                        require(!result.defined(), "unaligned hidden width did not select the generic implementation");
                    if (rows == 96 && !masked) {
                        cuda::DecodeWindow graph(stream);
                        tyloi::tensor::DenseTensor captured;
                        cuda::test::capture_test_window(
                            graph, [&] { captured = integrated(); }, [] {}, [&] { captured = {}; });
                        require(graph.valid(), "expert pair did not capture");
                        graph.run();
                        same_hidden(captured, hidden_expected);
                        std::swap(ga_host.data_ptr<uint64_t>()[0], ga_host.data_ptr<uint64_t>()[1]);
                        ga_host.data_ptr<uint64_t>()[2] = 0;
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(ga.data_ptr(), ga_host.data_ptr(), ga.nbytes(),
                                                                    cudaMemcpyHostToDevice, stream));
                        std::swap(ids_host.data_ptr<int64_t>()[0], ids_host.data_ptr<int64_t>()[routes - 1]);
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(ids.data_ptr(), ids_host.data_ptr(), ids.nbytes(),
                                                                    cudaMemcpyHostToDevice, stream));
                        cuda::prepare_route_groups(ids.data_ptr<int64_t>(), tokens * routes, tokens,
                                                   groups.data_ptr<cuda::RouteGroup>(), stream);
                        reference();
                        graph.run();
                        same_hidden(captured, hidden_expected);
                        if (tokens == 1) {
                            route_rows.device_groups = {};
                            same_hidden(integrated(), hidden_expected);
                        }
                        route_rows.tokens = 33;
                        require(!integrated().defined(), "unsupported Gate/Up window was accepted");
                        route_rows.tokens = 0;
                        require(!integrated().defined(),
                                "unsupported token window did not select the generic implementation");
                    }
                }
        }
}
} // namespace model_optimization
