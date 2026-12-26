#pragma once

#include "engine/backends/cuda/kernels/projection/dense.h"
#include "engine/weights/moe/prepare/projection.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

inline void floating_expert_projection_check() {
    using namespace tyloi;
    namespace gpu = tyloi::cuda;
    const auto upload_values = [](const auto& values, ScalarType type, const std::vector<std::int64_t>& shape) {
        return gpu::from_blob(const_cast<typename std::decay_t<decltype(values)>::value_type*>(values.data()), shape,
                              TensorOptions{}.dtype(type))
            .clone()
            .to(kCUDA);
    };
    int cases = 0;
    for (auto dtype : {kFloat16, kBFloat16, kFloat32})
        for (int width : {17, 256}) {
            constexpr int experts = 5, outputs = 7, routes = 3;
            std::vector<float> values(experts * outputs * width);
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = std::sin(float(i + 3) * .171f) * .3f;
            const auto weight = upload_values(values, kFloat32, {experts, outputs, width}).to(dtype);
            const auto host_weight = weight.to(kFloat32).cpu().contiguous();
            for (int tokens : {1, 3, 9})
                for (bool routed_input : {false, true})
                    for (auto id_type : {kInt32, kInt64}) {
                        std::vector<float> activation(tokens * (routed_input ? routes : 1) * width);
                        for (std::size_t i = 0; i < activation.size(); ++i)
                            activation[i] = std::cos(float(i + 1) * .117f) * .7f;
                        const auto shape = routed_input ? std::vector<std::int64_t>{tokens, routes, width}
                                                        : std::vector<std::int64_t>{tokens, width};
                        // F32 sources exercise the weight-dtype conversion made by the old dense-bank projection.
                        auto input = upload_values(activation, kFloat32, shape);
                        const auto host_input = input.to(dtype).to(kFloat32).cpu().contiguous();
                        std::vector<std::int64_t> pointers(experts), selected(tokens * routes);
                        for (int e = 0; e < experts; ++e)
                            pointers[e] = reinterpret_cast<std::intptr_t>(weight.data_ptr()) +
                                          std::int64_t(e) * outputs * width * scalar_size(dtype);
                        auto addresses = upload_values(pointers, kInt64, {experts});
                        auto ids = gpu::zeros({tokens, routes}, TensorOptions{}.device(kCUDA).dtype(id_type));
                        const auto set_routes = [&](int step) {
                            for (int i = 0; i < tokens * routes; ++i)
                                selected[i] = (i % routes + step) % experts;
                            if (step == 2) {
                                selected[0] = -1;
                                selected.back() = experts;
                            }
                            auto next = pointers;
                            next[(step + 1) % experts] = 0;
                            if (step == 1)
                                std::swap(next[0], next[3]);
                            addresses.copy_(upload_values(next, kInt64, {experts}));
                            ids.copy_(upload_values(selected, kInt64, {tokens, routes}).to(id_type));
                            return next;
                        };
                        const auto compare = [&](const DenseTensor& actual, const std::vector<std::int64_t>& active) {
                            if (actual.scalar_type() != dtype ||
                                actual.sizes().vec() != std::vector<std::int64_t>{tokens, routes, outputs})
                                throw std::runtime_error("floating indexed expert result dtype or shape differs");
                            const auto host = actual.to(kFloat32).cpu().contiguous();
                            for (int slot = 0; slot < tokens * routes; ++slot)
                                for (int row = 0; row < outputs; ++row) {
                                    const auto e = selected[slot];
                                    double reference = 0;
                                    if (e >= 0 && e < experts && active[e]) {
                                        const auto source_expert =
                                            (active[e] - pointers[0]) / (outputs * width * scalar_size(dtype));
                                        const auto* w =
                                            host_weight.data_ptr<float>() + (source_expert * outputs + row) * width;
                                        const auto* x = host_input.data_ptr<float>() +
                                                        (routed_input ? slot : slot / routes) * width;
                                        for (int column = 0; column < width; ++column)
                                            reference += double(w[column]) * x[column];
                                    }
                                    const float value = host.data_ptr<float>()[slot * outputs + row];
                                    const double tolerance = dtype == kBFloat16  ? .004
                                                             : dtype == kFloat16 ? .0005
                                                                                 : .000002;
                                    if (!std::isfinite(value) ||
                                        std::abs(value - reference) > tolerance * (1 + std::abs(reference)))
                                        throw std::runtime_error(
                                            "floating indexed expert differs from independent dot product");
                                    if ((!reference && (e < 0 || e >= experts || !active[e])) && value != 0.f)
                                        throw std::runtime_error("floating indexed expert missing image is not zero");
                                }
                            ++cases;
                        };
                        set_routes(0);
                        DenseTensor actual;
                        gpu::DecodeWindow window(mfq_current_cuda_stream());
                        gpu::test::capture_test_window(
                            window,
                            [&] {
                                auto grouped = weights::group_expert_rows(ids, experts, true);
                                actual = dense_indexed_projection_cuda(input, addresses,
                                                                       grouped.device_ids.reshape({tokens, routes}),
                                                                       grouped.device_groups, dtype, outputs);
                            },
                            [] {}, [&] { actual = {}; });
                        for (int step = 0; step < 3; ++step) {
                            const auto active = set_routes(step);
                            window.run();
                            compare(actual, active);
                            const auto independent =
                                dense_indexed_projection_cuda(input, addresses, ids, {}, dtype, outputs);
                            auto a = actual.cpu().contiguous(), b = independent.cpu().contiguous();
                            if (std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()))
                                throw std::runtime_error("floating indexed expert grouping changed the summation tree");
                        }
                    }
        }
    std::cout << "floating_indexed_expert_cases=" << cases
              << " F16/BF16/F32, shared and routed activations, changing Graph addresses/IDs, masks and tails PASS\n";
}
