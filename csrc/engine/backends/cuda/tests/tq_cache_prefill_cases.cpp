#include "engine/ops/ffn.h"
#include "tq_cache_cases.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/weights/moe/profile.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/tq/prefill.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/ffn/mlp.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/projection/tq/layout.h"
#include "engine/backends/cuda/executor/routed_prefill.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/kernels/projection/dense.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/moe/metrics.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::cuda::test::tq_cache_cases {

namespace ops = ::tyloi::ops;

void residual_epilogues(const tyloi::encoding::TqTensor& weight) {
    using namespace tyloi;
    constexpr std::int64_t streams = 4;
    const auto options = tensor::TensorOptions{}.device(weight.device()).dtype(tensor::kFloat32);
    const auto injection = cuda::full({streams, weight.size(1)}, 0.02, options.dtype(tensor::kBFloat16));
    TqProjectionGroup projection_group({weight});
    const auto close = [](const tensor::DenseTensor& result, const tensor::DenseTensor& reference) {
        check(result.defined() && result.sizes() == reference.sizes(), "TQ fused GR result has the wrong shape");
        auto actual = result.cpu(), expected = reference.cpu();
        for (std::int64_t i = 0; i < actual.numel(); ++i)
            check(std::abs(actual.data_ptr<float>()[i] - expected.data_ptr<float>()[i]) < 2e-6f,
                  "TQ fused GR changed projection arithmetic");
    };
    for (int rows = 1; rows <= 4; ++rows) {
        const auto input = cuda::full({rows, weight.size(1)}, 0.015, options);
        const auto normalized = cuda::full({rows, weight.size(0)}, -0.125, options);
        const auto projected = cuda::tq::project(weight, nullptr, input);
        close(projected, projection_group.forward(nullptr, input).front());
        const auto down = mfq_qwen4_exp::gated_residual_bottleneck(projected, streams);
        close(cuda::tq::residual_epilogue(weight, input, {}, streams, false), down);
        close(cuda::tq::residual_epilogue(weight, input, {}, streams, true),
              mfq_qwen4_exp::gated_residual_injection(projected, streams));
        close(cuda::tq::residual_epilogue(weight, input, normalized, streams, false),
              mfq_qwen4_exp::gated_residual_mix(projected, normalized, streams));
        const auto combined = cuda::tq::residual_down(weight, input, injection, streams);
        check(combined.size() == 2, "TQ did not combine down and dense injection");
        close(combined[0], down);
        close(combined[1], try_gr_bf16_injection_cuda(input, injection, streams));
        check(!cuda::tq::residual_epilogue(weight, input.to(tensor::kFloat16), {}, streams, false).defined(),
              "TQ fused GR silently changed FP16 intermediate rounding");
    }
}

void long_residual_projection(tyloi::cuda::Executor& executor) {
    constexpr std::int64_t rows = 256, width = 4352;
    const auto wire = expert(3, width);
    auto source =
        std::make_shared<encoding::TqRows>(wire.size(), [&](std::uint64_t offset, std::byte* target, std::size_t size) {
            check(offset <= wire.size() && size <= wire.size() - offset, "invalid long TQ test read");
            std::memcpy(target, wire.data() + offset, size);
        });
    const auto table = std::make_shared<encoding::TqTable>(
        std::vector<std::shared_ptr<encoding::TqRows>>{std::move(source)}, rows, rows, wire.size());
    TqCache cache(2 << 20, 2 << 20, 0, false, executor.tq());
    const auto id = cache.add(table, rows);
    const std::int64_t first = 0;
    residual_epilogues(cache.get(id, &first, 1, 0).front());
}

void routed_prefill(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr std::int64_t width = 256, experts = 8, routes = 3;
    const auto options = tensor::TensorOptions{}.device(tensor::kCUDA).dtype(tensor::kFloat16);
    const auto close = [](const tensor::DenseTensor& result, const tensor::DenseTensor& reference) {
        const auto actual = result.to(tensor::kFloat32), expected = reference.to(tensor::kFloat32);
        const auto error = (actual - expected).abs().max().item<float>();
        const auto scale = expected.abs().max().item<float>();
        check(std::isfinite(error) && error <= std::max(1e-5f, 0.0025f * scale),
              "TQ shared prefill changed selected expert arithmetic");
    };
    for (const unsigned permanent_roles : {0u, 2u, 4u, 7u}) {
        auto cache = std::make_shared<TqCache>(0, 2 << 20, 0, false, executor.tq());
        const auto make_bank = [&](unsigned role) {
            auto value = std::make_shared<TqBank>();
            value->cache = cache;
            value->source_id = cache->add(table, width, (permanent_roles & (1u << role)) != 0);
            value->experts = experts;
            value->input = value->out = width;
            return value;
        };
        const TqMoeBanks banks{make_bank(0), make_bank(1), make_bank(2), {}};
        cache->prime_sources(tensor::Device(tensor::kCUDA, 0), 0, {});
        for (const auto tokens : {1, 32, 96, 385}) {
            std::vector<std::int64_t> selected(tokens * routes);
            for (int token = 0; token < tokens; ++token) {
                selected[token * routes] = 0;
                selected[token * routes + 1] = tokens <= 32 ? 0 : token < 180 ? 1 : 2 + token % 5;
                selected[token * routes + 2] = token < 5 ? 7 : 2 + token % 5;
            }
            if (tokens == 1)
                selected = {0, 4, 7};
            std::vector<float> values(tokens * width);
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = .015f * std::sin(float(i) * .017f) + .005f;
            const auto input = cuda::tensor(values).reshape({tokens, width}).to(options);
            const auto ids = cuda::tensor(selected, options.dtype(tensor::kInt64)).reshape({tokens, routes});
            const auto scores = cuda::full({tokens, routes}, 1.0 / routes, options.dtype(tensor::kFloat32));
            std::vector<std::int64_t> unique;
            std::vector<std::vector<std::int64_t>> slots;
            weights::group_routed_experts(selected, experts, unique, &slots);
            const auto reference_pairs = [&](tensor::ScalarType dtype, bool partitioned) {
                auto source = input.to(dtype);
                auto expected = cuda::zeros({tokens, routes, width}, source.options());
                auto activated = cuda::empty({tokens, routes, width}, source.options());
                auto* blas = &executor.tq()->get(0)->blas();
                for (std::size_t i = 0; i < unique.size(); ++i) {
                    if (partitioned && (unique[i] < 2 || unique[i] >= 7))
                        continue;
                    const auto g = cache->get(banks.gate->source_id, &unique[i], 1, 0);
                    const auto u = cache->get(banks.up->source_id, &unique[i], 1, 0);
                    const auto d = cache->get(banks.down->source_id, &unique[i], 1, 0);
                    if (slots[i].size() >= std::size_t(tq_detail::gemm_min_tokens(dtype)))
                        tq_ops::run_long_expert(g[0], u[0], d[0], slots[i], routes, source,
                                                expected.reshape({tokens * routes, width}), blas, .2f);
                    else
                        tq_ops::run_indexed(g, u, d, slots, i, routes, source, activated, expected, .2f,
                                            dtype == tensor::kFloat16 && executor.tq()->get(0)->indexed_mma());
                }
                return expected;
            };
            const auto expected_pairs = reference_pairs(tensor::kFloat16, false);
            if (tokens <= 32 && permanent_roles == 0) {
                const auto owners = cache->get(banks.up->source_id, selected.data(), selected.size(), 0);
                const auto project = executor.projector(cuda::Executor::current_ffn());
                std::vector<float> routed_values(tokens * routes * width);
                for (std::size_t i = 0; i < routed_values.size(); ++i)
                    routed_values[i] = .0125f * std::sin(float(i) * .031f);
                const auto routed = cuda::tensor(routed_values).reshape({tokens, routes, width}).to(options);
                for (const auto dtype : {tensor::kFloat16, tensor::kBFloat16, tensor::kFloat32})
                    for (const bool route_major : {false, true}) {
                        const auto source = (route_major ? routed : input).to(dtype);
                        auto expected = cuda::empty({tokens, routes, width}, source.options());
                        tq_ops::routed_projection(owners, source, expected);
                        close(project.run(tensor::Tensor(banks.up), source, ids), expected);
                    }
            }
            auto expected = cuda::empty({tokens, width}, options);
            tq_detail::status(mfq_tq_weighted_reduce(expected_pairs.data_ptr(), scores.data_ptr<float>(),
                                                     expected.data_ptr(), tokens, routes, width, 0,
                                                     mfq_current_cuda_stream()));
            close(banks.forward(*executor.tq(), input, ids, scores, .2f), expected);
            if (tokens == 385 && permanent_roles == 0) {
                // The same wave contains >256-token ordinary GEMM, compact
                // GEMM, and sparse indexed jobs. Owned experts still scatter
                // to the original router slots when other experts are absent.
                const auto partial_pairs = reference_pairs(tensor::kFloat16, true);
                auto partial = cuda::empty_like(expected);
                tq_detail::status(mfq_tq_weighted_reduce(partial_pairs.data_ptr(), scores.data_ptr<float>(),
                                                         partial.data_ptr(), tokens, routes, width, 0,
                                                         mfq_current_cuda_stream()));
                close(banks.forward(*executor.tq(), input, ids, scores, .2f, nullptr, 2, 7), partial);
                // Exercise the production EP entry with actual sliced bank
                // handles. Filtering IDs alone does not test its provider.
                const auto sliced_bank = [&](const std::shared_ptr<const TqBank>& bank) {
                    auto local = std::make_shared<TqBank>(*bank);
                    local->slices = {{0, 2, 7}};
                    return tensor::Tensor(std::move(local));
                };
                const auto sliced = tq_banks(sliced_bank(banks.gate), sliced_bank(banks.up), sliced_bank(banks.down));
                const auto project = executor.projector(cuda::Executor::current_ffn());
                close(project.run(sliced, input, ids, scores, .2f), partial);
                const auto foreign_ids = cuda::zeros({3, routes}, options.dtype(tensor::kInt64));
                const auto absent = project.run(sliced, input.narrow(0, 0, 3).contiguous(), foreign_ids,
                                                scores.narrow(0, 0, 3).contiguous(), .2f);
                check(absent.to(tensor::kFloat32).abs().max().item<float>() == 0.f,
                      "TQ sliced projection wrote routes outside its expert ownership");
                for (const auto dtype : {tensor::kBFloat16, tensor::kFloat32}) {
                    const auto expected = reference_pairs(dtype, false);
                    const auto actual = tq_ops::prefill_pairs(*executor.tq(), banks, input.to(dtype), ids, unique,
                                                              slots, .2f, false, nullptr);
                    close(actual, expected);
                }
            }
            if (tokens != 96 || permanent_roles == 4)
                continue;
            // A small live-memory allowance plus borrowed scratch forces
            // partial upload waves. The same check covers streamed, mixed,
            // and wholly permanent banks; permanent roles must not upload.
            const auto context = cuda::default_context(0);
            const auto prior_limit = context->memory_stats().limit;
            auto backing = cuda::empty({2 << 20}, options.dtype(tensor::kUInt8));
            executor.drain();
            context->reclaim_idle_memory();
            // Ordinary pool pages remain usable even when no new physical
            // memory is admitted. Hold that existing capacity explicitly,
            // then include the measured remainder in the test's allowance.
            std::vector<tensor::DenseTensor> occupied;
            constexpr std::size_t ordinary_allowance = 4 << 20;
            for (int attempt = 0; context->reusable_workspace_bytes() > ordinary_allowance && attempt < 8; ++attempt) {
                const auto idle = context->reusable_workspace_bytes();
                occupied.push_back(cuda::empty({static_cast<std::int64_t>(idle - ordinary_allowance / 2)},
                                               options.dtype(tensor::kUInt8)));
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            }
            const auto reusable = context->reusable_workspace_bytes();
            check(reusable <= ordinary_allowance, "TQ pressure fixture could not occupy existing idle workspace");
            const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
            const auto stream = mfq_current_cuda_stream();
            const auto before = metric(*cache, "ram_expert_pcie_read_bytes");
            bool borrowed = false;
            try {
                context->set_memory_limit(live + ordinary_allowance - reusable);
                context->begin_workspace_loan({{backing.data_ptr(), backing.nbytes()}}, stream);
                borrowed = true;
                cuda::RoutedPrefillStats stats;
                auto actual = tq_ops::prefill_pairs(*executor.tq(), banks, input, ids, unique, slots, .2f, false,
                                                    nullptr, &stats);
                check(stats.waves > 1 && (permanent_roles == 7 || stats.buffers > 0),
                      ("TQ pressure fixture did not execute shared partial upload waves: roles=" +
                       std::to_string(permanent_roles) + " waves=" + std::to_string(stats.waves) +
                       " buffers=" + std::to_string(stats.buffers) + " capacity=" + std::to_string(stats.capacity) +
                       " reusable=" + std::to_string(reusable))
                          .c_str());
                close(actual, expected_pairs);
                actual = {};
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                check(!context->workspace_touched_regions().empty(), "TQ prefill did not consume borrowed scratch");
                context->end_workspace_loan();
                borrowed = false;
                context->set_memory_limit(prior_limit);
            } catch (...) {
                if (borrowed)
                    context->retire_workspace_loan();
                context->set_memory_limit(prior_limit);
                throw;
            }
            std::size_t maximum_upload = 0;
            for (const auto expert : unique)
                for (unsigned role = 0; role < 3; ++role)
                    if (!(permanent_roles & (1u << role)))
                        maximum_upload += table->expert_image_bytes(expert, width);
            check(metric(*cache, "ram_expert_pcie_read_bytes") - before <= double(maximum_upload),
                  "TQ prefill uploaded a permanent role or repeated a selected expert");
        }
    }
    std::cout << "TQ shared eager prefill mixed precision, short/fused/GEMM, permanent roles, partial waves and borrow "
                 "PASS\n";
}

void asymmetric_prefill_oracle(tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr std::int64_t columns = 2560, hidden = 640, experts = 8, routes = 3;
    const auto options = tensor::TensorOptions{}.device(tensor::kCUDA).dtype(tensor::kFloat16);
    auto cache = std::make_shared<TqCache>(0, 64 << 20, 0, false, executor.tq());
    std::array<std::shared_ptr<TqBank>, 3> projections;
    std::array<std::vector<tensor::DenseTensor>, 3> decoded;
    for (unsigned role = 0; role < 3; ++role) {
        const auto input = role == 2 ? hidden : columns, output = role == 2 ? columns : hidden;
        std::vector<Bytes> images;
        for (unsigned expert_id = 0; expert_id < experts; ++expert_id) {
            auto wire =
                role == 2 ? column_expert(expert_id + role, input, output) : expert(expert_id + role, input, output);
            const encoding::TqLayout layout(wire.data(), wire.size());
            std::uint32_t random = 0x1234567u + 101 * expert_id + 8191 * role;
            for (std::size_t i = layout.columns ? layout.packed : layout.scales; i < wire.size(); ++i) {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                wire[i] = static_cast<std::uint8_t>(random);
            }
            for (std::size_t row = 0; row < layout.rows; ++row) {
                auto value = encoding::TqLayout::integer(wire.data() + 64 + row * 8, 8);
                value = (value & ~(std::uint64_t{0xffff} << 40)) | ((std::uint64_t{0x3400} + (row % 8) * 0x80) << 40);
                encoding::TqLayout::integer(wire.data() + 64 + row * 8, value, 8);
            }
            images.push_back(std::move(wire));
        }
        auto bank = std::make_shared<TqBank>();
        bank->cache = cache;
        bank->source_id = cache->add(test_table(std::move(images), input), output);
        bank->experts = experts;
        bank->input = input;
        bank->out = output;
        projections[role] = std::move(bank);
        for (std::int64_t expert_id = 0; expert_id < experts; ++expert_id) {
            const auto image = cache->get(projections[role]->source_id, &expert_id, 1, 0)[0];
            auto dense = cuda::empty({output, input}, options);
            tq_detail::status(
                mfq_tq_decode_rows(cuda::tq::view(image), 0, output, dense.data_ptr(), mfq_current_cuda_stream()));
            decoded[role].push_back(dense.transpose(0, 1).contiguous().to(tensor::kFloat32));
        }
    }
    const TqMoeBanks banks{projections[0], projections[1], projections[2], {}};
    for (const int tokens : {32, 385}) {
        std::vector<std::int64_t> selected(tokens * routes);
        std::vector<float> values(tokens * columns);
        for (int row = 0; row < tokens; ++row) {
            selected[row * routes] = 0;
            selected[row * routes + 1] = tokens == 32 ? 0 : row < 180 ? 1 : 2 + row % 5;
            selected[row * routes + 2] = row < 5 ? 7 : 2 + row % 5;
        }
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = .0125f * std::sin(float(i % columns) * .013f + float(i / columns) * .071f);
        const auto input = cuda::tensor(values).reshape({tokens, columns}).to(options);
        const auto ids = cuda::tensor(selected, options.dtype(tensor::kInt64)).reshape({tokens, routes});
        const auto rows = weights::group_expert_rows(ids, experts);
        auto expected = cuda::empty({tokens * routes, columns}, options);
        for (const auto& group : rows.groups) {
            const auto gathered =
                input.index_select(0, rows.indices().inputs.narrow(0, group.begin, group.count)).to(tensor::kFloat32);
            // Independent dense FP32 products; only the representation's
            // decoder is shared. No routed or phase arithmetic enters here.
            const auto gate = cuda::matmul(gathered, decoded[0][group.expert]).to(tensor::kFloat16);
            const auto up = cuda::matmul(gathered, decoded[1][group.expert]).to(tensor::kFloat16);
            const auto activated =
                cuda::expert_activation(ops::MlpActivation::silu_gated, gate, up, .2).to(tensor::kFloat32);
            const auto down = cuda::matmul(activated, decoded[2][group.expert]).to(tensor::kFloat16);
            expected.index_copy_(0, rows.indices().slots.narrow(0, group.begin, group.count), down);
        }
        std::vector<std::int64_t> unique;
        std::vector<std::vector<std::int64_t>> slots;
        weights::group_routed_experts(selected, experts, unique, &slots);
        const auto context = cuda::default_context(0);
        const auto prior_limit = context->memory_stats().limit;
        std::vector<tensor::DenseTensor> occupied;
        tensor::DenseTensor backing;
        bool borrowed = false;
        try {
            if (tokens == 385) {
                backing = cuda::empty({8 << 20}, options.dtype(tensor::kUInt8));
                executor.drain();
                context->reclaim_idle_memory();
                // The 385-row group declares about 22 MiB of live arithmetic
                // plus 3 MiB of images. The common scheduler keeps 2x
                // headroom: 64 MiB ordinary + 8 MiB loan fits one group and
                // still forces several waves across these eight experts.
                constexpr std::size_t allowance = 64 << 20;
                for (int attempt = 0; context->reusable_workspace_bytes() > allowance && attempt < 8; ++attempt) {
                    occupied.push_back(
                        cuda::empty({static_cast<std::int64_t>(context->reusable_workspace_bytes() - allowance / 2)},
                                    options.dtype(tensor::kUInt8)));
                    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
                }
                const auto reusable = context->reusable_workspace_bytes();
                check(reusable <= allowance, "TQ asymmetric oracle could not occupy idle workspace");
                const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
                context->set_memory_limit(live + allowance - reusable);
                context->begin_workspace_loan({{backing.data_ptr(), backing.nbytes()}}, mfq_current_cuda_stream());
                borrowed = true;
            }
            cuda::RoutedPrefillStats stats;
            auto actual =
                tq_ops::prefill_pairs(*executor.tq(), banks, input, ids, unique, slots, .2f, false, nullptr, &stats);
            const auto result = actual.reshape(expected.sizes()).to(tensor::kFloat32).cpu(),
                       reference = expected.to(tensor::kFloat32).cpu();
            float peak = 0, error = 0;
            for (std::int64_t i = 0; i < result.numel(); ++i) {
                check(std::isfinite(result.data_ptr<float>()[i]), "TQ asymmetric prefill produced nonfinite output");
                peak = std::max(peak, std::abs(reference.data_ptr<float>()[i]));
                error = std::max(error, std::abs(result.data_ptr<float>()[i] - reference.data_ptr<float>()[i]));
            }
            check(error <= std::max(1e-5f, .0025f * peak),
                  "TQ 2560/640 prefill differs from independent dense FP32 products");
            if (tokens == 385)
                check(stats.waves > 1 && stats.buffers > 0,
                      "TQ 2560/640 oracle did not exercise multiple shared upload waves");
            actual = {};
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            if (borrowed) {
                context->end_workspace_loan();
                borrowed = false;
            }
            context->set_memory_limit(prior_limit);
            std::cout << "TQ independent dense oracle K=2560 H=640 M=" << tokens << " waves=" << stats.waves
                      << " max_error=" << error << " magnitude=" << peak << '\n';
        } catch (...) {
            if (borrowed)
                context->retire_workspace_loan();
            context->set_memory_limit(prior_limit);
            throw;
        }
    }
}

void batch_route_observation(const std::shared_ptr<encoding::TqTable>& table, tyloi::cuda::Executor& executor) {
    using namespace tyloi;
    constexpr int tokens = 3, routes = 3, width = 256, experts = 8;
    const auto options = tensor::TensorOptions{}.device(tensor::kCUDA).dtype(tensor::kFloat16);
    const std::vector<std::int32_t> selected{0, 1, 0, 3, 1, 2, 7, 3, 0};
    const auto ids = cuda::tensor(selected, options.dtype(tensor::kInt32)).reshape({tokens, routes});
    const auto input = cuda::full({tokens, width}, .0125, options);
    const auto scores = cuda::full({tokens, routes}, 1.0 / routes, options.dtype(tensor::kFloat32));
    for (const bool split : {false, true})
        for (const bool independent : {false, true}) {
            auto mode = cuda::Executor::current_ffn();
            mode.batch_serial = independent;
            mode.independent = independent;
            auto mode_scope = executor.enter(mode);
            auto cache = std::make_shared<TqCache>(128 << 10, 4 << 20, 0, false, executor.tq());
            const auto make_bank = [&] {
                auto bank = std::make_shared<TqBank>();
                bank->cache = cache;
                bank->source_id = cache->add(table, width);
                bank->experts = experts;
                bank->input = bank->out = width;
                return tensor::Tensor(std::move(bank));
            };
            const std::array gate_up{make_bank(), make_bank()};
            const auto down = make_bank();
            const auto activation = split ? ops::MlpActivation::silu_gated : ops::MlpActivation::relu_squared;
            const auto execute = [&](bool prefill) {
                weights::ExpertBatch batch(std::span{gate_up}.first(split ? 2 : 1), down, tensor::Tensor(ids), 0,
                                           tokens, activation, prefill);
                const auto result =
                    ops::Ffn::routed(tensor::Tensor(input), tensor::Tensor(scores), batch, {.activation = activation});
                return ops::Ffn::combine(result, tensor::Tensor(scores), {}).dense();
            };
            const auto verify = [&](auto work) {
                const auto request_rows = independent ? std::vector<int>{1, 1, 1} : std::vector<int>{tokens};
                weights::PrefillRouteJournal journal(request_rows);
                cache->attach_prefill(journal);
                try {
                    work();
                } catch (...) {
                    cache->detach_prefill(journal);
                    throw;
                }
                cache->detach_prefill(journal);
                const auto heat = journal.refill_heat(0, false);
                // A duplicate retirement repeats the covered interval and makes
                // this journal incomplete; a missing sample leaves it empty.
                check(heat.scores.size() == experts, "TQ batch route sample was missing or duplicated");
                for (int expert = 0; expert < experts; ++expert) {
                    const auto count = std::count(selected.begin(), selected.end(), expert);
                    check(std::abs(heat.scores[expert] - weights::expert_prefill_usage(count, tokens)) < 1e-6f,
                          "TQ batch route heat differs from its selected expert IDs");
                    if (independent) {
                        const auto with_tail = journal.refill_heat(0, true);
                        check(std::abs(with_tail.scores[expert] - heat.scores[expert] - float(count)) < 1e-6f,
                              "TQ independent requests did not receive equal recent-route weight");
                    }
                }
            };
            verify([&] { execute(false); });
            verify([&] { execute(true); });
            auto output = cuda::empty_like(input);
            cuda::DecodeWindow window(mfq_current_cuda_stream());
            auto capture = window.begin_capture();
            while (capture->next()) {
                bool warm;
                try {
                    output.copy_(execute(false));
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
            check(window.valid() && window.nodes(), "TQ batch route observation did not capture");
            verify([&] {
                window.run();
                executor.drain();
            });
        }
    std::cout << "TQ two/three-projection eager, prefill and Graph route samples recorded once; independent requests "
                 "balanced PASS\n";
}

} // namespace tyloi::cuda::test::tq_cache_cases
