#include "tests/support/check.h"
#include "gguf_prefill_fusion_cases.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/working_set.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/kernels/elementwise/activation_raw.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <cmath>
#include <exception>
#include <iostream>
#include <string_view>

using tyloi::cuda::gguf::gguf_prefill_acc_rms;
using tyloi::cuda::gguf::gguf_prefill_materialize;
using tyloi::cuda::gguf::gguf_prefill_product;
using tyloi::cuda::gguf::gguf_rms_gated_product;
using tyloi::cuda::gguf::GgufPrefillInputScope;
using tyloi::cuda::gguf::GgufPrefillProduct;
using tyloi::encoding::GgmlQuantizedTensor;
using tyloi::tensor::DenseTensor;

int main(int argc, char** argv) try {
    using namespace gguf_prefill;
    const auto option = argc == 2 ? std::string_view(argv[1]) : std::string_view{};
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || !device_count)
        return 77;
    const bool verification_recency = option == "--speculative-journal-check";
    const bool row_graph = option == "--row-graph-check";
    const bool row_prefetch = option == "--row-prefetch-check";
    const bool prefix_loan = option == "--prefix-dense-loan-check";
    const bool routed_mmq = option == "--routed-mmq-check";
    const bool mmq_schedule = option == "--mmq-schedule-check";
    const bool mmq_swiglu = option == "--mmq-swiglu-check";
    const bool decode_residency = option == "--admitted-decode-check";
    const bool gated_input = option == "--gated-input-check";
    if (!verification_recency && !row_graph && !row_prefetch && !prefix_loan && !routed_mmq && !mmq_schedule &&
        !mmq_swiglu && !decode_residency && !gated_input && !tyloi::cuda::gguf::grouped_f16_available(0))
        return 77;
    const MfqCudaGuard guard(0);
    tyloi::cuda::Executor executor({}, 0);
    auto execution = executor.enter();
    if (prefix_loan || row_graph) {
        int can_map = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0));
        if (!can_map)
            return tyloi::test::skip_test("host memory mapping unavailable");
    }
    if (prefix_loan) {
        tyloi::cuda::test::verify_prefix_dense_loan();
        return 0;
    }
    if (row_prefetch) {
        tyloi::cuda::test::verify_row_prefetch_contract();
        return 0;
    }
    if (option.empty()) {
        test_routed_ssd_policy();
    }
    if (verification_recency) {
        test_verification_resident_recency();
        return 0;
    }
    if (row_graph) {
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
        if (!tyloi::cuda::test::gguf_mmq_schedule_contract::verify_mmq_schedule(mfq_current_cuda_device()))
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
    const auto stream = mfq_get_current_cuda_stream(0);
    test_residual_inputs(stream);
    int cases = 0, skipped = 0;
    double worst = 0;
    for (int heads : {3, 7, 48})
        for (int width : {17, 32, 64, 128, 192, 320})
            for (bool silu : {false, true}) {
                const int batch = 2, tokens = 19, cols = heads * width, stride = cols + 11;
                auto x = ::tyloi::cuda::empty(
                    {batch, heads, tokens, width},
                    tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32).device(tyloi::tensor::kCPU));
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
                auto gpu = x.to(tyloi::tensor::kCUDA), gate = g.to(tyloi::tensor::kCUDA).narrow(2, 0, cols),
                     weight = norm.to(tyloi::tensor::kCUDA);
                auto packed =
                    ::tyloi::cuda::empty({batch * tokens, cols}, gpu.options().dtype(tyloi::tensor::kFloat16));
                auto exp = ::tyloi::cuda::empty({batch * tokens}, gpu.options().dtype(tyloi::tensor::kInt32));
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
                                                   gpu.options().dtype(tyloi::tensor::kUInt8)),
                         expected = ::tyloi::cuda::empty_like(q8);
                    tyloi::cuda::gguf::quantize_rms_gated_input(
                        gpu.data_ptr<float>(), gate.data_ptr<float>(), weight.data_ptr<float>(), batch, heads, tokens,
                        width, gate.stride(0), gate.stride(1), 1e-5f, silu, q8.data_ptr(), stream.stream());
                    tyloi::cuda::gguf::quantize_input(gated.data_ptr<float>(), batch * tokens, cols,
                                                      expected.data_ptr(), stream.stream());
                    auto a = q8.to(tyloi::tensor::kCPU), r = expected.to(tyloi::tensor::kCPU);
                    require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                            "Sigmoid/SiLU RMS Q8 packet differs from reference");
                }
                auto packed_cpu = packed.to(tyloi::tensor::kCPU), reference_cpu = reference.to(tyloi::tensor::kCPU),
                     reference_exp_cpu = reference_exp.to(tyloi::tensor::kCPU);
                auto actual = packed.to(tyloi::tensor::kFloat32).to(tyloi::tensor::kCPU),
                     exps = exp.to(tyloi::tensor::kCPU);
                require(std::memcmp(packed_cpu.data_ptr(), reference_cpu.data_ptr(), packed_cpu.nbytes()) == 0 &&
                            std::memcmp(exps.data_ptr(), reference_exp_cpu.data_ptr(), exps.nbytes()) == 0,
                        "fused prefill differs from ordinary RMS/layout/gate/scale arithmetic");
                double error = 0, energy = 0, maxerr = 0, peak = 0;
                // Restore a scaled gate at consumption and preserve every FP32 operation
                // used by the ordinary gate path, including padded batch/token strides.
                auto gate_half = g.to(tyloi::tensor::kFloat16), decoded_gate = gate_half.to(tyloi::tensor::kFloat32);
                auto gr = ::tyloi::cuda::empty({batch * tokens}, x.options().dtype(tyloi::tensor::kInt32));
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
                auto encoded_gpu = gate_half.to(tyloi::tensor::kCUDA),
                     decoded_gpu = decoded_gate.to(tyloi::tensor::kCUDA);
                auto gr_gpu = gr.to(tyloi::tensor::kCUDA), gc_gpu = gc.to(tyloi::tensor::kCUDA);
                tyloi::cuda::gguf::pack_rms_gated_prefill(gpu.data_ptr<float>(), decoded_gpu.data_ptr<float>(),
                                                          weight.data_ptr<float>(), batch, heads, tokens, width,
                                                          tokens * stride, stride, 1e-5f, silu, reference.data_ptr(),
                                                          reference_exp.data_ptr<int32_t>(), stream.stream());
                tyloi::cuda::gguf::pack_rms_scaled_gate_prefill(
                    gpu.data_ptr<float>(), encoded_gpu.data_ptr(), weight.data_ptr<float>(), gr_gpu.data_ptr<int32_t>(),
                    gc_gpu.data_ptr<int32_t>(), batch, heads, tokens, width, tokens * stride, stride, 1e-5f, silu,
                    packed.data_ptr(), exp.data_ptr<int32_t>(), stream.stream());
                auto encoded_result = packed.to(tyloi::tensor::kCPU),
                     decoded_result = reference.to(tyloi::tensor::kCPU);
                auto encoded_exp = exp.to(tyloi::tensor::kCPU), decoded_exp = reference_exp.to(tyloi::tensor::kCPU);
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
    auto x = ::tyloi::cuda::empty(
        {2, 512, 127}, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32).device(tyloi::tensor::kCUDA));
    x.fill_(.375);
    tyloi::tensor::DenseTensor half, exp;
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
            auto actual = half.to(tyloi::tensor::kFloat32).to(tyloi::tensor::kCPU), exps = exp.to(tyloi::tensor::kCPU);
            for (int64_t i = 0; i < actual.numel(); ++i)
                require(std::ldexp(actual.data_ptr<float>()[i], exps.data_ptr<int32_t>()[i / 127]) == .375f,
                        "shared input changed values");
        }
    }
    require(!GgufPrefillInputScope::lookup(x, half, exp), "destroyed scope remained visible");
    for (int columns : {128, 256})
        for (int rows : {9, 33}) {
            auto weights = ::tyloi::cuda::empty(
                {rows, columns},
                tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
            for (int64_t i = 0; i < weights.numel(); ++i)
                weights.data_ptr<float>()[i] = float(std::sin(i * .013) * .4);
            const auto row_bytes = ggml_row_size(GGML_TYPE_Q8_0, columns);
            auto bytes =
                ::tyloi::cuda::empty({int64_t(rows * row_bytes)}, weights.options().dtype(tyloi::tensor::kUInt8));
            for (int row = 0; row < rows; ++row)
                quantize_row_q8_0_ref(weights.data_ptr<float>() + row * columns,
                                      reinterpret_cast<block_q8_0*>(bytes.data_ptr<uint8_t>() + row * row_bytes),
                                      columns);
            tyloi::encoding::GgmlQuantizedTensor w;
            w.type = GGML_TYPE_Q8_0;
            w.out = rows;
            w.neuron_len = columns;
            w.row_bytes = row_bytes;
            w.packed = bytes.to(tyloi::tensor::kCUDA);
            auto values = ::tyloi::cuda::empty({512, columns}, weights.options());
            for (int64_t i = 0; i < values.numel(); ++i)
                values.data_ptr<float>()[i] = float(std::cos(i * .071) * 3.);
            auto input = values.to(tyloi::tensor::kCUDA);
            GgufPrefillInputScope scope(input);
            const auto product = gguf_prefill_product(w, input);
            require(product.defined(), "normalized FP16 prefill product missing");
            const auto raw = product.values.to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32),
                       re = product.row_exponents.to(tyloi::tensor::kCPU),
                       ce = product.column_exponents.to(tyloi::tensor::kCPU);
            const auto reference =
                tyloi::cuda::gguf::project(w, input).to(tyloi::tensor::kCPU, tyloi::tensor::kFloat32);
            for (int64_t i = 0; i < reference.numel(); ++i)
                require(std::ldexp(raw.data_ptr<float>()[i],
                                   re.data_ptr<int32_t>()[i / rows] + ce.data_ptr<int32_t>()[i % rows]) ==
                            reference.data_ptr<float>()[i],
                        "scaled GEMM product reconstruction changed values");
            auto attended = input.reshape({1, 512, 4, columns / 4}).permute({0, 2, 1, 3}).contiguous();
            auto norm = ::tyloi::cuda::empty({columns / 4}, input.options());
            norm.fill_(.75);
            GgufPrefillProduct scaled_gate{
                input.to(tyloi::tensor::kFloat16),
                ::tyloi::cuda::zeros({512}, input.options().dtype(tyloi::tensor::kInt32)),
                ::tyloi::cuda::zeros({columns}, input.options().dtype(tyloi::tensor::kInt32))};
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
            auto host = ::tyloi::cuda::empty(
                {tokens, columns},
                tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32).device(tyloi::tensor::kCPU));
            auto residual = ::tyloi::cuda::empty_like(host), weight = ::tyloi::cuda::empty({columns}, host.options());
            auto re = ::tyloi::cuda::empty({tokens}, host.options().dtype(tyloi::tensor::kInt32)),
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
            auto raw = host.to(tyloi::tensor::kFloat16);
            auto restored = raw.to(tyloi::tensor::kFloat32);
            for (int64_t i = 0; i < host.numel(); ++i)
                restored.data_ptr<float>()[i] =
                    std::ldexp(restored.data_ptr<float>()[i],
                               re.data_ptr<int32_t>()[i / columns] + ce.data_ptr<int32_t>()[i % columns]);
            const GgufPrefillProduct product{raw.to(tyloi::tensor::kCUDA), re.to(tyloi::tensor::kCUDA),
                                             ce.to(tyloi::tensor::kCUDA)};
            auto gpu_residual = residual.to(tyloi::tensor::kFloat16).to(tyloi::tensor::kCUDA),
                 gpu_weight = weight.to(tyloi::tensor::kCUDA);
            const auto expected =
                acc_rms_norm_f16_cuda(gpu_residual, restored.to(tyloi::tensor::kCUDA), gpu_weight, 1e-5, offset);
            const auto actual = gguf_prefill_acc_rms(product, gpu_residual, gpu_weight, 1e-5, offset);
            for (int i = 0; i < 2; ++i) {
                auto a = actual[i].to(tyloi::tensor::kCPU), r = expected[i].to(tyloi::tensor::kCPU);
                require(std::memcmp(a.data_ptr(), r.data_ptr(), a.nbytes()) == 0,
                        "fused product restoration/residual/RMS changed FP16 rounding or reduction");
            }
        }
    TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
    require(cases > 0, "no fused RMS gated prefill geometry ran");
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
