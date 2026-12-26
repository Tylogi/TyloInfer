#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/gguf/quad/small_m.h"
#include "engine/backends/cuda/kernels/projection/gguf/quad/storage.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/prefill.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/ops/ops.h"
#include "engine/models/qwen4/ops.h"
#include "engine/models/qwen4_exp/ops.h"
#include "gguf_projection_precision_test.h"
#include "gguf_residual_prepare_test.h"
#include "gguf_quad_storage_test.h"
#include "gguf_iq2_fractional_test.h"
#include "gguf_token_vector_test.h"
#include "gguf_q2_affine_test.h"
#include "gguf_loader_contract_test.h"
#include "dense_projection_contract_test.h"
#include "gguf_normalized_projection_contract_test.h"
#include "gguf_native_activation_contract_test.h"
#include "gguf_dense_pairs_test.h"
#include "gguf_mmq_contract_test.h"
#include "gguf_combined_contract_test.h"
#include "gguf_shared_projection_contract_test.h"
#include "gguf_cpu_expert_contract_test.h"
#include "routed_host_evacuation_test.h"
#include "routed_speculative_contract_test.h"
#include "routed_activation_contract_test.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace gg = tyloi::cuda::gguf;
using tyloi::DenseTensor;
using tyloi::GgmlQuantizedTensor;
using tyloi::Tensor;
static void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
static void same(const ::tyloi::DenseTensor& a, const ::tyloi::DenseTensor& b, const char* message) {
    auto x = a.cpu(), y = b.cpu();
    require(x.sizes() == y.sizes() && x.scalar_type() == y.scalar_type() && x.nbytes() == y.nbytes(), message);
    require(!x.nbytes() || std::memcmp(x.data_ptr(), y.data_ptr(), x.nbytes()) == 0, message);
}
static ::tyloi::DenseTensor values(std::vector<int64_t> shape, ::tyloi::ScalarType dtype, float phase = 0) {
    auto host = ::tyloi::cuda::empty(shape, ::tyloi::TensorOptions{}.device(::tyloi::kCPU).dtype(::tyloi::kFloat32));
    for (int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .127f + phase) * 1.7f;
    return host.to(dtype).to(::tyloi::kCUDA);
}
static ::tyloi::DenseTensor gated(const ::tyloi::DenseTensor& up, const ::tyloi::DenseTensor& gate, bool silu) {
    return up * (silu ? ::tyloi::cuda::silu(gate) : ::tyloi::cuda::sigmoid(gate));
}
static GgmlQuantizedTensor packed_weight(ggml_type type, int rows, int columns, const DenseTensor& bytes, bool quad) {
    GgmlQuantizedTensor weight;
    weight.type = type;
    weight.out = rows;
    weight.neuron_len = columns;
    weight.row_bytes = ggml_row_size(type, columns);
    weight.packed = bytes.to(tyloi::kCUDA);
    if (quad && gg::supports_quad_storage(type)) {
        const auto stream = tyloi::cuda::current_stream();
        const auto native = std::exchange(weight.packed, tyloi::cuda::empty_like(weight.packed));
        gg::pack_quad_storage(type, native.data_ptr(), weight.row_bytes, rows, columns, weight.packed.data_ptr(),
                              stream.stream());
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        weight.quad_storage_rows = rows;
    }
    return weight;
}

static GgmlQuantizedTensor quantized_weight(ggml_type type, int rows, int columns, bool quad = true) {
    auto host = values({rows, columns}, tyloi::kFloat32).cpu();
    auto importance = tyloi::cuda::ones({columns}, host.options());
    const auto row_bytes = ggml_row_size(type, columns);
    auto bytes = tyloi::cuda::empty({static_cast<int64_t>(rows * row_bytes)}, host.options().dtype(tyloi::kUInt8));
    require(ggml_quantize_chunk(type, host.data_ptr<float>(), bytes.data_ptr(), 0, rows, columns,
                                importance.data_ptr<float>()) == bytes.nbytes(),
            "synthetic GGUF quantization failed");
    return packed_weight(type, rows, columns, bytes, quad);
}

static void model_embedding_precision_check() {
    const tyloi::Device device{tyloi::kCUDA, 0};
    const std::array<int64_t, 3> tokens{0, 3, 7};
    const auto ids = tyloi::ops::reshape(tyloi::ops::tensor(tokens, device), {1, 3});
    const std::array<Tensor, 3> tables{
        Tensor{values({8, 256}, tyloi::kFloat32)},
        std::make_shared<GgmlQuantizedTensor>(quantized_weight(GGML_TYPE_Q4_0, 8, 256, false)),
        std::make_shared<GgmlQuantizedTensor>(quantized_weight(GGML_TYPE_Q8_0, 8, 256, false))};
    const auto check = [&](auto& model) {
        model.device = device;
        for (const auto& table : tables) {
            model.embed = table;
            auto expected = tyloi::ops::embedding(ids, table);
            require(expected.scalar_type() == tyloi::kFloat32, "embedding fixture must retain FP32 values");
            auto actual = model.embedding(ids);
            same(actual.dense(), expected.dense(), "target embedding lost precision before draft projection");
            auto repeated = model.repeat_hidden(actual, 4);
            same(repeated.dense(), tyloi::ops::repeat(tyloi::ops::cast(expected, tyloi::kFloat16), {1, 1, 4}).dense(),
                 "target activation conversion changed");
        }
    };
    tyloi::models::qwen4::Model released;
    tyloi::models::qwen4_exp::Model experimental;
    check(released);
    check(experimental);
    std::cout << "Target embedding precision and activation conversion PASS\n";
}

static void check_streamed_projection() {
    using namespace tyloi;
    const int device = cuda::current_stream().device();
    const auto context = cuda::default_context(device);
    struct MemoryLimit {
        std::shared_ptr<cuda::Context> context;
        std::size_t previous;
        ~MemoryLimit() { context->set_memory_limit(previous); }
    } limit{context, context->memory_stats().limit};
    struct Case {
        GgmlQuantizedTensor weight;
        DenseTensor input;
        std::array<DenseTensor, 3> output;
    };
    std::vector<Case> cases;
    constexpr int rows = 32771, columns = 1792, tokens = 79;
    const bool tensorcore = gg::grouped_f16_available(device);
    for (const auto& [format, quad] : {std::pair{GGML_TYPE_Q4_0, false}, std::pair{GGML_TYPE_IQ3_S, true}}) {
        constexpr int seed_rows = 17;
        const auto seed = quantized_weight(format, seed_rows, columns, false).packed.cpu();
        const auto stride = ggml_row_size(format, columns);
        auto encoded = cuda::empty({std::int64_t(rows * stride)}, seed.options());
        for (int row = 0; row < rows; ++row)
            std::memcpy(encoded.data_ptr<std::byte>() + row * stride,
                        seed.data_ptr<std::byte>() + (row % seed_rows) * stride, stride);
        const auto weight = packed_weight(format, rows, columns, encoded, quad);
        require(bool(weight.quad_storage_rows) == quad, "streamed GGUF case has the wrong storage layout");
        for (const auto dtype : {kFloat16, kFloat32}) {
            auto& test = cases.emplace_back(Case{weight, values({tokens, columns}, dtype), {}});
            context->reclaim_idle_memory();
            const auto live = std::max(context->resident_memory_usage(), context->memory_stats().allocated);
            context->set_memory_limit(live + (96u << 20));
            const auto bytes_per_row =
                dtype == kFloat16 ? columns * 2 : columns * 4 + (tensorcore ? columns * 2 : tokens * 4);
            const auto tile = cuda::prefill_weight_rows(rows, bytes_per_row, 32, device, true);
            require(tile > 1 && tile < rows && rows % tile,
                    "test did not select streamed weights with a final partial tile");
            for (auto& actual : test.output)
                actual = gg::project(weight, test.input, false).cpu().to(kFloat32).contiguous();
            context->set_memory_limit(0);
        }
    }
    // Only now materialize the full references so their idle allocator pages
    // cannot make the constrained tests select unstreamed GEMMs.
    for (const auto& test : cases) {
        const auto reference = gg::project(test.weight, test.input, false).cpu().to(kFloat32).contiguous();
        for (const auto& actual : test.output) {
            require(actual.sizes() == reference.sizes(), "streamed projection changed its output shape");
            double error = 0, norm = 0;
            for (std::int64_t index = 0; index < actual.numel(); ++index) {
                const double value = actual.data_ptr<float>()[index];
                const double expected = reference.data_ptr<float>()[index];
                require(std::isfinite(value), "streamed projection produced a nonfinite result");
                error += (value - expected) * (value - expected);
                norm += expected * expected;
            }
            require(error <= 4e-6 * std::max(norm, 1e-30), "streamed prefill changed projection results");
        }
    }
    std::cout << "GGUF streamed dense prefill, partial tiles and repeat workspace reuse PASS\n";
}

static void check_prepared_projection() {
    using namespace tyloi;
    const auto stream = cuda::current_stream().stream();
    for (auto format : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K}) {
        for (int columns : {256, 1536, 2048, 3072, 5120}) {
            const auto weight = quantized_weight(format, 17, columns, false);
            const std::vector<GgmlQuantizedTensor> weights{weight};
            for (auto dtype : {kFloat16, kFloat32}) {
                for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 16, 32}) {
                    const auto input = values({tokens, columns}, dtype);
                    const auto packet = gg::prepare_input(weights, input);
                    const auto prepared = gg::project_input(packet, weights).front();
                    same(prepared, gg::project(weight, input, false), "prepared Q8 changed the output");
                    if (!packet.aligned_m1 && !packet.interleaved.defined()) {
                        auto manual = cuda::empty_like(packet.native);
                        if (dtype == kFloat16)
                            gg::quantize_input_f16(input.data_ptr(), tokens, columns, manual.data_ptr(), stream);
                        else
                            gg::quantize_input(input.data_ptr<float>(), tokens, columns, manual.data_ptr(), stream);
                        same(packet.native, manual, "prepared native Q8 packet differs");
                    }
                    if (format != GGML_TYPE_Q6_K || tokens == 1)
                        continue;
                    const auto batch = prepared.cpu().to(kFloat32).contiguous();
                    double error = 0., norm = 0.;
                    for (int token = 0; token < tokens; ++token) {
                        const auto scalar =
                            gg::project(weight, input.narrow(0, token, 1), false).cpu().to(kFloat32).contiguous();
                        for (int row = 0; row < weight.out; ++row) {
                            const double value = scalar.data_ptr<float>()[row];
                            const double difference = batch.data_ptr<float>()[token * weight.out + row] - value;
                            error += difference * difference;
                            norm += value * value;
                        }
                    }
                    const double tolerance = dtype == kFloat16 ? 1e-3 : 1e-5;
                    require(std::isfinite(error) && error <= tolerance * tolerance * std::max(norm, 1e-30),
                            "Q6_K multi-row projection differs from singleton dot products");
                }
            }
        }
    }
}

static void check_interleaved_projections() {
    using namespace tyloi;
    const auto stream = cuda::current_stream().stream();
    for (int columns : {256, 768, 4096, 6144}) {
        std::vector<GgmlQuantizedTensor> weights;
        for (auto format : {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS})
            for (int rows : {1, 17, 129})
                weights.push_back(quantized_weight(format, rows, columns, false));
        const auto row_bytes = static_cast<std::int64_t>(gg::q8_row_bytes(columns));
        for (auto dtype : {kFloat16, kFloat32}) {
            const auto input = values({8, columns}, dtype);
            const auto options = input.options().dtype(kUInt8);
            auto native = cuda::empty({8 * row_bytes}, options);
            if (dtype == kFloat16)
                gg::quantize_input_f16(input.data_ptr(), 8, columns, native.data_ptr(), stream);
            else
                gg::quantize_input(input.data_ptr<float>(), 8, columns, native.data_ptr(), stream);
            for (int tokens = 2; tokens <= 8; ++tokens) {
                const auto packet = native.narrow(0, 0, tokens * row_bytes);
                if (tokens <= 4) {
                    auto dual = cuda::empty_like(packet);
                    auto interleaved = cuda::empty(
                        {static_cast<std::int64_t>(gg::interleaved_activation_bytes(tokens, columns))}, options);
                    gg::quantize_input_interleaved(input.data_ptr(), dtype == kFloat16, tokens, columns,
                                                   interleaved.data_ptr(), dual.data_ptr(), stream);
                    same(dual, packet, "dual-layout packing changed original Q8 bytes");
                    const auto source = packet.cpu(), actual = interleaved.cpu();
                    std::vector<std::uint8_t> expected(actual.nbytes(), 0);
                    const int capacity = tokens == 2 ? 2 : 4, blocks = columns / 32;
                    const auto block_bytes = row_bytes / blocks;
                    for (int token = 0; token < tokens; ++token)
                        for (int block = 0; block < blocks; ++block) {
                            const auto* q = source.data_ptr<std::uint8_t>() + (token * blocks + block) * block_bytes;
                            for (int word = 0; word < 8; ++word)
                                std::memcpy(expected.data() + ((word * blocks + block) * capacity + token) * 4,
                                            q + 4 + word * 4, 4);
                            ggml_fp16_t scale_bits;
                            std::memcpy(&scale_bits, q, sizeof(scale_bits));
                            const float scale = ggml_fp16_to_fp32(scale_bits);
                            std::memcpy(expected.data() + columns * capacity +
                                            (block * capacity + token) * sizeof(float),
                                        &scale, sizeof(float));
                        }
                    require(std::memcmp(expected.data(), actual.data_ptr(), expected.size()) == 0,
                            "interleaved Q8 changed codes, scales or padding");
                    for (const auto& weight : weights)
                        for (auto output : {kFloat16, kFloat32}) {
                            const auto reference = gg::project_q8(weight, packet, tokens, output, false);
                            same(gg::project_q8(weight, interleaved, tokens, output, true), reference,
                                 "interleaved projection changed output bits");
                            if (dtype == output)
                                same(gg::project(weight, input.narrow(0, 0, tokens)), reference,
                                     "default projection changed its Q8 result");
                        }
                }
                for (const auto& weight : weights)
                    if (weight.type == GGML_TYPE_IQ4_XS)
                        for (auto output : {kFloat16, kFloat32}) {
                            std::vector<DenseTensor> serial;
                            for (int row = 0; row < tokens; ++row)
                                serial.push_back(gg::project_q8(weight, native.narrow(0, row * row_bytes, row_bytes), 1,
                                                                output, false));
                            same(gg::project_q8(weight, packet, tokens, output, false), cuda::cat(serial, 0),
                                 "IQ4_XS changed its reduction across verification widths");
                        }
            }
        }
    }
}

static void check_shared_projection_inputs() {
    tyloi::cuda::test::gguf_shared_projection_contract::verify_shared_projection_inputs();
}

static void check_native_q8_windows() {
    using namespace tyloi;
    const auto stream = cuda::current_stream().stream();
    constexpr int rows = 4099;
    for (int columns : {512, 2048, 3072, 4096}) {
        const auto weight = quantized_weight(GGML_TYPE_Q8_0, rows, columns, false);
        const auto bytes = static_cast<std::int64_t>(gg::q8_row_bytes(columns));
        const auto input = values({32, columns}, kFloat32, .3f);
        auto packet = cuda::empty({32 * bytes}, input.options().dtype(kUInt8));
        gg::quantize_input(input.data_ptr<float>(), 32, columns, packet.data_ptr(), stream);
        for (auto dtype : {kFloat16, kFloat32}) {
            const auto options = input.options().dtype(dtype);
            const auto run = [&](int first, int count) {
                auto out = cuda::empty({3, count, rows}, options);
                std::array<gg::DenseProjection, 3> projections{};
                for (int i = 0; i < 3; ++i)
                    projections[i] = {weight.packed.data_ptr(), weight.row_bytes, rows, out.select(0, i).data_ptr(),
                                      weight.type};
                gg::matvec_group(projections.data(), projections.size(), columns,
                                 packet.data_ptr<std::uint8_t>() + first * bytes, nullptr, count, dtype == kFloat16,
                                 stream);
                return out;
            };
            std::vector<DenseTensor> pairs;
            for (int first = 0; first < 32; first += 2)
                pairs.push_back(run(first, 2));
            const auto expected = cuda::cat(pairs, 1);
            for (int count : {6, 8, 10, 12, 16, 24, 32})
                same(run(0, count), expected.narrow(1, 0, count).contiguous(),
                     "Q8 token tiling changed a projection result");
        }
    }
}

static void check_split_projection_groups() {
    check_native_q8_windows();
    using namespace tyloi;
    for (int columns : {512, 1280, 2048, 3072, 8192}) {
        std::vector<GgmlQuantizedTensor> weights;
        for (int rows : {1, 13, 48, 17, 33, 5, 3, 7, 21})
            weights.push_back(quantized_weight(GGML_TYPE_Q8_0, rows, columns, false));
        for (int rows : {5, 6, 7, 8})
            for (auto type : {kFloat16, kFloat32, kBFloat16}) {
                const auto x = values({1, rows, columns}, type, .4f);
                const auto grouped = gg::project_group(weights, x);
                require(grouped.size() == weights.size(), "split projection group lost a matrix");
                for (std::size_t i = 0; i < weights.size(); ++i)
                    same(grouped[i], gg::project_group({weights[i]}, x).front(),
                         "split projection packet changed its reduction");
            }
    }
}

static void check_iq4_mixed_group() {
    using namespace tyloi;
    for (int columns : {256, 768, 4096, 6144})
        for (auto peer : {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ2_XXS}) {
            const std::vector<GgmlQuantizedTensor> weights{quantized_weight(GGML_TYPE_IQ4_XS, 17, columns),
                                                           quantized_weight(peer, 9, columns)};
            for (int rows : {1, 2, 3, 4, 8})
                for (auto type : {kFloat16, kFloat32, kBFloat16}) {
                    const auto input = values({1, rows, columns}, type);
                    const auto result = gg::project_group(weights, input);
                    require(result.size() == weights.size(), "mixed IQ4_XS group lost a projection");
                    same(result[0], gg::project(weights[0], input), "IQ4_XS mixed group changed its reduction");
                }
        }
}

static void tiled_quad_projection_check() {
    constexpr int columns = 768;
    const auto stream = tyloi::cuda::current_stream().stream();
    const auto row_bytes = static_cast<std::int64_t>(gg::q8_row_bytes(columns));
    for (const auto type : {GGML_TYPE_Q2_K, GGML_TYPE_IQ2_XS}) {
        const auto weight = quantized_weight(type, 36, columns);
        for (const std::int64_t rows : {9, 12, 17}) {
            const auto input = values({rows, columns}, tyloi::kFloat32);
            auto packet = tyloi::cuda::empty({rows * row_bytes}, input.options().dtype(tyloi::kUInt8));
            gg::quantize_input(input.data_ptr<float>(), rows, columns, packet.data_ptr(), stream);
            std::vector<DenseTensor> tiles;
            for (std::int64_t first = 0; first < rows; first += gg::quad_small_m_limit) {
                const auto width = std::min(rows - first, gg::quad_small_m_limit);
                tiles.push_back(gg::project_q8(weight, packet.narrow(0, first * row_bytes, width * row_bytes), width,
                                               tyloi::kFloat32, false));
            }
            const auto expected = tyloi::cuda::cat(tiles, 0);
            same(gg::project_q8(weight, packet, rows, tyloi::kFloat32, false), expected,
                 "tiled quad projection overwrote or changed a token tile");
            same(gg::project(weight, input), expected, "ordinary quad projection missed the tiled Q8 path");
        }
    }
}

static DenseTensor rms_gated_projection(const GgmlQuantizedTensor& weight, const DenseTensor& input,
                                        const DenseTensor& gate, const DenseTensor& norm, bool silu, bool fused) {
    const auto batch = input.size(0), heads = input.size(1), tokens = input.size(2), width = input.size(3);
    const auto rows = batch * tokens, columns = heads * width;
    const bool interleaved = gg::position_major_q8(weight, rows);
    const auto bytes = interleaved ? gg::interleaved_activation_bytes(rows, columns) : rows * gg::q8_row_bytes(columns);
    auto packed = tyloi::cuda::empty({static_cast<int64_t>(bytes)}, input.options().dtype(tyloi::kUInt8));
    const auto stream = tyloi::cuda::current_stream().stream();
    if (fused) {
        if (interleaved)
            gg::quantize_rms_gated_input_interleaved(
                input.data_ptr<float>(), gate.data_ptr<float>(), norm.data_ptr<float>(), batch, heads, tokens, width,
                gate.stride(0), gate.stride(1), 1e-5, silu, packed.data_ptr(), stream);
        else
            gg::quantize_rms_gated_input(input.data_ptr<float>(), gate.data_ptr<float>(), norm.data_ptr<float>(), batch,
                                         heads, tokens, width, gate.stride(0), gate.stride(1), 1e-5, silu,
                                         packed.data_ptr(), stream);
    } else {
        auto normalized = rms_norm_cuda(input.reshape({-1, width}), norm, 1e-5)
                              .reshape_as(input)
                              .transpose(1, 2)
                              .contiguous()
                              .reshape({batch, tokens, columns});
        auto materialized = gated(normalized, gate.contiguous(), silu);
        if (interleaved)
            gg::quantize_input_interleaved(materialized.data_ptr(), false, rows, columns, packed.data_ptr(), nullptr,
                                           stream);
        else
            gg::quantize_input(materialized.data_ptr<float>(), rows, columns, packed.data_ptr(), stream);
    }
    return gg::project_q8(weight, packed, rows, tyloi::kFloat32, interleaved);
}
static double measure(const std::function<::tyloi::DenseTensor()>& fn) {
    tyloi::cuda::Graph graph;
    graph.prepare_memory();
    {
        auto warm = fn();
    }
    graph.capture_begin();
    for (int i = 0; i < 16; ++i) {
        auto output = fn();
    }
    graph.capture_end();
    auto stream = mfq_get_current_cuda_stream(0).stream();
    for (int i = 0; i < 32; ++i)
        graph.replay();
    cudaEvent_t begin, end;
    TYLOINFER_CUDA_CHECK(cudaEventCreate(&begin));
    TYLOINFER_CUDA_CHECK(cudaEventCreate(&end));
    std::vector<double> samples;
    for (int i = 0; i < 3; ++i) {
        TYLOINFER_CUDA_CHECK(cudaEventRecord(begin, stream));
        for (int n = 0; n < 32; ++n)
            graph.replay();
        TYLOINFER_CUDA_CHECK(cudaEventRecord(end, stream));
        TYLOINFER_CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0;
        TYLOINFER_CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        samples.push_back(ms * 1000. / 512);
    }
    TYLOINFER_CUDA_CHECK(cudaEventDestroy(begin));
    TYLOINFER_CUDA_CHECK(cudaEventDestroy(end));
    std::sort(samples.begin(), samples.end());
    return samples[1];
}
#include "gguf_small_window_rms_test.h"
int main(int argc, char** argv) try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
    const MfqCudaGuard guard(0);
    tyloi::cuda::Executor executor({}, 0);
    auto execution = executor.enter();
    const auto stream = mfq_get_current_cuda_stream(0);
    if (argc > 1 && std::string_view(argv[1]) == "--rms-only") {
        small_window_rms_checks();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    const auto check = argc == 2 ? std::string_view(argv[1]) : std::string_view{};
    if (check == "--routed-activation-contract") {
        tyloi::cuda::test::verify_routed_activation_contract();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        return 0;
    }
    if (check == "--routed-speculative-contract") {
        tyloi::cuda::test::verify_routed_speculative_contract(tyloi::Device(tyloi::kCUDA, 0));
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        return 0;
    }
    if (check == "--cpu-expert-contract" || check == "--cpu-auto-balance-contract") {
        if (check == "--cpu-expert-contract")
            tyloi::cuda::test::verify_gguf_cpu_expert_contract();
        else
            tyloi::cuda::test::verify_gguf_cpu_auto_balance_contract();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--host-evacuation-contract") {
        tyloi::cuda::test::verify_routed_host_evacuation(tyloi::Device(tyloi::kCUDA, 0));
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        return 0;
    }
    if (check == "--combined-contract") {
        tyloi::cuda::test::verify_gguf_combined_contract(executor);
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--mmq-contract") {
        tyloi::cuda::test::verify_gguf_mmq_contract(executor);
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--dense-pairs-contract") {
        gguf_dense_pairs_test::run_m1_affine_k();
        gguf_dense_pairs_test::run_aligned_m1();
        gguf_dense_pairs_test::run_dense_format_pairs();
        gguf_dense_pairs_test::run_long_dense_pairs();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--native-activation-contract") {
        gguf_storage_test::verify_gguf_native_fused_rms_input();
        gguf_storage_test::verify_gguf_native_fused_residual_input();
        gguf_storage_test::verify_gguf_residual_rms_order();
        gguf_storage_test::verify_gguf_native_fused_hidden_quantization();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--normalized-projection-contract") {
        gguf_storage_test::verify_gguf_weight_packet_preferences();
        gguf_storage_test::verify_gguf_corrected_normalized_input();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--model-embedding-contract") {
        model_embedding_precision_check();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--small-f32-projection-check") {
        tyloi::cuda::test::verify_dense_projection_contract();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        return 0;
    }
    if (check == "--loader-contract-check") {
        tyloi::cuda::test::verify_gguf_loader_contract();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--quad-storage-check" || check == "--quad-token-vector-check" ||
        check == "--q2-packed-affine-check" || check == "--quad-decode-check") {
        if (check == "--quad-storage-check") {
            std::cout.setf(std::ios::unitbuf);
            gguf_storage_test::run_quad_compute_storage();
            gguf_storage_test::run_iq2_fractional_cpu_reference();
            gguf_storage_test::run_quad_token_vectors();
            gguf_storage_test::run_q2_packed_affine();
        } else if (check == "--quad-token-vector-check")
            gguf_storage_test::run_quad_token_vectors();
        else if (check == "--q2-packed-affine-check")
            gguf_storage_test::run_q2_packed_affine();
        else
            gguf_storage_test::run_quad_decode_views();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--residual-pre-check") {
        gguf_residual_prepare_test::run_gguf_residual_pre_runtime();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (argc == 5 && std::string_view(argv[1]) == "--residual-activation-bench") {
        gguf_residual_prepare_test::run_gguf_residual_activation(std::stoi(argv[2]), std::stoi(argv[3]),
                                                                 std::stoi(argv[4]));
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--prefill-stream-check") {
        check_streamed_projection();
        ggml_quantize_free();
        return 0;
    }
    if (check == "--prefill-precision-check" || check == "--parallel-projection-check") {
        if (check == "--prefill-precision-check") {
            gguf_projection_precision_test::check_prefill_precision();
        } else {
            if (!tyloi::cuda::default_context(stream.device_index())->supports_async_allocations())
                return 77;
            gguf_projection_precision_test::check_parallel_projection(executor);
        }
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--prepared-projection-check") {
        check_prepared_projection();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    if (check == "--interleaved-projection-check" || check == "--iq4-decode-consistency-check") {
        check_interleaved_projections();
        if (check == "--interleaved-projection-check")
            check_split_projection_groups();
        if (check == "--interleaved-projection-check")
            check_shared_projection_inputs();
        else
            check_iq4_mixed_group();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        ggml_quantize_free();
        return 0;
    }
    const bool benchmark = argc > 1 && std::string_view(argv[1]) == "--bench";
    int cases = 0;
    for (int tokens : {2, 3, 4})
        for (int width : {32, 256, 512, 17408})
            for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32})
                for (bool silu : {false, true}) {
                    auto up = values({tokens, width}, dtype), gate = values({tokens, width}, dtype, .7f);
                    auto old_up = up.cpu(), old_gate = gate.cpu();
                    auto materialized = gated(up, gate, silu);
                    auto expected = ::tyloi::cuda::empty({int64_t(gg::interleaved_activation_bytes(tokens, width))},
                                                         up.options().dtype(::tyloi::kUInt8));
                    auto storage = ::tyloi::cuda::empty({expected.numel() + 32}, expected.options());
                    storage.fill_(165);
                    auto actual = storage.narrow(0, 16, expected.numel());
                    gg::quantize_input_interleaved(materialized.data_ptr(), dtype == ::tyloi::kFloat16, tokens, width,
                                                   expected.data_ptr(), nullptr, stream.stream());
                    gg::quantize_gated_input_interleaved(up.data_ptr(), gate.data_ptr(), dtype == ::tyloi::kFloat16,
                                                         tokens, width, silu, actual.data_ptr(), stream.stream());
                    same(actual, expected, "interleaved gate differs from separate activation/multiply/quantization");
                    same(up, old_up, "interleaved gate modified its up input");
                    same(gate, old_gate, "interleaved gate modified its gate input");
                    auto host = storage.cpu();
                    for (int i = 0; i < 16; ++i)
                        require(host.data_ptr<uint8_t>()[i] == 165 &&
                                    host.data_ptr<uint8_t>()[host.numel() - 16 + i] == 165,
                                "interleaved packing overwrote its bounds");
                    ++cases;
                }
    for (auto geometry : {std::pair{1, 2}, std::pair{1, 3}, std::pair{1, 4}, std::pair{2, 1}, std::pair{2, 2},
                          std::pair{3, 1}, std::pair{4, 1}})
        for (int width : {32, 128, 160})
            for (bool silu : {false, true}) {
                const auto [batch, tokens] = geometry;
                const int heads = 8, columns = heads * width, rows = batch * tokens;
                for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32}) {
                    auto x = values({batch, tokens, columns}, dtype);
                    auto head_gate = values({batch, tokens, heads, width + 7}, dtype, .6f).narrow(3, 0, width);
                    auto flat_gate = head_gate.contiguous().reshape_as(x);
                    auto materialized = gated(x, flat_gate, silu);
                    auto expected = ::tyloi::cuda::empty({int64_t(gg::interleaved_activation_bytes(rows, columns))},
                                                         x.options().dtype(::tyloi::kUInt8));
                    auto actual = ::tyloi::cuda::empty_like(expected);
                    gg::quantize_input_interleaved(materialized.data_ptr(), dtype == ::tyloi::kFloat16, rows, columns,
                                                   expected.data_ptr(), nullptr, stream.stream());
                    gg::quantize_gated_head_input_interleaved(
                        x.data_ptr(), head_gate.data_ptr(), dtype == ::tyloi::kFloat16, batch, tokens, heads, width,
                        head_gate.stride(0), head_gate.stride(1), head_gate.stride(2), silu, actual.data_ptr(),
                        stream.stream());
                    same(actual, expected, "strided head gate changed its position-major packet");
                    ++cases;
                }
                auto attended = values({batch, heads, tokens, width}, ::tyloi::kFloat32),
                     norm = values({width}, ::tyloi::kFloat32, .8f);
                auto gate = values({batch, tokens, columns + 13}, ::tyloi::kFloat32, .4f).narrow(2, 0, columns);
                auto normalized = rms_norm_cuda(attended.reshape({-1, width}), norm, 1e-5)
                                      .reshape_as(attended)
                                      .transpose(1, 2)
                                      .contiguous()
                                      .reshape({batch, tokens, columns});
                auto materialized = gated(normalized, gate.contiguous(), silu);
                auto expected = ::tyloi::cuda::empty({int64_t(gg::interleaved_activation_bytes(rows, columns))},
                                                     attended.options().dtype(::tyloi::kUInt8));
                auto actual = ::tyloi::cuda::empty_like(expected);
                gg::quantize_input_interleaved(materialized.data_ptr(), false, rows, columns, expected.data_ptr(),
                                               nullptr, stream.stream());
                gg::quantize_rms_gated_input_interleaved(
                    attended.data_ptr<float>(), gate.data_ptr<float>(), norm.data_ptr<float>(), batch, heads, tokens,
                    width, gate.stride(0), gate.stride(1), 1e-5, silu, actual.data_ptr(), stream.stream());
                same(actual, expected, "grouped RMS/gate changed its position-major packet");
                ++cases;
            }
    const auto projector = executor.projector(tyloi::cuda::Executor::current_ffn());
    int projections = 0;
    for (auto type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
        const int rows = 36, columns = 512, heads = 4, width = columns / heads;
        auto image = std::make_shared<GgmlQuantizedTensor>(quantized_weight(type, rows, columns));
        const Tensor weight = image;
        for (int tokens : {1, 2, 3, 4, 5, 8, 32})
            for (auto dtype : {::tyloi::kFloat16, ::tyloi::kFloat32})
                for (bool silu : {false, true}) {
                    auto up = values({1, tokens, columns}, dtype);
                    auto head_gate = values({1, tokens, heads, width + 7}, dtype, .5f).narrow(3, 0, width);
                    auto gate = head_gate.contiguous().reshape_as(up);
                    const auto mode = silu ? InputGateMode::Silu : InputGateMode::Sigmoid;
                    const auto expected = projector.run(weight, gated(up, gate, silu));
                    const auto fused = gg::project_gated(*image, up, gate, silu);
                    require(fused.defined(), "eligible GGUF gate rejected fused Q8 preparation");
                    same(projector.gated(weight, up, gate, mode), expected,
                         "GGUF gated projection changed the unfused result");
                    same(fused, expected, "GGUF fused Q8 preparation or projection changed the unfused result");
                    require(gg::project_gated(*image, up, head_gate, silu).defined(),
                            "eligible strided head gate missed Q8 preparation");
                    same(projector.gated(weight, up, head_gate, mode), expected,
                         "GGUF head-gated projection changed output");
                    auto attended =
                        up.to(::tyloi::kFloat32).reshape({1, tokens, heads, width}).transpose(1, 2).contiguous();
                    auto norm = values({width}, ::tyloi::kFloat32, .8f), fg = gate.to(::tyloi::kFloat32);
                    same(rms_gated_projection(*image, attended, fg, norm, silu, true),
                         rms_gated_projection(*image, attended, fg, norm, silu, false),
                         "GGUF grouped RMS/gate projection changed output");
                    projections += 4;
                    if (benchmark && tokens >= 2 && tokens <= 4 && dtype == ::tyloi::kFloat16 && silu) {
                        double old_us = measure([&] { return projector.run(weight, gated(up, gate, true)); });
                        double new_us = measure([&] { return projector.gated(weight, up, gate, InputGateMode::Silu); });
                        std::cout << nlohmann::json{{"format", ggml_type_name(type)},
                                                    {"M", tokens},
                                                    {"rows", rows},
                                                    {"K", columns},
                                                    {"ordinary_us", old_us},
                                                    {"fused_us", new_us},
                                                    {"ratio", new_us / old_us},
                                                    {"scope", "gating, Q8 packing and projection"}}
                                         .dump()
                                  << std::endl;
                    }
                    if (tokens == 3 && dtype == ::tyloi::kFloat16 && silu) {
                        {
                            tyloi::cuda::Graph graph;
                            graph.prepare_memory();
                            {
                                auto warm = projector.gated(weight, up, head_gate, InputGateMode::Silu);
                            }
                            graph.capture_begin();
                            auto output = projector.gated(weight, up, head_gate, InputGateMode::Silu);
                            graph.capture_end();
                            for (int iteration = 0; iteration < 3; ++iteration) {
                                up.copy_(values({1, tokens, columns}, dtype, float(iteration) * .3f));
                                graph.replay();
                                same(output, projector.run(weight, gated(up, gate, true)),
                                     "changing-input Graph replay changed fused projection");
                            }
                        }
                        tyloi::cuda::Graph rms_graph;
                        rms_graph.prepare_memory();
                        {
                            auto warm = rms_gated_projection(*image, attended, fg, norm, true, true);
                        }
                        rms_graph.capture_begin();
                        auto rms_output = rms_gated_projection(*image, attended, fg, norm, true, true);
                        rms_graph.capture_end();
                        for (int iteration = 0; iteration < 3; ++iteration) {
                            attended.copy_(
                                values({1, heads, tokens, width}, ::tyloi::kFloat32, float(iteration) * .4f));
                            rms_graph.replay();
                            same(rms_output, rms_gated_projection(*image, attended, fg, norm, true, false),
                                 "changing-input RMS/gate Graph replay changed projection");
                        }
                    }
                }
    }
    bool invalid = false;
    auto x = values({1, 32}, ::tyloi::kFloat32),
         packet = ::tyloi::cuda::empty({1024}, x.options().dtype(::tyloi::kUInt8));
    try {
        gg::quantize_gated_input_interleaved(x.data_ptr(), x.data_ptr(), false, 1, 32, true, packet.data_ptr(),
                                             stream.stream());
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    require(invalid, "invalid interleaved token count accepted");
    small_window_rms_checks();
    tiled_quad_projection_check();
    TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
    ggml_quantize_free();
    std::cout << "Small-window gated packing PASS cases=" << cases << " exact_projections=" << projections
              << "; immutable inputs, guard bytes, padded strides, batched rows and changing-input Graph replay PASS"
              << std::endl;
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
