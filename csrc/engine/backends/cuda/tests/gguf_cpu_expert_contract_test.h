#pragma once

#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/ops/ffn/experts/gguf_cpu.h"
#include "engine/ops/ffn.h"
#include "engine/weights/encoding/gguf/decode.h"
#include "engine/weights/moe/batch.h"
#include "engine/weights/moe/residency/startup_profile.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <utility>

namespace tyloi::cuda::test {
namespace gguf_cpu_expert_contract_detail {

using gguf_storage_test::require;
namespace host_math = cpu::gguf;
constexpr int width = 256, routes = 3;
constexpr std::array cpu_formats{
    GGML_TYPE_Q2_K,    GGML_TYPE_Q3_K,   GGML_TYPE_Q4_K,    GGML_TYPE_Q5_K,  GGML_TYPE_Q6_K,  GGML_TYPE_Q8_0,
    GGML_TYPE_Q4_0,    GGML_TYPE_Q4_1,   GGML_TYPE_Q5_0,    GGML_TYPE_Q5_1,  GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_XS,
    GGML_TYPE_IQ4_NL,  GGML_TYPE_Q2_0,   GGML_TYPE_MXFP4,   GGML_TYPE_NVFP4, GGML_TYPE_TQ2_T, GGML_TYPE_TQK4,
    GGML_TYPE_TQK5,    GGML_TYPE_TQK6,   GGML_TYPE_TQK7,    GGML_TYPE_TQP5,  GGML_TYPE_TQP6,  GGML_TYPE_TQP7};

inline void row_payload(std::span<std::byte> bytes, ggml_type type) {
    uint32_t seed = 0x3f718621;
    for (auto& value : bytes) {
        seed = seed * 1664525u + 1013904223u;
        value = std::byte(seed >> 24);
    }
    const auto block = ggml_type_size(type);
    for (std::size_t i = 0; i < bytes.size(); i += block) {
        auto* p = bytes.data() + i;
        const float scale[] = {.03125f, -.015625f, 0.f, .000030517578125f};
        const auto d = ggml_fp32_to_fp16(scale[(i / block) % 4]);
        const auto put = [&](std::size_t offset) { std::memcpy(p + offset, &d, 2); };
        if (type == GGML_TYPE_Q2_K) {
            put(offsetof(block_q2_K, d));
            put(offsetof(block_q2_K, dmin));
        } else if (type == GGML_TYPE_Q3_K)
            put(offsetof(block_q3_K, d));
        else if (type == GGML_TYPE_Q6_K)
            put(offsetof(block_q6_K, d));
        else if (type == GGML_TYPE_MXFP4)
            p[0] = std::byte(120 + i / block % 8);
        else if (type == GGML_TYPE_NVFP4) {
            for (int j = 0; j < 4; ++j)
                p[j] = std::byte(32 + (i / block + j) % 16);
        } else if (type == GGML_TYPE_IQ1_M) {
            auto* q = reinterpret_cast<block_iq1_m*>(p);
            for (int j = 0; j < 4; ++j) {
                uint16_t value;
                std::memcpy(&value, q->scales + 2 * j, 2);
                value = (value & 0xfff) | (((d >> (4 * j)) & 15) << 12);
                std::memcpy(q->scales + 2 * j, &value, 2);
            }
        } else {
            put(0);
            if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1)
                put(2);
        }
    }
}

inline void row_math() {
    using gguf_storage_test::Source;
    constexpr int rows = 17, tokens = 4;
    for (const auto type : cpu_formats) {
        const int block = int(ggml_blck_size(type));
        const std::vector<int> columns_set{block, block * 3, block * 10};
        std::cerr << "cpu_row_contract format=" << ggml_type_name(type) << '\n';
        for (const int columns : columns_set) {
            Source source;
            source.add("projection", {rows, columns}, type);
            std::vector<std::byte> packed(source.find_tensor("projection")->nbytes);
            source.tensor_reader("projection")(0, packed.data(), packed.size());
            row_payload(packed, type);
            const auto stride = tyloi::gguf::row_bytes(type, columns);
            const host_math::Projection weights{reinterpret_cast<const std::uint8_t*>(packed.data()), stride, type,
                                                rows, columns};
            require(host_math::input_supported(type) && host_math::down_supported(type),
                    "CPU projection missing a Gate/Up or Down capability");
            const int kind = host_math::activation_kind(type);
            const auto packet = host_math::input_bytes(columns, type);
            std::array<std::vector<std::byte>, tokens> activation;
            std::array<const void*, tokens> inputs;
            std::array<std::array<float, rows>, tokens> out{}, serial{};
            std::array<float*, tokens> results;
            std::vector<float> input(columns), decoded_input(tokens * columns), decoded_weights(rows * columns);
            for (int row = 0; row < rows; ++row)
                tyloi::gguf::decode_row(type, packed.data() + row * stride, decoded_weights.data() + row * columns,
                                        columns);
            for (int token = 0; token < tokens; ++token) {
                for (int col = 0; col < columns; ++col)
                    input[col] = .31f * std::sin(float(col * 13 + token * 23) * .017f);
                if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                    // Distinct group ranges and exact half steps expose reciprocal rounding.
                    const float peak = float(token + 1) * .09375f;
                    input[0] = peak;
                    for (int i = 1; i < 32; ++i)
                        input[i] = (i - 15.5f) * (peak / 127.f);
                }
                activation[token].resize(packet);
                inputs[token] = activation[token].data();
                results[token] = out[token].data();
                host_math::quantize_input(input.data(), activation[token].data(), columns, type);
                if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                    const auto* groups = static_cast<const block_q8_0*>(inputs[token]);
                    for (int g = 0; g < columns / 32; ++g) {
                        const auto* x = input.data() + 32 * g;
                        float maximum = 0;
                        for (int i = 0; i < 32; ++i)
                            maximum = std::max(maximum, std::abs(x[i]));
                        const float scale = maximum / 127.f;
                        require(groups[g].d == ggml_fp32_to_fp16(scale),
                                "Affine group scale differs from device packing");
                        for (int i = 0; i < 32; ++i) {
                            const auto code = scale ? std::round(x[i] / scale) : 0.f;
                            require(groups[g].qs[i] == code, "Affine group codes differ from device packing");
                        }
                    }
                }
                if (kind == GGML_TYPE_Q8_K) {
                    dequantize_row_q8_K(static_cast<const block_q8_K*>(inputs[token]),
                                        decoded_input.data() + token * columns, columns);
                } else if (kind == GGML_TYPE_Q8_1) {
                    const auto* q = static_cast<const block_q8_1*>(inputs[token]);
                    for (int i = 0; i < columns; ++i)
                        decoded_input[token * columns + i] = ggml_fp16_to_fp32(q[i / 32].d) * q[i / 32].qs[i % 32];
                } else {
                    dequantize_row_q8_0(static_cast<const block_q8_0*>(inputs[token]),
                                        decoded_input.data() + token * columns, columns);
                }
                auto* output = serial[token].data();
                host_math::project(weights, &inputs[token], 1, &output, 0, rows, {});
            }
            for (int m = 1; m <= tokens; ++m) {
                host_math::project(weights, inputs.data(), m, results.data(), 0, rows, {});
                require(std::memcmp(serial.data(), out.data(), m * rows * sizeof(float)) == 0,
                        "batched CPU GGUF projection changed serial output bytes");
                host_math::project(weights, inputs.data(), m, results.data(), 0, rows, {false, false, true});
                require(std::memcmp(serial.data(), out.data(), m * rows * sizeof(float)) == 0,
                        "CPU VNNI changed AVX2 projection bits or output tails");
                for (int token = 0; token < m; ++token)
                    for (int row = 0; row < rows; ++row) {
                        double dot = 0, magnitude = 0;
                        for (int col = 0; col < columns; ++col) {
                            const auto term =
                                double(decoded_weights[row * columns + col]) * decoded_input[token * columns + col];
                            dot += term;
                            magnitude += std::abs(term);
                        }
                        if (kind == GGML_TYPE_Q8_1) {
                            const auto* a = static_cast<const block_q8_1*>(inputs[token]);
                            const auto* w = packed.data() + row * stride;
                            for (int b = 0; b < columns / 32; ++b) {
                                const float minimum =
                                    type == GGML_TYPE_Q4_1
                                        ? ggml_fp16_to_fp32(reinterpret_cast<const block_q4_1*>(w)[b].m)
                                        : ggml_fp16_to_fp32(reinterpret_cast<const block_q5_1*>(w)[b].m);
                                int sum = 0;
                                for (auto q : a[b].qs)
                                    sum += q;
                                dot += minimum *
                                       (double(ggml_fp16_to_fp32(a[b].s)) - double(ggml_fp16_to_fp32(a[b].d)) * sum);
                            }
                        }
                        // Trellis SIMD uses Strata's 13-fraction-bit codebook.
                        const double tolerance = type >= GGML_TYPE_TQ2_T ? 2e-4 : 2e-6;
                        require(std::abs(dot - out[token][row]) < tolerance * magnitude + 1e-6,
                                "CPU GGUF row differs from independent decoded FP64 dot");
                    }
            }
        }
    }
}

struct Environment {
    static constexpr std::array names{"TYLOINFER_ROUTED_RESIDENT_OVERLAP", "TYLOINFER_MOE_RAM_PCIE_FRACTION",
                                      "TYLOINFER_TRACE_MOE_SERVE", "TYLOINFER_ROUTED_GRAPH_DMA"};
    std::array<std::optional<std::string>, names.size()> saved;
    Environment() {
        for (std::size_t index = 0; index < names.size(); ++index)
            saved[index] = env_value(names[index]);
        env_set(names[0], "1");
        env_set(names[2], "0");
    }
    ~Environment() {
        for (std::size_t index = 0; index < names.size(); ++index) {
            if (saved[index])
                env_set(names[index], saved[index]->c_str());
            else
                env_clear(names[index]);
        }
    }
    void fraction(const char* value) const {
        if (value)
            env_set(names[1], value);
        else
            env_clear(names[1]);
    }
    void native_dma(bool enable) const { env_set(names[3], enable ? "1" : "0"); }
};

struct ProfileScope {
    RoutedReplayProfile* previous;
    explicit ProfileScope(RoutedReplayProfile& profile) : previous(std::exchange(routed_replay_profile, &profile)) {}
    ~ProfileScope() { routed_replay_profile = previous; }
};

struct CpuMetrics {
    double experts, batches, math_ms, extra_wait_ms, samples, skipped, gpu_waits;
    static CpuMetrics read(const weights::RoutedExpertCache& cache) {
        const auto values = cache.metrics();
        const auto get = [&](const char* name) {
            const auto found =
                std::find_if(values.begin(), values.end(), [&](const auto& value) { return value.first == name; });
            require(found != values.end(), "CPU execution metric is missing from cache health");
            return found->second;
        };
        return {get("expert_cpu_experts"),
                get("expert_cpu_math_batches"),
                get("expert_cpu_math_ms"),
                get("expert_cpu_extra_wait_ms"),
                get("expert_cpu_observation_samples"),
                get("expert_cpu_observation_skipped_samples"),
                get("expert_cpu_gpu_wait_samples")};
    }
};

struct Fixture {
    Device device;
    std::shared_ptr<weights::RoutedExpertCache> cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
    std::array<std::shared_ptr<GgmlExpertBank>, 3> banks;
    std::array<std::shared_ptr<std::vector<std::byte>>, 3> images;
    std::array<Tensor, 2> gate_up, shared_gate_up;
    Tensor down, shared_down, shared_gate;

    Fixture(Device target, ggml_type down_type, ggml_type gate_type = GGML_TYPE_IQ2_XS,
            ggml_type up_type = GGML_TYPE_IQ3_XXS)
        : device(target) {
        constexpr std::array names{"gate", "up", "down"};
        const std::array types{gate_type, up_type, down_type};
        for (int role = 0; role < 3; ++role) {
            auto bank = std::make_shared<GgmlExpertBank>();
            bank->cache = cache;
            bank->target = device;
            bank->name = std::string("model.block.0.mlp.experts.") + names[role] + ".weight";
            bank->experts = routes;
            bank->image.out = bank->image.neuron_len = width;
            bank->image.type = types[role];
            bank->image.row_bytes = tyloi::gguf::row_bytes(types[role], width);
            bank->expert_bytes = width * bank->image.row_bytes;
            auto image = std::make_shared<std::vector<std::byte>>(bank->total_bytes());
            for (std::size_t i = 0; i < image->size(); ++i)
                (*image)[i] = std::byte((i * 29 + i / 11 + role * 17 + 7) & 63);
            // Keep distinct nonzero experts and SwiGLU results in finite FP16 range.
            const auto block_bytes = ggml_type_size(types[role]);
            for (std::size_t i = 0; i < image->size(); i += block_bytes) {
                const bool affine = types[role] == GGML_TYPE_Q4_K || types[role] == GGML_TYPE_Q5_K;
                const auto scale =
                    ggml_fp32_to_fp16((1 + i / block_bytes % 4) * (affine ? .0001220703125f : .0078125f));
                std::memcpy(image->data() + i, &scale, sizeof(scale));
                if (affine)
                    std::memcpy(image->data() + i + sizeof(scale), &scale, sizeof(scale));
            }
            bank->source_id =
                cache->register_source(bank,
                                       [image](std::uint64_t offset, std::byte* destination, std::size_t bytes) {
                                           if (offset > image->size() || bytes > image->size() - offset)
                                               throw std::out_of_range("CPU expert fixture source range");
                                           std::memcpy(destination, image->data() + offset, bytes);
                                       },
                                       {});
            banks[role] = std::move(bank);
            images[role] = std::move(image);
        }
        gate_up = {Tensor(banks[0]), Tensor(banks[1])};
        down = Tensor(banks[2]);
        const auto options = TensorOptions{}.device(device).dtype(kFloat16);
        shared_gate_up = {Tensor(cuda::zeros({width, width}, options)), Tensor(cuda::zeros({width, width}, options))};
        shared_down = Tensor(cuda::zeros({width, width}, options));
        shared_gate = Tensor(cuda::zeros({1, width}, options));
        cache->prime_sources(device, 0, {});
        for (int expert = 0; expert < routes; ++expert) {
            std::size_t pageable = 0;
            const auto retained = cache->retain_ram_expert(views(), expert, pageable);
            require(std::ranges::all_of(retained, [](const auto& owner) { return bool(owner); }),
                    "CPU expert fixture did not prime all three RAM image roles");
        }
    }

    std::array<const GgmlExpertBank*, 3> views() const { return {banks[0].get(), banks[1].get(), banks[2].get()}; }

    void resident_expert_zero() {
        std::size_t budget = 0;
        for (const auto& bank : banks)
            budget += weights::routed_upload_stride(bank->expert_bytes);
        cache->resize(budget);
        constexpr std::array<std::int64_t, 1> selected{0};
        std::size_t missing_bytes = 0;
        for (const auto& bank : banks)
            missing_bytes += bank->bytes(0);
        require(cache->graph_transfer_bytes(views(), selected) == missing_bytes,
                "CPU workload omitted an uncached projection");
        for (const auto& bank : banks) {
            cache->prepare(*bank, selected).wait();
            missing_bytes -= bank->bytes(0);
            require(cache->graph_transfer_bytes(views(), selected) == missing_bytes,
                    "CPU workload counted a partially resident projection as a transfer");
        }
        // Register the new budget with the regular admission boundary before
        // measuring whether later warmup contributed any route observations.
        cache->admit_routes(device, 0);
        Executor::current().drain();
        require(cache->resident_bytes() == budget, "CPU auto fixture must have exactly one complete resident expert");
    }

    DenseTensor forward(const DenseTensor& input, const DenseTensor& ids, const DenseTensor& scores) {
        weights::ExpertBatch batch(gate_up, down, Tensor(ids), 0, input.size(0));
        return tyloi::ops::Ffn::routed_shared(Tensor(input), Tensor(scores), batch, shared_gate_up, shared_down,
                                              Tensor(input), shared_gate, {})
            .dense();
    }
};

inline DenseTensor input_for(int rows, Device device) {
    std::vector<float> input(rows * width);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = .1f * std::sin(float(i * 13) * .017f);
    return cuda::tensor(input, TensorOptions{}.device(kCPU).dtype(kFloat32))
        .reshape({rows, width})
        .to(kFloat16)
        .to(device);
}

inline std::vector<std::int32_t> pattern_ids(int rows, int pattern) {
    const std::array<std::array<std::int32_t, routes>, 3> ids{{{0, 1, 2}, {1, 0, 0}, {0, 0, 0}}};
    std::vector<std::int32_t> result(rows * routes);
    for (int row = 0; row < rows; ++row)
        std::copy(ids[pattern].begin(), ids[pattern].end(), result.begin() + row * routes);
    return result;
}

inline void write_ids(DenseTensor& target, const std::vector<std::int32_t>& ids) {
    target.copy_(
        cuda::tensor(ids, TensorOptions{}.device(kCPU).dtype(kInt32)).to(target.scalar_type()).reshape(target.sizes()));
}

using Values = std::vector<float>;

inline Values cpu_pairs(const Fixture& fixture, const DenseTensor& input, const std::vector<std::int32_t>& ids) {
    const auto host = input.to(kFloat32).cpu();
    const auto down_type = fixture.banks[2]->image.type;
    const auto gate_type = fixture.banks[0]->image.type, up_type = fixture.banks[1]->image.type;
    std::vector<std::byte> in_packet(host_math::input_bytes(width, gate_type));
    std::vector<std::byte> up_packet(host_math::input_bytes(width, up_type));
    std::vector<std::byte> down_packet(host_math::hidden_bytes(width, down_type));
    std::array<float, width> gate{}, up{}, hidden{};
    Values pairs(ids.size() * width);
    for (std::size_t pair = 0; pair < ids.size(); ++pair) {
        host_math::quantize_input(host.data_ptr<float>() + pair / routes * width, in_packet.data(), width, gate_type);
        host_math::quantize_input(host.data_ptr<float>() + pair / routes * width, up_packet.data(), width, up_type);
        const auto project = [&](int role, const void* input, float* output) {
            const auto& bank = *fixture.banks[role];
            const auto* data = fixture.images[role]->data() + bank.offset(ids[pair]);
            const host_math::Projection projection{reinterpret_cast<const std::uint8_t*>(data), bank.image.row_bytes,
                                                   bank.image.type, width, width};
            host_math::project(projection, &input, 1, &output, 0, width);
        };
        project(0, in_packet.data(), gate.data());
        project(1, up_packet.data(), up.data());
        host_math::swiglu(gate.data(), up.data(), hidden.data(), width, true, 0);
        host_math::quantize_hidden(hidden.data(), down_packet.data(), width, down_type);
        project(2, down_packet.data(), pairs.data() + pair * width);
    }
    return pairs;
}

inline std::array<Values, 3> gpu_pairs(Fixture& fixture, const Environment& environment, const DenseTensor& input,
                                       DenseTensor& ids, DenseTensor& scores,
                                       const std::array<std::vector<std::int32_t>, 3>& patterns) {
    environment.fraction("1");
    auto output = cuda::empty_like(input);
    DecodeWindow window(mfq_current_cuda_stream());
    write_ids(ids, patterns[0]);
    fixture.cache->begin_routes(ids.size(0));
    gguf_storage_test::capture_window(window, [&] { output.copy_(fixture.forward(input, ids, scores)); });
    fixture.cache->discard_routes();
    std::array<Values, 3> references;
    for (std::size_t pattern = 0; pattern < patterns.size(); ++pattern) {
        auto& pairs = references[pattern];
        pairs.resize(ids.numel() * width);
        write_ids(ids, patterns[pattern]);
        for (int route = 0; route < routes; ++route) {
            scores.zero_();
            scores.select(1, route).fill_(1.f);
            fixture.cache->begin_routes(ids.size(0));
            window.run();
            fixture.cache->discard_routes();
            const auto values = output.to(kFloat32).cpu();
            for (int row = 0; row < input.size(0); ++row)
                std::copy_n(values.data_ptr<float>() + row * width, width,
                            pairs.data() + (row * routes + route) * width);
        }
    }
    scores.fill_(.3f);
    return references;
}

inline float half_round(float value) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(value)); }

inline void check_merge(const DenseTensor& output, const std::vector<std::int32_t>& ids, const Values& cpu,
                        const Values& gpu, const std::function<bool(int)>& cpu_expert) {
    const auto actual = output.to(kFloat32).cpu();
    float error = 0, peak = 0;
    for (int row = 0; row < output.size(0); ++row)
        for (int col = 0; col < width; ++col) {
            float expected = 0;
            for (int slot = 0; slot < routes; ++slot) {
                const auto pair = row * routes + slot;
                const auto at = pair * width + col;
                expected = std::fma(.3f, half_round(cpu_expert(ids[pair]) ? cpu[at] : gpu[at]), expected);
            }
            expected = half_round(expected);
            const auto value = actual.data_ptr<float>()[row * width + col];
            require(std::isfinite(value) && std::isfinite(expected), "CPU/GPU expert merge produced nonfinite values");
            error = std::max(error, std::abs(value - expected));
            peak = std::max(peak, std::abs(expected));
        }
    require(error < 1e-6f + 1e-5f * peak, "CPU/GPU expert merge changed the serial reference");
}

inline void check_envelope(const DenseTensor& output, const Values& cpu, const Values& gpu) {
    const auto actual = output.to(kFloat32).cpu();
    for (int row = 0; row < output.size(0); ++row)
        for (int col = 0; col < width; ++col) {
            float lower = 0, upper = 0;
            for (int slot = 0; slot < routes; ++slot) {
                const auto at = (row * routes + slot) * width + col;
                const auto a = half_round(cpu[at]), b = half_round(gpu[at]);
                lower += .3f * std::min(a, b);
                upper += .3f * std::max(a, b);
            }
            const auto value = actual.data_ptr<float>()[row * width + col];
            const auto tolerance = 1e-6f + .001f * std::max(std::abs(lower), std::abs(upper));
            require(std::isfinite(value) && value >= lower - tolerance && value <= upper + tolerance,
                    "automatic CPU split escaped the per-expert CPU/GPU output envelope");
        }
}

inline void cpu_batch_matches_serial(const Fixture& fixture, const DenseTensor& input,
                                     const std::vector<std::int32_t>& ids, const Values& serial) {
    require(host_math::available() && gguf::HostExpertMath::supports(fixture.views(), input.size(0)),
            "CPU expert operator rejected supported row geometry");
    RoutedHostBuffers buffers(input.size(0), routes, width, width);
    buffers.input.copy_(input.to(kFloat32).cpu());
    gguf::HostExpertMath math(buffers, fixture.views());
    const std::vector<std::int64_t> selected(ids.begin(), ids.end());
    auto missing = std::vector<std::int64_t>{0, 1, 2};
    const auto transferred = fixture.cache->streamed_bytes();
    require(math.select(selected, missing, routes) == routes && missing.empty(),
            "CPU batch lost a complete expert or duplicate token slot");
    math.run();
    require(std::memcmp(serial.data(), buffers.values.data_ptr(), buffers.values.nbytes()) == 0,
            "batched CPU experts changed independent one-pair output bytes");
    for (int row = 0; row < input.size(0); ++row)
        require(buffers.masks.data_ptr<std::uint32_t>()[row] == 7, "CPU expert omitted a selected route");
    require(fixture.cache->streamed_bytes() == transferred, "CPU expert math transferred weight payload");
}

} // namespace gguf_cpu_expert_contract_detail

inline void verify_gguf_cpu_expert_contract() {
    using namespace gguf_cpu_expert_contract_detail;
    if (!host_math::available()) {
        std::cout << "CPU GGUF expert test skipped: required CPU ISA unavailable\n";
        return;
    }
    const gguf_storage_test::Execution execution;
    auto mode = Executor::current_ffn();
    mode.batch_serial = false;
    auto ffn_scope = Executor::current().enter(mode);
    row_math();
    const Environment environment;
    const Device device(kCUDA, mfq_current_cuda_device());
    const auto options = TensorOptions{}.device(device);
    for (std::size_t index = 0; index < cpu_formats.size(); ++index) {
        const auto gate = cpu_formats[index], up = cpu_formats[(index + 1) % cpu_formats.size()];
        Fixture fixture(device, gate, gate, up);
        const auto projection = host_expert_projection(fixture.gate_up[0], false);
        require(projection.shares_input(fixture.gate_up[1]) ==
                    (host_math::activation_kind(gate) == host_math::activation_kind(up)),
                "mixed-format projections shared incompatible activation packets");
        for (int rows : {1, 4, 7}) {
            const auto input = input_for(rows, device);
            const auto ids = pattern_ids(rows, 0);
            cpu_batch_matches_serial(fixture, input, ids, cpu_pairs(fixture, input, ids));
        }
    }
    for (const auto [type, native_dma] :
         {std::pair{GGML_TYPE_IQ4_NL, false}, std::pair{GGML_TYPE_Q2_0, false}, std::pair{GGML_TYPE_IQ4_NL, true},
          std::pair{GGML_TYPE_Q5_K, false}, std::pair{GGML_TYPE_Q5_K, true}, std::pair{GGML_TYPE_Q6_K, false},
          std::pair{GGML_TYPE_Q8_0, true}, std::pair{GGML_TYPE_IQ3_S, false}, std::pair{GGML_TYPE_TQK6, true}}) {
        environment.native_dma(native_dma);
        Fixture fixture(device, type, type == GGML_TYPE_Q5_K ? GGML_TYPE_Q4_K : GGML_TYPE_IQ2_XS,
                        type == GGML_TYPE_Q5_K ? GGML_TYPE_Q4_K : GGML_TYPE_IQ3_XXS);
        const auto expert_bytes =
            fixture.banks[0]->expert_bytes + fixture.banks[1]->expert_bytes + fixture.banks[2]->expert_bytes;
        for (int rows = 1; rows <= (native_dma ? 2 : 4); ++rows) {
            const auto input = input_for(rows, device);
            auto ids = cuda::zeros({rows, routes}, options.dtype(kInt32));
            auto scores = cuda::full({rows, routes}, .3, options.dtype(kFloat32));
            std::array<std::vector<std::int32_t>, 3> patterns;
            for (int pattern = 0; pattern < routes; ++pattern) {
                patterns[pattern] = pattern_ids(rows, 0);
                for (auto& expert : patterns[pattern])
                    expert = (expert + pattern) % routes;
            }
            const auto gpu = gpu_pairs(fixture, environment, input, ids, scores, patterns);
            std::array<Values, 3> cpu;
            for (int pattern = 0; pattern < routes; ++pattern)
                cpu[pattern] = cpu_pairs(fixture, input, patterns[pattern]);
            cpu_batch_matches_serial(fixture, input, patterns[0], cpu[0]);
            if (rows > 1) {
                auto duplicate = patterns[0];
                duplicate[1] = 0;
                duplicate[routes] = 1;
                cpu_batch_matches_serial(fixture, input, duplicate, cpu_pairs(fixture, input, duplicate));
            }
            for (const int quota : {1, routes}) {
                environment.fraction(quota == routes ? "0" : "0.6666666666666666");
                write_ids(ids, patterns[0]);
                auto output = cuda::empty_like(input);
                DecodeWindow window(mfq_current_cuda_stream());
                gguf_storage_test::capture_window(window, [&] { output.copy_(fixture.forward(input, ids, scores)); });
                const auto& stages = RoutedGraphRegistry::of(window).layers;
                require(stages.size() == 1 && stages.begin()->second->workspace->copy->use_dma == native_dma &&
                            stages.begin()->second->host_placement().device,
                        "GGUF Graph did not install its selected transport and device mask");
                for (int replay = 0; replay < routes; ++replay) {
                    write_ids(ids, patterns[replay]);
                    const auto before = fixture.cache->streamed_bytes();
                    const auto before_cpu = CpuMetrics::read(*fixture.cache);
                    RoutedReplayProfile profile;
                    const ProfileScope profile_scope(profile);
                    window.run();
                    require(profile.cpu_experts == quota && profile.cpu_split_samples == 0,
                            "manual CPU quota routed a different number of experts or trained the automatic policy");
                    const auto after_cpu = CpuMetrics::read(*fixture.cache);
                    require(after_cpu.experts - before_cpu.experts == quota &&
                                after_cpu.batches - before_cpu.batches == 1 && after_cpu.math_ms > before_cpu.math_ms &&
                                after_cpu.samples == before_cpu.samples && after_cpu.skipped == before_cpu.skipped,
                            "CPU cache health did not count actual manual execution independently of learning");
                    require(fixture.cache->streamed_bytes() - before == (routes - quota) * expert_bytes &&
                                (quota != routes || profile.upload_bytes == 0),
                            "manual split copied a CPU expert or omitted its GPU upload");
                    check_merge(output, patterns[replay], cpu[replay], gpu[replay],
                                [&](int expert) { return quota == routes || expert == patterns[replay].front(); });
                }
                // Ordinary replay must report through cache health without a
                // diagnostic scope or per-replay stderr output.
                require(!routed_replay_profile, "CPU metrics fixture retained its diagnostic scope");
                write_ids(ids, patterns[0]);
                const auto before_cpu = CpuMetrics::read(*fixture.cache);
                window.run();
                const auto after_cpu = CpuMetrics::read(*fixture.cache);
                require(after_cpu.experts - before_cpu.experts == quota &&
                            after_cpu.batches - before_cpu.batches == 1 && after_cpu.math_ms > before_cpu.math_ms &&
                            after_cpu.samples == before_cpu.samples &&
                            after_cpu.extra_wait_ms == before_cpu.extra_wait_ms,
                        "ordinary CPU replay lost execution health counters or trained a manual split");
                check_merge(output, patterns[0], cpu[0], gpu[0],
                            [&](int expert) { return quota == routes || expert == patterns[0].front(); });
                ids.fill_(99);
                const auto before_invalid_cpu = CpuMetrics::read(*fixture.cache);
                bool rejected = false;
                try {
                    window.run();
                } catch (const std::out_of_range&) {
                    rejected = true;
                }
                require(rejected, "CPU expert replay accepted an invalid route");
                const auto after_invalid_cpu = CpuMetrics::read(*fixture.cache);
                require(after_invalid_cpu.experts == before_invalid_cpu.experts &&
                            after_invalid_cpu.batches == before_invalid_cpu.batches,
                        "failed route selection counted CPU work that never executed");
            }
        }
    }
    std::cout << "CPU GGUF expert rows: 30 encodings, M1-M4 dots, M1/M4/M7 mixed-format experts, Graph quota/merge and "
                 "zero-weight-H2D PASS\n";
}

inline void verify_gguf_cpu_auto_balance_contract() {
    using namespace gguf_cpu_expert_contract_detail;
    if (!host_math::available()) {
        std::cout << "CPU GGUF auto split skipped: required CPU ISA unavailable\n";
        return;
    }
    MoeCpuSplit stalled;
    stalled.observe(1, 1, 1, true, 2000., 1000., 1800.);
    for (int step = 0; step < 128; ++step)
        require(stalled.quota(1, false) == 0, "learning-disabled CPU quota issued an exploratory transfer");
    for (int step = 0; step < 63; ++step)
        require(stalled.quota(1) == 0, "learning-disabled CPU quota advanced the probe interval");
    require(stalled.quota(1) == 1, "CPU quota dropped its scheduled probe after learning resumed");
    const gguf_storage_test::Execution execution;
    auto mode = Executor::current_ffn();
    mode.batch_serial = false;
    auto ffn_scope = Executor::current().enter(mode);
    const Environment environment;
    const Device device(kCUDA, mfq_current_cuda_device());
    const auto options = TensorOptions{}.device(device);
    for (int rows : {1, 2, 4}) {
        Fixture fixture(device, GGML_TYPE_Q2_0);
        fixture.resident_expert_zero();
        auto input = input_for(rows, device);
        auto ids = cuda::zeros({rows, routes}, options.dtype(kInt32));
        auto scores = cuda::full({rows, routes}, .3, options.dtype(kFloat32));
        const std::array patterns{pattern_ids(rows, 0), pattern_ids(rows, 1), pattern_ids(rows, 2)};
        const auto gpu = gpu_pairs(fixture, environment, input, ids, scores, patterns);
        std::array<Values, 3> cpu;
        for (int pattern = 0; pattern < 3; ++pattern)
            cpu[pattern] = cpu_pairs(fixture, input, patterns[pattern]);
        environment.fraction(nullptr);
        require(fixture.cache->learning_enabled() && !fixture.cache->admission_due(),
                "CPU split fixture started with pending adaptive admission");
        write_ids(ids, patterns[0]);
        auto output = cuda::empty_like(input);
        DecodeWindow window(mfq_current_cuda_stream());
        RoutedReplayProfile warmup;
        {
            const ProfileScope profile_scope(warmup);
            fixture.cache->begin_routes(rows);
            gguf_storage_test::capture_window(window, [&] { output.copy_(fixture.forward(input, ids, scores)); });
            fixture.cache->discard_routes();
        }
        require(warmup.cpu_split_samples == 0 && !fixture.cache->admission_due(),
                "Graph discovery or recording trained CPU split or resident routing");
        require(fixture.cache->set_learning(false), "fixture did not disable an enabled cache policy");
        RoutedReplayProfile disabled;
        {
            const ProfileScope profile_scope(disabled);
            const std::vector<std::uint8_t> keep(rows, 1);
            for (int step = 0; step < 4; ++step) {
                fixture.cache->begin_routes(rows);
                window.run();
                fixture.cache->commit_routes(keep, true);
            }
        }
        require(disabled.cpu_experts == 4 && disabled.cpu_split_samples == 0,
                "learning-disabled replay changed its initial quota or trained the CPU split");
        require(!fixture.cache->set_learning(true) && !fixture.cache->admission_due(),
                "disabled warmup changed resident admission");
        bool used_gpu_transfer = false;
        std::uint64_t selected = 0, samples = 0;
        for (int step = 0; step < 48; ++step) {
            const auto pattern = step % 3;
            write_ids(ids, patterns[pattern]);
            const auto before = fixture.cache->streamed_bytes();
            const auto before_cpu = CpuMetrics::read(*fixture.cache);
            RoutedReplayProfile learned;
            {
                const ProfileScope profile_scope(learned);
                fixture.cache->begin_routes(rows);
                window.run();
                fixture.cache->discard_routes();
            }
            if (pattern == 2)
                require(learned.cpu_experts == 0 && learned.cpu_split_samples == 0 &&
                            fixture.cache->streamed_bytes() == before,
                        "resident-only expert routes sampled CPU timing or transferred weights");
            require(learned.cpu_split_samples == std::uint64_t(learned.cpu_experts != 0),
                    "one routed CPU batch was observed zero or multiple times after Graph completion");
            const auto after_cpu = CpuMetrics::read(*fixture.cache);
            require(after_cpu.experts - before_cpu.experts == learned.cpu_experts &&
                        after_cpu.batches - before_cpu.batches == double(learned.cpu_experts != 0) &&
                        after_cpu.samples - before_cpu.samples == double(pattern != 2) &&
                        after_cpu.skipped == before_cpu.skipped &&
                        after_cpu.extra_wait_ms >= before_cpu.extra_wait_ms &&
                        after_cpu.gpu_waits - before_cpu.gpu_waits <= after_cpu.samples - before_cpu.samples,
                    "CPU health counters lost a completed learning sample or counted resident-only routes");
            require(std::abs((after_cpu.math_ms - before_cpu.math_ms) - learned.host_expert_math.count() / 1e6) < 1e-6,
                    "CPU health and replay profile measured different math intervals");
            selected += learned.cpu_experts;
            samples += learned.cpu_split_samples;
            used_gpu_transfer |= fixture.cache->streamed_bytes() > before;
            check_envelope(output, cpu[pattern], gpu[pattern]);
        }
        require(selected > 0 && samples > 0 && samples <= 48 && used_gpu_transfer,
                "48 real replays did not exercise learned CPU selection and remaining GPU transfer");
        require(!routed_replay_profile, "automatic CPU metrics fixture retained its diagnostic scope");
        write_ids(ids, patterns[0]);
        const auto before_cpu = CpuMetrics::read(*fixture.cache);
        fixture.cache->begin_routes(rows);
        window.run();
        fixture.cache->discard_routes();
        const auto after_cpu = CpuMetrics::read(*fixture.cache);
        require(after_cpu.samples - before_cpu.samples == 1 && after_cpu.skipped == before_cpu.skipped &&
                    after_cpu.batches - before_cpu.batches == double(after_cpu.experts != before_cpu.experts) &&
                    after_cpu.extra_wait_ms >= before_cpu.extra_wait_ms,
                "ordinary automatic replay lost its completed CPU/GPU observation");
        check_envelope(output, cpu[0], gpu[0]);
    }
    std::cout << "CPU GGUF automatic split: M1/M2/M4, 48 replays, disable/restore and output envelope PASS\n";
}

} // namespace tyloi::cuda::test
