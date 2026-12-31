#include "engine/weights/loader.h"
#include "execution_fixture.h"
#include "memory_tensor_source.h"
#include "engine/io/path.h"
#include "tests/row_residual_fixture.h"

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/gguf/row_correction.h"
#include "engine/ops/ffn.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/weights/tables/rows.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/moe/profile.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::cuda::test::gguf_row_correction {
using namespace tyloi;
namespace gguf = cuda::gguf;
constexpr std::int64_t width = 256;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void close(const tensor::DenseTensor& value, const tensor::DenseTensor& reference, const char* message) {
    const auto actual = value.to(tensor::kCPU, tensor::kFloat32).contiguous();
    const auto expected = reference.to(tensor::kCPU, tensor::kFloat32).contiguous();
    require(actual.sizes() == expected.sizes(), "correction changed tensor shape");
    float error = 0, maximum = 0;
    for (std::int64_t i = 0; i < expected.numel(); ++i) {
        const auto a = actual.data_ptr<float>()[i], b = expected.data_ptr<float>()[i];
        require(std::isfinite(a) && std::isfinite(b), message);
        error = std::max(error, std::abs(a - b));
        maximum = std::max(maximum, std::abs(b));
    }
    if (error > 2e-4f * (1 + maximum))
        throw std::runtime_error(std::string(message) + " (error " + std::to_string(error) + ")");
}

MemoryTensorSource make_source(const char* name, ggml_type type, std::vector<std::int64_t> shape,
                               std::shared_ptr<const weights::RowResidualFile> residual, double phase = 0,
                               bool rotated = false) {
    MemoryTensorSource source;
    auto dtype = "GGUF_" + std::string(ggml_type_name(type));
    std::transform(dtype.begin(), dtype.end(), dtype.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    const auto stride = ggml_row_size(type, width);
    const auto rows = shape[0] * (shape.size() == 3 ? shape[1] : 1);
    source.bytes.resize(static_cast<std::size_t>(rows) * stride);
    source.records[0] = {name, dtype, dtype, std::move(shape), source.bytes.size()};
    source.residual = std::move(residual);
    std::array<float, width> values;
    for (std::int64_t row = 0; row < rows; ++row) {
        auto* bytes = source.bytes.data() + row * stride;
        for (std::int64_t column = 0; column < width; ++column)
            values[column] = float(.12 * std::sin(phase + row * .13 + column * .07));
        if (type == GGML_TYPE_Q3_K) {
            quantize_row_q3_K_ref(values.data(), reinterpret_cast<block_q3_K*>(bytes), width);
        } else if (type == GGML_TYPE_Q8_0) {
            quantize_row_q8_0_ref(values.data(), reinterpret_cast<block_q8_0*>(bytes), width);
        } else {
            for (std::size_t i = 0; i < stride; ++i)
                bytes[i] = std::uint8_t(i * 29 + row * 17 + 7);
            for (std::size_t i = 0; i < stride; i += ggml_type_size(type)) {
                bytes[i] = 0;
                bytes[i + 1] = 0x30;
            }
        }
    }
    if (rotated) {
        std::string signs;
        for (int column = 0; column < width; ++column)
            signs += (column % 3 ? "1," : "-1,");
        signs.pop_back();
        source.meta["gguf_hadamard"] = "{\"" + std::string(name) + "\":{\"block_size\":128,\"signs\":[" + signs + "]}}";
        source.meta["gguf_requires_hadamard"] = "true";
    }
    return source;
}

tensor::DenseTensor activations(std::int64_t rows, tensor::Device device) {
    std::vector<float> values(rows * width);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = .1f * std::sin(float(i) * .17f);
    return cuda::tensor(values, tensor::TensorOptions{}.device(device).dtype(tensor::kFloat32)).reshape({rows, width});
}

void check_rows(const MemoryTensorSource& source, const tensor::DenseTensor& all, tensor::Device device,
                std::int64_t rows) {
    auto table = std::make_shared<weights::GgufRows>(source, "weight");
    weights::RowReader reader(
        weights::RowReader::source({tensor::Tensor(std::make_shared<weights::Rows>(table))}, rows));
    const std::vector<std::int64_t> shape{3}, ids{rows - 1, 0, rows / 2};
    const auto selected = [&](const auto& indices) {
        return ::tyloi::ops::index_select(tensor::Tensor(all), 0, ::tyloi::ops::tensor(indices, device)).dense();
    };
    close(reader.collect(ids, shape, tensor::Device(tensor::kCPU)).dense(), selected(ids),
          "CPU row lookup omitted the correction");
    close(reader.collect(ids, shape, device).dense(), selected(ids).to(tensor::kFloat16),
          "GPU row lookup omitted the correction");
    auto stage = reader.stage(shape, device);
    stage->upload(ids, shape);
    stage->decode();
    close(stage->output().dense(), selected(ids).to(tensor::kFloat16), "Staged decoded rows differ");

    if (mfq_cuda_graph_capture_supported()) {
        cuda::DecodeWindow window(mfq_current_cuda_stream());
        window.prepare_pool();
        auto recording = window.begin_capture();
        while (recording->next()) {
            stage->decode();
            if (recording->finish()) {
                recording->pause();
                recording->resume();
            }
        }
        recording->complete();
        const std::vector<std::int64_t> replay{0, 1, rows - 1};
        stage->upload(replay, shape);
        window.run();
        close(stage->output().dense(), selected(replay).to(tensor::kFloat16),
              "Graph row stage retained stale corrections");
    }
}

void check_dense(TestExecution& execution, std::shared_ptr<const weights::RowResidualFile> residual) {
    const auto rows = static_cast<std::int64_t>(residual->row_count());
    require(rows >= 3 && residual->columns() == width, "dense GGUF correction fixture requires 256 columns");
    const auto device = execution.device;
    for (const auto type : {GGML_TYPE_Q3_K, GGML_TYPE_TQK6, GGML_TYPE_TQP6}) {
        for (const bool rotation : {false, true}) {
            const auto source = make_source("weight", type, {rows, width}, residual, 0, rotation);
            const auto original = source.bytes;
            const auto auxiliary_source = make_source("auxiliary", type, {rows, width}, {}, .71);
            auto loader = tyloi::weights::Loader(source, execution.weights, {}, {.target = device});
            const auto weight = loader.weight("weight");
            const auto auxiliary =
                tyloi::weights::Loader(auxiliary_source, execution.weights, {}, {.target = device}).weight("auxiliary");
            const auto* correction = weight.representation<encoding::GgmlQuantizedTensor>();
            require(correction && correction->correction && bool(correction->rotation) == rotation,
                    "GGUF weight loader did not attach the correction or rotation");
            auto base = std::make_shared<encoding::GgmlQuantizedTensor>(*correction);
            base->correction.reset();
            const auto delta = gguf::dequantize_correction(*correction->correction, device.index);
            const auto dequantized = gguf::dequantize(*correction);
            close(dequantized, gguf::dequantize(*base) + delta, "GGUF corrected weights differ from base plus delta");
            const auto cpu = loader.for_layer(tensor::Device(tensor::kCPU)).weight("weight");
            close(gguf::dequantize(*cpu.representation<encoding::GgmlQuantizedTensor>()), dequantized,
                  "CPU and CUDA corrected weights differ");

            for (const int tokens : {1, 2, 3, 4, 33}) {
                for (const auto dtype : {tensor::kFloat16, tensor::kFloat32}) {
                    const auto input = activations(tokens, device).to(dtype);
                    const auto expected = (gguf::project(*base, input).to(tensor::kFloat32) +
                                           cuda::matmul(input.to(tensor::kFloat32), delta.transpose(0, 1)))
                                              .to(dtype);
                    close(::tyloi::cuda::ops::project(input, weight).dense(), expected,
                          "GGUF projection lost a row correction");
                    if (tokens <= 4) {
                        const std::array weights{weight, auxiliary};
                        const auto group = ::tyloi::cuda::ops::project_group(input, weights);
                        require(group.size() == weights.size(), "GGUF correction changed projection grouping");
                        close(group[0].dense(), expected, "Grouped projection lost a row correction");
                        close(group[1].dense(), ::tyloi::cuda::ops::project(input, auxiliary).dense(),
                              "A correction changed the neighboring projection");
                    }
                }
            }
            const std::array<std::int64_t, 3> indices{rows - 1, 0, rows / 2};
            const auto ids = ::tyloi::ops::tensor(indices, device);
            close(::tyloi::ops::embedding(ids, weight).dense(),
                  ::tyloi::ops::index_select(tensor::Tensor(dequantized), 0, ids).dense(),
                  "GGUF embedding lost a row correction");
            if (!rotation)
                check_rows(source, dequantized, device, rows);
            require(source.bytes == original, "GGUF correction modified base checkpoint bytes");
        }
    }
}

void check_routed(TestExecution& execution, std::shared_ptr<const weights::RowResidualFile> residual,
                  bool predictor = false) {
    constexpr int experts = 3, routes = 3;
    require(residual->row_count() >= experts * width && residual->columns() == width,
            "routed GGUF correction fixture has the wrong shape");
    const auto device = execution.device;
    const std::vector<std::int64_t> shape{experts, width, width};
    const std::array sources{
        make_source(predictor ? "predictor.block.0.mlp.experts.gate.weight" : "gate", GGML_TYPE_Q8_0, shape, residual,
                    .12),
        make_source(predictor ? "predictor.block.0.mlp.experts.up.weight" : "up", GGML_TYPE_Q8_0, shape, residual, .37),
        make_source(predictor ? "predictor.block.0.mlp.experts.down.weight" : "down", GGML_TYPE_Q8_0, shape, residual,
                    .70),
    };
    execution.weights.begin_load(false);
    std::array<tensor::Tensor, 3> banks;
    for (std::size_t role = 0; role < banks.size(); ++role) {
        const auto& source = sources[role];
        auto loader = tyloi::weights::Loader(source, execution.weights, {}, {.target = device});
        banks[role] = loader.routed(source.records[0].name, 0, experts, width, width);
    }
    execution.weights.finalize(0);
    const auto* gate = banks[0].representation<GgmlExpertBank>();
    require(gate && gate->image.correction, "GGUF expert loader dropped the correction");
    std::array<const weights::RoutedExpertBank*, 3> sources_in_cache;
    for (std::size_t role = 0; role < banks.size(); ++role) {
        const auto* stored = banks[role].representation<GgmlExpertBank>();
        require(stored && !stored->resident.defined(), "corrected expert image bypassed the shared cache");
        sources_in_cache[role] = stored;
    }
    weights::RoutedExpertCache::ResidentViews resident;
    if (predictor) {
        execution.weights.resize(gate->cache->cache_demand());
        gate->cache->prime_sources(device, 0, {});
        execution.executor.drain();
        resident = gate->cache->pin_resident_views(sources_in_cache);
        require(resident.residency != nullptr,
                "automatic corrected predictor expert images did not become fully resident");
    }
    const auto payload_bytes = [&] {
        std::array<double, 2> result{};
        for (const auto& [name, count] : gate->cache->metrics()) {
            if (name == "expert_logical_transfer_bytes")
                result[0] = count;
            if (name == "ssd_expert_bytes_read")
                result[1] = count;
        }
        return result;
    };
    const auto delta = gguf::dequantize_correction(*gate->image.correction, -1).contiguous();

    for (const int tokens : {1, 2, 3, 4, 33}) {
        const auto input = activations(tokens, device).to(tensor::kFloat16);
        std::vector<std::int32_t> selected(tokens * routes);
        for (std::size_t slot = 0; slot < selected.size(); ++slot)
            selected[slot] = static_cast<std::int32_t>((slot + slot / routes) % experts);
        const auto ids = ::tyloi::ops::reshape(::tyloi::ops::tensor(selected, device), {tokens, routes});
        const auto scores = cuda::full({tokens, routes}, .2, input.options().dtype(tensor::kFloat32));

        const auto grouped = weights::group_expert_rows(ids.dense(), experts);
        std::vector<std::int64_t> distinct;
        for (const auto& group : grouped.groups)
            distinct.push_back(group.expert);
        const auto project = [&](const tensor::Tensor& bank, const tensor::DenseTensor& values) {
            const auto& weight = *bank.representation<GgmlExpertBank>();
            require(weight.image.correction.has_value(), "Missing routed projection correction");
            auto prepared = weights::prepare_indexed_projection(weight, distinct);
            prepared.wait();
            for (auto& image : prepared.ggml)
                image.correction.reset();
            auto raw = cuda::empty({tokens * routes, width}, values.options());
            gguf::project_routed(prepared.ggml, grouped, 0, values, raw);
            auto output = raw.to(tensor::kCPU, tensor::kFloat32).contiguous();
            prepared.retire();
            const auto x = values.to(tensor::kCPU, tensor::kFloat32).contiguous();
            auto* projected = output.data_ptr<float>();
            for (std::size_t slot = 0; slot < selected.size(); ++slot) {
                const auto* activation = x.data_ptr<float>() + (values.dim() == 3 ? slot : slot / routes) * width;
                for (std::int64_t row = 0; row < width; ++row) {
                    const auto* correction = delta.data_ptr<float>() + (selected[slot] * width + row) * width;
                    double sum = 0;
                    for (std::int64_t column = 0; column < width; ++column)
                        sum += double(activation[column]) * correction[column];
                    projected[slot * width + row] += static_cast<float>(sum);
                }
            }
            return output.to(device, input.scalar_type());
        };

        auto gate_values = cuda::clamp_max(project(banks[0], input).to(tensor::kFloat32), .2);
        auto up_values = cuda::clamp(project(banks[1], input).to(tensor::kFloat32), -.2, .2);
        const auto hidden = ((gate_values * cuda::sigmoid(gate_values)) * up_values)
                                .to(input.scalar_type())
                                .reshape({tokens, routes, width});
        const auto down = project(banks[2], hidden).reshape({tokens, routes, width}).to(tensor::kFloat32);
        const auto expected = (down * scores.unsqueeze(-1)).sum(1).to(input.scalar_type());

        for (bool prefill : {false, true}) {
            const auto before = predictor ? payload_bytes() : std::array<double, 2>{};
            weights::ExpertBatch batch(std::span{banks}.first(2), banks[2], ids, 0, tokens,
                                       ::tyloi::ops::MlpActivation::silu_gated, prefill);
            const auto fused =
                ::tyloi::ops::Ffn::routed(tensor::Tensor(input), tensor::Tensor(scores), batch, {.swiglu_limit = .2});
            const auto result = ::tyloi::ops::Ffn::combine(fused, tensor::Tensor(scores), {}).dense();
            close(result, expected, "Routed GGUF corrections differ from independent projection corrections");
            if (predictor)
                require(payload_bytes() == before,
                        "resident corrected experts moved weight payload during FFN execution");
        }
    }
}

} // namespace tyloi::cuda::test::gguf_row_correction

void check_gguf_row_correction(int argc, char** argv) {
    using namespace tyloi::cuda::test::gguf_row_correction;
    const auto run = [](const std::filesystem::path& dense, const std::filesystem::path& routed) {
        TestExecution execution;
        check_dense(execution, std::make_shared<const tyloi::weights::RowResidualFile>(dense));
        const auto correction = std::make_shared<const tyloi::weights::RowResidualFile>(routed);
        check_routed(execution, correction);
        check_routed(execution, correction, true);
    };
    if (argc == 4) {
        run(tyloi::io::path_from_utf8(argv[2]), tyloi::io::path_from_utf8(argv[3]));
    } else {
        if (argc != 2)
            throw std::runtime_error("use --row-correction-check with zero or two residual fixtures");
        const tyloi::test::RowResidualFixture dense(10, width), routed(3 * width, width);
        run(dense.path(), routed.path());
    }
    std::cout << "PASS: GGUF row corrections with rotation, parallel projections, row replay and routed FFN\n";
}
