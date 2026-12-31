#include "execution_fixture.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/models/source/hf_source.h"
#include "engine/ops/ffn.h"
#include "engine/weights/loader.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/matrix_bank.h"

#include "engine/weights/source/meta.h"

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

struct FixtureDirectory {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("native-expert-source-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    FixtureDirectory() { std::filesystem::create_directories(path); }
    ~FixtureDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

constexpr std::int64_t width = 128, experts = 3;
constexpr std::array names{"model.blocks.0.mlp.experts.gate.weight", "model.blocks.0.mlp.experts.up.weight",
                           "model.blocks.0.mlp.experts.down.weight"};

void write_source(const std::filesystem::path& path, int encoding) {
    std::filesystem::create_directories(path / ".mfq-assets" / "hf");
    std::ofstream(path / "config.json") << R"({"model_type":"qwen3_5"})";
    tyloi::weights::Metadata mapping = tyloi::weights::Metadata::object(), header = tyloi::weights::Metadata::object();
    std::vector<std::uint8_t> payload;
    const auto tensor = [&](const std::string& name, const char* dtype, std::vector<std::int64_t> shape,
                            const std::vector<std::uint8_t>& bytes) {
        const auto first = payload.size();
        payload.insert(payload.end(), bytes.begin(), bytes.end());
        header[name] = {{"dtype", dtype},
                        {"shape", shape},
                        {"data_offsets", tyloi::weights::Metadata::Array{first, payload.size()}}};
    };
    for (const auto* role : {"gate", "up", "down"})
        for (int expert = 0; expert < experts; ++expert) {
            const auto selected = encoding == 3 ? expert : encoding;
            const std::string raw = std::string("raw.") + role + "." + std::to_string(expert);
            const auto canonical = std::string("model.blocks.0.mlp.experts.") + std::to_string(expert) + "." + role;
            mapping[canonical + ".weight"] = raw + ".weight";
            mapping[canonical + ".weight_scale"] = raw + (selected == 2 ? ".weight_scale_inv" : ".scale");
            if (selected == 0) {
                tensor(raw + ".weight", "I8", {width, width / 2}, std::vector<std::uint8_t>(width * width / 2, 0x22));
                tensor(raw + ".scale", "F8_E8M0", {width, width / 32},
                       std::vector<std::uint8_t>(width * width / 32, static_cast<std::uint8_t>(124 + expert)));
            } else if (selected == 1) {
                tensor(raw + ".weight", "F8_E4M3", {width, width}, std::vector<std::uint8_t>(width * width, 0x38));
                tensor(raw + ".scale", "F8_E8M0", {width, width / 32},
                       std::vector<std::uint8_t>(width * width / 32, static_cast<std::uint8_t>(124 + expert)));
            } else {
                tensor(raw + ".weight", "F8_E4M3", {width, width}, std::vector<std::uint8_t>(width * width, 0x38));
                const std::uint16_t scale = static_cast<std::uint16_t>(0x3e00 + expert * 128);
                tensor(raw + ".weight_scale_inv", "BF16", {1, 1},
                       {static_cast<std::uint8_t>(scale), static_cast<std::uint8_t>(scale >> 8)});
            }
        }
    std::ofstream(path / ".mfq-assets" / "hf" / "source_tensor_map.json") << tyloi::weights::Metadata{
        {"schema", "mfq.hf-source-map"},
        {"version", 1},
        {"canonical_to_source", mapping}}.dump();
    const auto text = header.dump();
    const std::uint64_t length = text.size();
    std::ofstream stream(path / "model.safetensors", std::ios::binary);
    stream.write(reinterpret_cast<const char*>(&length), sizeof(length));
    stream.write(text.data(), static_cast<std::streamsize>(text.size()));
    stream.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

void verify_projection(const tyloi::tensor::DenseTensor& actual, const std::vector<std::int32_t>& ids) {
    auto output = actual.cpu().to(tyloi::tensor::kFloat32).contiguous();
    require(output.numel() == static_cast<std::int64_t>(ids.size()) * width, "native expert output shape differs");
    const auto* values = output.data_ptr<float>();
    for (std::size_t slot = 0; slot < ids.size(); ++slot) {
        const auto expected = std::ldexp(0.125f, ids[slot]);
        for (std::int64_t column = 0; column < width; ++column)
            require(std::abs(values[slot * width + column] - expected) < 0.0005f,
                    "native HF expert matrix output differs");
    }
}

} // namespace

void check_native_expert_sources() {
    using namespace tyloi;
    for (int encoding = 0; encoding < 4; ++encoding) {
        FixtureDirectory directory;
        write_source(directory.path, encoding);
        models::HfSource source(directory.path);
        TestExecution execution;
        execution.weights.begin_load();
        const auto loader = tyloi::weights::Loader(source, execution.weights, {}, {.target = execution.device});
        std::array<tyloi::tensor::Tensor, 2> gate_up{loader.routed(names[0], 0, experts, width, width),
                                                     loader.experts(names[1], true, 0)};
        const auto down = loader.routed(names[2], 0, experts, width, width);
        for (const auto& weight : {gate_up[0], gate_up[1], down}) {
            const auto* bank = weight.representation<MatrixExpertBank>();
            require(bank && bank->images.size() == experts && !bank->resident.defined(),
                    "native HF experts bypassed the shared image cache");
        }
        execution.weights.resize(2 * 1024 * 1024);
        for (const std::int64_t rows : {1, 4, 65}) {
            const auto input =
                cuda::full({rows, width}, 1.0 / width,
                           tyloi::tensor::TensorOptions{}.device(execution.device).dtype(tyloi::tensor::kFloat16));
            std::vector<std::int32_t> selection(static_cast<std::size_t>(rows * 2));
            for (std::int64_t row = 0; row < rows; ++row) {
                selection[row * 2] = static_cast<std::int32_t>(row % experts);
                selection[row * 2 + 1] = static_cast<std::int32_t>((row + 1) % experts);
            }
            const auto ids =
                cuda::tensor(selection,
                             tyloi::tensor::TensorOptions{}.device(execution.device).dtype(tyloi::tensor::kInt32))
                    .reshape({rows, 2});
            verify_projection(cuda::ops::project(input, gate_up[0], ids), selection);
            const auto scores =
                cuda::tensor(std::vector<float>{0.25f, 0.75f},
                             tyloi::tensor::TensorOptions{}.device(execution.device).dtype(tyloi::tensor::kFloat32))
                    .reshape({1, 2})
                    .repeat({rows, 1});
            weights::ExpertBatch batch(gate_up, down, ids, 0, rows, ops::MlpActivation::silu_gated, rows > 32);
            const auto result = ops::Ffn::routed(input, scores, batch, {});
            const auto output =
                ops::Ffn::combine(result, scores, {}).dense().cpu().to(tyloi::tensor::kFloat32).contiguous();
            require(output.sizes() == input.sizes(), "native HF routed FFN output shape differs");
            for (std::int64_t row = 0; row < rows; ++row) {
                float expected = 0;
                for (int route = 0; route < 2; ++route) {
                    const auto value = std::ldexp(0.125f, selection[row * 2 + route]);
                    expected += (route ? 0.75f : 0.25f) * width * value * value * value / (1 + std::exp(-value));
                }
                for (std::int64_t column = 0; column < width; ++column)
                    require(std::abs(output.data_ptr<float>()[row * width + column] - expected) <
                                std::max(0.002f, expected * 0.005f),
                            "native HF routed FFN output differs");
            }
        }
    }
    std::cout << "native HF MXFP4, MXFP8, block FP8 and mixed expert execution PASS\n";
}
