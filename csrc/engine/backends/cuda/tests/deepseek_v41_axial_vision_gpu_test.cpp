#include "deepseek_v41_vision_fixture.h"
#include <cmath>
#include "engine/backends/cuda/executor/executor.h"
#include "engine/models/deepseek_v41/axial_patch_encoder.h"
#include "engine/models/source/model.h"
#include "engine/ops/ops.h"
#include "engine/weights/cache/cache.h"
#include "engine/weights/cache/workspace.h"
#include "engine/weights/loader.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Arguments {
    std::string model;
    std::string patches;
    std::string output;
    int height = 0;
    int width = 0;
    int hidden = 0;
    int layers = 0;
    int heads = 0;
    int intermediate = 0;
    int patch_size = 0;
    int downsample_ratio = 0;
    int output_hidden = 0;
};

std::string required(int& index, int argc, char** argv) {
    if (++index >= argc) {
        throw std::invalid_argument(
            std::string("missing value after ") + argv[index - 1]);
    }
    return argv[index];
}

int positive(const std::string& value, const char* name) {
    const int parsed = std::stoi(value);
    if (parsed <= 0) {
        throw std::invalid_argument(
            std::string("invalid axial vision ") + name);
    }
    return parsed;
}

Arguments parse(int argc, char** argv) {
    Arguments result;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--model") {
            result.model = required(index, argc, argv);
        } else if (argument == "--patches") {
            result.patches = required(index, argc, argv);
        } else if (argument == "--output") {
            result.output = required(index, argc, argv);
        } else if (argument == "--height") {
            result.height = positive(required(index, argc, argv), "height");
        } else if (argument == "--width") {
            result.width = positive(required(index, argc, argv), "width");
        } else if (argument == "--hidden") {
            result.hidden = positive(required(index, argc, argv), "hidden");
        } else if (argument == "--layers") {
            result.layers = positive(required(index, argc, argv), "layers");
        } else if (argument == "--heads") {
            result.heads = positive(required(index, argc, argv), "heads");
        } else if (argument == "--intermediate") {
            result.intermediate =
                positive(required(index, argc, argv), "intermediate");
        } else if (argument == "--patch-size") {
            result.patch_size =
                positive(required(index, argc, argv), "patch size");
        } else if (argument == "--downsample-ratio") {
            result.downsample_ratio =
                positive(required(index, argc, argv), "downsample ratio");
        } else if (argument == "--output-hidden") {
            result.output_hidden =
                positive(required(index, argc, argv), "output hidden");
        } else {
            throw std::invalid_argument(
                "unknown argument: " + argument);
        }
    }
    if (result.model.empty() || result.patches.empty() ||
        result.output.empty()) {
        throw std::invalid_argument(
            "--model, --patches and --output are required");
    }
    return result;
}

std::vector<float> read_floats(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open patch file: " + path);
    }
    input.seekg(0, std::ios::end);
    const auto size = static_cast<std::streamoff>(input.tellg());
    input.seekg(0, std::ios::beg);
    if (size < 0 || size % static_cast<std::streamoff>(sizeof(float))) {
        throw std::runtime_error(
            "patch file is not aligned F32 data: " + path);
    }
    std::vector<float> result(
        static_cast<std::size_t>(size / sizeof(float)));
    input.read(
        reinterpret_cast<char*>(result.data()),
        static_cast<std::streamsize>(size));
    if (!input) {
        throw std::runtime_error("truncated patch file: " + path);
    }
    return result;
}

void write_floats(
    const std::string& path,
    const tyloi::DenseTensor& value) {
    const auto bytes = static_cast<std::size_t>(value.nbytes());
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("cannot open output file: " + path);
    }
    output.write(
        reinterpret_cast<const char*>(value.data_ptr<float>()),
        static_cast<std::streamsize>(bytes));
    if (!output) {
        throw std::runtime_error("cannot write output file: " + path);
    }
}

tyloi::DenseTensor encode(
    const tyloi::cuda::axial_patch_vision::Encoder& encoder,
    tyloi::weights::Cache& weights,
    const tyloi::cuda::axial_patch_vision::Config& config,
    tyloi::Tensor patches,
    int height, int width) {
    const auto expected_rows = tyloi::models::axial_patch_vision::aligned_grid(
        height, width, static_cast<int>(config.downsample_ratio)).count();
    auto steps = encoder.encode(std::move(patches), height, width);
    tyloi::weights::Loan loan(weights);
    tyloi::Tensor encoded;
    while (auto step = steps.next()) {
        if (step.workspace) {
            const auto work = *step.workspace;
            if (work.bytes) loan.begin(work.bytes);
            else loan.finish(*work.output);
        } else if (step.value) encoded = std::move(*step.value);
    }
    if (!encoded) throw std::runtime_error("axial vision produced no output");
    auto host = encoded.dense().to(tyloi::kFloat32).to(tyloi::Device{tyloi::kCPU}).contiguous();
    if (host.dim() != 2 || host.size(0) != expected_rows || host.size(1) != config.output_hidden) {
        throw std::runtime_error(
            "axial vision output geometry mismatch");
    }
    return host;
}

void test_grids(tyloi::weights::Cache& weights, tyloi::Device device) {
    const auto source = tyloi::tests::axial_vision::fixture();
    const auto loader = weights.loader(*source, {}, {.target = device});
    const tyloi::cuda::axial_patch_vision::Config config{8, 1, 1, 12, 2, 3, 16};
    const auto encoder = tyloi::cuda::axial_patch_vision::Encoder::load(loader, config);
    const auto options = tyloi::TensorOptions().dtype(tyloi::kFloat32).device(device);
    const auto grid = encode(encoder, weights, config, tyloi::ops::zeros({16, 3, 2, 2}, options), 4, 4);
    const auto full = encode(encoder, weights, config, tyloi::ops::zeros({9, 12}, options), 3, 3);
    const auto corner = encode(encoder, weights, config, tyloi::ops::zeros({1, 12}, options), 1, 1);
    // Constant patch embeddings give the same result for the same padding pattern.
    for (int i = 0; i < config.output_hidden; ++i) {
        const auto a = full.data_ptr<float>()[i];
        const auto b = corner.data_ptr<float>()[i];
        const auto* rows = grid.data_ptr<float>();
        if (!(a > b && std::abs(a - rows[i]) < .003f &&
              std::abs(b - rows[3 * config.output_hidden + i]) < .003f))
            throw std::runtime_error("axial vision padding changed between grid sizes");
    }
    try {
        encode(encoder, weights, config, tyloi::ops::zeros({16, 2, 2, 3}, options), 4, 4);
        throw std::logic_error("axial vision accepted channels-last patch data");
    } catch (const std::invalid_argument&) {}
}

} // namespace

int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        return 77;
    }
    const tyloi::Device device{tyloi::kCUDA, 0};
    tyloi::cuda::Executor execution({}, device.index);
    auto scope = execution.enter();
    tyloi::weights::Cache weights;
    if (argc == 1) {
        test_grids(weights, device);
        return 0;
    }
    const auto arguments = parse(argc, argv);
    auto source = tyloi::open_model_source(arguments.model);
    const auto loader = weights.loader(*source, {}, {.target = device});
    tyloi::cuda::axial_patch_vision::Config config{
        arguments.hidden,
        arguments.layers,
        arguments.heads,
        arguments.intermediate,
        arguments.patch_size,
        arguments.downsample_ratio,
        arguments.output_hidden,
        10'000.0,
        1e-6,
    };
    auto encoder = tyloi::cuda::axial_patch_vision::Encoder::load(loader, config);
    const auto values = read_floats(arguments.patches);
    const auto expected =
        static_cast<std::size_t>(arguments.height) * arguments.width *
        static_cast<std::size_t>(config.patch_width());
    if (values.size() != expected) {
        throw std::invalid_argument(
            "patch file size disagrees with the requested grid");
    }
    auto patches = tyloi::ops::from_blob(
                       const_cast<float*>(values.data()),
                       {static_cast<std::int64_t>(arguments.height) *
                            arguments.width,
                        config.patch_width()},
                       tyloi::TensorOptions()
                           .dtype(tyloi::kFloat32)
                           .device(tyloi::kCPU))
                       .relocated(device);
    auto host = encode(encoder, weights, config, std::move(patches), arguments.height, arguments.width);
    write_floats(arguments.output, host);
    std::cout << "axial_vision_rows=" << host.size(0)
              << " width=" << host.size(1) << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "DeepSeek-V4.1 axial vision test failed: "
              << error.what() << '\n';
    return 1;
}
