#include "execution_fixture.h"
#include "engine/ops/ops.h"
#include "engine/weights/encoding/fp8/channel.h"
#include "engine/weights/layer_stream.h"
#include "engine/weights/loader.h"
#include "engine/weights/prepare/channel_fp8.h"
#include "memory_tensor_source.h"

#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string_view>

void check_gguf_row_correction(int argc, char** argv);

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct StreamedWeight {
    tyloi::Tensor weight;

    template<class Visit>
    void visit_tensors(const Visit& visit) { visit(weight); }
};

static void check_dense_loading() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    MemoryTensorSource source;
    TestExecution execution;
    const auto gpu = execution.weights.loader(source, {}, {.target = execution.device});
    const auto cpu = gpu.for_layer(Device(kCPU));
    const uint32_t rank = 2;
    const int64_t shape[] = {2, 2};
    const size_t header = sizeof(rank) + sizeof(shape);
    auto same = [](const Tensor& actual, const DenseTensor& expected) {
        const auto value = actual.dense().cpu().contiguous();
        return value.scalar_type() == expected.scalar_type() && value.sizes() == expected.sizes() &&
               std::memcmp(value.data_ptr(), expected.data_ptr(), expected.nbytes()) == 0;
    };
    for (const auto &[name, dtype] : std::vector<std::pair<std::string, ScalarType>>{
             {"BF16", kBFloat16}, {"F16", kFloat16}, {"F32", kFloat32}, {"I64", kInt64}, {"I32", kInt32}}) {
        const auto expected = tensor(std::vector<float>{-3.25, 0, 1.125, 7}).reshape({2, 2}).to(dtype);
        source.records[0].dtype = name;
        source.records[0].stored_dtype = name;
        source.bytes.resize(header + expected.nbytes());
        std::memcpy(source.bytes.data(), &rank, sizeof(rank));
        std::memcpy(source.bytes.data() + sizeof(rank), shape, sizeof(shape));
        std::memcpy(source.bytes.data() + header, expected.data_ptr(), expected.nbytes());
        source.records[0].nbytes = source.bytes.size();
        if (name == "F32" || name == "F16" || name == "BF16") {
            for (const auto& loader : {gpu, cpu}) {
                const auto linear = loader.weight("weight");
                check(linear.device() == loader.placement.target && same(linear, expected),
                      "linear loader changed dtype, values or placement");
            }
            if (name == "F32") {
                const Tensor input = tensor(std::vector<float>{1, 2}).reshape({1, 2}).to(execution.device);
                const auto reference = tensor(std::vector<float>{-3.25, 15.125}).reshape({1, 2});
                const auto linear = gpu.weight("weight");
                check(same(tyloi::ops::project(input, linear), reference), "loaded linear output changed");
                const auto verify_group = [&](const std::vector<Tensor>& group) {
                    const auto outputs = tyloi::ops::project_group(input, group);
                    check(outputs.size() == 2 && same(outputs[0], reference) && same(outputs[1], reference),
                          "loaded projection group output changed");
                };
                verify_group(gpu.group({"weight", "weight"}));
                verify_group(gpu.gate_up({"weight", "weight"}, linear));
            }
        }
        const auto native = gpu.native("weight");
        check(native.device() == execution.device && same(native, expected), "dense native dtype/value changed");
        const auto promoted = name == "BF16" || name == "F16" ? kFloat32 : dtype;
        for (const auto& loader : {gpu, cpu}) {
            const auto value = loader.tensor("weight");
            check(value.device() == loader.placement.target && value.scalar_type() == promoted &&
                      same(value, expected.to(promoted)), "dense load placement/promotion changed");
        }
    }
    const auto valid = source.bytes;
    auto rejects = [&] {
        source.records[0].nbytes = source.bytes.size();
        bool rejected = false;
        try { (void)cpu.host("weight"); }
        catch (const std::exception&) { rejected = true; }
        check(rejected, "malformed dense tensor accepted");
    };
    for (size_t size : {size_t(0), size_t(3), header - 1, valid.size() - 1}) {
        source.bytes = valid;
        source.bytes.resize(size);
        rejects();
    }
    for (int64_t extent : {int64_t(-1), std::numeric_limits<int64_t>::max()}) {
        source.bytes = valid;
        std::memcpy(source.bytes.data() + sizeof(rank), &extent, sizeof(extent));
        rejects();
    }
}

static void check_mapped_fp8_loading() {
    using namespace tyloi;
    namespace fp = channel_fp8;
    TestExecution execution;
    const auto path = std::filesystem::temp_directory_path() /
        ("tyloi-weight-fp8-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        const std::filesystem::path& path;
        ~Cleanup() { std::error_code error; std::filesystem::remove(path, error); }
    } cleanup{path};
    ChannelFp8Tensor mapped, copied;
    {
        MemoryTensorSource source;
        const auto layout = fp::layout(2, 3, fp::ScaleKind::Bf16, true);
        source.records[0] = {"weight", std::string(fp::dtype), "F8_E4M3", std::vector<std::int64_t>{2, 3}, layout.bytes};
        const auto header = fp::prefix(layout);
        source.bytes.resize(layout.bytes);
        std::memcpy(source.bytes.data(), header.data(), header.size());
        const std::uint8_t values[]{0xb8, 0x31, 0x42, 0x03, 0x46, 0x52};
        const std::uint8_t scales[]{0x80, 0x3f, 0x00, 0x40};
        std::memcpy(source.bytes.data() + fp::header_bytes, values, sizeof(values));
        std::memcpy(source.bytes.data() + layout.scales, scales, sizeof(scales));
        {
            std::ofstream stream(path, std::ios::binary);
            stream.put('\0');
            stream.write(reinterpret_cast<const char*>(values), sizeof(values));
            check(bool(stream), "cannot write FP8 file backing fixture");
        }
        mapped = weights::load_mapped_channel_fp8(source, source.records[0], {path, 1, sizeof(values)});
        copied = weights::load_channel_fp8(source.bytes, Device(kCPU));
    }
    check(mapped.dynamic_activations && mapped.values.sizes() == copied.values.sizes() &&
            std::memcmp(mapped.values.data_ptr(), copied.values.data_ptr(), copied.values.nbytes()) == 0 &&
            std::memcmp(mapped.scales.data_ptr(), copied.scales.data_ptr(), copied.scales.nbytes()) == 0,
        "mapped FP8 changed shape, values or scales after provider destruction");

    auto second = copied;
    second.values = copied.values.clone();
    second.values.data_ptr<std::uint8_t>()[0] = 0x32;
    auto third = copied;
    third.values = copied.values.clone();
    third.values.data_ptr<std::uint8_t>()[0] = 0x54;
    std::array<StreamedWeight, 3> layers{{
        {Tensor{std::make_shared<ChannelFp8Tensor>(mapped)}},
        {Tensor{std::make_shared<ChannelFp8Tensor>(second)}},
        {Tensor{std::make_shared<ChannelFp8Tensor>(third)}}}};
    const weights::LayerFileRanges files{{mapped.values.data_ptr(), {path, 1, mapped.values.nbytes()}}};
    const auto stream = weights::LayerStream::prepare(execution.device, true, layers, files);
    check(stream->file_bytes() == copied.values.nbytes(), "streaming did not retain the FP8 file interval");
    mapped = {};

    const auto check_layer = [&](std::size_t index, const ChannelFp8Tensor& expected) {
        execution.executor.stage_layer(index);
        const auto* fp8 = layers[index].weight.representation<ChannelFp8Tensor>();
        const auto values = fp8->values.cpu();
        const auto scales = fp8->scales.cpu();
        check(std::memcmp(values.data_ptr(), expected.values.data_ptr(), expected.values.nbytes()) == 0 &&
                std::memcmp(scales.data_ptr(), expected.scales.data_ptr(), expected.scales.nbytes()) == 0,
            "streamed FP8 changed values or scales");
    };
    check_layer(0, copied);
    check_layer(1, second);
    check_layer(2, third);
    check_layer(0, copied);
}

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    try {
        if (argc > 1) {
            check(std::string_view(argv[1]) == "--row-correction-check", "invalid weight loader test option");
            check_gguf_row_correction(argc, argv);
            return 0;
        }
        check_dense_loading();
        check_mapped_fp8_loading();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        std::cout << "PASS: dense and linear loading preserve dtype, placement, outputs and validation\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
