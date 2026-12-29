#include "execution_fixture.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/weight_upload.h"
#include "engine/ops/ffn.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/tensor/encoding/fp8/channel.h"
#include "engine/tensor/encoding/sq/fp8_blob.h"
#include "engine/weights/loader.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/float_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/load.h"
#include "memory_tensor_source.h"
#include "gguf_runtime_contract_fixture.h"
#include "engine/models/load.h"
#include "engine/models/qwen4/components.h"
#include "engine/models/qwen4/model.h"
#include "engine/models/qwen4/predictor.h"
#include "tests/support/check.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

void check_floating_expert_graph();
void check_gguf_row_correction(int argc, char** argv);
void check_native_expert_sources();

static void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
struct StreamedWeight {
    tyloi::tensor::Tensor weight;

    template <class Visit> void visit_tensors(const Visit& visit) { visit(weight); }
};

static void check_partial_predictor_load() {
    using namespace tyloi;
    using namespace tyloi::models::qwen4;
    TestExecution execution;
    cuda::test::gguf_runtime_contract::Source source;
    for (const auto* name : {"embedding_norm", "hidden_norm", "output_norm", "block.0.attention.norm"})
        source.add_dense(std::string("predictor.") + name + ".weight", {32});
    for (const auto* name : {"embedding", "hidden"})
        source.add_dense(std::string("predictor.fusion.") + name + ".weight", {32, 32});
    weights::Loader::Placement placement;
    placement.target = execution.device;
    const weights::Loader loader(source, execution.weights, {}, placement);
    Model model;
    model.config.hidden = 32;
    model.config.streams = 1;
    model.config.predictor_layers = 1;
    model.graph.components.emplace_back().kind = "predictor";
    model.parts = std::make_unique<Components>();
    try {
        load_components(*model.parts, model, loader, {});
    } catch (const std::exception& error) {
        const auto* draft = dynamic_cast<const Predictor*>(model.predictor());
        const bool retained = draft && draft->embedding_norm && draft->layers.size() == 1;
        execution.executor.drain();
        tyloi::test::require(std::string_view(error.what()).find("predictor.block.0.mlp.norm.weight") !=
                                 std::string_view::npos,
                             "Qwen4 predictor failed before the missing MLP norm");
        tyloi::test::require(retained, "Qwen4 released the partially loaded predictor or layer before drain");
        return;
    }
    throw std::runtime_error("Qwen4 accepted an incomplete predictor layer");
}

static void check_dense_loading() {
    using namespace tyloi::cuda;
    using namespace tyloi;
    MemoryTensorSource source;
    TestExecution execution;
    const auto gpu = tyloi::weights::Loader(source, execution.weights, {}, {.target = execution.device});
    const auto cpu = gpu.for_layer(tyloi::tensor::Device(tyloi::tensor::kCPU));
    const uint32_t rank = 2;
    const int64_t shape[] = {2, 2};
    const size_t header = sizeof(rank) + sizeof(shape);
    auto same = [](const tyloi::tensor::Tensor& actual, const tyloi::tensor::DenseTensor& expected) {
        const auto value = actual.dense().cpu().contiguous();
        return value.scalar_type() == expected.scalar_type() && value.sizes() == expected.sizes() &&
               std::memcmp(value.data_ptr(), expected.data_ptr(), expected.nbytes()) == 0;
    };
    for (const auto& [name, dtype] :
         std::vector<std::pair<std::string, tyloi::tensor::ScalarType>>{{"BF16", tyloi::tensor::kBFloat16},
                                                                        {"F16", tyloi::tensor::kFloat16},
                                                                        {"F32", tyloi::tensor::kFloat32},
                                                                        {"I64", tyloi::tensor::kInt64},
                                                                        {"I32", tyloi::tensor::kInt32}}) {
        const auto expected = tyloi::cuda::tensor(std::vector<float>{-3.25, 0, 1.125, 7}).reshape({2, 2}).to(dtype);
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
                const tyloi::tensor::Tensor input =
                    tyloi::cuda::tensor(std::vector<float>{1, 2}).reshape({1, 2}).to(execution.device);
                const auto reference = tyloi::cuda::tensor(std::vector<float>{-3.25, 15.125}).reshape({1, 2});
                const auto linear = gpu.weight("weight");
                check(same(tyloi::ops::project(input, linear), reference), "loaded linear output changed");
                const auto verify_group = [&](const std::vector<tyloi::tensor::Tensor>& group) {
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
        const auto promoted = name == "BF16" || name == "F16" ? tyloi::tensor::kFloat32 : dtype;
        for (const auto& loader : {gpu, cpu}) {
            const auto value = loader.tensor("weight");
            check(value.device() == loader.placement.target && value.scalar_type() == promoted &&
                      same(value, expected.to(promoted)),
                  "dense load placement/promotion changed");
        }
    }
    const auto valid = source.bytes;
    auto rejects = [&] {
        source.records[0].nbytes = source.bytes.size();
        bool rejected = false;
        try {
            (void)cpu.host("weight");
        } catch (const std::exception&) {
            rejected = true;
        }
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
static void check_floating_expert_sources() {
    using namespace tyloi;
    TestExecution execution;
    const std::vector<std::int64_t> shape{3, 2, 7};
    const auto header = tyloi::encoding::dense::prefix(shape);
    constexpr auto name = "predictor.block.0.mlp.experts.gate.weight";
    for (const auto& [tag, dtype] :
         std::array{std::pair{"BF16", tyloi::tensor::kBFloat16}, std::pair{"F16", tyloi::tensor::kFloat16},
                    std::pair{"F32", tyloi::tensor::kFloat32}}) {
        const auto expected = cuda::arange(42, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32))
                                  .reshape({3, 2, 7})
                                  .to(dtype)
                                  .contiguous();
        MemoryTensorSource source;
        source.records[0] = {name, tag, tag, shape, header.size() + expected.nbytes()};
        source.bytes.resize(header.size() + expected.nbytes());
        std::memcpy(source.bytes.data(), header.data(), header.size());
        std::memcpy(source.bytes.data() + header.size(), expected.data_ptr(), expected.nbytes());
        std::size_t header_reads = 0;
        source.before_read = [&](std::uint64_t offset, const std::byte*, std::size_t bytes) {
            if (!offset && bytes == header.size())
                ++header_reads;
        };
        auto& weights = execution.weights;
        weights.begin_load();
        const auto cuda_loader = tyloi::weights::Loader(source, weights, {}, {.target = execution.device});
        const auto cpu_loader = cuda_loader.for_layer(tyloi::tensor::Device(tyloi::tensor::kCPU));
        check(cpu_loader.routed_resident_bytes(name) == source.bytes.size() &&
                  cuda_loader.routed_resident_bytes(name) == 0,
              "floating routed residency estimate disagrees with source capability");
        const auto host = cpu_loader.routed(name, 0, 3, 2, 7).dense();
        check(host.scalar_type() == dtype && std::memcmp(host.data_ptr(), expected.data_ptr(), expected.nbytes()) == 0,
              "CPU floating experts changed storage or values");
        const auto before_route = header_reads;
        const auto weight = cuda_loader.routed(name, 0, 3, 2, 7);
        const auto* bank = weight.representation<FloatingExpertBank>();
        check(bank && bank->scalar_type() == dtype && bank->backing_nbytes() == 0 &&
                  bank->total_bytes() == expected.nbytes() && header_reads == before_route + 1,
              "floating expert bank eagerly materialized or did not read its header exactly once");
        const auto via_experts = cuda_loader.experts(name, true, 0);
        check(via_experts.representation<FloatingExpertBank>() != nullptr,
              "generic floating expert Loader did not use the routed source");
        const auto demand = bank->cache->cache_demand();
        bool rejected = false;
        try {
            (void)cuda_loader.routed(name, 0, 3, 7, 2);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected && bank->cache->cache_demand() == demand, "a mismatched floating source published a bank");

        source.bytes.clear();
        weights.resize(2 * tyloi::weights::routed_upload_stride(bank->bytes(0)));
        constexpr std::array<std::int64_t, 2> selection{2, 0};
        auto images = bank->cache->prepare(*bank, selection);
        images.wait();
        check(images.images.size() == selection.size(), "floating routed source changed image count");
        for (std::size_t i = 0; i < selection.size(); ++i) {
            const auto view = bank->view_image(images.images[i]);
            const auto result = view.cpu().contiguous();
            const auto wanted = expected.select(0, selection[i]);
            check(view.storage() == images.images[i].storage() && view.data_ptr() == images.images[i].data_ptr() &&
                      result.sizes() == wanted.sizes() && result.scalar_type() == wanted.scalar_type() &&
                      std::memcmp(result.data_ptr(), wanted.data_ptr(), wanted.nbytes()) == 0,
                  "floating expert alias or retained byte range changed");
        }
        images.retire();
    }
    std::cout << "floating routed sources, native storage and retained images PASS\n";
}

static void check_floating_expert_prefill() {
    using namespace tyloi;
    TestExecution execution;
    constexpr std::int64_t experts = 3, width = 16, rows = 48, routes = 2;
    const std::vector<std::int64_t> shape{experts, width, width};
    const auto header = tyloi::encoding::dense::prefix(shape);
    std::vector<float> values(experts * width * width);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = (static_cast<float>((17 * i + i / 7) % 15) - 7) / 16;
    const auto payload = cuda::tensor(values, tyloi::tensor::TensorOptions{}.dtype(tyloi::tensor::kFloat32))
                             .to(tyloi::tensor::kBFloat16)
                             .contiguous();

    MemoryTensorSource source;
    source.bytes.resize(header.size() + payload.nbytes());
    std::memcpy(source.bytes.data(), header.data(), header.size());
    std::memcpy(source.bytes.data() + header.size(), payload.data_ptr(), payload.nbytes());
    source.records.clear();
    const std::array names{"mlp.experts.gate.weight", "mlp.experts.up.weight", "mlp.experts.down.weight"};
    for (auto name : names)
        source.records.push_back({name, "BF16", "BF16", shape, source.bytes.size()});

    execution.weights.begin_load();
    const auto loader = tyloi::weights::Loader(source, execution.weights, {}, {.target = execution.device});
    const std::array routed_gate_up{loader.routed(names[0], 0, experts, width, width),
                                    loader.routed(names[1], 0, experts, width, width)};
    const auto routed_down = loader.routed(names[2], 0, experts, width, width);
    const std::array dense_gate_up{loader.native(names[0]), loader.native(names[1])};
    const auto dense_down = loader.native(names[2]);
    execution.weights.resize(6 * tyloi::weights::routed_upload_stride(payload.nbytes() / experts));

    std::vector<float> activations(rows * width), scores(rows * routes);
    std::vector<std::int32_t> ids(rows * routes);
    for (std::size_t i = 0; i < activations.size(); ++i)
        activations[i] = (static_cast<float>((11 * i + i / 3) % 19) - 9) / 16;
    for (std::int64_t row = 0; row < rows; ++row) {
        ids[row * routes] = row % 5 ? 0 : 1;
        ids[row * routes + 1] = row % 5 && row % 3 == 0 ? 1 : 2;
        scores[row * routes] = row % 2 ? .625f : .75f;
        scores[row * routes + 1] = 1.f - scores[row * routes];
    }
    const auto options = tyloi::tensor::TensorOptions{}.device(execution.device);
    const tyloi::tensor::Tensor input = cuda::tensor(activations, options.dtype(tyloi::tensor::kFloat32))
                                            .to(tyloi::tensor::kFloat16)
                                            .reshape({rows, width});
    const tyloi::tensor::Tensor weights =
        cuda::tensor(scores, options.dtype(tyloi::tensor::kFloat32)).reshape({rows, routes});
    const tyloi::tensor::Tensor selections =
        cuda::tensor(ids, options.dtype(tyloi::tensor::kInt32)).reshape({rows, routes});
    auto mode = cuda::Executor::current_ffn();
    mode.batch_serial = false;
    const auto scope = execution.executor.enter(mode);
    const auto run = [&](std::span<const tyloi::tensor::Tensor> gate_up, const tyloi::tensor::Tensor& down) {
        tyloi::weights::ExpertBatch batch(gate_up, down, selections, 0, rows, ops::MlpActivation::silu_gated, true);
        auto result = ops::Ffn::routed(input, weights, batch, {});
        check(result.reduced && result.values.scalar_type() == tyloi::tensor::kBFloat16,
              "floating expert prefill changed BF16 output or route reduction");
        return result.values.dense().cpu().contiguous();
    };
    const auto expected = run(dense_gate_up, dense_down);
    const auto actual = run(routed_gate_up, routed_down);
    check(actual.sizes() == expected.sizes() &&
              std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.nbytes()) == 0,
          "BF16 expert prefill with F16 input differs from the native BF16 FFN");
    std::cout << "48-row routed BF16 prefill with F16 input PASS\n";
}

static void check_bounded_native_loading() {
    using namespace tyloi;
    constexpr auto chunk = cuda::WeightUploadStaging::chunk_bytes;
    constexpr std::size_t tail = 18, payload_bytes = 2 * chunk + tail;
    const std::vector<std::int64_t> shape{1, 1, payload_bytes / sizeof(std::uint16_t)};
    const auto header = tyloi::encoding::dense::prefix(shape);
    MemoryTensorSource source;
    source.records[0] = {"weight", "BF16", "BF16", shape, header.size() + payload_bytes};
    source.bytes.resize(header.size() + payload_bytes);
    std::memcpy(source.bytes.data(), header.data(), header.size());
    auto* payload = source.bytes.data() + header.size();
    for (std::size_t i = 0; i < payload_bytes; ++i)
        payload[i] = static_cast<std::uint8_t>(i ^ (i >> 12) ^ (i >> 22));

    TestExecution execution;
    const auto gpu = tyloi::weights::Loader(source, execution.weights, {}, {.target = execution.device});
    const auto cpu = gpu.for_layer(tyloi::tensor::Device(tyloi::tensor::kCPU));
    std::vector<std::size_t> reads;
    std::vector<const std::byte*> slots;
    bool fail = true;
    struct InjectedReadFailure : std::runtime_error {
        InjectedReadFailure() : std::runtime_error("injected bounded native tensor read failure") {}
    };
    source.before_read = [&](std::uint64_t offset, const std::byte* destination, std::size_t bytes) {
        if (offset < header.size())
            return;
        reads.push_back(bytes);
        slots.push_back(destination);
        if (fail && offset == header.size() + chunk)
            throw InjectedReadFailure{};
    };
    const auto host_before = cuda::tensor_host_bytes.load();
    const auto context = cuda::default_context(execution.device.index);
    const auto device_before = context->memory_stats().allocated;
    bool rejected = false;
    try {
        (void)gpu.native("weight");
    } catch (const InjectedReadFailure&) {
        rejected = true;
    }
    execution.executor.drain();
    context->reclaim_idle_memory();
    check(rejected && reads == std::vector<std::size_t>{chunk, chunk},
          "bounded upload did not propagate a read failure after the first submission");
    check(cuda::tensor_host_bytes.load() == host_before && context->memory_stats().allocated == device_before,
          "failed bounded upload retained host or device allocation");

    fail = false;
    reads.clear();
    slots.clear();
    {
        const auto result = gpu.native("weight").dense().cpu();
        check(result.scalar_type() == tyloi::tensor::kBFloat16 && result.sizes().vec() == shape &&
                  std::memcmp(result.data_ptr(), payload, payload_bytes) == 0,
              "bounded native weight changed dtype, shape or bits after retry");
        check(reads == std::vector<std::size_t>{chunk, chunk, tail} && slots[0] == slots[2],
              "bounded native upload did not reuse staging for the short tail");
    }

    source.records[0].shape.reset();
    reads.clear();
    slots.clear();
    const auto host = cpu.native("weight").dense();
    check(host.scalar_type() == tyloi::tensor::kBFloat16 && host.sizes().vec() == shape &&
              reads == std::vector<std::size_t>{payload_bytes} && slots[0] == host.data_ptr<std::byte>() &&
              std::memcmp(host.data_ptr(), payload, payload_bytes) == 0,
          "native CPU weight did not read directly into its final storage");

    source.records[0].shape = std::vector<std::int64_t>{1, 2, payload_bytes / sizeof(std::uint16_t)};
    reads.clear();
    rejected = false;
    try {
        (void)gpu.native("weight");
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected && reads.empty(), "bounded loader read payload before validating the shape header");
}

static void check_mapped_fp8_loading(bool transient = false) {
    using namespace tyloi;
    namespace fp = tyloi::encoding::fp8;
    TestExecution execution;
    const auto path =
        std::filesystem::temp_directory_path() /
        ("tyloi-weight-fp8-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        const std::filesystem::path& path;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } cleanup{path};
    tyloi::encoding::ChannelFp8Tensor mapped, copied;
    {
        MemoryTensorSource source;
        const auto layout = fp::layout(2, 3, fp::ScaleKind::Bf16, true);
        source.records[0] = {"weight", std::string(fp::dtype), "F8_E4M3", std::vector<std::int64_t>{2, 3},
                             layout.bytes};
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
        copied = weights::load_channel_fp8(source.bytes, tyloi::tensor::Device(tyloi::tensor::kCPU));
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
    std::array<StreamedWeight, 3> layers{
        {{tyloi::tensor::Tensor{std::make_shared<tyloi::encoding::ChannelFp8Tensor>(mapped)}},
         {tyloi::tensor::Tensor{std::make_shared<tyloi::encoding::ChannelFp8Tensor>(second)}},
         {tyloi::tensor::Tensor{std::make_shared<tyloi::encoding::ChannelFp8Tensor>(third)}}}};
    const weights::LayerFileRanges files{{mapped.values.data_ptr(), {path, 1, mapped.values.nbytes()}}};
    const auto stream = weights::LayerStream::prepare(execution.device, true, layers, files, transient);
    check(stream->transient() == transient && (stream->device_bytes() == 0) == transient,
          "streamed buffers did not honor deferred allocation");
    check(stream->file_bytes() == copied.values.nbytes(), "streaming did not retain the FP8 file interval");
    mapped = {};

    const auto check_layer = [&](std::size_t index, const tyloi::encoding::ChannelFp8Tensor& expected) {
        execution.executor.stage_layer(index);
        const auto* fp8 = layers[index].weight.representation<tyloi::encoding::ChannelFp8Tensor>();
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
    if (transient)
        for (int round = 0; round < 3; ++round) {
            const auto backing = layers[0].weight.buffers().front()->weak_storage_owner();
            check(stream->device_bytes() == stream->required_device_bytes(), "stream buffers were not materialized");
            stream->release();
            check(stream->device_bytes() == 0 && backing.expired(), "idle stream retained device backing");
            check(layers[0].weight.buffers().front()->data_ptr() == nullptr, "idle layer kept an old device address");
            memory::trim_host_cache();
            check(stream->file_bytes() == copied.values.nbytes(), "idle RAM images were not reclaimable");
            stream->release();
            check_layer(2, third);
            check_layer(0, copied);
            check_layer(1, second);
        }
}

static void check_native_block_fp8_loading() {
    using namespace tyloi;
    constexpr std::int64_t outputs = 129, width = 256;
    TestExecution execution;
    MemoryTensorSource source;
    const auto header = tyloi::encoding::fp8sq::block128_prefix({outputs, width}, "BF16", {2, 2}, "weight");
    source.bytes.resize(header.size() + outputs * width + 8);
    std::memcpy(source.bytes.data(), header.data(), header.size());
    std::fill(source.bytes.begin() + header.size(), source.bytes.end() - 8, std::uint8_t{0x38});
    const std::uint16_t scales[]{0x3f80, 0x4000, 0x4040, 0x4080};
    std::memcpy(source.bytes.data() + source.bytes.size() - 8, scales, 8);
    source.records[0] = {"weight", std::string(tyloi::encoding::fp8sq::kNativeBlock128Dtype), "F8_E4M3",
                         std::vector<std::int64_t>{outputs, width}, source.bytes.size()};
    const auto loader = tyloi::weights::Loader(source, execution.weights, {}, {.target = execution.device});
    const auto weight = loader.weight("weight");
    for (const auto tokens : {1, 4, 65}) {
        for (const auto type : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32, tyloi::tensor::kBFloat16}) {
            const tyloi::tensor::Tensor input =
                cuda::ones({1, tokens, width}, tyloi::tensor::TensorOptions{}.device(execution.device).dtype(type));
            const auto result = ops::project(input, weight).dense().to(tyloi::tensor::kFloat32).cpu().contiguous();
            check(result.sizes() == tyloi::tensor::IntArrayRef{1, tokens, outputs},
                  "native block FP8 projection changed the leading dimensions");
            for (std::int64_t row = 0; row < tokens; ++row)
                for (std::int64_t column = 0; column < outputs; ++column)
                    check(std::abs(result.data_ptr<float>()[row * outputs + column] -
                                   (column < 128 ? 384.0f : 896.0f)) < 0.01f,
                          "native block FP8 projection changed scales or output values");
        }
    }
    source.bytes[tyloi::encoding::fp8sq::kHeaderBytes] &= 0xf8;
    bool rejected = false;
    try {
        static_cast<void>(loader.weight("weight"));
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "native block FP8 accepted a quantized legacy row");
}

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        return 77;
    try {
        if (argc > 1) {
            if (std::string_view(argv[1]) != "--row-correction-check")
                throw std::runtime_error("invalid weight loader test option");
            check_gguf_row_correction(argc, argv);
            return 0;
        }
        check_partial_predictor_load();
        check_dense_loading();
        check_floating_expert_sources();
        check_floating_expert_prefill();
        check_floating_expert_graph();
        check_bounded_native_loading();
        check_mapped_fp8_loading();
        check_mapped_fp8_loading(true);
        check_native_block_fp8_loading();
        check_native_expert_sources();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        std::cout << "PASS: dense and linear loading preserve dtype, placement, outputs and validation\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
