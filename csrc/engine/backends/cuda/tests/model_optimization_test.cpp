#include "engine/plugins/qwen4/bridge.h"
#include "engine/backends/cuda/executor/graph/batch_cache.h"
#include "plugins/cuda/qwen4/indexed.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/ops/ffn/tq/routed.h"
#include "engine/backends/cuda/ops/projection/tq/layout.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4_exp/factory.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "capture_fixture.h"
#include "gguf_routed_reduce_test.h"
#include "plugins/cuda/qwen4/residual.h"
#include "plugins/cuda/qwen4/gate_up.h"
#include "plugins/cuda/qwen4/down.h"
#include "engine/plugins/qwen4/selection.h"
#include "engine/plugins/qwen4/prefill_adapter.h"
#include "plugins/cuda/qwen4/prefill.h"
#include "plugins/cuda/qwen4/decode.h"
#include "plugins/cuda/qwen4/gdn.h"
#include "plugins/cuda/qwen4/mmq_prepare.h"
#include "engine/backends/cuda/ops/gguf/prefill_fusion.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/ops/projection/input_scope.h"
#include "engine/backends/cuda/kernels/projection/gguf/mmq/mmq.h"
#include "plugins/cuda/qwen4/fixed.h"
#include "plugins/cuda/qwen4/topk.h"
#include "engine/backends/cuda/ops/ffn/experts/shared_gate.h"
#include "engine/backends/cuda/kernels/recurrent/gdn/raw.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/weights/tq/image.h"
#include "tests/packed_tq_fixture.h"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual.h"
#include "engine/backends/cuda/kernels/projection/gguf/residual/residual_prepare.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "components/ggml/src/ggml-quants.h"
#include "engine/tensor/encoding/ggml.h"
#include "engine/weights/moe/ggml_bank.h"
#include "engine/weights/moe/prepare/projection.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

using namespace tyloi;

static void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
static Tensor values(std::vector<int64_t> shape, ScalarType dtype);
static void same(const Tensor& actual, const Tensor& expected);

struct PackageSource final : ModelSource {
    std::vector<std::filesystem::path> paths;
    std::unordered_map<std::string, std::string> properties;
    std::vector<TensorMetadata> records;
    std::vector<std::string> blobs;
    std::string_view architecture() const noexcept override { return "qwen4"; }
    std::optional<ModelGraph> model_graph() const override { return {}; }
    const std::vector<std::filesystem::path>& source_paths() const noexcept override { return paths; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override { return properties; }
    const std::vector<TensorMetadata>& tensors() const noexcept override { return records; }
    const TensorMetadata* find_tensor(std::string_view) const noexcept override { return nullptr; }
    void read_range_into(std::string_view, std::uint64_t, std::byte*, std::size_t) const override {
        throw std::logic_error("package selection fixture has no tensor bytes");
    }
    const std::vector<std::string>& assets() const noexcept override { return blobs; }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override { return {}; }
};

struct PackageEnvironment {
    std::string name;
    std::optional<std::string> saved;
    explicit PackageEnvironment(const char* key) : name(key) {
        if (const auto* value = std::getenv(key))
            saved = value;
        set("1");
    }
    void set(const char* value) const {
#ifdef _WIN32
        _putenv_s(name.c_str(), value ? value : "");
#else
        if (value)
            setenv(name.c_str(), value, 1);
        else
            unsetenv(name.c_str());
#endif
    }
    ~PackageEnvironment() { set(saved ? saved->c_str() : nullptr); }
};

static std::shared_ptr<PackageSource> test_format_selection(models::qwen4::Model& model) {
    using optimizations::qwen4::Format;
    using optimizations::qwen4::select_format;
    PackageEnvironment tq("TYLOINFER_QWEN4_TQ"), gguf("TYLOINFER_QWEN4_GGUF");
    auto source = std::make_shared<PackageSource>();
    require(select_format(nullptr) == Format::unsupported, "unknown source enabled package");
    require(select_format(source.get()) == Format::unsupported, "dense source enabled package");
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    require(select_format(source.get()) == Format::tq, "TQ source not selected");
    for (const auto* backbone : {"qwen4_exp", "qwen3", "deepseek_v4", ""}) {
        model.source = source;
        model.graph.backbone = backbone;
        require(!model.layer_factory(), "foreign backbone enabled package");
    }
    gguf.set("0");
    require(select_format(source.get()) == Format::tq, "GGUF switch changed TQ");
    tq.set("0");
    require(select_format(source.get()) == Format::unsupported, "TQ opt-out ignored");
    tq.set("invalid");
    bool rejected = false;
    try {
        (void)select_format(source.get());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "invalid format option ignored");
    tq.set("0");
    gguf.set("1");
    source->records.clear();
    source->properties["gguf_metadata"] = "{}";
    require(select_format(source.get()) == Format::gguf, "TQ switch changed GGUF");
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    require(select_format(source.get()) == Format::unsupported, "mixed source enabled package");
    source->records.clear();
    model.source = source;
    model.graph.backbone = "qwen4";
    gguf.set("0");
    require(!model.layer_factory() && model.optimization_package().empty(),
            "disabled format installed specialized layers");
    auto hidden = values({1, 1, 32}, kFloat32);
    models::qwen4::Model reference;
    same(model.repeat_hidden(hidden, 2), reference.repeat_hidden(hidden, 2));
    gguf.set("1");
    auto layer = model.layer_factory()();
    layer->device = Device(kCUDA, 0);
    ops::ExpertSpec experts;
    layer->configure_experts(experts);
    require(!experts.indexed_down && !experts.indexed_short && !experts.stage_indexed_jobs,
            "TQ indexed callbacks or staging leaked into GGUF");
    return source;
}

static Tensor values(std::vector<int64_t> shape, ScalarType dtype) {
    auto host = cuda::empty(shape, TensorOptions{}.device(kCPU).dtype(kFloat32));
    for (int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = std::sin(float(i) * .123f) * 3.7f;
    auto typed = host.to(dtype);
    if (dtype == kFloat16 && typed.numel() >= 5) {
        auto* bits = static_cast<std::uint16_t*>(typed.data_ptr());
        bits[0] = 0x8000;
        bits[1] = 0x0001;
        bits[2] = 0x7c00;
        bits[3] = 0x7e15;
        bits[4] = 0xfe29;
    }
    return typed.to(kCUDA);
}

struct SelectionEnvironment {
    std::optional<std::string> saved;
    SelectionEnvironment() {
        if (const auto* value = std::getenv("TYLOINFER_MODEL_OPTIMIZATIONS"))
            saved = value;
        set("auto");
    }
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s("TYLOINFER_MODEL_OPTIMIZATIONS", value ? value : "");
#else
        if (value)
            setenv("TYLOINFER_MODEL_OPTIMIZATIONS", value, 1);
        else
            unsetenv("TYLOINFER_MODEL_OPTIMIZATIONS");
#endif
    }
    ~SelectionEnvironment() { set(saved ? saved->c_str() : nullptr); }
};

static void same(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().cpu(), b = expected.dense().cpu();
    require(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type(), "operator output changed shape or dtype");
    require(a.nbytes() == b.nbytes() && (!a.nbytes() || !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes())),
            "operator output differs from the original model");
}

static void reference_routed_q8(ggml_type type, const uint64_t* addresses, uint64_t stride, int experts, int rows,
                                int columns, const DenseTensor& ids, const DenseTensor& groups, int tokens, int routes,
                                const DenseTensor& input, bool routed_input, DenseTensor& output, cudaStream_t stream,
                                bool preserve_missing = false) {
    if (tokens <= 8) {
        cuda::gguf::grouped_routed_matvec_q8(type, addresses, stride, experts, rows, columns, ids.data_ptr<int64_t>(),
                                             groups.data_ptr<cuda::RouteGroup>(), tokens, routes, input.data_ptr(),
                                             routed_input, output.data_ptr<float>(), stream, preserve_missing);
        return;
    }
    // The wide reference uses a different reduction tree. Compare it within
    // FP32 rounding error, then use the established eight-row tree for exact checks.
    auto legacy = cuda::empty_like(output);
    if (preserve_missing)
        legacy.copy_(output);
    cuda::gguf::grouped_routed_matvec_q8(type, addresses, stride, experts, rows, columns, ids.data_ptr<int64_t>(),
                                         groups.data_ptr<cuda::RouteGroup>(), tokens, routes, input.data_ptr(),
                                         routed_input, legacy.data_ptr<float>(), stream, preserve_missing);
    auto partition = cuda::empty({int64_t((8 * routes + 1) * sizeof(cuda::RouteGroup))}, groups.options());
    for (int start = 0; start < tokens; start += 8) {
        const int count = std::min(8, tokens - start);
        const auto* selected = ids.data_ptr<int64_t>() + start * routes;
        const auto input_stride = (routed_input ? routes : 1) * cuda::gguf::q8_row_bytes(columns);
        const auto offset = int64_t(start) * input_stride;
        const void* activation = static_cast<const uint8_t*>(input.data_ptr()) + offset;
        auto* destination = output.data_ptr<float>() + int64_t(start) * routes * rows;
        DenseTensor padded_ids, padded_input, padded_output;
        // Inactive rows keep the eight-row reduction tree at a ragged tail.
        // A singleton uses a different Q6 tree even with identical weights.
        if (count < 8) {
            padded_ids = cuda::full({8, routes}, -1, ids.options());
            padded_ids.narrow(0, 0, count).copy_(ids.narrow(0, start, count));
            padded_input = cuda::zeros({int64_t(8 * input_stride)}, input.options());
            padded_input.narrow(0, 0, count * input_stride).copy_(input.narrow(0, offset, count * input_stride));
            padded_output = cuda::zeros({int64_t(8 * routes * rows)}, output.options());
            if (preserve_missing)
                padded_output.narrow(0, 0, count * routes * rows)
                    .copy_(output.reshape({tokens * routes * rows})
                               .narrow(0, start * routes * rows, count * routes * rows));
            selected = padded_ids.data_ptr<int64_t>();
            activation = padded_input.data_ptr();
            destination = padded_output.data_ptr<float>();
        }
        cuda::prepare_route_groups(selected, 8 * routes, 8, partition.data_ptr<cuda::RouteGroup>(), stream);
        cuda::gguf::grouped_routed_matvec_q8(type, addresses, stride, experts, rows, columns, selected,
                                             partition.data_ptr<cuda::RouteGroup>(), 8, routes, activation,
                                             routed_input, destination, stream, preserve_missing);
        if (count < 8)
            output.reshape({tokens * routes * rows})
                .narrow(0, start * routes * rows, count * routes * rows)
                .copy_(padded_output.narrow(0, 0, count * routes * rows));
    }
    auto a = output.cpu(), b = legacy.cpu();
    float scale = 0;
    for (int64_t i = 0; i < b.numel(); ++i)
        scale = std::max(scale, std::abs(b.data_ptr<float>()[i]));
    for (int64_t i = 0; i < a.numel(); ++i)
        require(std::isfinite(a.data_ptr<float>()[i]) &&
                    std::abs(a.data_ptr<float>()[i] - b.data_ptr<float>()[i]) <= 2e-6f * std::max(1.f, scale),
                "wide routed projection exceeds FP32 reduction rounding error");
}

static Tensor random_values(std::vector<int64_t> shape, ScalarType dtype, unsigned seed) {
    auto host = cuda::empty(shape, TensorOptions{}.device(kCPU).dtype(kFloat32));
    std::mt19937 generator(seed);
    std::normal_distribution<float> distribution(0, .2f);
    for (int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = distribution(generator);
    return host.to(dtype).to(kCUDA);
}

static void close(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().to(kFloat32).cpu(), b = expected.dense().to(kFloat32).cpu();
    require(a.sizes() == b.sizes(), "router output shape changed");
    for (int64_t i = 0; i < a.numel(); ++i) {
        const float x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
        require(std::isfinite(x) && std::abs(x - y) <= 2e-5f * (1 + std::abs(y)),
                "router FP32 accumulation differs from reference");
    }
}

static double router_time(const models::qwen4::Layer& layer, const Tensor& input, const Tensor& weight,
                          bool prepare = false) {
    constexpr int count = 100;
    cuda::DecodeWindow graph(mfq_current_cuda_stream());
    std::vector<Tensor> retained;
    models::Moe weights;
    weights.router = weight;
    weights.gate_up = {weight};
    cuda::test::capture_test_window(
        graph,
        [&] {
            for (int i = 0; i < count; ++i) {
                if (prepare) {
                    auto result = layer.prepare_routing(input, weights);
                    retained.push_back(std::move(result.source));
                    retained.push_back(std::move(result.logits));
                } else
                    retained.push_back(layer.router_logits(input, weight));
            }
        },
        [] {}, [&] { retained.clear(); });
    require(graph.valid(), "router did not record a graph");
    graph.run();
    if (prepare) {
        auto reference = layer.prepare_routing(input, weights);
        same(retained[retained.size() - 2], reference.source);
        same(retained.back(), reference.logits);
    } else
        same(retained.back(), layer.router_logits(input, weight));
    cudaEvent_t begin, end;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventCreate(&begin));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventCreate(&end));
    std::array<float, 7> samples{};
    for (auto& ms : samples) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventRecord(begin, mfq_current_cuda_stream()));
        for (int i = 0; i < 5; ++i)
            graph.run();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventRecord(end, mfq_current_cuda_stream()));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventSynchronize(end));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2] * 1000.0 / (5 * count);
}

template <class Run> static double residual_time(Run run) {
    cuda::DecodeWindow graph(mfq_current_cuda_stream());
    cuda::test::capture_test_window(
        graph,
        [&] {
            for (int i = 0; i < 64; ++i)
                run(i);
        },
        [] {}, [] {});
    require(graph.valid(), "residual kernel did not capture");
    for (int warm = 0; warm < 64; ++warm)
        graph.run();
    cudaEvent_t begin, end;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventCreate(&begin));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventCreate(&end));
    std::array<float, 7> samples{};
    for (auto& ms : samples) {
        cudaEventRecord(begin, mfq_current_cuda_stream());
        for (int r = 0; r < 5; ++r)
            graph.run();
        cudaEventRecord(end, mfq_current_cuda_stream());
        cudaEventSynchronize(end);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    std::sort(samples.begin(), samples.end());
    return samples[3] * 1000.0 / (64 * 5);
}

static Tensor quantized_residual_weight(int rows, int columns, ggml_type type, unsigned seed = 0) {
    auto source = random_values({rows, columns}, kFloat32, rows + columns + seed).dense().cpu();
    const auto stride = columns / ggml_blck_size(type) * ggml_type_size(type);
    auto host = cuda::empty({int64_t(rows * stride)}, source.options().dtype(kUInt8));
    if (type == GGML_TYPE_Q8_0)
        quantize_row_q8_0_ref(source.data_ptr<float>(), static_cast<block_q8_0*>(host.data_ptr()), source.numel());
    else if (type == GGML_TYPE_Q4_K)
        quantize_row_q4_K_ref(source.data_ptr<float>(), static_cast<block_q4_K*>(host.data_ptr()), source.numel());
    else if (type == GGML_TYPE_Q6_K)
        quantize_row_q6_K_ref(source.data_ptr<float>(), static_cast<block_q6_K*>(host.data_ptr()), source.numel());
    else if (type == GGML_TYPE_IQ4_XS)
        quantize_row_iq4_xs_ref(source.data_ptr<float>(), static_cast<block_iq4_xs*>(host.data_ptr()), source.numel());
    else
        quantize_row_q5_K_ref(source.data_ptr<float>(), static_cast<block_q5_K*>(host.data_ptr()), source.numel());
    auto encoded = std::make_shared<GgmlQuantizedTensor>();
    encoded->packed = host.to(kCUDA);
    encoded->out = rows;
    encoded->neuron_len = columns;
    encoded->row_bytes = stride;
    encoded->type = type;
    return encoded;
}

static void close_affine_projection(const Tensor& actual, const Tensor& expected);

static void test_down(const models::qwen4::Layer& layer) {
    ops::ExpertSpec spec;
    layer.configure_experts(spec);
    require(spec.down != nullptr, "Down optimization was not installed");
    const bool timing = std::getenv("TYLOINFER_TEST_DOWN_TIMING") != nullptr;
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0})
        for (auto shape : {std::array<int, 2>{2048, 512}, {71, 256}, {1024, 1024}, {257, 2048}}) {
            const auto rows = shape[0], columns = shape[1];
            const int routes = 8, experts = rows == 71 ? 4 * routes : 16;
            auto tensor = quantized_residual_weight(experts * rows, columns, type, 27);
            const auto& weight = *tensor.representation<GgmlQuantizedTensor>();
            for (int tokens : {1, 2, 3, 4, 5, 7, 8, 9, 16, 32})
                for (bool masked : {false, true})
                    try {
                        auto ids_host = cuda::empty({tokens, routes}, TensorOptions{}.device(kCPU).dtype(kInt64));
                        for (int i = 0; i < tokens * routes; ++i)
                            ids_host.data_ptr<int64_t>()[i] =
                                (i % routes + (rows == 71 ? routes : 3) * (i / routes)) % experts;
                        if (masked) {
                            ids_host.data_ptr<int64_t>()[0] = -1;
                            ids_host.data_ptr<int64_t>()[1] = experts;
                        }
                        auto ids = ids_host.to(kCUDA);
                        auto host = cuda::empty({experts}, ids_host.options());
                        for (int i = 0; i < experts; ++i)
                            host.data_ptr<uint64_t>()[i] = masked && i % 3 == 0
                                                               ? 0
                                                               : reinterpret_cast<uint64_t>(weight.packed.data_ptr()) +
                                                                     std::uint64_t(i) * rows * weight.row_bytes;
                        auto addresses = host.to(kCUDA);
                        auto groups = cuda::empty({int64_t((tokens * routes + 1) * sizeof(cuda::RouteGroup))},
                                                  ids.options().dtype(kUInt8));
                        const auto stream = mfq_current_cuda_stream();
                        cuda::prepare_route_groups(ids.data_ptr<int64_t>(), tokens * routes, tokens,
                                                   groups.data_ptr<cuda::RouteGroup>(), stream);
                        auto source = random_values({tokens * routes, columns}, kFloat32, 83);
                        auto input = cuda::empty({int64_t(tokens * routes * cuda::gguf::q8_row_bytes(columns))},
                                                 groups.options());
                        cuda::gguf::quantize_input(source.dense().data_ptr<float>(), tokens * routes, columns,
                                                   input.data_ptr(), stream);
                        auto output = random_values({tokens, routes, rows}, kFloat32, 54).dense();
                        auto expected = output.clone();
                        auto single = output.clone();
                        const auto baseline = [&](int) {
                            cuda::gguf::grouped_routed_matvec_q8(
                                type, addresses.data_ptr<uint64_t>(), weight.row_bytes, experts, rows, columns,
                                ids.data_ptr<int64_t>(), groups.data_ptr<cuda::RouteGroup>(), tokens, routes,
                                input.data_ptr(), true, expected.data_ptr<float>(), stream, masked);
                        };
                        const auto optimized = [&](int) {
                            require(optimizations::qwen4::down_cuda(
                                        type, addresses.data_ptr<uint64_t>(), weight.row_bytes, experts, rows, columns,
                                        ids.data_ptr<int64_t>(), groups.data_ptr<cuda::RouteGroup>(), tokens, routes,
                                        input.data_ptr(), output.data_ptr<float>(), masked, stream),
                                    "supported Down shape was rejected");
                            TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
                        };
                        const auto reference = [&] {
                            reference_routed_q8(type, addresses.data_ptr<uint64_t>(), weight.row_bytes, experts, rows,
                                                columns, ids, groups, tokens, routes, input, true, expected, stream,
                                                masked);
                        };
                        const auto compare = [&] {
                            if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K)
                                close_affine_projection(output, expected);
                            else
                                same(output, expected);
                        };
                        reference();
                        optimized(0);
                        if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
                            for (int t = 0; t < tokens; ++t) {
                                const auto* x = static_cast<const std::uint8_t*>(input.data_ptr()) +
                                                t * routes * cuda::gguf::q8_row_bytes(columns);
                                require(optimizations::qwen4::down_cuda(
                                            type, addresses.data_ptr<uint64_t>(), weight.row_bytes, experts, rows,
                                            columns, ids.data_ptr<int64_t>() + t * routes, nullptr, 1, routes, x,
                                            single.data_ptr<float>() + t * routes * rows, masked, stream),
                                        "single-token Down projection rejected");
                            }
                            same(output, single);
                        }
                        try {
                            compare();
                        } catch (...) {
                            std::cerr << "down type=" << int(type) << " N=" << rows << " K=" << columns
                                      << " M=" << tokens << '\n';
                            throw;
                        }
                        auto bank = std::make_shared<GgmlExpertBank>();
                        bank->image = weight;
                        bank->image.out = rows;
                        bank->source_id = 1;
                        bank->experts = experts;
                        bank->target = Device(kCUDA, 0);
                        weights::ExpertRows route_rows{};
                        route_rows.tokens = tokens;
                        route_rows.routes = routes;
                        route_rows.experts = experts;
                        route_rows.device_ids = ids;
                        route_rows.device_groups = groups;
                        const auto integrated = [&] {
                            return spec.down(bank, addresses, route_rows, input, output, masked);
                        };
                        if (type == GGML_TYPE_Q8_0 && tokens > 4 && tokens <= 8)
                            require(!integrated(), "preferred generic Down tile was replaced");
                        else {
                            require(integrated(), "supported Down operator was rejected");
                            compare();
                            if (rows == 71 && !masked) {
                                cuda::DecodeWindow graph(stream);
                                cuda::test::capture_test_window(
                                    graph, [&] { require(integrated(), "Down capture rejected"); }, [] {}, [] {});
                                require(graph.valid(), "Down operator did not capture");
                                graph.run();
                                compare();
                                std::swap(host.data_ptr<uint64_t>()[0], host.data_ptr<uint64_t>()[1]);
                                host.data_ptr<uint64_t>()[2] = 0;
                                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(addresses.data_ptr(), host.data_ptr(),
                                                                            host.nbytes(), cudaMemcpyHostToDevice,
                                                                            stream));
                                std::swap(ids_host.data_ptr<int64_t>()[0], ids_host.data_ptr<int64_t>()[routes - 1]);
                                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(
                                    ids.data_ptr(), ids_host.data_ptr(), ids.nbytes(), cudaMemcpyHostToDevice, stream));
                                cuda::prepare_route_groups(ids.data_ptr<int64_t>(), tokens * routes, tokens,
                                                           groups.data_ptr<cuda::RouteGroup>(), stream);
                                reference();
                                graph.run();
                                compare();
                                if (tokens == 1) {
                                    route_rows.device_groups = {};
                                    require(integrated(), "single Down route rejected");
                                    compare();
                                }
                                route_rows.tokens = 33;
                                require(!integrated(), "unsupported Down window was accepted");
                                route_rows.tokens = 0;
                                require(!integrated(), "unsupported Down window was accepted");
                            }
                        }
                        if (timing && rows == 2048 && !masked) {
                            const auto before = residual_time(baseline), after = residual_time(optimized);
                            reference();
                            compare();
                            std::cout << "down type=" << int(type) << " M=" << tokens << " generic_us=" << before
                                      << " package_us=" << after << '\n';
                        }
                    } catch (...) {
                        std::cerr << "Down check failed type=" << int(type) << " N=" << rows << " K=" << columns
                                  << " M=" << tokens << " masked=" << masked << '\n';
                        throw;
                    }
        }
}

static void close_affine_projection(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().cpu(), b = expected.dense().cpu();
    require(a.sizes() == b.sizes() && a.scalar_type() == kFloat32 && b.scalar_type() == kFloat32,
            "affine projection shape or dtype changed");
    double error = 0, energy = 0;
    for (int64_t i = 0; i < a.numel(); ++i) {
        const double x = a.data_ptr<float>()[i], y = b.data_ptr<float>()[i];
        require(std::isfinite(x) && std::isfinite(y), "affine projection is nonfinite");
        error += (x - y) * (x - y);
        energy += y * y;
        require(std::abs(x - y) <= 2e-5 * (1. + std::abs(y)), "affine projection rounding error is excessive");
    }
    require(error <= 1e-12 * std::max(energy, 1e-20), "affine projection error is excessive");
}

static void close_gate_hidden(const Tensor& actual, const Tensor& expected) {
    auto a = actual.dense().cpu(), b = expected.dense().cpu();
    require(a.sizes() == b.sizes() && a.scalar_type() == kUInt8 && b.scalar_type() == kUInt8 &&
                a.nbytes() % sizeof(block_q8_1) == 0,
            "Gate/Up hidden packet layout changed");
    const auto* x = static_cast<const block_q8_1*>(a.data_ptr());
    const auto* y = static_cast<const block_q8_1*>(b.data_ptr());
    double error = 0, energy = 0;
    for (std::size_t i = 0; i < a.nbytes() / sizeof(block_q8_1); ++i) {
        const double dx = ggml_fp16_to_fp32(x[i].d), dy = ggml_fp16_to_fp32(y[i].d);
        require(std::isfinite(dx) && std::isfinite(dy) && std::abs(dx - dy) <= .002 * std::abs(dy) + 1e-7,
                "Gate/Up hidden scale changed beyond FP16 rounding");
        for (int j = 0; j < 32; ++j) {
            require(std::abs(int(x[i].qs[j]) - int(y[i].qs[j])) <= 1,
                    "Gate/Up hidden code changed by more than one quantization level");
            const double v = dx * x[i].qs[j], r = dy * y[i].qs[j];
            error += (v - r) * (v - r);
            energy += r * r;
        }
    }
    require(error <= 1e-6 * std::max(energy, 1e-20), "Gate/Up hidden quantization error is excessive");
}

static void test_gate_up(const models::qwen4::Layer& layer) {
    const bool timing = std::getenv("TYLOINFER_TEST_GATE_UP_TIMING") != nullptr;
    const bool empty_timing = std::getenv("TYLOINFER_TEST_GATE_UP_EMPTY_TIMING") != nullptr;
    ops::ExpertSpec spec;
    layer.configure_experts(spec);
    require(spec.gate_up != nullptr, "expert optimization was not installed");
    const auto options = TensorOptions{}.device(kCPU);
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS})
        for (auto shape : {std::array<int, 2>{512, 2048}, {96, 256}, {37, 768}}) {
            const auto rows = shape[0], columns = shape[1];
            const int routes = 8, experts = rows == 96 ? 4 * routes : 16;
            auto wg = quantized_residual_weight(experts * rows, columns, type, 11);
            auto wu = quantized_residual_weight(experts * rows, columns, type, 37);
            const auto& gate_weight = *wg.representation<GgmlQuantizedTensor>();
            const auto& up_weight = *wu.representation<GgmlQuantizedTensor>();
            for (int tokens : {1, 2, 3, 4, 5, 7, 8, 12, 16, 32})
                for (bool masked : {false, true}) {
                    auto ids_host = cuda::empty({tokens, routes}, options.dtype(kInt64));
                    for (int i = 0; i < tokens * routes; ++i)
                        ids_host.data_ptr<int64_t>()[i] =
                            (i % routes + (rows == 96 ? routes : 3) * (i / routes)) % experts;
                    if (masked) {
                        ids_host.data_ptr<int64_t>()[0] = -1;
                        ids_host.data_ptr<int64_t>()[1] = experts;
                    }
                    auto ids = ids_host.to(kCUDA);
                    auto ga_host = cuda::empty({experts}, options.dtype(kInt64));
                    auto ua_host = cuda::empty_like(ga_host);
                    for (int i = 0; i < experts; ++i) {
                        ga_host.data_ptr<uint64_t>()[i] =
                            masked && i % 3 == 0 ? 0
                                                 : reinterpret_cast<uint64_t>(gate_weight.packed.data_ptr()) +
                                                       i * rows * gate_weight.row_bytes;
                        ua_host.data_ptr<uint64_t>()[i] =
                            masked && i % 4 == 1 ? 0
                                                 : reinterpret_cast<uint64_t>(up_weight.packed.data_ptr()) +
                                                       i * rows * up_weight.row_bytes;
                    }
                    auto ga = ga_host.to(kCUDA), ua = ua_host.to(kCUDA);
                    auto groups = cuda::empty({int64_t((tokens * routes + 1) * sizeof(cuda::RouteGroup))},
                                              options.dtype(kUInt8).device(kCUDA));
                    const auto stream = mfq_current_cuda_stream();
                    cuda::prepare_route_groups(ids.data_ptr<int64_t>(), tokens * routes, tokens,
                                               groups.data_ptr<cuda::RouteGroup>(), stream);
                    auto source = random_values({tokens, columns}, kFloat32, 46);
                    auto input = cuda::empty({int64_t(tokens * cuda::gguf::q8_row_bytes(columns))}, groups.options());
                    cuda::gguf::quantize_input(source.dense().data_ptr<float>(), tokens, columns, input.data_ptr(),
                                               stream);
                    auto gate = cuda::empty({tokens, routes, rows}, source.options()), up = cuda::empty_like(gate);
                    auto gate_expected = cuda::empty_like(gate), up_expected = cuda::empty_like(gate);
                    auto hidden =
                        cuda::empty({int64_t(tokens * routes * (rows % 32 == 0 ? cuda::gguf::q8_row_bytes(rows) : 1))},
                                    groups.options());
                    auto hidden_expected = cuda::empty_like(hidden);
                    const auto baseline = [&](int) {
                        cuda::gguf::grouped_routed_matvec_q8(
                            type, ga.data_ptr<uint64_t>(), gate_weight.row_bytes, experts, rows, columns,
                            ids.data_ptr<int64_t>(), groups.data_ptr<cuda::RouteGroup>(), tokens, routes,
                            input.data_ptr(), false, gate_expected.data_ptr<float>(), stream);
                        cuda::gguf::grouped_routed_matvec_q8(
                            type, ua.data_ptr<uint64_t>(), up_weight.row_bytes, experts, rows, columns,
                            ids.data_ptr<int64_t>(), groups.data_ptr<cuda::RouteGroup>(), tokens, routes,
                            input.data_ptr(), false, up_expected.data_ptr<float>(), stream);
                        if (rows % 32 == 0)
                            cuda::gguf::quantize_moe_hidden(gate_expected.data_ptr<float>(),
                                                            up_expected.data_ptr<float>(), tokens * routes, rows, true,
                                                            0, hidden_expected.data_ptr(), stream);
                    };
                    const auto optimized = [&](int, bool fused) {
                        require(optimizations::qwen4::gate_up_cuda(
                                    type, ga.data_ptr<uint64_t>(), ua.data_ptr<uint64_t>(), gate_weight.row_bytes,
                                    up_weight.row_bytes, experts, rows, columns, ids.data_ptr<int64_t>(),
                                    groups.data_ptr<cuda::RouteGroup>(), tokens, routes, input.data_ptr(),
                                    gate.data_ptr<float>(), up.data_ptr<float>(), fused ? hidden.data_ptr() : nullptr,
                                    stream),
                                "supported expert pair was rejected");
                        TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
                        if (!fused && rows % 32 == 0)
                            cuda::gguf::quantize_moe_hidden(gate.data_ptr<float>(), up.data_ptr<float>(),
                                                            tokens * routes, rows, true, 0, hidden.data_ptr(), stream);
                    };
                    const auto reference = [&] {
                        reference_routed_q8(type, ga.data_ptr<uint64_t>(), gate_weight.row_bytes, experts, rows,
                                            columns, ids, groups, tokens, routes, input, false, gate_expected, stream);
                        reference_routed_q8(type, ua.data_ptr<uint64_t>(), up_weight.row_bytes, experts, rows, columns,
                                            ids, groups, tokens, routes, input, false, up_expected, stream);
                        if (rows % 32 == 0)
                            cuda::gguf::quantize_moe_hidden(gate_expected.data_ptr<float>(),
                                                            up_expected.data_ptr<float>(), tokens * routes, rows, true,
                                                            0, hidden_expected.data_ptr(), stream);
                    };
                    reference();
                    optimized(0, false);
                    if (tokens == 1 && !masked) {
                        const auto* unaligned =
                            static_cast<const std::uint8_t*>(input.data_ptr()) + sizeof(std::uint32_t);
                        require(!optimizations::qwen4::gate_up_cuda(
                                    type, ga.data_ptr<uint64_t>(), ua.data_ptr<uint64_t>(), gate_weight.row_bytes,
                                    up_weight.row_bytes, experts, rows, columns, ids.data_ptr<int64_t>(),
                                    groups.data_ptr<cuda::RouteGroup>(), tokens, routes, unaligned,
                                    gate.data_ptr<float>(), up.data_ptr<float>(), nullptr, stream),
                                "unaligned Gate/Up packet accepted vector loads");
                    }
                    const auto same_projection = [&](const Tensor& actual, const Tensor& expected) {
                        if (type == GGML_TYPE_IQ4_XS)
                            same(actual, expected);
                        else
                            close_affine_projection(actual, expected);
                    };
                    const auto same_hidden = [&](const Tensor& actual, const Tensor& expected) {
                        if (type == GGML_TYPE_IQ4_XS)
                            same(actual, expected);
                        else
                            close_gate_hidden(actual, expected);
                    };
                    try {
                        same_projection(gate, gate_expected);
                        same_projection(up, up_expected);
                    } catch (...) {
                        std::cerr << "pair type=" << int(type) << " rows=" << rows << " K=" << columns
                                  << " M=" << tokens << " masked=" << masked << '\n';
                        throw;
                    }
                    if (rows % 32 == 0) {
                        same_hidden(hidden, hidden_expected);
                        optimized(0, true);
                        same_hidden(hidden, hidden_expected);
                    }
                    // MTP verification must match separate one-token projections exactly,
                    // including missing roles, padding and the fused Q8 packet boundary.
                    auto single_gate = cuda::empty_like(gate), single_up = cuda::empty_like(up);
                    auto single_hidden = cuda::empty_like(hidden);
                    const auto input_bytes = cuda::gguf::q8_row_bytes(columns);
                    for (int t = 0; t < tokens; ++t) {
                        const auto* x = static_cast<const std::uint8_t*>(input.data_ptr()) + t * input_bytes;
                        const auto* selected = ids.data_ptr<int64_t>() + t * routes;
                        require(optimizations::qwen4::gate_up_cuda(
                                    type, ga.data_ptr<uint64_t>(), ua.data_ptr<uint64_t>(), gate_weight.row_bytes,
                                    up_weight.row_bytes, experts, rows, columns, selected, nullptr, 1, routes, x,
                                    single_gate.data_ptr<float>() + t * routes * rows,
                                    single_up.data_ptr<float>() + t * routes * rows, nullptr, stream),
                                "single-token projection rejected");
                        if (rows % 32 == 0)
                            require(optimizations::qwen4::gate_up_cuda(
                                        type, ga.data_ptr<uint64_t>(), ua.data_ptr<uint64_t>(), gate_weight.row_bytes,
                                        up_weight.row_bytes, experts, rows, columns, selected, nullptr, 1, routes, x,
                                        nullptr, nullptr,
                                        static_cast<std::uint8_t*>(single_hidden.data_ptr()) +
                                            t * routes * cuda::gguf::q8_row_bytes(rows),
                                        stream),
                                    "single-token hidden projection rejected");
                    }
                    same(gate, single_gate);
                    same(up, single_up);
                    if (rows % 32 == 0)
                        same(hidden, single_hidden);
                    auto make_bank = [&](const GgmlQuantizedTensor& image) {
                        auto bank = std::make_shared<GgmlExpertBank>();
                        bank->image = image;
                        bank->image.out = rows;
                        bank->source_id = 1;
                        bank->experts = experts;
                        bank->target = Device(kCUDA, 0);
                        return bank;
                    };
                    const Tensor gate_bank = make_bank(gate_weight), up_bank = make_bank(up_weight);
                    auto down_bank = make_bank(up_weight);
                    down_bank->image.neuron_len = rows;
                    down_bank->image.out = columns;
                    weights::ExpertRows route_rows{};
                    route_rows.tokens = tokens;
                    route_rows.routes = routes;
                    route_rows.experts = experts;
                    route_rows.device_ids = ids;
                    route_rows.device_groups = groups;
                    const auto integrated = [&] {
                        return spec.gate_up(gate_bank, up_bank, down_bank, ga, ua, route_rows, input, input);
                    };
                    auto result = integrated();
                    if (rows % 32 == 0)
                        same_hidden(result, hidden_expected);
                    else
                        require(!result.defined(), "unaligned hidden width did not select the generic implementation");
                    if (rows == 96 && !masked) {
                        cuda::DecodeWindow graph(stream);
                        DenseTensor captured;
                        cuda::test::capture_test_window(
                            graph, [&] { captured = integrated(); }, [] {}, [&] { captured = {}; });
                        require(graph.valid(), "expert pair did not capture");
                        graph.run();
                        same_hidden(captured, hidden_expected);
                        std::swap(ga_host.data_ptr<uint64_t>()[0], ga_host.data_ptr<uint64_t>()[1]);
                        ga_host.data_ptr<uint64_t>()[2] = 0;
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(ga.data_ptr(), ga_host.data_ptr(), ga.nbytes(),
                                                                    cudaMemcpyHostToDevice, stream));
                        std::swap(ids_host.data_ptr<int64_t>()[0], ids_host.data_ptr<int64_t>()[routes - 1]);
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(ids.data_ptr(), ids_host.data_ptr(), ids.nbytes(),
                                                                    cudaMemcpyHostToDevice, stream));
                        cuda::prepare_route_groups(ids.data_ptr<int64_t>(), tokens * routes, tokens,
                                                   groups.data_ptr<cuda::RouteGroup>(), stream);
                        reference();
                        graph.run();
                        same_hidden(captured, hidden_expected);
                        if (tokens == 1) {
                            route_rows.device_groups = {};
                            same_hidden(integrated(), hidden_expected);
                        }
                        route_rows.tokens = 33;
                        require(!integrated().defined(), "unsupported Gate/Up window was accepted");
                        route_rows.tokens = 0;
                        require(!integrated().defined(),
                                "unsupported token window did not select the generic implementation");
                    }
                    if (timing && rows == 512 && !masked) {
                        const auto before = residual_time(baseline),
                                   paired = residual_time([&](int i) { optimized(i, false); }),
                                   fused = residual_time([&](int i) { optimized(i, true); });
                        reference();
                        same_hidden(hidden, hidden_expected);
                        std::cout << "gate_up type=" << int(type) << " M=" << tokens << " generic_us=" << before
                                  << " paired_us=" << paired << " fused_us=" << fused << '\n';
                    }
                    if (empty_timing && rows == 512 && !masked) {
                        ga.fill_(0);
                        ua.fill_(0);
                        baseline(0);
                        const auto paired = residual_time([&](int i) { optimized(i, false); });
                        same(gate, gate_expected);
                        same(up, up_expected);
                        same(hidden, hidden_expected);
                        const auto us = residual_time([&](int i) { optimized(i, true); });
                        same(hidden, hidden_expected);
                        std::cout << "gate_up_empty type=" << int(type) << " M=" << tokens << " us=" << us
                                  << " paired_us=" << paired << '\n';
                    }
                }
        }
}

static int mmq_scope_calls = 0;
static bool decline_mmq_preparation(const float*, void*, int32_t*, int, int64_t, int64_t, cudaStream_t) {
    ++mmq_scope_calls;
    return false;
}
static void test_gguf_mmq_preparation() {
    auto small = random_values({9, 256}, kFloat32, 33);
    const auto fallback = [&] {
        return cuda::gguf::GgufPrefillInputScope::prepare_mmq(small.dense().clone(), GGML_TYPE_Q8_0);
    };
    mmq_scope_calls = 0;
    {
        cuda::gguf::GgufMmqPreparationScope outer(decline_mmq_preparation);
        fallback();
        require(mmq_scope_calls == 1, "MMQ scope was not installed");
        {
            cuda::gguf::GgufMmqPreparationScope inner(nullptr);
            fallback();
        }
        require(mmq_scope_calls == 1, "MMQ nested empty scope was not isolated");
        fallback();
        require(mmq_scope_calls == 2, "MMQ parent scope was not restored");
    }
    fallback();
    require(mmq_scope_calls == 2, "MMQ scope leaked into ordinary projection");
    if (!optimizations::qwen4::mmq_scaled_available()) {
        std::cout << "MMQ scoped override and absent optional tail fallback PASS\n";
        return;
    }
    const auto stream = mfq_current_cuda_stream();
    for (int rows : {9, 128, 512})
        for (int columns : {256, 2048, 4096, 8192})
            for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q2_K}) {
                auto input = random_values({rows, columns}, kFloat32, 29);
                auto scaled = ops::empty({rows, columns}, input.options());
                const auto bytes = int64_t(cuda::gguf::mmq::activation_bytes(rows, columns));
                auto expected = ops::empty({bytes}, input.options().dtype(kUInt8));
                auto actual = ops::empty({bytes}, input.options().dtype(kUInt8));
                auto exponents = ops::empty({rows}, input.options().dtype(kInt32));
                auto expected_exponents = ops::empty({rows}, input.options().dtype(kInt32));
                TYLOINFER_CUDA_CHECK(cudaMemsetAsync(expected.dense().data_ptr(), 0xa5, bytes, stream));
                TYLOINFER_CUDA_CHECK(cudaMemsetAsync(actual.dense().data_ptr(), 0xa5, bytes, stream));
                const auto baseline = [&] {
                    cuda::gguf::pack_scaled_f32(input.dense().data_ptr<float>(), scaled.dense().data_ptr<float>(),
                                                expected_exponents.dense().data_ptr<int32_t>(), rows, columns, stream);
                    cuda::gguf::mmq::quantize(scaled.dense().data_ptr<float>(), nullptr, expected.dense().data_ptr(),
                                              type, columns, rows, stream);
                };
                const auto candidate = [&] {
                    require(optimizations::qwen4::mmq_scaled_cuda(
                                input.dense().data_ptr<float>(), actual.dense().data_ptr(),
                                exponents.dense().data_ptr<int32_t>(), cuda::gguf::mmq::activation_layout(type), rows,
                                columns, stream),
                            "MMQ preparation rejected supported geometry");
                };
                baseline();
                candidate();
                same(actual, expected);
                same(exponents, expected_exponents);
                cuda::DecodeWindow graph(stream);
                cuda::test::capture_test_window(graph, candidate, [] {}, [] {});
                require(graph.valid(), "scaled MMQ did not capture");
                for (int changed = 0; changed < 7; ++changed) {
                    auto next = random_values({rows, columns}, kFloat32, 31 + changed);
                    input.dense().copy_(next.dense());
                    graph.run();
                    baseline();
                    same(actual, expected);
                    same(exponents, expected_exponents);
                }
                require(!optimizations::qwen4::mmq_scaled_cuda(
                            input.dense().data_ptr<float>(), actual.dense().data_ptr(),
                            exponents.dense().data_ptr<int32_t>(), 0, 1, columns, stream),
                        "MMQ preparation captured decode");
            }
    std::cout << "Scaled MMQ preparation: 36 geometries, three layouts, guard, seven changed graph replays and scope "
                 "restoration PASS\n";
}

static int residual_admission_calls = 0;
static Tensor (*residual_reuse_function)(const Tensor&, const Tensor&) = nullptr;
static int residual_reuse_calls = 0, residual_reuse_hits = 0;
static Tensor residual_reuse_probe(const Tensor& input, const Tensor& weight) {
    const auto rows = input.numel() / input.size(-1);
    if (input.size(-1) != 8192 || rows != 128)
        return residual_reuse_function(input, weight);
    require(cuda::ProjectionInputScope::accepts(input.dense()), "wide normalized residual input has no reuse scope");
    cuda::ProjectionInputScope inspect(input.dense());
    const auto before = inspect.packets();
    auto output = residual_reuse_function(input, weight);
    require(output && inspect.packets() == 1, "wide residual projection did not publish exactly one packet");
    ++residual_reuse_calls;
    if (before == 1)
        ++residual_reuse_hits;
    return output;
}
static void test_gguf_dense_direct() {
    if (!optimizations::qwen4::mmq_scaled_available())
        return;
    PackageEnvironment tensorcore("TYLOINFER_PREFILL_TENSORCORE");
    tensorcore.set("0");
    int cases = 0;
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K})
        for (auto shape : {std::array{256, 8192}, std::array{8192, 256}, std::array{2048, 2048}, std::array{4, 8192},
                           std::array{132, 256}, std::array{128, 512}, std::array{256, 1024}}) {
            auto weight = quantized_residual_weight(shape[0], shape[1], type, 17);
            const auto& packed = *weight.representation<GgmlQuantizedTensor>();
            for (int rows : {128, 512}) {
                auto input = random_values({rows, shape[1]}, kFloat32, 37);
                const auto run = [&](bool direct) {
                    const cuda::gguf::GgufMmqPreparationScope scope(optimizations::qwen4::mmq_scaled_cuda, direct);
                    return Tensor{cuda::gguf::project(packed, input.dense())};
                };
                same(run(true), run(false));
                auto changed = random_values({rows, shape[1]}, kFloat32, 73);
                input.dense().copy_(changed.dense());
                same(run(true), run(false));
                {
                    const cuda::gguf::GgufMmqPreparationScope outer(optimizations::qwen4::mmq_scaled_cuda, true);
                    {
                        const cuda::gguf::GgufMmqPreparationScope inner(nullptr, false);
                        same(Tensor{cuda::gguf::project(packed, input.dense())}, run(false));
                    }
                    same(Tensor{cuda::gguf::project(packed, input.dense())}, run(true));
                }
                ++cases;
            }
        }
    require(cases == 56, "dense direct MMQ shape coverage incomplete");
    require(!cuda::gguf::mmq::direct_fits(GGML_TYPE_Q8_0, 4, 8192, 0), "partial row tile admitted direct weights");
    require(!cuda::gguf::mmq::direct_fits(GGML_TYPE_Q8_0, 128, 288, 0), "partial K tile admitted direct weights");
    std::cout << "GGUF dense direct: 56 geometries, four formats, changed inputs, partial-tile fallback and nested "
                 "scope restoration PASS\n";
}
static ops::ResidualResult residual_admission_probe(const ops::ResidualWeights&, std::int64_t, double, const Tensor&,
                                                    const Tensor&, const Tensor&) {
    ++residual_admission_calls;
    return {};
}
static void test_residual_admission() {
    ops::ResidualWeights weights{random_values({32}, kFloat32, 31), {}, {}, {}};
    ops::ResidualConfig config{32, 1, 1e-6, false, Device(kCUDA)};
    ops::Residual baseline(weights, config);
    for (int limit : {0, 1, 8}) {
        config.prepare = residual_admission_probe;
        config.prepare_max_tokens = limit;
        ops::Residual candidate(weights, config);
        for (int tokens : {1, 2, 8, 9, 128}) {
            auto input = random_values({1, tokens, 32}, kFloat32, 23);
            auto branch = random_values({1, tokens, 32}, kFloat32, 19);
            auto gate = random_values({1, tokens, 1}, kFloat32, 7);
            residual_admission_calls = 0;
            same(candidate.pre(input).mixed, baseline.pre(input).mixed);
            same(candidate.pre_after(branch, input, gate).mixed, baseline.pre_after(branch, input, gate).mixed);
            const bool admitted = limit == 0 || tokens <= limit;
            require(admitted ? residual_admission_calls > 0 : residual_admission_calls == 0,
                    "residual callback token admission did not preserve configured scope");
        }
    }
    std::cout << "Residual callback admission: wide pre/pre_after skips and default unlimited behavior PASS\n";
}
static void test_moe_hc_chain(const models::qwen4::Layer& layer) {
    gguf_routed_reduce_test::run_fused_expert_reduce();
    std::cout << "F32 shared reduce: original F16 rounding, mapped CPU masks and tails PASS\n";
    constexpr int hidden = 2048, streams = 4, width = 8192, rank = 256;
    ops::ResidualWeights weights{random_values({width}, kFloat32, 6),
                                 quantized_residual_weight(rank, width, GGML_TYPE_Q8_0),
                                 quantized_residual_weight(width, rank, GGML_TYPE_Q8_0),
                                 quantized_residual_weight(streams, width, GGML_TYPE_Q8_0)};
    ops::ResidualConfig config{hidden, streams, 1e-6, false, Device(kCUDA)};
    ops::Residual generic(weights, config);
    layer.configure_residual(config);
    ops::Residual candidate(weights, config);
    for (int tokens : {1, 2, 3, 4, 8, 9, 16, 32, 33, 128}) {
        auto input = random_values({1, tokens, width}, kFloat32, 93);
        require(!generic.can_chain(input), "generic HC changed chaining admission");
        require(candidate.can_chain(input) == (tokens <= config.prepare_max_tokens),
                "package HC window admission differs");
        require(!candidate.can_chain(input.dense().to(kFloat16)), "Half residual changed chaining admission");
    }
    auto input = random_values({1, 1, width}, kFloat32, 93);
    auto wrong = config;
    wrong.final = true; // Model config never installs final callbacks.
    wrong.prepare = nullptr;
    require(!ops::Residual(weights, wrong).can_chain(input), "missing prepare callback admitted chaining");
    auto mixed = weights;
    mixed.up = random_values({width, rank}, kBFloat16, 18);
    require(!ops::Residual(mixed, config).can_chain(input), "mixed BF16 Up admitted chaining");
    auto partial = weights;
    partial.up = quantized_residual_weight(width, rank, GGML_TYPE_Q5_K);
    require(!ops::Residual(partial, config).can_chain(input), "unverified HC format admitted chaining");
    require(!candidate.can_chain(ops::reshape(input, {1, 8192, 1})), "wrong residual feature width admitted chaining");
    require(!candidate.can_chain(random_values({1, 8192, 2}, kFloat32, 9).dense().select(2, 0)),
            "strided residual admitted chaining");
    for (bool projections : {false, true}) {
        auto policy = cuda::Executor::current().options();
        if (projections)
            policy.residual.fused_projections = false;
        else
            policy.residual.fused_post_norm = false;
        cuda::Executor disabled(policy, 0);
        auto scope = disabled.enter();
        require(!candidate.can_chain(input), "disabled residual fusion admitted chaining");
    }
    const auto compare = [](const auto& a, const auto& b) {
        same(a.mixed, b.mixed);
        same(a.residual, b.residual);
        same(a.gate, b.gate);
    };
    int replays = 0;
    for (int rows : {1, 2, 3, 4, 8, 12, 16, 32})
        for (auto branch_type : {kFloat16, kFloat32})
            for (auto gate_type : {kFloat16, kFloat32}) {
                input = random_values({1, rows, width}, kFloat32, 93);
                auto branch = random_values({1, rows, hidden}, branch_type, 24),
                     gate = random_values({1, rows, streams}, gate_type, 71);
                ops::ResidualResult actual;
                cuda::DecodeWindow graph(mfq_current_cuda_stream());
                cuda::test::capture_test_window(
                    graph, [&] { actual = candidate.pre_after(branch, input, gate); }, [] {}, [&] { actual = {}; });
                require(graph.valid(), "chained HC did not capture");
                ops::ResidualResult original;
                cuda::DecodeWindow original_graph(mfq_current_cuda_stream());
                cuda::test::capture_test_window(
                    original_graph, [&] { original = candidate.pre(candidate.post(branch, input, gate)); }, [] {},
                    [&] { original = {}; });
                require(original_graph.valid() && original_graph.nodes() == graph.nodes() + 1,
                        "chained HC graph did not remove exactly the separate post node");
                for (int replay = 0; replay < 8; ++replay) {
                    input.dense().copy_(random_values({1, rows, width}, kFloat32, 94 + replay).dense());
                    branch.dense().copy_(random_values({1, rows, hidden}, branch_type, 25 + replay).dense());
                    gate.dense().copy_(random_values({1, rows, streams}, gate_type, 72 + replay).dense());
                    if (replay == 4)
                        branch.dense().fill_(0);
                    if (replay == 5)
                        input.dense().fill_(1000);
                    // The oracle materializes the previous post before pre, exactly
                    // as the old non-chaining model path did, including mixed dtypes.
                    auto expected = candidate.pre(candidate.post(branch, input, gate));
                    original_graph.run();
                    graph.run();
                    compare(actual, expected);
                    compare(actual, original);
                    ++replays;
                }
            }
    std::cout << "HC chaining: " << replays
              << " changed-input graph replays, mixed branch/gate dtypes, exact residual/mixed/gate and guarded "
                 "fallback PASS\n";
}

static void test_residual_operator(const models::qwen4::Layer& layer) {
    const bool timing = std::getenv("TYLOINFER_TEST_RESIDUAL_TIMING") != nullptr;
    for (int streams : {1, 3, 4})
        for (int hidden : {256, 2048})
            for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q5_K})
                for (int rank : {256, 2048}) {
                    if (rank == 2048 && (streams != 4 || hidden != 256 || type != GGML_TYPE_Q8_0))
                        continue;
                    const int width = hidden * streams;
                    ops::ResidualWeights weights{
                        random_values({width}, kFloat32, 6), quantized_residual_weight(rank, width, type),
                        quantized_residual_weight(width, rank, type), quantized_residual_weight(streams, width, type)};
                    ops::ResidualConfig config{hidden, streams, 1e-6, false, Device(kCUDA)};
                    ops::Residual baseline(weights, config);
                    layer.configure_residual(config);
                    if (config.reuse_projection_input) {
                        residual_reuse_function = config.projection;
                        config.projection = residual_reuse_probe;
                    }
                    ops::Residual optimized(weights, config);
                    for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 128, 512}) {
                        if (tokens > 9 && !(streams == 4 && hidden == 2048 && rank == 256))
                            continue;
                        residual_reuse_calls = residual_reuse_hits = 0;
                        auto input = random_values({1, tokens, width}, kFloat32, 93);
                        const auto compare = [&](const auto& a, const auto& b) {
                            try {
                                same(a.mixed, b.mixed);
                                same(a.residual, b.residual);
                                same(a.gate, b.gate);
                            } catch (...) {
                                std::cerr << "GR mismatch streams=" << streams << " hidden=" << hidden
                                          << " rank=" << rank << " format=" << type << " M=" << tokens << '\n';
                                for (const auto& pair : {std::pair{a.mixed, b.mixed}, std::pair{a.residual, b.residual},
                                                         std::pair{a.gate, b.gate}}) {
                                    DenseTensor x = pair.first.dense().to(kFloat32).cpu(),
                                                y = pair.second.dense().to(kFloat32).cpu();
                                    float error = 0;
                                    for (std::int64_t i = 0; i < x.numel(); ++i)
                                        error =
                                            std::max(error, std::abs(x.data_ptr<float>()[i] - y.data_ptr<float>()[i]));
                                    std::cerr << "max_abs_error=" << error << '\n';
                                }
                                throw;
                            }
                        };
                        compare(optimized.pre(input), baseline.pre(input));
                        for (auto dtype : {kFloat16, kFloat32}) {
                            auto branch = random_values({1, tokens, hidden}, dtype, 24);
                            auto gate = random_values({1, tokens, streams}, dtype, 71);
                            compare(optimized.pre_after(branch, input, gate), baseline.pre_after(branch, input, gate));
                        }
                        if (tokens == 128 && config.reuse_projection_input)
                            require(residual_reuse_calls == 6 && residual_reuse_hits == 3,
                                    "wide residual did not reuse the down packet for injection");
                        // Ordinary wide prefill retains Core's uncaptured weight-ready
                        // events. Keep the original whole-operator graph range; the new
                        // packet kernel has independent changed-input graph tests above.
                        if (tokens > 9)
                            continue;
                        cuda::DecodeWindow graph(mfq_current_cuda_stream());
                        ops::ResidualResult actual;
                        cuda::test::capture_test_window(
                            graph, [&] { actual = optimized.pre(input); }, [] {}, [&] { actual = {}; });
                        require(graph.valid(), "optimized residual operator did not capture");
                        graph.run();
                        compare(actual, baseline.pre(input));
                        if (timing && streams == 4 && hidden == 2048 && type == GGML_TYPE_Q8_0 && tokens <= 8) {
                            std::vector<ops::ResidualResult> retained;
                            const auto before = residual_time([&](int) { retained.push_back(baseline.pre(input)); });
                            retained.clear();
                            const auto after = residual_time([&](int) { retained.push_back(optimized.pre(input)); });
                            std::cout << "gr_pre M=" << tokens << " generic_us=" << before << " package_us=" << after
                                      << '\n';
                        }
                    }
                }
}

static void test_verification_residual(const models::qwen4::Layer& layer) {
    const bool timing = std::getenv("TYLOINFER_TEST_VERIFICATION_GR") != nullptr;
    for (int streams : {1, 2, 4})
        for (int hidden : {256, 2048})
            for (int rank : {64, 256, 512, 2048}) {
                if (hidden == 2048 && (streams != 4 || rank != 256))
                    continue;
                const int width = hidden * streams;
                ops::ResidualWeights weights{random_values({width}, kFloat32, 6),
                                             quantized_residual_weight(rank, width, GGML_TYPE_Q8_0),
                                             quantized_residual_weight(width, rank, GGML_TYPE_Q8_0),
                                             quantized_residual_weight(streams, width, GGML_TYPE_Q8_0)};
                ops::ResidualConfig config{hidden, streams, 1e-6, false, Device(kCUDA)};
                ops::Residual baseline(weights, config);
                layer.configure_residual(config);
                ops::Residual optimized(weights, config);
                for (auto dtype : {kFloat16, kFloat32})
                    for (int tokens : {2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 20, 24, 28, 31, 32, 33}) {
                        auto input = random_values({1, tokens, width}, dtype, 93);
                        auto branch = random_values({1, tokens, hidden}, dtype, 24);
                        auto prior = random_values({1, tokens, streams}, dtype, 71);
                        const auto compare = [&](const ops::ResidualResult& actual,
                                                 const ops::ResidualResult& expected) {
                            try {
                                same(actual.mixed, expected.mixed);
                                same(actual.residual, expected.residual);
                                same(actual.gate, expected.gate);
                            } catch (...) {
                                std::cerr << "verification GR mismatch dtype=" << int(dtype) << " M=" << tokens
                                          << " streams=" << streams << " hidden=" << hidden << " rank=" << rank << '\n';
                                for (const auto& p : {std::pair{actual.mixed, expected.mixed},
                                                      std::pair{actual.residual, expected.residual},
                                                      std::pair{actual.gate, expected.gate}}) {
                                    auto a = p.first.dense().to(kFloat32).cpu(),
                                         b = p.second.dense().to(kFloat32).cpu();
                                    float max_error = 0;
                                    int differences = 0;
                                    std::int64_t first = -1;
                                    for (std::int64_t i = 0; i < a.numel(); ++i)
                                        if (a.data_ptr<float>()[i] != b.data_ptr<float>()[i]) {
                                            if (first < 0)
                                                first = i;
                                            ++differences;
                                            max_error = std::max(
                                                max_error, std::abs(a.data_ptr<float>()[i] - b.data_ptr<float>()[i]));
                                        }
                                    std::cerr << "differences=" << differences << " first=" << first
                                              << " max_error=" << max_error << '\n';
                                }
                                throw;
                            }
                        };
                        compare(optimized.pre(input), baseline.pre(input));
                        compare(optimized.pre_after(branch, input, prior), baseline.pre_after(branch, input, prior));
                        if (tokens == 33)
                            continue;
                        cuda::DecodeWindow graph(mfq_current_cuda_stream());
                        ops::ResidualResult actual;
                        cuda::test::capture_test_window(
                            graph, [&] { actual = optimized.pre_after(branch, input, prior); }, [] {},
                            [&] { actual = {}; });
                        require(graph.valid(), "verification GR did not capture");
                        for (int replay = 0; replay < 3; ++replay) {
                            input.dense().copy_(random_values({1, tokens, width}, dtype, 101 + replay).dense());
                            branch.dense().copy_(random_values({1, tokens, hidden}, dtype, 41 + replay).dense());
                            prior.dense().copy_(random_values({1, tokens, streams}, dtype, 81 + replay).dense());
                            graph.run();
                            compare(actual, baseline.pre_after(branch, input, prior));
                        }
                        if (timing && hidden == 2048 && (tokens == 4 || tokens == 8 || tokens == 12 || tokens == 16)) {
                            std::vector<ops::ResidualResult> retained;
                            const auto before = residual_time(
                                [&](int) { retained.push_back(baseline.pre_after(branch, input, prior)); });
                            retained.clear();
                            const auto after = residual_time(
                                [&](int) { retained.push_back(optimized.pre_after(branch, input, prior)); });
                            std::cout << "verification_gr dtype=" << int(dtype) << " M=" << tokens
                                      << " generic_us=" << before << " package_us=" << after << '\n';
                        }
                    }
            }
    std::cout << "Verification GR: half/float, mixed/gate/residual equality, changing-input graph replays and wide "
                 "fallback PASS\n";
}

static Tensor residual_no_reuse_probe(const Tensor& input, const Tensor& weight) {
    if (input.size(-1) == 8192 && input.numel() / input.size(-1) == 128) {
        require(!cuda::ProjectionInputScope::accepts(input.dense()),
                "mixed-format residual unexpectedly enabled packet reuse");
        ++residual_reuse_calls;
    }
    return residual_reuse_function(input, weight);
}

static void test_residual_dense_up(const models::qwen4::Layer& layer) {
    // Qwen4 may mix Q8 Down/injection with a BF16 Up. Exercise the packet
    // admission boundary independently from the all-GGUF residual fixture.
    const int hidden = 2048, streams = 4, width = hidden * streams, rank = 256;
    ops::ResidualWeights weights{
        random_values({width}, kFloat32, 6), quantized_residual_weight(rank, width, GGML_TYPE_Q8_0),
        random_values({width, rank}, kBFloat16, 31), quantized_residual_weight(streams, width, GGML_TYPE_Q8_0)};
    ops::ResidualConfig config{hidden, streams, 1e-6, false, Device(kCUDA)};
    ops::Residual baseline(weights, config);
    layer.configure_residual(config);
    if (config.reuse_projection_input) {
        residual_reuse_function = config.projection;
        config.projection = residual_no_reuse_probe;
    }
    ops::Residual optimized(weights, config);
    for (int tokens : {9, 33, 128, 512})
        for (int seed : {93, 19, 412}) {
            auto input = random_values({1, tokens, width}, kFloat32, seed);
            auto branch = random_values({1, tokens, hidden}, kFloat16, seed + 1);
            auto gate = random_values({1, tokens, streams}, kFloat32, seed + 2);
            const auto compare = [&](const auto& a, const auto& b) {
                same(a.mixed, b.mixed);
                same(a.residual, b.residual);
                same(a.gate, b.gate);
            };
            residual_reuse_calls = residual_reuse_hits = 0;
            compare(optimized.pre(input), baseline.pre(input));
            compare(optimized.pre_after(branch, input, gate), baseline.pre_after(branch, input, gate));
            if (tokens == 128 && config.reuse_projection_input)
                require(residual_reuse_calls == 4 && residual_reuse_hits == 0,
                        "mixed BF16 Up residual unexpectedly retained an input packet");
        }
    std::cout
        << "GGUF mixed BF16 Up: 12 changing inputs, pre/pre_after, exact outputs and mixed-format fallback PASS\n";
}

static void test_tq_prefill(models::qwen4::Model& model) {
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_PREFILL");
    PackageEnvironment tensorcore("TYLOINFER_PREFILL_TENSORCORE");
    tensorcore.set("0");
    int blas_major = 0, blas_minor = 0, blas_patch = 0;
    const bool available = optimizations::qwen4::tq_prefill_f32_available() &&
                           cublasGetProperty(MAJOR_VERSION, &blas_major) == CUBLAS_STATUS_SUCCESS &&
                           cublasGetProperty(MINOR_VERSION, &blas_minor) == CUBLAS_STATUS_SUCCESS &&
                           cublasGetProperty(PATCH_LEVEL, &blas_patch) == CUBLAS_STATUS_SUCCESS && blas_major == 13 &&
                           blas_minor == 1 && blas_patch == 0;
    const auto saved = model.source;
    auto source = std::make_shared<PackageSource>();
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    model.source = source;
    auto layer = model.layer_factory()();
    layer->device = Device(kCUDA, 0);
    ops::GdnWeights gdn;
    ops::QsaWeights qsa;
    layer->configure_gdn(gdn);
    layer->configure_qsa(qsa);
    require(gdn.projection.function && qsa.projection.function, "TQ prefill callbacks missing");
    struct Shape {
        int outputs, columns;
    };
    for (bool columns : {false, true})
        for (const auto shape :
             {Shape{8192, 2048}, Shape{9216, 2048}, Shape{12288, 2048}, Shape{2048, 4096}, Shape{1024, 8192}}) {
            ::tyloi::test::packed_tq::Fixture fixture(shape.outputs, shape.columns, columns, 6, 193);
            for (auto& descriptor : fixture.descriptors)
                descriptor =
                    (descriptor & ~(std::uint64_t(0xffff) << 40)) | (std::uint64_t(ggml_fp32_to_fp16(.125f)) << 40);
            Tensor weight(std::make_shared<encoding::TqTensor>(to_device_tq(fixture.wire(), shape.columns, 0)));
            auto input = random_values({1, 128, shape.columns}, kFloat32, 74);
            auto expected = ops::project(input, weight);
            auto actual = gdn.projection.function(input, weight);
            if (!available) {
                require(!actual, "TQ exact prefill admitted an unsupported backend");
                continue;
            }
            require(bool(actual), "supported exact TQ prefill declined");
            same(actual, expected);
            for (int rows : {1, 4, 127, 129})
                require(!optimizations::qwen4::project_tq_prefill(random_values({1, rows, shape.columns}, kFloat32, 13),
                                                                  weight),
                        "TQ prefill changed unsupported token count");
            for (auto dtype : {kFloat16, kBFloat16})
                require(!gdn.projection.function(ops::cast(input, dtype), weight), "TQ prefill narrowed input");
            setting.set("0");
            require(!gdn.projection.function(input, weight), "TQ prefill opt-out ignored");
            setting.set("1");
            if (shape.outputs == 8192 && shape.columns == 2048 && !columns) {
                cuda::DecodeWindow graph(mfq_current_cuda_stream());
                cuda::test::capture_test_window(
                    graph, [&] { actual = gdn.projection.function(input, weight); }, [] {}, [&] { actual = {}; });
                require(graph.valid(), "TQ prefill graph capture failed");
                for (float v : {.017f, -.093f}) {
                    input.dense().fill_(v);
                    graph.run();
                    same(actual, ops::project(input, weight));
                }
                const std::array<Tensor, 3> mixed{weight, random_values({32, shape.columns}, kBFloat16, 61), weight};
                const auto before = ops::project_group(input, mixed, 2), after = gdn.projection.group(input, mixed, 2);
                require(before.size() == after.size(), "TQ prefill group join changed");
                for (std::size_t i = 0; i < before.size(); ++i)
                    same(after[i], before[i]);
                const auto short_input = random_values({1, 4, shape.columns}, kFloat32, 11);
                const auto short_before = ops::project_group(short_input, mixed, 2),
                           short_after = gdn.projection.group(short_input, mixed, 2);
                for (std::size_t i = 0; i < short_before.size(); ++i)
                    same(short_after[i], short_before[i]);
            }
        }
    model.source = saved;
    auto gguf_layer = model.layer_factory()();
    gguf_layer->device = Device(kCUDA, 0);
    ops::GdnWeights gguf_gdn;
    ops::QsaWeights gguf_qsa;
    gguf_layer->configure_gdn(gguf_gdn);
    gguf_layer->configure_qsa(gguf_qsa);
    const bool gguf_preparation = optimizations::qwen4::mmq_scaled_available();
    require(bool(gguf_gdn.projection.function) == gguf_preparation &&
                bool(gguf_qsa.projection.function) == gguf_preparation,
            "GGUF preparation availability differs");
    if (gguf_preparation) {
        require(gguf_gdn.projection.function != gdn.projection.function &&
                    gguf_qsa.projection.function != qsa.projection.function,
                "TQ prefill callback selected for GGUF");
        auto input = random_values({1, 128, 2048}, kFloat32, 73);
        ::tyloi::test::packed_tq::Fixture fixture(256, 2048, true, 5, 51);
        Tensor tq_weight(std::make_shared<encoding::TqTensor>(to_device_tq(fixture.wire(), 2048, 0)));
        require(!gguf_gdn.projection.function(input, tq_weight), "GGUF preparation admitted TQ weights");
        auto weight = quantized_residual_weight(256, 2048, GGML_TYPE_Q8_0);
        same(gguf_gdn.projection.function(input, weight), ops::project(input, weight));
        const std::array<Tensor, 3> mixed{weight, random_values({32, 2048}, kBFloat16, 61), weight};
        const auto before = ops::project_group(input, mixed, 2), after = gguf_gdn.projection.group(input, mixed, 2);
        require(before.size() == after.size(), "GGUF preparation changed joined prefix");
        for (std::size_t i = 0; i < before.size(); ++i)
            same(after[i], before[i]);
        PackageEnvironment preparation("TYLOINFER_QWEN4_GGUF_PREPARE");
        preparation.set("0");
        ops::GdnWeights disabled_gdn;
        ops::QsaWeights disabled_qsa;
        gguf_layer->configure_gdn(disabled_gdn);
        gguf_layer->configure_qsa(disabled_qsa);
        require(!disabled_gdn.projection.function && !disabled_qsa.projection.function,
                "GGUF preparation opt-out ignored");
        std::cout << "GGUF preparation: format separation, mixed BF16 group, joined prefix and opt-out PASS\n";
    }
    std::cout << (available ? "TQ exact prefill: packed scales, mixed group, fallback and changed graph PASS\n"
                            : "TQ exact prefill: unsupported backend fallback PASS\n");
}

static void test_tq_decode() {
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_DECODE");
    using optimizations::qwen4::project_tq_decode;
    const bool available = optimizations::qwen4::tq_decode_f32_available();
    for (bool columns : {false, true})
        for (int width : {2048, 4096, 8192}) {
            ::tyloi::test::packed_tq::Fixture fixture(2048, width, columns, 6, 217);
            for (auto& descriptor : fixture.descriptors)
                descriptor =
                    (descriptor & ~(std::uint64_t(0xffff) << 40)) | (std::uint64_t(ggml_fp32_to_fp16(.125f)) << 40);
            Tensor weight(std::make_shared<encoding::TqTensor>(to_device_tq(fixture.wire(), width, 0)));
            for (int tokens : {1, 2, 4})
                for (auto dtype : {kFloat32, kFloat16, kBFloat16}) {
                    auto input = random_values({1, tokens, width}, dtype, 97);
                    auto actual = project_tq_decode(input, weight);
                    const bool supported = available && columns && width >= 4096 && tokens == 1 && dtype == kFloat32;
                    require(bool(actual) == supported, "TQ decode admission differs");
                    if (!supported)
                        continue;
                    same(actual, ops::project(input, weight));
                    setting.set("0");
                    require(!project_tq_decode(input, weight), "TQ decode opt-out ignored");
                    setting.set("1");
                    cuda::DecodeWindow graph(mfq_current_cuda_stream());
                    cuda::test::capture_test_window(
                        graph, [&] { actual = project_tq_decode(input, weight); }, [] {}, [&] { actual = {}; });
                    require(graph.valid(), "TQ decode graph capture failed");
                    for (float value : {.019f, -.077f, 0.f}) {
                        input.dense().fill_(value);
                        graph.run();
                        same(actual, ops::project(input, weight));
                    }
                    const std::array<Tensor, 3> group{weight, random_values({32, width}, kBFloat16, 83), weight};
                    ops::ProjectionOverride policy{optimizations::qwen4::project_tq};
                    const auto before = ops::project_group(input, group, 2), after = policy.group(input, group, 2);
                    require(before.size() == after.size(), "TQ decode mixed group changed length");
                    for (std::size_t i = 0; i < before.size(); ++i)
                        same(after[i], before[i]);
                }
        }
    std::cout << (available ? "TQ static decode: real packing, mixed row bits, changed graph and fallback PASS\n"
                            : "TQ static decode: unsupported backend fallback PASS\n");
}

static void test_tq_wide() {
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_WIDE");
    std::vector<Tensor> packed;
    for (int rows : {12288, 6144, 1024}) {
        ::tyloi::test::packed_tq::Fixture f(rows, 2048, true, 6, rows + 7);
        packed.emplace_back(std::make_shared<encoding::TqTensor>(to_device_tq(f.wire(), 2048, 0)));
    }
    std::vector<Tensor> weights{packed[0], packed[1], random_values({32, 2048}, kBFloat16, 13), packed[2],
                                random_values({32, 2048}, kBFloat16, 19)};
    auto input = random_values({1, 1, 2048}, kFloat32, 101);
    ops::ProjectionOverride numeric;
    numeric.function = optimizations::qwen4::project_tq;
    numeric.group_function = optimizations::qwen4::project_tq_group;
    for (std::size_t prefix : {1, 2, 3}) {
        auto baseline = ops::project_group(input, weights, prefix), actual = numeric.group(input, weights, prefix);
        require(baseline.size() == actual.size(), "wide TQ joined output count changed");
        for (std::size_t i = 0; i < baseline.size(); ++i)
            same(actual[i], baseline[i]);
        cuda::DecodeWindow graph(mfq_current_cuda_stream());
        std::vector<Tensor> captured;
        cuda::test::capture_test_window(
            graph, [&] { captured = numeric.group(input, weights, prefix); }, [] {}, [&] { captured.clear(); });
        require(graph.valid(), "wide TQ mixed group capture failed");
        for (float value : {.013f, -.023f, 0.f}) {
            input.dense().fill_(value);
            graph.run();
            auto expected = ops::project_group(input, weights, prefix);
            for (std::size_t i = 0; i < expected.size(); ++i)
                same(captured[i], expected[i]);
        }
    }
    setting.set("0");
    require(optimizations::qwen4::project_tq_group(input, weights, 1).empty(), "wide TQ opt-out ignored");
    setting.set("1");
    for (auto bad : {random_values({1, 2, 2048}, kFloat32, 3), random_values({1, 1, 2048}, kFloat16, 7)})
        require(optimizations::qwen4::project_tq_group(bad, weights, 1).empty(),
                "wide TQ shape/dtype admission too broad");
    ::tyloi::test::packed_tq::Fixture fallback(1024, 2048, false, 6, 29);
    weights[1] = Tensor(std::make_shared<encoding::TqTensor>(to_device_tq(fallback.wire(), 2048, 0)));
    auto expected = ops::project_group(input, weights, 1), actual = numeric.group(input, weights, 1);
    for (std::size_t i = 0; i < expected.size(); ++i)
        same(actual[i], expected[i]);
    std::vector<Tensor> small;
    for (int rows : {16, 32}) {
        ::tyloi::test::packed_tq::Fixture f(rows, 2048, true, 6, rows + 7);
        small.emplace_back(std::make_shared<encoding::TqTensor>(to_device_tq(f.wire(), 2048, 0)));
    }
    auto a = numeric.group(input, small, 1), b = ops::project_group(input, small, 1);
    for (std::size_t i = 0; i < b.size(); ++i)
        same(a[i], b[i]);
    std::cout << "TQ wide group: real mixed-bit weights, mixed BF16 branch, joined prefixes, graph replay and fallback "
                 "PASS\n";
}

static void test_selected_experts(const auto& layer) {
    PackageEnvironment setting("TYLOINFER_QWEN4_TOPK");
    const auto stream = mfq_current_cuda_stream();
    models::Moe weights;
    weights.top_k = 8;
    weights.routing = {ops::RouterActivation::softmax, true, false, 1.0};
    const auto equal = [](const ops::SelectedExperts& actual, const ops::SelectedExperts& expected) {
        require(actual.ids.scalar_type() == kInt32 || actual.ids.scalar_type() == kInt64, "route IDs are not integers");
        same(actual.ids.dense().to(kInt64), expected.ids.dense().to(kInt64));
        same(actual.weights, expected.weights);
    };
    for (auto dtype : {kFloat32, kFloat16, kBFloat16})
        for (int rows : {1, 2, 4, 9, 32, 129})
            for (int experts : {17, 256}) {
                auto logits = random_values({rows, experts}, dtype, 71 + rows + experts);
                for (int scenario = 0; scenario < 6; ++scenario) {
                    if (scenario == 1)
                        logits.dense().fill_(0.f);
                    if (scenario == 2)
                        logits.dense().fill_(-INFINITY);
                    if (scenario == 3)
                        logits.dense().fill_(NAN);
                    if (scenario == 4)
                        logits.dense().fill_(INFINITY);
                    if (scenario == 5)
                        logits = random_values({rows, experts}, dtype, 19);
                    auto expected = ops::topk(logits, 8, weights.routing),
                         actual = layer.select_experts(logits, weights);
                    equal(actual, expected);
                }
                setting.set("0");
                auto disabled = layer.select_experts(logits, weights);
                setting.set("1");
                auto expected = ops::topk(logits, 8, weights.routing);
                equal(disabled, expected);
                if (dtype == kBFloat16 || experts != 256)
                    continue;
                ops::SelectedExperts captured;
                cuda::DecodeWindow graph(stream);
                cuda::test::capture_test_window(
                    graph, [&] { captured = layer.select_experts(logits, weights); }, [] {}, [&] { captured = {}; });
                require(graph.valid(), "top-8 graph capture failed");
                for (float value : {.25f, -3.f, 0.f}) {
                    logits.dense().fill_(value);
                    graph.run();
                    auto result = ops::topk(logits, 8, weights.routing);
                    equal(captured, result);
                }
                if (std::getenv("TYLOINFER_TEST_TOPK_TIMING") &&
                    (rows == 1 || optimizations::qwen4::topk256_rows_available())) {
                    logits = random_values({rows, experts}, dtype, 71);
                    const auto us = residual_time([&](int) {
                        const auto* data = logits.dense().data_ptr();
                        auto* scores = captured.weights.dense().data_ptr<float>();
                        require(rows == 1
                                    ? optimizations::qwen4::topk256_wide_cuda(data, dtype == kFloat16,
                                                                              captured.ids.dense().data_ptr<int64_t>(),
                                                                              scores, 1.f, stream)
                                    : optimizations::qwen4::topk256_rows_cuda(data, dtype == kFloat16,
                                                                              captured.ids.dense().data_ptr<int32_t>(),
                                                                              scores, rows, 1.f, stream),
                                "top-8 timing rejected its supported input");
                    });
                    const auto result = ops::topk(logits, 8, weights.routing);
                    equal(captured, result);
                    std::cout << "topk dtype=" << int(dtype) << " rows=" << rows << " us=" << us << '\n';
                }
                for (auto route : {ops::MoeRouting{ops::RouterActivation::softmax, false, false, 1.},
                                   ops::MoeRouting{ops::RouterActivation::softmax, false, true, 1.},
                                   ops::MoeRouting{ops::RouterActivation::sigmoid, true, false, 1.}}) {
                    weights.routing = route;
                    auto x = layer.select_experts(logits, weights), y = ops::topk(logits, 8, route);
                    equal(x, y);
                }
                weights.routing = {ops::RouterActivation::softmax, true, false, 1.0};
            }
    std::cout << "Qwen4 top-8: exact ties/nonfinite, shape/dtype/activation/opt-out fallback and changed graph PASS\n";
}

static void test_tq_fixed(ops::ExpertFixed override) {
    require(override != nullptr, "TQ fixed numeric override missing");
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_FIXED");
    const bool available = optimizations::qwen4::supports_fixed_experts(2048, 512, 2048, 8);
    require(available && !optimizations::qwen4::supports_fixed_experts(2048, 512, 2048, 7),
            "fixed expert shape negotiation failed");
    constexpr int experts = 8;
    const auto stream = mfq_current_cuda_stream();
    for (bool columns : {false, true})
        for (bool padded : {false, true})
            for (int misaligned : {0, 1, 2}) {
                if (!columns && misaligned == 2)
                    continue;
                std::vector<Tensor> retained;
                std::array<DenseTensor, 3> tables;
                std::array<std::vector<TrellisProjectionView>, 3> host;
                for (int role = 0; role < 3; ++role) {
                    for (int e = 0; e < experts; ++e) {
                        const int rows = role == 2 ? 2048 : 512, width = role == 2 ? 512 : 2048;
                        ::tyloi::test::packed_tq::Fixture f(rows, width + (padded ? 256 : 0), columns, 6,
                                                            101 + e + role * 17);
                        for (auto& d : f.descriptors)
                            d = (d & ~(std::uint64_t(0xffff) << 40)) |
                                (std::uint64_t(ggml_fp32_to_fp16(.015625f)) << 40);
                        Tensor w(std::make_shared<encoding::TqTensor>(to_device_tq(f.wire(), width, 0)));
                        host[role].push_back(cuda::tq::view(*w.representation<encoding::TqTensor>()));
                        retained.push_back(w);
                        if (misaligned == 2) {
                            const auto stored = host[role].back().stored_columns;
                            auto storage = cuda::empty({int64_t(stored + 1)},
                                                       TensorOptions{}.device(Device(kCUDA, 0)).dtype(kFloat16));
                            auto shifted = storage.narrow(0, 1, stored);
                            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(shifted.data_ptr(), host[role].back().scales,
                                                                 stored * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                                                                 stream));
                            host[role].back().scales = shifted.data_ptr();
                            retained.emplace_back(std::move(storage));
                        }
                    }
                    tables[role] = cuda::empty({int64_t(experts * sizeof(TrellisProjectionView))},
                                               TensorOptions{}.device(Device(kCUDA, 0)).dtype(kUInt8));
                    TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(tables[role].data_ptr(), host[role].data(),
                                                         tables[role].nbytes(), cudaMemcpyHostToDevice, stream));
                }
                auto input_storage = random_values({1, 2048 + (misaligned == 1)}, kFloat16, 43).dense();
                auto input = input_storage.narrow(1, misaligned == 1 ? 1 : 0, 2048);
                auto coefficients = random_values({1, 8}, kFloat32, 21).dense();
                auto a = cuda::empty({1, 2048}, input.options()), b = cuda::empty_like(a);
                auto ha = cuda::empty({8, 512}, input.options()), hb = cuda::empty_like(ha);
                for (auto dtype : {kInt32, kInt64})
                    for (float limit : {0.f, .05f}) {
                        auto ids = cuda::empty({1, 8}, input.options().dtype(dtype));
                        const auto run = [&] {
                            return override(tables[0], tables[1], tables[2], ids, input.data_ptr(),
                                            coefficients.data_ptr<float>(), hb, b, 2048, 512, 2048, experts, limit,
                                            reinterpret_cast<std::uintptr_t>(stream));
                        };
                        const auto baseline = [&] {
                            TYLOINFER_CUDA_CHECK(cudaError_t(mfq_tq_fixed_resident_swiglu_f16(
                                tables[0].data_ptr<TrellisProjectionView>(),
                                tables[1].data_ptr<TrellisProjectionView>(),
                                tables[2].data_ptr<TrellisProjectionView>(), ids.data_ptr(), int(ids.element_size()),
                                input.data_ptr(), ha.data_ptr(), 8, 512, experts, limit, stream)));
                            TYLOINFER_CUDA_CHECK(cudaError_t(mfq_tq_fixed_resident_down_reduce_f16(
                                tables[0].data_ptr<TrellisProjectionView>(),
                                tables[1].data_ptr<TrellisProjectionView>(),
                                tables[2].data_ptr<TrellisProjectionView>(), ids.data_ptr(), int(ids.element_size()),
                                ha.data_ptr(), coefficients.data_ptr<float>(), a.data_ptr(), 2048, 512, experts,
                                stream)));
                        };
                        ids.fill_(0);
                        if (!available) {
                            require(!run(), "unsupported fixed TQ arithmetic admitted");
                            continue;
                        }
                        baseline();
                        require(run(), "supported fixed TQ declined");
                        same(b, a);
                        same(hb, ha);
                        setting.set("0");
                        require(!run(), "TQ fixed opt-out ignored");
                        setting.set("1");
                        require(!override(tables[0], tables[1], tables[2], ids, input.data_ptr(),
                                          coefficients.data_ptr<float>(), hb, b, 2047, 512, 2048, experts, limit,
                                          reinterpret_cast<std::uintptr_t>(stream)),
                                "TQ fixed shape fallback failed");
                        cuda::DecodeWindow graph(stream);
                        cuda::test::capture_test_window(
                            graph, [&] { require(run(), "TQ fixed capture declined"); }, [] {}, [] {});
                        require(graph.valid(), "TQ fixed graph not captured");
                        for (int replay = 0; replay < 4; ++replay) {
                            std::array<int64_t, 8> selected{7, 6, 5, 4, 3, 2, 1, 0};
                            if (replay == 1)
                                selected.fill(3);
                            if (replay == 2)
                                selected = {-1, 8, 2, 3, 4, 5, 6, 7};
                            if (dtype == kInt32) {
                                std::array<int32_t, 8> small;
                                std::copy(selected.begin(), selected.end(), small.begin());
                                TYLOINFER_CUDA_CHECK(
                                    cudaMemcpyAsync(ids.data_ptr(), small.data(), 32, cudaMemcpyHostToDevice, stream));
                                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                            } else {
                                if (replay == 3)
                                    selected[0] = INT64_MAX;
                                TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(ids.data_ptr(), selected.data(), 64,
                                                                     cudaMemcpyHostToDevice, stream));
                                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                            }
                            input.fill_(replay % 2 ? .007f : -.003f);
                            baseline();
                            graph.run();
                            same(b, a);
                            same(hb, ha);
                        }
                    }
            }
    std::cout << (available
                      ? "TQ fixed experts: mixed bits, changed IDs/input graph, alignment, clamp and fallback PASS\n"
                      : "TQ fixed experts: unsupported backend fallback PASS\n");
}

static void test_tq_shared_scale(ops::SharedExpertScale function) {
    require(function != nullptr, "shared gate numeric callback missing");
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_SHARED_GATE");
    const auto stream = mfq_current_cuda_stream();
    auto input = random_values({1, 2048}, kFloat16, 19).dense(),
         weight = random_values({1, 2048}, kBFloat16, 7).dense();
    auto expert = random_values({1, 2048}, kFloat16, 13).dense();
    auto baseline = try_shared_gate_multiply_cuda(input, weight, expert);
    require(bool(baseline), "shared gate baseline declined");
    auto candidate = function(input, weight, expert);
    require(candidate.defined(), "shared gate candidate declined");
    same(candidate, *baseline);
    setting.set("0");
    require(!function(input, weight, expert).defined(), "shared gate opt-out ignored");
    setting.set("1");
    require(!function(input.to(kFloat32), weight, expert).defined(), "shared gate dtype fallback ignored");
    auto short_input = random_values({1, 1024}, kFloat16, 7).dense();
    require(!function(short_input, weight, expert).defined(), "shared gate shape fallback ignored");
    cuda::DecodeWindow graph(stream);
    cuda::test::capture_test_window(
        graph, [&] { candidate = function(input, weight, expert); }, [] {}, [&] { candidate = {}; });
    require(graph.valid(), "shared gate graph capture failed");
    for (float value : {.013f, -.071f, 0.f, INFINITY, NAN}) {
        input.fill_(value);
        expert.fill_(-.1f);
        graph.run();
        auto expected = try_shared_gate_multiply_cuda(input, weight, expert);
        same(candidate, *expected);
    }
    std::cout << "TQ shared gate: rounding, NaN/Inf, changed graph and shape/dtype/opt-out fallback PASS\n";
}

static void test_tq_gdn(const models::qwen4::Layer& layer, const char* option = "TYLOINFER_QWEN4_TQ_GDN") {
    ops::GdnWeights weights;
    layer.configure_gdn(weights);
    auto function = weights.decode;
    require(function != nullptr, "TQ GDN numeric callback missing");
    PackageEnvironment setting(option), fixed("TYLOINFER_GDN_FIXED_GEOMETRY"),
        normalization("TYLOINFER_GDN_BROADCAST_NORMALIZATION");
    fixed.set("1");
    normalization.set("2");
    setting.set("1");
    const auto stream = mfq_current_cuda_stream();
    const auto address = reinterpret_cast<std::uintptr_t>(stream);
    auto input = random_values({1, 1, 8192}, kFloat32, 11).dense(),
         gate = random_values({1, 1, 4096}, kFloat32, 12).dense();
    auto alpha = random_values({1, 1, 32}, kFloat32, 13).dense(),
         beta = random_values({1, 1, 32}, kFloat32, 14).dense();
    auto convolution = random_values({1, 3, 8192}, kFloat32, 15).dense(),
         state = random_values({1, 32, 128, 128}, kFloat32, 16).dense();
    auto weight = random_values({8192, 4}, kFloat32, 17).dense(), bias = random_values({32}, kFloat32, 18).dense();
    auto alog = random_values({32}, kFloat32, 19).dense(), norm = random_values({128}, kFloat32, 20).dense();
    for (bool tiled : {false, true})
        for (bool prepared : {false, true}) {
            auto ca = convolution.clone(), cb = convolution.clone(), sa = state.clone(), sb = state.clone();
            auto oa = prepared ? cuda::empty({4608}, input.options().dtype(kUInt8))
                               : cuda::empty({1, 1, 4096}, input.options());
            auto ob = cuda::empty_like(oa);
            auto wa = cuda::empty({1, 32, 129}, input.options()), wb = cuda::empty_like(wa);
            const auto reset = [&] {
                ca.copy_(convolution);
                cb.copy_(convolution);
                sa.copy_(state);
                sb.copy_(state);
                wa.fill_(0);
                wb.fill_(0);
            };
            reset();
            cuda::gdn_raw::Decode a{};
            a.qkv = input.data_ptr();
            a.gate = gate.data_ptr();
            a.alpha = alpha.data_ptr();
            a.beta = beta.data_ptr();
            a.conv_state = ca.data_ptr<float>();
            a.state = sa.data_ptr<float>();
            a.weight = weight.data_ptr<float>();
            a.dt_bias = bias.data_ptr<float>();
            a.a_log = alog.data_ptr<float>();
            a.norm = norm.data_ptr<float>();
            a.output = oa.data_ptr();
            a.conv_out = ca.data_ptr<float>();
            a.state_out = sa.data_ptr<float>();
            a.workspace = wa.data_ptr<float>();
            a.batch = 1;
            a.key_heads = 16;
            a.value_heads = 32;
            a.width = 128;
            a.taps = 4;
            a.tiles = 4;
            a.layout = 0;
            a.conv_eps = 1e-6f;
            a.norm_eps = .013456789123;
            a.quantize_output = prepared;
            a.transposed = true;
            a.inplace_conv = true;
            a.warp_reductions = true;
            a.tiled = tiled;
            a.qkv_float = true;
            a.alpha_stride0 = a.beta_stride0 = 32;
            a.alpha_stride2 = a.beta_stride2 = 1;
            a.qkv_stride0 = 8192;
            a.gate_stride0 = 4096;
            auto b = a;
            b.conv_state = cb.data_ptr<float>();
            b.conv_out = cb.data_ptr<float>();
            b.state = sb.data_ptr<float>();
            b.state_out = sb.data_ptr<float>();
            b.workspace = wb.data_ptr<float>();
            b.output = ob.data_ptr();
            const auto launch = [&] { require(function(&b, address), "TQ GDN candidate declined supported input"); };
            if (std::getenv("TYLOINFER_TEST_GDN_TIMING") && std::string_view(option) == "TYLOINFER_QWEN4_GGUF_GDN") {
                input.copy_(random_values({1, 1, 8192}, kFloat32, 11).dense());
                reset();
                const auto us = residual_time([&](int) { launch(); });
                std::cout << "gdn tiled=" << tiled << " q8=" << prepared << " package_us=" << us << '\n';
                reset();
            }
            cuda::DecodeWindow graph(stream);
            cuda::test::capture_test_window(graph, launch, reset);
            require(graph.valid(), "TQ GDN graph capture failed");
            reset();
            for (int replay = 0; replay < 7; ++replay) {
                if (replay == 4)
                    input.fill_(0);
                else if (replay == 5)
                    input.fill_(INFINITY);
                else if (replay == 6)
                    input.fill_(NAN);
                else
                    input.copy_(random_values({1, 1, 8192}, kFloat32, 71 + replay).dense());
                cuda::gdn_raw::decode(a, stream);
                graph.run();
                same(oa, ob);
                same(ca, cb);
                same(sa, sb);
                same(wa, wb);
            }
            setting.set("0");
            require(!function(&b, address), "GDN package opt-out ignored");
            setting.set("1");
            fixed.set("0");
            require(!function(&b, address), "GDN fixed geometry opt-out ignored");
            fixed.set("1");
            normalization.set("0");
            require(!function(&b, address), "GDN normalization override ignored");
            normalization.set("2");
            auto bad = b;
            bad.batch = 2;
            require(!function(&bad, address), "GDN batch fallback ignored");
            bad = b;
            bad.tiles = 2;
            require(!function(&bad, address), "GDN tile fallback ignored");
            bad = b;
            bad.gate_half = true;
            require(!function(&bad, address), "GDN dtype fallback ignored");
            bad = b;
            bad.position_major = true;
            require(!function(&bad, address), "GDN position-major output fallback ignored");
            bad = b;
            bad.checkpoint_state = sb.data_ptr<float>();
            require(!function(&bad, address), "GDN checkpoint fallback ignored");
            bad = b;
            bad.state_addresses = reinterpret_cast<int64_t*>(sb.data_ptr());
            require(!function(&bad, address), "GDN independent state fallback ignored");
        }
    std::cout << "GDN: float and Q8 output/conv/recurrent/workspace bits, 28 changed graph replays, nonfinite and "
                 "fallback PASS\n";
}

static void test_tq_indexed_stage(const ops::ExpertSpec& spec) {
    if (!spec.stage_indexed_jobs)
        return;
    ::tyloi::test::packed_tq::Fixture fg(512, 2048, true, 6, 191), fu(512, 2048, true, 6, 193),
        fd(2048, 512, true, 6, 197);
    auto gate = to_device_tq(fg.wire(), 2048, 0), up = to_device_tq(fu.wire(), 2048, 0),
         down = to_device_tq(fd.wire(), 512, 0);
    std::vector<encoding::TqTensor> gates(8, gate), ups(8, up), downs(8, down);
    TqGemmResources resources(0);
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat16);
    for (int round = 0; round < 2; ++round) {
        std::vector<DenseTensor> inputs, hidden, actual, expected;
        std::vector<std::vector<std::vector<int64_t>>> routes;
        for (int batch = 0; batch < 6; ++batch) {
            const int step = round * 6 + batch;
            std::vector<std::vector<int64_t>> slots(8);
            int cursor = 0;
            for (int e = 0; e < 8; ++e)
                for (int t = 0; t < (e + step) % 13; ++t)
                    slots[e].push_back((cursor++ * 17 + step * 19) % 1024);
            routes.push_back(std::move(slots));
            inputs.push_back(random_values({128, 2048}, kFloat16, 211 + step).dense());
            hidden.push_back(cuda::empty({128, 8, 512}, options));
            actual.push_back(cuda::full({128, 8, 2048}, .25, options));
            expected.push_back(cuda::full({128, 8, 2048}, .25, options));
        }
        for (int batch = 0; batch < 6; ++batch)
            tq_ops::run_indexed(gates, ups, downs, routes[batch], 0, 8, inputs[batch], hidden[batch], expected[batch],
                                .05f, true);
        // Queue every changed plan before reading any output, so retirement
        // cannot depend on an intervening CPU comparison or input upload.
        for (int batch = 0; batch < 6; ++batch)
            tq_ops::run_indexed(gates, ups, downs, routes[batch], 0, 8, inputs[batch], hidden[batch], actual[batch],
                                .05f, true, {}, spec.indexed_down, spec.indexed_short, &resources);
        for (int batch = 0; batch < 6; ++batch)
            same(actual[batch], expected[batch]);
    }
    std::cout << "TQ indexed staging: 12 queued changed-input/route batches, exact outputs and fenced reuse PASS\n";
}

static void test_tq_indexed_short(ops::ExpertIndexedShort function) {
    require(function, "TQ indexed short callback missing");
    if (!optimizations::qwen4::tq_indexed_short_available()) {
        DenseTensor input, output;
        require(!function(nullptr, nullptr, 0, input, output, 0, 0, 0, false, 0, 0),
                "missing short ABI changed fallback");
        return;
    }
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_INDEXED_SHORT");
    const bool available = optimizations::qwen4::tq_indexed_short_available();
    const auto stream = mfq_current_cuda_stream();
    const auto address = reinterpret_cast<std::uintptr_t>(stream);
    for (bool pair : {false, true})
        for (bool with_bias : {false, true})
            for (int tile : {1, 2, 3, 4}) {
                const int rows = pair ? 512 : 2048, width = pair ? 2048 : 512;
                ::tyloi::test::packed_tq::Fixture fixture(rows, width, true, 6, 179), second(rows, width, true, 6, 181);
                auto weight = to_device_tq(fixture.wire(), width, 0), up = to_device_tq(second.wire(), width, 0);
                auto view = cuda::tq::view(weight), view2 = cuda::tq::view(up);
                auto bias = random_values({rows}, kFloat32, 173).dense();
                if (with_bias)
                    view.bias = bias.data_ptr<float>();
                std::vector<TrellisIndexedProjectionJob> jobs(16);
                const auto populate = [&](int step) {
                    for (int j = 0; j < 16; ++j) {
                        jobs[j].weight = view;
                        jobs[j].second = view2;
                        jobs[j].count = (j + step) % (tile + 1);
                        for (int t = 0; t < 4; ++t) {
                            jobs[j].input_offsets[t] = ((j * 4 + t * 3 + step) % 64) * width;
                            jobs[j].output_offsets[t] = (j * 4 + t) * rows;
                        }
                    }
                };
                populate(0);
                auto metadata = cuda::from_blob(jobs.data(), {int64_t(jobs.size() * sizeof(jobs[0]))},
                                                TensorOptions{}.dtype(kUInt8))
                                    .clone()
                                    .to(kCUDA);
                auto input = random_values({64, width}, kFloat16, 51).dense();
                auto actual = cuda::empty({16, 4, rows}, input.options()), expected = cuda::empty_like(actual);
                const float limit = with_bias ? .05f : 0.f;
                if (!available) {
                    require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(),
                                      rows, tile, pair, limit, address),
                            "unsupported indexed short arithmetic admitted");
                    continue;
                }
                const auto candidate = [&] {
                    require(function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(),
                                     rows, tile, pair, limit, address),
                            "indexed short declined supported jobs");
                };
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                cuda::DecodeWindow graph(stream);
                cuda::test::capture_test_window(graph, candidate, [] {});
                require(graph.valid(), "indexed short graph did not capture");
                for (int replay = 0; replay < 7; ++replay) {
                    populate(replay);
                    metadata.copy_(cuda::from_blob(jobs.data(), {int64_t(jobs.size() * sizeof(jobs[0]))},
                                                   TensorOptions{}.dtype(kUInt8)));
                    if (replay == 4)
                        input.fill_(0);
                    else if (replay == 5)
                        input.fill_(INFINITY);
                    else if (replay == 6)
                        input.fill_(NAN);
                    else
                        input.copy_(random_values({64, width}, kFloat16, 52 + replay).dense());
                    actual.fill_(.25);
                    expected.fill_(.25);
                    const int status =
                        pair ? mfq_tq_indexed_swiglu(metadata.data_ptr<TrellisIndexedProjectionJob>(), input.data_ptr(),
                                                     expected.data_ptr(), 16, rows, 0, tile, limit, stream)
                             : mfq_tq_indexed(metadata.data_ptr<TrellisIndexedProjectionJob>(), input.data_ptr(),
                                              expected.data_ptr(), 16, rows, 0, tile, stream);
                    require(status == 0, "indexed short baseline launch failed");
                    graph.run();
                    same(actual, expected);
                }
                const auto saved = jobs;
                for (int bad = 0; bad < 8; ++bad) {
                    jobs = saved;
                    auto& j = jobs[0];
                    j.count = tile;
                    if (bad == 0)
                        j.weight.columns = 0;
                    if (bad == 1)
                        j.weight.stored_columns += 32;
                    if (bad == 2)
                        j.weight.column_offset = 16;
                    if (bad == 3)
                        j.weight.rows--;
                    if (bad == 4)
                        j.input_offsets[0] |= 4;
                    if (bad == 5) {
                        if (pair)
                            j.second.columns = 0;
                        else
                            j.weight.scales = nullptr;
                    }
                    if (bad == 6)
                        j.count = tile + 1;
                    if (bad == 7)
                        j.weight.words = nullptr;
                    require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(),
                                      rows, tile, pair, limit, address),
                            "unsupported short job admitted");
                }
                jobs = saved;
                setting.set("0");
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), rows,
                                  tile, pair, limit, address),
                        "indexed short opt-out ignored");
                setting.set("1");
                auto odd = cuda::empty({64 * width + 1}, input.options()).narrow(0, 1, 64 * width);
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), odd, actual, jobs.size(), rows,
                                  tile, pair, limit, address),
                        "unaligned short input admitted");
                auto bf16 = input.to(kBFloat16);
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), bf16, actual, jobs.size(), rows,
                                  tile, pair, limit, address),
                        "BF16 short input admitted");
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]) - 8, input, actual, jobs.size(),
                                  rows, tile, pair, limit, address),
                        "wrong short ABI layout admitted");
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), rows,
                                  5, pair, limit, address),
                        "unsupported short tile admitted");
                require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), rows,
                                  tile, pair, NAN, address),
                        "nonfinite short limit admitted");
            }
    std::cout << (available ? "TQ indexed short: mixed 1..8-bit, 112 changed graph replays, bias/limit/nonfinite and "
                              "fallback PASS\n"
                            : "TQ indexed short: unsupported backend fallback PASS\n");
}

static void test_tq_indexed_down(ops::ExpertIndexedDown function) {
    require(function, "TQ indexed Down callback missing");
    if (!optimizations::qwen4::tq_indexed_down_available()) {
        DenseTensor input, output;
        require(!function(nullptr, nullptr, 0, input, output, 0, 0, 0), "missing indexed ABI changed fallback");
        return;
    }
    PackageEnvironment setting("TYLOINFER_QWEN4_TQ_INDEXED_DOWN");
    int major = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, mfq_current_cuda_device()));
    const bool available = major >= 8;
    const auto stream = mfq_current_cuda_stream();
    const auto address = reinterpret_cast<std::uintptr_t>(stream);
    for (bool with_bias : {false, true}) {
        ::tyloi::test::packed_tq::Fixture fixture(2048, 512, true, 6, 173);
        auto weight = to_device_tq(fixture.wire(), 512, 0);
        auto view = cuda::tq::view(weight);
        auto bias = random_values({2048}, kFloat32, 173).dense();
        if (with_bias)
            view.bias = bias.data_ptr<float>();
        std::vector<TrellisIndexedWideProjectionJob> jobs(16);
        const auto populate = [&](int step) {
            for (int j = 0; j < 16; ++j) {
                jobs[j].weight = view;
                jobs[j].count = (j + step) % 7 == 0 ? 0 : 5 + (j + step) % 4;
                for (int t = 0; t < 8; ++t) {
                    jobs[j].input_offsets[t] = ((j * 8 + t * 3 + step) % 128) * 512;
                    jobs[j].output_offsets[t] = (j * 8 + t) * 2048;
                }
            }
        };
        populate(0);
        auto metadata =
            cuda::from_blob(jobs.data(), {int64_t(jobs.size() * sizeof(jobs[0]))}, TensorOptions{}.dtype(kUInt8))
                .clone()
                .to(kCUDA);
        auto input = random_values({128, 512}, kFloat16, 51).dense();
        auto actual = cuda::empty({16, 8, 2048}, input.options()), expected = cuda::empty_like(actual);
        if (!available) {
            require(
                !function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), 2048, address),
                "unsupported indexed Down arithmetic admitted");
            require(cudaPeekAtLastError() == cudaSuccess, "unsupported indexed Down left a CUDA error");
            continue;
        }
        const auto candidate = [&] {
            require(
                function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), 2048, address),
                "indexed Down declined supported jobs");
        };
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        cuda::DecodeWindow graph(stream);
        cuda::test::capture_test_window(graph, candidate, [] {});
        require(graph.valid(), "indexed Down graph did not capture");
        for (int replay = 0; replay < 7; ++replay) {
            populate(replay);
            metadata.copy_(
                cuda::from_blob(jobs.data(), {int64_t(jobs.size() * sizeof(jobs[0]))}, TensorOptions{}.dtype(kUInt8)));
            if (replay == 4)
                input.fill_(0);
            else if (replay == 5)
                input.fill_(INFINITY);
            else if (replay == 6)
                input.fill_(NAN);
            else
                input.copy_(random_values({128, 512}, kFloat16, 52 + replay).dense());
            actual.fill_(.25);
            expected.fill_(.25);
            require(mfq_tq_indexed_wide(metadata.data_ptr<TrellisIndexedWideProjectionJob>(), input.data_ptr(),
                                        expected.data_ptr(), 16, 2048, 0, 8, stream) == 0,
                    "indexed baseline launch failed");
            graph.run();
            same(actual, expected);
        }
        const auto saved = jobs;
        for (int bad = 0; bad < 8; ++bad) {
            jobs = saved;
            auto& j = jobs[0];
            j.count = 8;
            if (bad == 0)
                j.weight.columns = 0;
            if (bad == 1)
                j.weight.stored_columns = 544;
            if (bad == 2)
                j.weight.column_offset = 16;
            if (bad == 3)
                j.weight.rows = 2047;
            if (bad == 4)
                j.input_offsets[0] |= 1;
            if (bad == 5)
                j.weight.scales = static_cast<const char*>(j.weight.scales) + 2;
            if (bad == 6)
                j.count = 4;
            if (bad == 7)
                j.weight.words = nullptr;
            require(
                !function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), 2048, address),
                "unsupported indexed job admitted");
        }
        jobs = saved;
        setting.set("0");
        require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), input, actual, jobs.size(), 2048, address),
                "indexed Down opt-out ignored");
        setting.set("1");
        auto odd = cuda::empty({128 * 512 + 1}, input.options()).narrow(0, 1, 128 * 512);
        require(!function(jobs.data(), metadata.data_ptr(), sizeof(jobs[0]), odd, actual, jobs.size(), 2048, address),
                "odd indexed input admitted");
    }
    std::cout << (available
                      ? "TQ indexed Down: mixed 1..8-bit, 14 changed graph replays, bias/nonfinite and fallback PASS\n"
                      : "TQ indexed Down: unsupported backend fallback PASS\n");
}

static void test_tq_residual(models::qwen4::Model& model, bool require_new_numeric = true) {
    const auto saved = model.source;
    auto source = std::make_shared<PackageSource>();
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    model.source = source;
    auto layer = model.layer_factory()();
    layer->device = Device(kCUDA, 0);
    ops::ExpertSpec experts;
    layer->configure_experts(experts);
    require(!experts.gate_up && !experts.down, "GGUF expert callbacks leaked into TQ");
    if (std::getenv("TYLOINFER_TEST_GDN_ONLY")) {
        test_tq_gdn(*layer);
        model.source = saved;
        auto gguf = model.layer_factory()();
        gguf->device = Device(kCUDA, 0);
        test_tq_gdn(*gguf, "TYLOINFER_QWEN4_GGUF_GDN");
        return;
    }
    if (require_new_numeric) {
        {
            PackageEnvironment stage("TYLOINFER_QWEN4_TQ_INDEXED_STAGE");
            stage.set("0");
            ops::ExpertSpec disabled;
            layer->configure_experts(disabled);
            require(!disabled.stage_indexed_jobs, "indexed staging opt-out ignored");
        }
        test_tq_indexed_stage(experts);
        if (std::getenv("TYLOINFER_TEST_INDEXED_STAGE_ONLY")) {
            model.source = saved;
            return;
        }
        test_tq_indexed_short(experts.indexed_short);
        if (std::getenv("TYLOINFER_TEST_INDEXED_SHORT_ONLY")) {
            model.source = saved;
            return;
        }
        test_tq_indexed_down(experts.indexed_down);
        if (std::getenv("TYLOINFER_TEST_INDEXED_DOWN_ONLY")) {
            model.source = saved;
            return;
        }
        test_tq_fixed(experts.fixed);
        test_tq_shared_scale(experts.shared_scale);
        test_tq_gdn(*layer);
    } else if (!optimizations::qwen4::tq_gdn_decode_available()) {
        ops::GdnWeights gdn;
        layer->configure_gdn(gdn);
        cuda::gdn_raw::Decode args{};
        require(gdn.decode && !gdn.decode(&args, reinterpret_cast<std::uintptr_t>(mfq_current_cuda_stream())),
                "missing GDN ABI tail did not return Core fallback");
    }
    const bool timing = std::getenv("TYLOINFER_TEST_TQ_RESIDUAL_TIMING") != nullptr;
    for (int hidden : {512, 2048}) {
        const int width = 4 * hidden;
        ops::ResidualWeights weights{random_values({width}, kFloat32, 8), random_values({256, width}, kBFloat16, 11),
                                     random_values({width, 256}, kBFloat16, 19),
                                     random_values({4, width}, kBFloat16, 23)};
        ops::ResidualConfig config{hidden, 4, 1e-6, false, Device(kCUDA, 0)};
        ops::Residual baseline(weights, config);
        layer->configure_residual(config);
        require(config.prepare != nullptr, "TQ GR callback missing");
        require(!config.reuse_projection_input, "GGUF residual reuse leaked into TQ");
        ops::Residual optimized(weights, config);
        const auto compare = [](const auto& a, const auto& b) {
            same(a.mixed, b.mixed);
            same(a.residual, b.residual);
            same(a.gate, b.gate);
        };
        for (int tokens : {1, 2, 7})
            for (auto dtype : {kFloat16, kFloat32}) {
                auto input = random_values({1, tokens, width}, dtype, 67);
                compare(optimized.pre(input), baseline.pre(input));
                if (hidden != 2048 || tokens != 1 || dtype != kFloat32)
                    require(!config.prepare(weights, 4, 1e-6, input, {}, {}).mixed,
                            "TQ GR unsupported shape/dtype did not decline");
                for (auto branch_type : {kFloat16, kFloat32}) {
                    auto branch = random_values({1, tokens, hidden}, branch_type, 31);
                    auto prior = random_values({1, tokens, 4}, kFloat32, 53);
                    compare(optimized.pre_after(branch, input, prior), baseline.pre_after(branch, input, prior));
                    if (tokens == 1 && hidden == 2048 && dtype == kFloat32) {
                        cuda::DecodeWindow graph(mfq_current_cuda_stream());
                        ops::ResidualResult actual;
                        cuda::test::capture_test_window(
                            graph, [&] { actual = optimized.pre_after(branch, input, prior); }, [] {},
                            [&] { actual = {}; });
                        require(graph.valid(), "TQ native GR failed to capture");
                        for (float value : {.013f, -.071f}) {
                            input.dense().fill_(value);
                            graph.run();
                            compare(actual, baseline.pre_after(branch, input, prior));
                        }
                        if (timing) {
                            std::vector<ops::ResidualResult> retained;
                            const auto before = residual_time(
                                [&](int) { retained.push_back(baseline.pre_after(branch, input, prior)); });
                            retained.clear();
                            const auto after = residual_time(
                                [&](int) { retained.push_back(optimized.pre_after(branch, input, prior)); });
                            std::cout << "tq_native_gr branch=" << int(branch_type) << " baseline_us=" << before
                                      << " package_us=" << after << '\n';
                        }
                    }
                }
            }
    }
    model.source = saved;
    (void)model.layer_factory();
}

static void test_residual_input() {
    for (int streams : {1, 2, 3, 4})
        for (int hidden : {32, 64, 128, 256, 2048, 3072})
            for (int tokens : {1, 2, 3, 4, 8}) {
                auto residual = random_values({tokens, streams * hidden}, kFloat32, 41);
                auto norm = random_values({streams * hidden}, kFloat32, 67);
                auto updated = cuda::empty_like(residual.dense()),
                     expected_updated = cuda::empty_like(residual.dense());
                auto normalized = cuda::empty_like(residual.dense()),
                     expected_normalized = cuda::empty_like(residual.dense());
                auto q8 = cuda::empty({std::int64_t(tokens * cuda::gguf::q8_row_bytes(streams * hidden))},
                                      residual.options().dtype(kUInt8));
                auto expected_q8 = cuda::empty_like(q8);
                const auto stream = mfq_current_cuda_stream();
                for (int mode = 0; mode < 5; ++mode) {
                    Tensor branch, gate;
                    if (mode) {
                        branch = random_values({tokens, hidden}, mode & 1 ? kFloat16 : kFloat32, 25);
                        gate = random_values({tokens, streams}, mode & 2 ? kFloat16 : kFloat32, 31);
                    }
                    const auto run = [&](bool optimized) {
                        auto* b = branch.defined() ? branch.dense().data_ptr() : nullptr;
                        auto* g = gate.defined() ? gate.dense().data_ptr() : nullptr;
                        if (optimized)
                            require(optimizations::qwen4::residual_prepare_input_cuda(
                                        residual.dense().data_ptr<float>(), b, mode & 1, g, mode & 2,
                                        norm.dense().data_ptr<float>(), tokens, hidden, streams, 1e-6f,
                                        updated.data_ptr<float>(), normalized.data_ptr<float>(), q8.data_ptr(), stream),
                                    "GR input preparation was rejected");
                        else
                            cuda::gguf::prepare_residual_input(residual.dense().data_ptr<float>(), b, mode & 1, g,
                                                               mode & 2, norm.dense().data_ptr<float>(), tokens, hidden,
                                                               streams, 1e-6f, expected_updated.data_ptr<float>(),
                                                               expected_normalized.data_ptr<float>(),
                                                               expected_q8.data_ptr(), stream);
                    };
                    run(false);
                    run(true);
                    same(normalized, expected_normalized);
                    same(q8, expected_q8);
                    if (mode)
                        same(updated, expected_updated);
                    if ((std::getenv("TYLOINFER_TEST_RESIDUAL_TIMING") ||
                         std::getenv("TYLOINFER_TEST_RESIDUAL_INPUT_TIMING")) &&
                        streams == 4 && hidden == 2048 && mode == 4) {
                        const auto before = residual_time([&](int) { run(false); });
                        const auto after = residual_time([&](int) { run(true); });
                        same(normalized, expected_normalized);
                        same(q8, expected_q8);
                        same(updated, expected_updated);
                        std::cout << "gr_input M=" << tokens << " generic_us=" << before << " package_us=" << after
                                  << '\n';
                    }
                }
            }
}

static void test_residual_mix() {
    const bool benchmark = std::getenv("TYLOINFER_TEST_RESIDUAL_TIMING") != nullptr ||
                           std::getenv("TYLOINFER_TEST_RESIDUAL_MIX_TIMING") != nullptr;
    for (int streams : {1, 2, 4})
        for (int rank : {64, 256, 512})
            for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8}) {
                const int hidden = streams == 4 ? 2048 : 71;
                const int stride = rank / 32 * sizeof(block_q8_0);
                const bool measure = benchmark && streams == 4 && rank == 256;
                const int copies = measure ? 16 : 1;
                auto weight = random_values({int64_t(hidden) * streams, rank}, kFloat32, 42).dense().cpu();
                auto host =
                    cuda::empty({int64_t(hidden) * streams * stride}, TensorOptions{}.device(kCPU).dtype(kUInt8));
                quantize_row_q8_0_ref(weight.data_ptr<float>(), static_cast<block_q8_0*>(host.data_ptr()),
                                      weight.numel());
                auto packed = cuda::empty({copies, host.numel()}, host.options().device(kCUDA));
                for (int i = 0; i < copies; ++i)
                    packed.select(0, i).copy_(host);
                auto source = random_values({tokens, rank}, kFloat32, 31);
                auto normalized = random_values({tokens, hidden * streams}, kFloat32, 93);
                auto activation =
                    cuda::empty({int64_t(tokens * cuda::gguf::q8_row_bytes(rank))}, host.options().device(kCUDA));
                auto output = cuda::empty({tokens, hidden}, source.options()), expected = cuda::empty_like(output);
                const auto stream = mfq_current_cuda_stream();
                cuda::gguf::quantize_input(source.dense().data_ptr<float>(), tokens, rank, activation.data_ptr(),
                                           stream);
                const auto baseline = [&](int i) {
                    for (int first = 0; first < tokens; first += 4) {
                        const auto count = std::min(tokens - first, 4);
                        cuda::gguf::residual_mix(GGML_TYPE_Q8_0, packed.select(0, i % copies).data_ptr(), stride,
                                                 hidden * streams, rank,
                                                 static_cast<const unsigned char*>(activation.data_ptr()) +
                                                     first * cuda::gguf::q8_row_bytes(rank),
                                                 count, normalized.dense().data_ptr<float>() + first * hidden * streams,
                                                 streams, expected.data_ptr<float>() + first * hidden, stream);
                    }
                };
                const auto optimized = [&](int i) {
                    require(optimizations::qwen4::residual_mix_q8_cuda(
                                packed.select(0, i % copies).data_ptr(), stride, hidden, rank, streams, tokens,
                                activation.data_ptr(), normalized.dense().data_ptr<float>(), output.data_ptr<float>(),
                                stream),
                            "supported residual geometry was rejected");
                    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
                };
                // The tiled reference retains the narrow window's fragment reduction;
                // the full operator test checks wide windows against their exact path.
                const auto compare = [&] {
                    if (tokens <= 4)
                        same(output, expected);
                    else
                        close(output, expected);
                };
                baseline(0);
                optimized(0);
                compare();
                auto injection = random_values({tokens, streams}, kFloat32, 38);
                auto gates = cuda::empty({tokens, streams}, source.options()), expected_gates = cuda::empty_like(gates);
                const auto prepare = [&] {
                    cuda::gguf::prepare_residual_activation(
                        source.dense().data_ptr<float>(), injection.dense().data_ptr<float>(), tokens, rank, streams,
                        activation.data_ptr(), expected_gates.data_ptr<float>(), stream);
                };
                const auto composed = [&](int i) {
                    prepare();
                    baseline(i);
                };
                const auto fused = [&](int i) {
                    require(optimizations::qwen4::residual_activate_mix_q8_cuda(
                                packed.select(0, i % copies).data_ptr(), stride, hidden, rank, streams, tokens,
                                source.dense().data_ptr<float>(), injection.dense().data_ptr<float>(),
                                normalized.dense().data_ptr<float>(), output.data_ptr<float>(), gates.data_ptr<float>(),
                                stream),
                            "supported fused residual geometry was rejected");
                    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
                };
                composed(0);
                fused(0);
                compare();
                same(gates, expected_gates);
                if (measure) {
                    const double before = residual_time(baseline), after = residual_time(optimized);
                    compare();
                    std::cout << "gr_up M=" << tokens << " bytes=" << host.nbytes() << " copies=" << copies
                              << " generic_us=" << before << " package_us=" << after << '\n';
                    const double prep = residual_time([&](int) { prepare(); });
                    const double full = residual_time(composed), combined = residual_time(fused);
                    compare();
                    same(gates, expected_gates);
                    std::cout << "gr_act_up M=" << tokens << " prepare_us=" << prep << " generic_us=" << full
                              << " package_us=" << combined << '\n';
                }
            }
}

static void test_router_projection(const models::qwen4::Layer& optimized_layer) {
    models::qwen4::Layer original_layer;
    ops::ExpertSpec original_experts;
    original_layer.configure_experts(original_experts);
    require(!original_experts.gate_up, "generic expert kernels changed");
    for (int width : {37, 2048, 3073})
        for (int experts : {17, 256})
            for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32}) {
                auto input = random_values({rows, width}, kFloat16, 13 + rows);
                auto weight = random_values({experts, width}, kFloat32, 37 + experts);
                const auto expected = original_layer.router_logits(input, weight);
                const auto actual = optimized_layer.router_logits(input, weight);
                same(actual, expected);
                const ops::MoeRouting routing{ops::RouterActivation::softmax, true};
                const auto before = ops::topk(expected, 8, routing), after = ops::topk(actual, 8, routing);
                same(after.ids, before.ids);
                close(after.weights, before.weights);
                models::Moe weights;
                weights.router = weight;
                weights.gate_up = {weight};
                auto full_input = random_values({1, rows, width}, kFloat32, 71 + rows);
                const auto prepared = optimized_layer.prepare_routing(full_input, weights);
                const auto reference = original_layer.prepare_routing(full_input, weights);
                same(prepared.source, reference.source);
                same(prepared.logits, reference.logits);
                if (rows == 4) {
                    auto strided = ops::transpose(random_values({width, rows}, kFloat16, 12), 0, 1);
                    same(optimized_layer.router_logits(strided, weight), original_layer.router_logits(strided, weight));
                }
                same(optimized_layer.router_logits(input, weight, 1), original_layer.router_logits(input, weight, 1));
                for (auto dtype : {kFloat32, kBFloat16}) {
                    auto fallback = ops::cast(input, dtype);
                    same(optimized_layer.router_logits(fallback, weight),
                         original_layer.router_logits(fallback, weight));
                }
                if (width == 2048 && experts == 256 && (rows <= 4 || rows % 4 == 0)) {
                    const auto baseline = router_time(original_layer, input, weight);
                    const auto optimized = router_time(optimized_layer, input, weight);
                    std::cout << "router M=" << rows << " generic_us=" << baseline << " package_us=" << optimized
                              << '\n';
                    const auto before_prepare = router_time(original_layer, full_input, weight, true);
                    const auto after_prepare = router_time(optimized_layer, full_input, weight, true);
                    std::cout << "router_prepare M=" << rows << " generic_us=" << before_prepare
                              << " package_us=" << after_prepare << '\n';
                }
            }
    std::cout << "Qwen4 router projection, input preparation and fallback PASS\n";
}

static void test_shared_routing(models::qwen4_exp::Model& model, bool installed) {
    PackageEnvironment tq("TYLOINFER_QWEN4_TQ"), gguf("TYLOINFER_QWEN4_GGUF");
    auto source = std::make_shared<PackageSource>();
    model.source = source;
    model.graph.backbone = "qwen4_exp";
    require(!model.layer_factory(), "dense model enabled routed package");
    source->records.push_back({"projection.weight", "TQ", "TQ"});
    for (const auto target : {Device(kCUDA, 0), Device(kCPU)}) {
        auto disabled = models::qwen4_exp::make_model(target, target.is_cpu());
        disabled->source = source;
        disabled->graph.backbone = "qwen4_exp";
        require(!disabled->layer_factory(), "disabled or CPU model enabled routed callbacks");
    }
    model.graph.backbone = "qwen4";
    require(!model.layer_factory(), "routed adapter accepted the wrong model");
    model.graph.backbone = "qwen4_exp";
    tq.set("0");
    require(!model.layer_factory(), "disabled TQ enabled routed package");
    tq.set("1");
    auto factory = model.layer_factory();
    require(bool(factory) == installed && model.optimization_package().empty() != installed,
            "routed adapter disagrees with package availability");
    if (!installed)
        return;
    auto layer = factory();
    layer->device = Device(kCUDA, 0);
    ops::ExpertSpec spec;
    spec.activation = ops::MlpActivation::silu_gated;
    layer->configure_experts(spec);
    require(spec.fixed && spec.indexed_down && !spec.gate_up, "TQ expert callbacks missing");
    models::qwen4_exp::Layer reference;
    for (int rows : {1, 4, 9}) {
        auto input = random_values({rows, 37}, kFloat16, 15 + rows);
        auto weight = random_values({256, 37}, kFloat32, 71);
        same(layer->router_logits(input, weight), reference.router_logits(input, weight));
    }
    test_selected_experts(*layer);
    source->properties["gguf_metadata"] = "{}";
    require(!model.layer_factory() && model.optimization_package().empty(), "mixed source enabled routed package");
    source->records.clear();
    factory = model.layer_factory();
    require(factory != nullptr, "GGUF routed adapter missing");
    auto gguf_layer = factory();
    gguf_layer->device = Device(kCUDA, 0);
    ops::ExpertSpec clipped;
    clipped.activation = ops::MlpActivation::silu_gated;
    clipped.swiglu_limit = 1;
    gguf_layer->configure_experts(clipped);
    require(clipped.down && !clipped.gate_up && !clipped.fixed, "unsafe GGUF expert callback selection");
    ops::ExpertSpec cpu;
    gguf_layer->device = Device(kCPU);
    gguf_layer->configure_experts(cpu);
    require(!cpu.down && !cpu.gate_up, "CPU layer enabled CUDA expert callbacks");
}

static void test_batch_graph_cache() {
    struct Buffers {
        Tensor output;
    };
    struct Request {};
    Request a, b, c;
    cuda::BatchGraphCache<Buffers, Request, Tensor> cache(false);
    auto input = values({1, 32}, kFloat32);
    const auto record = [&](const std::vector<Request*>& requests, const std::vector<int>& width) {
        cache.activate(requests);
        cache.select(width, true);
        cuda::test::capture_test_window(
            *cache.window, [&] { cache.output = ops::clone(input); }, [] {}, [&] { cache.output = {}; });
        cache.window->retain_result(cache.output);
        cache.window->run();
        same(cache.output, input);
        return cache.window.get();
    };
    auto* plain = record({&a, &b}, {1});
    auto* verify = record({&a, &b}, {2});
    cache.protect({1});
    require(!cache.evict_oldest(), "pressure evicted a graph selected for the next replay");
    record({&a}, {1});
    cache.activate({&a, &b});
    require(cache.window.get() == verify, "cohort switch discarded verification graph");
    cache.select({1}, false);
    require(cache.window.get() == plain, "width switch discarded ordinary graph");
    cache.window->run();
    same(cache.output, input);
    require(cache.evict_oldest(), "pressure did not evict inactive graph");
    require(cache.window.get() == plain, "pressure evicted active graph");
    record({&c}, {1});
    cache.activate({&a, &b});
    require(cache.window.get() == plain, "returning cohort recaptured a retained graph");
    cache.forget(&b);
    require(!cache.contains(&b) && cache.contains(&c), "request release invalidated unrelated graph");
    cache.activate({&c});
    cache.window->run();
    same(cache.output, input);
    cache.drop_all();
    require(!cache.window && !cache.contains(&c), "graph cache did not release retained state");
    std::cout << "batch graph cohort/width reuse, pressure eviction and request lifetime passed\n";
}

int main(int argc, char** argv) try {
    using namespace models::qwen4;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    const MfqCudaGuard guard(0);
    SelectionEnvironment selection;
    static_assert(!std::is_base_of_v<models::qwen4_exp::Model, models::qwen4::Model>);
    auto flash = models::qwen4_exp::make_model(Device(kCUDA, 0));
    require(flash->optimization_package().empty() && !flash->layer_factory(),
            "unloaded Flash-Next claimed an optimization package");
    auto cpu = make_model(Device(kCPU));
    auto generic = make_model(Device(kCUDA, 0), false);
    auto selected = make_model(Device(kCUDA, 0));
    const bool compatibility = argc > 1 && std::string(argv[1]) == "--compat";
    const bool legacy = compatibility || (argc > 1 && std::string(argv[1]) == "--legacy");
    if (legacy && !compatibility)
        require(!optimizations::qwen4::tq_prefill_f32_available(),
                "legacy package unexpectedly exposed the new prefill tail");
    if (argc > 1) {
        const std::string expected(argv[1]);
        require(expected == "--present" || expected == "--absent" || expected == "--legacy" || expected == "--compat",
                "unknown package expectation");
        require(selected->optimization_package().empty() == (expected == "--absent"),
                "runtime plugin selection did not match the expected installation");
    }
    require(cpu->optimization_package().empty(), "CUDA package selected for CPU");
    require(generic->optimization_package().empty(), "explicit generic selection ignored");
    require(!generic->layer_factory() && !cpu->layer_factory(), "generic layer selection changed");
    ops::ExpertSpec generic_experts;
    models::qwen4::Layer generic_layer;
    generic_layer.device = Device(kCUDA, 0);
    generic_layer.configure_experts(generic_experts);
    require(!generic_experts.gate_up && !generic_experts.down, "generic expert implementation changed");
    require(selected->optimization_package().empty() != optimization_package_available(),
            "package factory disagrees with the loaded plugin");
    selection.set("off");
    require(make_model(Device(kCUDA, 0))->optimization_package().empty(), "runtime opt-out ignored");
    selection.set("invalid");
    bool rejected = false;
    try {
        make_model(Device(kCUDA, 0));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "invalid Qwen4 optimization selection ignored");
    rejected = false;
    try {
        models::qwen4_exp::make_model(Device(kCUDA, 0));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "invalid Flash-Next selection ignored before format detection");
    selection.set("auto");

    cuda::Executor executor({}, 0);
    auto execution = executor.enter();
    if (std::getenv("TYLOINFER_TEST_BATCH_GRAPH_CACHE")) {
        test_batch_graph_cache();
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_DOWN_TIMING") || std::getenv("TYLOINFER_TEST_DOWN_VALIDATE")) {
        require(!selected->optimization_package().empty(), "Down check requires the package");
        test_format_selection(*selected);
        auto layer = selected->layer_factory()();
        layer->device = Device(kCUDA, 0);
        test_down(*layer);
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_ROUTER_ONLY")) {
        require(!selected->optimization_package().empty(), "router check requires the package");
        test_format_selection(*selected);
        auto layer = selected->layer_factory()();
        layer->device = Device(kCUDA, 0);
        test_router_projection(*layer);
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_TOPK_TIMING")) {
        require(!selected->optimization_package().empty(), "top-8 check requires the package");
        test_format_selection(*selected);
        auto layer = selected->layer_factory()();
        layer->device = Device(kCUDA, 0);
        test_selected_experts(*layer);
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_GATE_UP_TIMING") || std::getenv("TYLOINFER_TEST_GATE_UP_EMPTY_TIMING")) {
        require(!selected->optimization_package().empty(), "Gate/Up check requires the package");
        test_format_selection(*selected);
        auto layer = selected->layer_factory()();
        layer->device = Device(kCUDA, 0);
        test_gate_up(*layer);
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_MOE_HC_ONLY")) {
        test_format_selection(*selected);
        require(selected->layer_factory() != nullptr, "MoE/HC check requires the package");
        auto layer = selected->layer_factory()();
        layer->device = Device(kCUDA, 0);
        test_moe_hc_chain(*layer);
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_RESIDUAL_MIX_TIMING")) {
        require(!selected->optimization_package().empty(), "residual mix check requires the package");
        test_residual_mix();
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_VERIFICATION_GR")) {
        require(!selected->optimization_package().empty(), "verification GR check requires the package");
        test_format_selection(*selected);
        auto layer = selected->layer_factory()();
        layer->device = Device(kCUDA, 0);
        test_verification_residual(*layer);
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_RESIDUAL_INPUT_TIMING")) {
        require(!selected->optimization_package().empty(), "residual input check requires the package");
        test_residual_input();
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_GGUF_MMQ_ONLY")) {
        require(optimizations::qwen4::mmq_scaled_available(), "focused MMQ check requires the new package");
        test_gguf_dense_direct();
        return 0;
    }
    if (std::getenv("TYLOINFER_TEST_GDN_ONLY") || std::getenv("TYLOINFER_TEST_INDEXED_DOWN_ONLY") ||
        std::getenv("TYLOINFER_TEST_INDEXED_SHORT_ONLY") || std::getenv("TYLOINFER_TEST_INDEXED_STAGE_ONLY")) {
        if (!selected->optimization_package().empty())
            test_format_selection(*selected);
        test_tq_residual(*selected);
        return 0;
    }
    test_residual_admission();
    test_gguf_mmq_preparation();
    test_gguf_dense_direct();
    test_shared_routing(*flash, !selected->optimization_package().empty());
    if (!selected->optimization_package().empty())
        test_format_selection(*selected);
    if (const auto factory = selected->layer_factory()) {
        auto layer = factory();
        layer->device = Device(kCUDA, 0);
        test_residual_dense_up(*layer);
        if (std::getenv("TYLOINFER_TEST_MIXED_UP_ONLY"))
            return 0;
    }

    if (compatibility) {
        std::cout << "optional_tails decode=" << optimizations::qwen4::tq_decode_f32_available()
                  << " fixed=" << optimizations::qwen4::tq_fixed_available()
                  << " topk=" << optimizations::qwen4::topk256_available()
                  << " wide=" << optimizations::qwen4::tq_wide_available() << "\n";
        test_tq_wide();
    }
    if (selected->layer_factory() && legacy) {
        test_tq_residual(*selected, false);
        std::cout << "legacy TQ residual and missing GDN ABI fallback PASS\n";
    }
    if (selected->layer_factory() && !legacy) {
        test_tq_decode();
        test_tq_wide();
        test_tq_prefill(*selected);
        if (std::getenv("TYLOINFER_TEST_TQ_PREFILL_ONLY"))
            return 0;
        test_tq_residual(*selected);
        if (std::getenv("TYLOINFER_TEST_TQ_RESIDUAL_TIMING") || std::getenv("TYLOINFER_TEST_INDEXED_DOWN_ONLY"))
            return 0;
    }
    if (selected->layer_factory()) {
        if (!legacy) {
            auto down_layer = selected->layer_factory()();
            down_layer->device = Device(kCUDA, 0);
            test_down(*down_layer);
            if (std::getenv("TYLOINFER_TEST_DOWN_TIMING"))
                return 0;
            auto expert_layer = selected->layer_factory()();
            expert_layer->device = Device(kCUDA, 0);
            test_gate_up(*expert_layer);
            if (std::getenv("TYLOINFER_TEST_GATE_UP_TIMING"))
                return 0;
            test_residual_mix();
            test_residual_input();
        }
        if (const auto factory = selected->layer_factory()) {
            test_residual_operator(*factory());
            test_verification_residual(*factory());
        }
        if (std::getenv("TYLOINFER_TEST_RESIDUAL_TIMING"))
            return 0;
    }
    const auto factory = selected->layer_factory();
    auto optimized_layer = factory ? factory() : std::make_unique<Layer>();
    test_selected_experts(*optimized_layer);
    test_router_projection(*optimized_layer);
    for (int width : {37, 256, 513})
        for (int rows : {1, 4, 19})
            for (int streams : {1, 3, 4})
                for (auto dtype : {kFloat16, kFloat32, kBFloat16}) {
                    auto input = values({2, rows, width}, dtype);
                    const auto reference = generic->repeat_hidden(input, streams);
                    const auto actual = selected->repeat_hidden(input, streams);
                    same(actual, reference);
                    auto view = ops::transpose(input, 1, 2);
                    same(selected->repeat_hidden(view, streams), generic->repeat_hidden(view, streams));

                    if (rows != 4 || streams != 3)
                        continue;
                    cuda::DecodeWindow graph(mfq_current_cuda_stream());
                    Tensor captured;
                    cuda::test::capture_test_window(
                        graph, [&] { captured = selected->repeat_hidden(input, streams); }, [] {},
                        [&] { captured = {}; });
                    require(graph.valid(), "residual expansion did not record a graph");
                    graph.run();
                    same(captured, actual);
                    graph.run();
                    same(captured, actual);
                }
    std::cout << "model selection, router accuracy, bit-exact expansion, fallback and graph replay passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
