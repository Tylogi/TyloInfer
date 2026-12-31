#include "gguf_combined_contract_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/ops/projection/mmq.h"
#include "engine/ops/ffn.h"
#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/weights/loader.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <atomic>
#include <iostream>
#include <optional>

namespace tyloi::cuda::test {
namespace gguf_combined_contract_detail {
using gguf_storage_test::require;
constexpr int experts = 3, routes = 3, width = 256;

class Source final : public weights::Source {
  public:
    std::vector<weights::TensorMetadata> records;
    std::map<std::string, std::shared_ptr<const std::vector<std::byte>>> images;
    std::shared_ptr<std::atomic<std::size_t>> batches = std::make_shared<std::atomic<std::size_t>>(0);
    bool batched = false;

    void add(const std::string& name, ggml_type type) {
        const auto bytes = experts * width * ggml_row_size(type, width);
        auto image = std::make_shared<std::vector<std::byte>>(bytes);
        for (std::size_t i = 0; i < bytes; ++i)
            (*image)[i] = std::byte((i * 29 + i / 11 + 7) & 63);
        auto dtype = "GGUF_" + std::string(ggml_type_name(type));
        std::transform(dtype.begin(), dtype.end(), dtype.begin(),
                       [](char c) { return c >= 'a' && c <= 'z' ? char(c - 'a' + 'A') : c; });
        records.push_back({name, dtype, dtype, std::vector<std::int64_t>{experts, width, width}, bytes});
        images.emplace(name, std::move(image));
    }
    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> empty;
        return empty;
    }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override {
        static const std::unordered_map<std::string, std::string> empty;
        return empty;
    }
    const std::vector<weights::TensorMetadata>& tensors() const noexcept override { return records; }
    const weights::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        for (const auto& record : records)
            if (record.name == name)
                return &record;
        return nullptr;
    }
    static void copy(const std::vector<std::byte>& image, std::uint64_t offset, std::byte* output, std::size_t bytes) {
        if (offset > image.size() || bytes > image.size() - offset)
            throw std::out_of_range("combined FFN fixture read range");
        std::memcpy(output, image.data() + offset, bytes);
    }
    TensorReader tensor_reader(std::string_view name) const override {
        return [image = images.at(std::string(name))](std::uint64_t offset, std::byte* output, std::size_t bytes) {
            copy(*image, offset, output, bytes);
        };
    }
    TensorBatchReader tensor_batch_reader(std::string_view name) const override {
        if (!batched)
            return {};
        return [image = images.at(std::string(name)), count = batches](const std::vector<encoding::ReadSpan>& spans) {
            for (const auto& span : spans)
                copy(*image, span.offset, span.destination, span.size);
            ++*count;
        };
    }
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                         std::size_t bytes) const override {
        tensor_reader(name)(offset, output, bytes);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> empty;
        return empty;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override { return {}; }
};

struct Layer {
    Source source;
    Residency owner;
    std::array<tensor::Tensor, 2> gate_up;
    tensor::Tensor down;
    std::shared_ptr<weights::RoutedExpertCache> cache;

    Layer(tensor::Device device, bool batched, const weights::CachePolicy& policy = {}) {
        source.batched = batched;
        const std::array<std::string, 3> names{"model.block.0.mlp.experts.gate.weight",
                                               "model.block.0.mlp.experts.up.weight",
                                               "model.block.0.mlp.experts.down.weight"};
        source.add(names[0], GGML_TYPE_Q4_0);
        source.add(names[1], GGML_TYPE_Q5_0);
        source.add(names[2], GGML_TYPE_Q8_0);
        owner.begin_load();
        owner.configure(8192, policy, false, {});
        const auto loader = tyloi::weights::Loader(source, owner, {}, {.target = device});
        gate_up[0] = loader.routed(names[0], 0, experts, width, width, "gate");
        gate_up[1] = loader.routed(names[1], 0, experts, width, width, "up");
        down = loader.routed(names[2], 0, experts, width, width, "down");
        for (const auto& weight : {gate_up[0], gate_up[1], down}) {
            const auto* image = weights::expert_images(weight, device);
            require(image && image->cache && !image->resident.defined(),
                    "combined FFN fixture bypassed public streamed expert images");
            if (!cache)
                cache = image->cache;
            require(image->cache == cache, "combined FFN fixture split its shared cache owner");
        }
        owner.resize(0);
    }

    static tensor::DenseTensor activate(tensor::DenseTensor gate, tensor::DenseTensor up, tensor::ScalarType dtype,
                                        float limit) {
        // Preserve the original separate sigmoid/multiply and dtype rounding.
        if (limit > 0) {
            gate = cuda::clamp_max(gate.to(tensor::kFloat32), limit);
            up = cuda::clamp(up.to(tensor::kFloat32), -limit, limit);
        }
        return ((gate * cuda::sigmoid(gate)) * up).to(dtype).contiguous();
    }

    tensor::DenseTensor reference_pairs(const tensor::DenseTensor& input, const tensor::DenseTensor& ids,
                                        float limit) const {
        const auto rows = weights::group_expert_rows(ids, experts);
        const auto project = Executor::current().projector(Executor::current_ffn());
        const auto gate = project.run(gate_up[0], input, rows);
        const auto up = project.run(gate_up[1], input, rows);
        return project.run(down, activate(gate, up, input.scalar_type(), limit), rows);
    }

    tensor::DenseTensor run(const tensor::DenseTensor& input, const tensor::DenseTensor& ids,
                            const tensor::DenseTensor& scores, float limit) const {
        if (input.scalar_type() == tensor::kFloat16) {
            weights::ExpertBatch batch(gate_up, down, tensor::Tensor(ids), 0, input.size(0),
                                       ::tyloi::ops::MlpActivation::silu_gated, input.size(0) > 32);
            return ::tyloi::ops::Ffn::combine(::tyloi::ops::Ffn::routed(tensor::Tensor(input), tensor::Tensor(scores),
                                                                        batch, {.swiglu_limit = limit}),
                                              tensor::Tensor(scores), {})
                .dense();
        }
        // Ffn::routed's production contract is F16. The public activated-pairs
        // entry preserves the former F32 mathematical contract without a cast.
        auto pairs = ::tyloi::ops::routed_activated_pairs(
            gate_up, down, ids, input,
            [&](const tensor::DenseTensor& gate, const tensor::DenseTensor& up) {
                return activate(gate, up, tensor::kFloat32, limit);
            },
            0, static_cast<int>(input.size(0)));
        require(pairs.defined() && pairs.scalar_type() == tensor::kFloat32,
                "public activated FFN dropped its FP32 path");
        return moe_weighted_reduce_cuda(std::move(pairs), scores);
    }
};

tensor::DenseTensor input(int tokens, tensor::ScalarType dtype, tensor::Device device) {
    auto value = cuda::empty({tokens, width}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32));
    for (std::int64_t i = 0; i < value.numel(); ++i)
        value.data_ptr<float>()[i] = std::sin(float(i) * .17f) * .1f;
    return value.to(device, dtype);
}
tensor::DenseTensor ids(int tokens, int rotation, tensor::Device device) {
    auto value = cuda::empty({tokens, routes}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt32));
    for (std::int64_t i = 0; i < value.numel(); ++i)
        value.data_ptr<std::int32_t>()[i] = tokens == 64 ? (i % 16 < 3   ? 0
                                                            : i % 16 < 8 ? 1
                                                                         : 2)
                                                         : static_cast<int>((i + rotation) % experts);
    return value.to(device);
}

void check(const tensor::DenseTensor& actual, const tensor::DenseTensor& pairs, const tensor::DenseTensor& scores,
           int mode, int tokens, tensor::ScalarType dtype, float limit) {
    const auto expected = moe_weighted_reduce_cuda(pairs, scores);
    const auto result = actual.to(tensor::kCPU, tensor::kFloat32).contiguous();
    const auto reference = expected.to(tensor::kCPU, tensor::kFloat32).contiguous();
    require(actual.sizes() == expected.sizes() && actual.scalar_type() == expected.scalar_type(),
            "combined FFN changed output shape or dtype");
    double error = 0, maximum = 0;
    for (std::int64_t i = 0; i < result.numel(); ++i) {
        const auto value = result.data_ptr<float>()[i], wanted = reference.data_ptr<float>()[i];
        require(std::isfinite(value) && std::isfinite(wanted), "combined FFN produced nonfinite values");
        error = std::max(error, std::abs(double(value) - wanted));
        maximum = std::max(maximum, std::abs(double(wanted)));
    }
    // Retain the original aggregate's strict bound, including its absolute term.
    if (!(error < 1e-5 + maximum * 1e-4))
        std::cerr << "combined mode=" << mode << " M=" << tokens << " dtype=" << int(dtype) << " clamp=" << limit
                  << " error=" << error << " max=" << maximum << '\n';
    require(error < 1e-5 + maximum * 1e-4, "public combined FFN changed Gate/Up/Down or route reduction");

    const auto values = pairs.to(tensor::kCPU, tensor::kFloat32).contiguous();
    const auto weights = scores.cpu().contiguous();
    // This independent FP64 oracle checks route reduction, not a different
    // full-precision projection. The operands already include each projection's
    // actual Q8/GEMM and activation rounding. gamma_(2*routes) bounds separate
    // FP32 multiply/add as well as FMA; monotone final casting covers F16 output.
    constexpr double unit = std::numeric_limits<float>::epsilon() / 2.;
    constexpr double gamma = (2 * routes * unit) / (1. - 2 * routes * unit);
    const auto rounded = [&](double value) {
        const float f32 = static_cast<float>(value);
        return dtype == tensor::kFloat16 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(f32)) : f32;
    };
    for (int row = 0; row < tokens; ++row)
        for (int column = 0; column < width; ++column) {
            double total = 0, magnitude = 0;
            for (int route = 0; route < routes; ++route) {
                const auto pair = row * routes + route;
                const double value =
                    double(values.data_ptr<float>()[pair * width + column]) * weights.data_ptr<float>()[pair];
                total += value;
                magnitude += std::abs(value);
            }
            const double boundary = gamma * magnitude + 2 * routes * std::numeric_limits<float>::denorm_min();
            const auto lower = std::nextafter(rounded(total - boundary), -std::numeric_limits<float>::infinity());
            const auto upper = std::nextafter(rounded(total + boundary), std::numeric_limits<float>::infinity());
            const auto value = reference.data_ptr<float>()[row * width + column];
            require(value >= lower && value <= upper, "routed reduction exceeded its independent FP64 rounding bound");
        }
}
} // namespace gguf_combined_contract_detail

tensor::DenseTensor gguf_combined_contract_detail::activate(tensor::DenseTensor gate, tensor::DenseTensor up,
                                                            tensor::ScalarType dtype, float limit) {
    return gguf_combined_contract_detail::Layer::activate(std::move(gate), std::move(up), dtype, limit);
}

void verify_gguf_combined_contract(Executor& executor) {
    using namespace gguf_combined_contract_detail;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    KlMmqScope arithmetic(KlMmqMode::Default, executor.mmq());
    auto mode = Executor::current_ffn();
    mode.batch_serial = false;
    const auto scope = executor.enter(mode);
    int cases = 0;
    for (int storage = 0; storage < 3; ++storage) {
        const bool pageable = storage == 1, batched = storage == 2;
        weights::CachePolicy policy;
        policy.host_cache_bytes = batched ? 3 * 256 * 8 * 34 : pageable ? 1 : 2 * 1024 * 1024;
        policy.ram_pcie = pageable;
        policy.direct_ram = !pageable;
        Layer layer(device, batched, policy);
        for (int tokens : {1, 2, 4, 5, 8, 64})
            for (auto dtype : {tensor::kFloat16, tensor::kFloat32}) {
                const auto x = input(tokens, dtype, device), selected = ids(tokens, 0, device);
                const auto scores = cuda::full({tokens, routes}, .3, x.options().dtype(tensor::kFloat32));
                for (float limit : {0.f, .01f}) {
                    const auto reference = layer.reference_pairs(x, selected, limit);
                    const auto actual = layer.run(x, selected, scores, limit);
                    check(actual, reference, scores, storage, tokens, dtype, limit);
                    ++cases;
                }
            }
        for (auto dtype : {tensor::kFloat16, tensor::kFloat32})
            for (float limit : {0.f, .01f}) {
                auto x = input(2, dtype, device), selected = ids(2, 0, device);
                auto scores = cuda::full({2, routes}, .3, x.options().dtype(tensor::kFloat32));
                tensor::DenseTensor output;
                DecodeWindow window(mfq_current_cuda_stream());
                gguf_storage_test::capture_window(
                    window, [&] { output = layer.run(x, selected, scores, limit); }, [&] { output = {}; });
                require(window.valid() && window.nodes(), "combined FFN contract did not capture a public graph");
                for (auto& [_, stage] : RoutedGraphRegistry::of(window).layers)
                    stage->pcie_fraction = 1.0;
                for (int rotation : {1, 2}) {
                    selected.copy_(ids(2, rotation, device));
                    scores.fill_(.1 * rotation);
                    x.copy_(input(2, dtype, device) * (rotation == 1 ? 1.f : -.875f));
                    const auto reference = layer.reference_pairs(x, selected, limit);
                    window.run();
                    check(output, reference, scores, storage, 2, dtype, limit);
                    ++cases;
                }
                selected.fill_(99);
                bool rejected = false;
                try {
                    window.run();
                } catch (const std::out_of_range&) {
                    rejected = true;
                }
                require(rejected, "combined FFN graph accepted an invalid expert ID");
                executor.drain();
            }
        require(layer.cache->resident_bytes() == 0 && layer.cache->budget() == 0,
                "zero-budget combined FFN retained streamed experts on GPU");
        if (batched)
            require(layer.source.batches->load() > 0, "combined FFN ignored its public batch reader");
        executor.drain();
    }
    std::cout << "public combined FFN: M1/2/4/5/8/64, F16/F32, clamps, storage modes, Graph changes; original strict "
                 "bound + FP64 route oracle PASS cases="
              << cases << '\n';
}
} // namespace tyloi::cuda::test
