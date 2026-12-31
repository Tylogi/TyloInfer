#include "gguf_runtime_contract_fixture.h"
#include "gguf_combined_contract_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/models/source/hf_source.h"
#include "engine/weights/source/source.h"
#include "engine/tensor/encoding/ggml/decode.h"
#include "engine/weights/tables/rows.h"
#include "engine/backends/cuda/ops/gguf/rotation.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/weights/moe/spec.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/ops/ffn.h"
#include "engine/weights/loader.h"
#include "engine/weights/source/meta.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include <iostream>
#include <bit>
#include <numeric>
#include <thread>

namespace tyloi::cuda::test::gguf_runtime_contract {
using gguf_storage_test::require;
namespace gg = tyloi::cuda::gguf;
bool Source::supports_parallel_tensor_reads() const noexcept { return parallel_; }
void Source::enable_parallel_reads() { parallel_ = true; }
void Source::add_correction(const std::string& name, const std::filesystem::path& path) {
    corrections_[name] = std::make_shared<tyloi::weights::RowResidualFile>(path);
}
std::shared_ptr<const tyloi::weights::RowResidualFile> Source::row_residual(std::string_view name) const {
    const auto found = corrections_.find(std::string(name));
    return found == corrections_.end() ? nullptr : found->second;
}
void Source::add_hadamard(const std::string& name, int block, bool identity, int salt) {
    const auto* record = find_tensor(name);
    require(record && record->shape && record->shape->size() >= 2, "Hadamard fixture tensor missing");
    std::vector<int> signs;
    if (!identity)
        for (int64_t i = 0; i < record->shape->back(); ++i)
            signs.push_back((i * 17 + i / 7 + salt) % 3 ? -1 : 1);
    auto transforms = metadata_.count("gguf_hadamard") ? tyloi::weights::Metadata::parse(metadata_.at("gguf_hadamard"))
                                                       : tyloi::weights::Metadata::object();
    transforms[name] = {{"block_size", block}, {"signs", signs}};
    metadata_["gguf_hadamard"] = transforms.dump();
    metadata_["gguf_requires_hadamard"] = "true";
}
std::size_t Source::read_calls() const { return read_count_->load(); }
void Source::enable_batches() { batched_ = true; }
void Source::enable_mapping() { mapped_ = true; }
void Source::fail_next_batch() { *fail_batch_ = true; }
void Source::fail_next_read(bool background_only, std::size_t skip) {
    fail_background_->store(background_only);
    fail_skip_->store(skip);
    fail_read_->store(true);
}
void Source::clear_read_failure() { fail_read_->store(false); }
std::size_t Source::batch_calls() const { return batch_count_->load(); }
void Source::large_q4_scale(const std::string& name) {
    const std::uint16_t scale = 0x7bff;
    auto& image = *images_.at(name);
    for (std::size_t i = 0; i < image.size(); i += sizeof(block_q4_0))
        std::memcpy(image.data() + i, &scale, sizeof(scale));
}
void Source::full_q2_codes(const std::string& name) {
    auto& image = *images_.at(name);
    for (std::size_t i = 0; i < image.size(); ++i)
        image[i] = std::byte(uint8_t(i * 29 + i / 7 + 17));
    const float scales[] = {0.f, 1.f / 1024, -1.f / 512, 1.f / 2048};
    for (std::size_t i = 0; i < image.size(); i += sizeof(block_q2_K)) {
        const auto block = i / sizeof(block_q2_K);
        for (int j = 0; j < 16; ++j)
            image[i + offsetof(block_q2_K, scales) + j] =
                std::byte(uint8_t(((block + j * 5) % 16) | (((block * 3 + j * 7) % 16) << 4)));
        const auto d = ggml_fp32_to_fp16(scales[block % 4]);
        const auto minimum = ggml_fp32_to_fp16(scales[(block + 1) % 4]);
        std::memcpy(image.data() + i + offsetof(block_q2_K, d), &d, sizeof(d));
        std::memcpy(image.data() + i + offsetof(block_q2_K, dmin), &minimum, sizeof(minimum));
    }
}
void Source::full_q6_codes(const std::string& name) {
    auto& image = *images_.at(name);
    for (std::size_t i = 0; i < image.size(); ++i)
        image[i] = std::byte(uint8_t(i * 29 + i / 7 + 17));
    const float scales[] = {0.f, 1.f / 1024, -1.f / 512, 1.f / 2048};
    for (std::size_t i = 0; i < image.size(); i += sizeof(block_q6_K)) {
        const auto scale = ggml_fp32_to_fp16(scales[(i / sizeof(block_q6_K)) % 4]);
        std::memcpy(image.data() + i + offsetof(block_q6_K, d), &scale, sizeof(scale));
    }
}
void Source::full_iq3_codes(const std::string& name) {
    auto& image = *images_.at(name);
    for (std::size_t i = 0; i < image.size(); ++i)
        image[i] = std::byte(uint8_t(i * 29 + i / 7 + 17));
    const uint16_t scale = 0x3000;
    for (std::size_t i = 0; i < image.size(); i += ggml_type_size(GGML_TYPE_IQ3_S))
        std::memcpy(image.data() + i, &scale, sizeof(scale));
}
void Source::full_compact_codes(const std::string& name, ggml_type type) {
    auto& image = *images_.at(name);
    for (std::size_t i = 0; i < image.size(); ++i)
        image[i] = std::byte(uint8_t(i * 29 + i / 7 + 17));
    const uint16_t scale = 0x3000;
    for (std::size_t i = 0; i < image.size(); i += ggml_type_size(type))
        std::memcpy(image.data() + i + (type == GGML_TYPE_PTQ1_0 ? 26 : 0), &scale, sizeof(scale));
}
void Source::add_dense(const std::string& name, const std::vector<std::int64_t>& shape) {
    std::size_t count = 1;
    for (auto extent : shape)
        count *= extent;
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i)
        values[i] = std::sin(float(i) * .173f) * .03f;
    const auto payload = ::tyloi::cuda::tensor(values).to(tensor::kBFloat16).contiguous();
    const std::uint32_t rank = std::uint32_t(shape.size());
    const auto header = sizeof(rank) + shape.size() * sizeof(int64_t);
    auto image = std::make_shared<std::vector<std::byte>>(header + payload.nbytes());
    std::memcpy(image->data(), &rank, sizeof(rank));
    std::memcpy(image->data() + sizeof(rank), shape.data(), shape.size() * sizeof(int64_t));
    std::memcpy(image->data() + header, payload.data_ptr(), payload.nbytes());
    images_.emplace(name, image);
    records_.push_back({name, "BF16", "BF16", shape, image->size()});
}
const std::vector<std::filesystem::path>& Source::source_paths() const noexcept {
    static const std::vector<std::filesystem::path> value;
    return value;
}
std::string_view Source::architecture() const noexcept { return "test"; }
const std::unordered_map<std::string, std::string>& Source::metadata() const noexcept { return metadata_; }
const std::vector<tyloi::weights::TensorMetadata>& Source::tensors() const noexcept { return records_; }
const tyloi::weights::TensorMetadata* Source::find_tensor(std::string_view name) const noexcept {
    for (const auto& record : records_)
        if (record.name == name)
            return &record;
    return nullptr;
}
tyloi::weights::Source::TensorReader Source::tensor_reader(std::string_view name) const {
    const auto image = images_.at(std::string(name));
    return [image, reads = read_count_, fail = fail_read_, background = fail_background_, skip = fail_skip_,
            caller = std::this_thread::get_id()](std::uint64_t offset, std::byte* target, std::size_t count) {
        if ((!background->load() || caller != std::this_thread::get_id()) && fail->load()) {
            auto remaining = skip->load();
            while (remaining && !skip->compare_exchange_weak(remaining, remaining - 1)) {
            }
            if (!remaining && fail->exchange(false))
                throw std::runtime_error("fixture single read failure");
        }
        if (offset > image->size() || count > image->size() - offset)
            throw std::out_of_range("GGUF fixture read");
        ++*reads;
        std::memcpy(target, image->data() + offset, count);
    };
}
tyloi::weights::Source::TensorReader Source::mapped_tensor_reader(std::string_view name) const {
    return mapped_ ? tensor_reader(name) : TensorReader{};
}
tyloi::weights::Source::TensorBatchReader Source::tensor_batch_reader(std::string_view name) const {
    if (!batched_)
        return {};
    const auto read = tensor_reader(name);
    return [read, batches = batch_count_, fail = fail_batch_](const std::vector<encoding::ReadSpan>& spans) {
        ++*batches;
        for (const auto& span : spans) {
            read(span.offset, span.destination, span.size);
            if (*fail) {
                *fail = false;
                throw std::runtime_error("fixture batch read failure");
            }
        }
    };
}
void Source::read_range_into(std::string_view name, std::uint64_t offset, std::byte* target, std::size_t count) const {
    tensor_reader(name)(offset, target, count);
}
const std::vector<std::string>& Source::assets() const noexcept {
    static const std::vector<std::string> value;
    return value;
}
bool Source::has_asset(std::string_view) const noexcept { return false; }
std::vector<std::byte> Source::read_asset(std::string_view) const { return {}; }
std::optional<tyloi::ModelGraph> Source::model_graph() const { return {}; }
tensor::DenseTensor Source::decoded(const std::string& name) const {
    const auto& shape = *find_tensor(name)->shape;
    auto result = ::tyloi::cuda::empty(shape, tensor::TensorOptions().dtype(tensor::kFloat32).device(tensor::kCPU));
    const auto columns = shape.back(), rows = result.numel() / columns;
    const auto type = encoding::ggml::quant_type(find_tensor(name)->dtype);
    const auto stride = encoding::ggml::row_bytes(type, columns);
    for (std::int64_t row = 0; row < rows; ++row)
        encoding::ggml::decode_row(type, images_.at(name)->data() + row * stride,
                                   result.data_ptr<float>() + row * columns, columns);
    return result;
}
tensor::DenseTensor input(std::int64_t tokens, std::int64_t routes, bool routed) {
    auto result = ::tyloi::cuda::empty(routed ? std::vector<std::int64_t>{tokens, routes, 256}
                                              : std::vector<std::int64_t>{tokens, 256},
                                       tensor::TensorOptions().dtype(tensor::kFloat32).device(tensor::kCPU));
    for (std::int64_t i = 0; i < result.numel(); ++i)
        result.data_ptr<float>()[i] = std::sin(float(i) * .17f) * .1f;
    return result.to(tensor::kCUDA);
}

tensor::DenseTensor routes(std::int64_t tokens, int rotation) {
    auto result = ::tyloi::cuda::empty({tokens, 3}, tensor::TensorOptions().dtype(tensor::kInt64).device(tensor::kCPU));
    for (std::int64_t i = 0; i < result.numel(); ++i)
        result.data_ptr<std::int64_t>()[i] = (i + rotation) % 3;
    return result.to(tensor::kCUDA);
}

encoding::GgmlQuantizedTensor load(const weights::Source& source, const std::string& name, bool gpu, std::int64_t first,
                                   std::int64_t last, std::int64_t column_first, std::int64_t column_last) {
    return weights::load_gguf(
        source, name, gpu ? tensor::Device(tensor::kCUDA, mfq_current_cuda_device()) : tensor::Device(tensor::kCPU),
        first, last, column_first, column_last);
}

Layer::Layer(const weights::Source& source, const std::string& prefix, bool resident) {
    const auto* gate_record = source.find_tensor(prefix + "gate");
    require(gate_record && gate_record->shape && gate_record->shape->size() == 3,
            "runtime fixture requires a rank-three Gate image");
    const auto& shape = *gate_record->shape;
    experts = shape[0];
    hidden = shape[1];
    width = shape[2];
    owner.begin_load();
    owner.configure(0, {}, false, {});
    auto loader =
        tyloi::weights::Loader(source, owner, {}, {.target = tensor::Device(tensor::kCUDA, mfq_current_cuda_device())});
    gate_up[0] = loader.routed(prefix + "gate", 0, experts, hidden, width, "gate");
    gate_up[1] = loader.routed(prefix + "up", 0, experts, hidden, width, "up");
    down = loader.routed(prefix + "down", 0, experts, width, hidden, "down");
    std::size_t bytes = 0;
    for (const auto& tensor : {gate_up[0], gate_up[1], down}) {
        const auto* bank = weights::expert_images(tensor, tensor.device());
        require(bank && bank->cache, "runtime fixture did not load a public expert image provider");
        if (!cache)
            cache = bank->cache;
        require(cache == bank->cache, "runtime fixture split its routed cache owner");
        bytes += bank->total_bytes();
    }
    cache->resize(resident ? bytes : 0);
    if (resident) {
        std::vector<std::int64_t> selected(static_cast<std::size_t>(experts));
        std::iota(selected.begin(), selected.end(), 0);
        for (const auto& tensor : {gate_up[0], gate_up[1], down}) {
            const auto& bank = *weights::expert_images(tensor, tensor.device());
            auto prepared = cache->prepare(bank, selected, nullptr, true);
            prepared.wait_for_uploads();
            prepared.retire();
        }
        const bool permanent =
            std::ranges::all_of(std::array{gate_up[0], gate_up[1], down}, [](const tensor::Tensor& weight) {
                return weights::expert_images(weight, weight.device())->resident.defined();
            });
        require(permanent || cache->resident_bytes() == bytes, "runtime fixture failed to seed full resident images");
    }
}
const encoding::GgmlQuantizedTensor& Layer::image(int role) const {
    const auto* bank = (role == 2 ? down : gate_up.at(role)).representation<GgmlExpertBank>();
    require(bank != nullptr, "runtime fixture lost its native GGUF operator metadata");
    return bank->image;
}
tensor::DenseTensor Layer::pairs(const tensor::DenseTensor& x, const tensor::DenseTensor& ids, float limit) const {
    const auto project = Executor::current().projector(Executor::current_ffn());
    const auto rows = weights::group_expert_rows(ids, experts);
    const auto g = project.run(gate_up[0], x, rows), u = project.run(gate_up[1], x, rows);
    const auto hidden = gguf_combined_contract_detail::activate(g, u, x.scalar_type(), limit);
    return project.run(down, hidden, rows);
}
tensor::DenseTensor Layer::forward(const tensor::DenseTensor& x, const tensor::DenseTensor& ids,
                                   const tensor::DenseTensor& scores, float limit) const {
    if (x.scalar_type() == tensor::kFloat16) {
        weights::ExpertBatch batch(gate_up, down, tensor::Tensor(ids.to(tensor::kInt32).contiguous()), 0, x.size(0),
                                   ::tyloi::ops::MlpActivation::silu_gated, x.size(0) > 32);
        return ::tyloi::ops::Ffn::combine(
                   ::tyloi::ops::Ffn::routed(tensor::Tensor(x), tensor::Tensor(scores), batch, {.swiglu_limit = limit}),
                   tensor::Tensor(scores), {})
            .dense();
    }
    auto result = ::tyloi::ops::routed_activated_pairs(
        gate_up, down, ids, x,
        [&](const tensor::DenseTensor& g, const tensor::DenseTensor& u) {
            return gguf_combined_contract_detail::activate(g, u, x.scalar_type(), limit);
        },
        0, static_cast<int>(x.size(0)));
    require(result.defined(), "public activated pairs rejected the runtime fixture");
    return moe_weighted_reduce_cuda(result, scores);
}
void check_moe(const tensor::DenseTensor& actual, const Layer& banks, const tensor::DenseTensor& x,
               const tensor::DenseTensor& ids, const tensor::DenseTensor& scores, float limit) {
    const auto expected = moe_weighted_reduce_cuda(banks.pairs(x, ids, limit), scores);
    const auto error = (actual.to(tensor::kFloat32) - expected.to(tensor::kFloat32)).abs().max().item<float>();
    const auto bound = 1e-5f + expected.abs().max().item<float>() * 1e-4f;
    if (!(std::isfinite(error) && error < bound))
        std::cerr << "routed reference rows=" << x.size(0) << " dtype=" << int(x.scalar_type())
                  << " formats=" << int(banks.image(0).type) << ',' << int(banks.image(1).type) << ','
                  << int(banks.image(2).type) << " clamp=" << limit << " error=" << error << " bound=" << bound << '\n';
    require(std::isfinite(error) && error < bound,
            "public FFN changed the historical separate Gate/Up/Down numerical bound");
}

} // namespace tyloi::cuda::test::gguf_runtime_contract
