#pragma once

#include "gguf_combined_contract_test.h"
#include "engine/models/source/hf_source.h"
#include "engine/weights/source/row_residual.h"
#include "engine/weights/encoding/gguf/decode.h"
#include "engine/weights/rows/gguf.h"
#include "engine/backends/cuda/ops/gguf/rotation.h"
#include "engine/weights/moe/ggml_bank.h"
#include "nlohmann/json.hpp"
#include <bit>
#include <numeric>
#include <thread>

namespace tyloi::cuda::test::gguf_runtime_contract {
using gguf_storage_test::require;
using Settings = gguf_combined_contract_detail::Settings;
namespace gg = tyloi::cuda::gguf;
class Source final : public tyloi::ModelSource {
    std::vector<tyloi::TensorMetadata> records_;
    std::map<std::string, std::shared_ptr<std::vector<std::byte>>> images_;
    std::shared_ptr<std::atomic<std::size_t>> read_count_ = std::make_shared<std::atomic<std::size_t>>(0);
    std::shared_ptr<std::atomic<std::size_t>> batch_count_ = std::make_shared<std::atomic<std::size_t>>(0);
    std::shared_ptr<bool> fail_batch_ = std::make_shared<bool>(false);
    std::shared_ptr<std::atomic<bool>> fail_read_ = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<bool>> fail_background_ = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<std::size_t>> fail_skip_ = std::make_shared<std::atomic<std::size_t>>(0);
    std::map<std::string, std::shared_ptr<const tyloi::RowResidualFile>> corrections_;
    bool batched_ = false, mapped_ = false, parallel_ = false;
    std::unordered_map<std::string, std::string> metadata_;

  public:
    bool supports_parallel_tensor_reads() const noexcept override { return parallel_; }
    void enable_parallel_reads() { parallel_ = true; }
    void add_correction(const std::string& name, const std::filesystem::path& path) {
        corrections_[name] = std::make_shared<tyloi::RowResidualFile>(path);
    }
    std::shared_ptr<const tyloi::RowResidualFile> row_residual(std::string_view name) const override {
        const auto found = corrections_.find(std::string(name));
        return found == corrections_.end() ? nullptr : found->second;
    }
    void add_hadamard(const std::string& name, int block = 128, bool identity = false, int salt = 0) {
        const auto* record = find_tensor(name);
        require(record && record->shape && record->shape->size() >= 2, "Hadamard fixture tensor missing");
        std::vector<int> signs;
        if (!identity)
            for (int64_t i = 0; i < record->shape->back(); ++i)
                signs.push_back((i * 17 + i / 7 + salt) % 3 ? -1 : 1);
        auto transforms = metadata_.count("gguf_hadamard") ? nlohmann::json::parse(metadata_.at("gguf_hadamard"))
                                                           : nlohmann::json::object();
        transforms[name] = {{"block_size", block}, {"signs", signs}};
        metadata_["gguf_hadamard"] = transforms.dump();
        metadata_["gguf_requires_hadamard"] = "true";
    }
    std::size_t read_calls() const { return read_count_->load(); }
    void enable_batches() { batched_ = true; }
    void enable_mapping() { mapped_ = true; }
    void fail_next_batch() { *fail_batch_ = true; }
    void fail_next_read(bool background_only = false, std::size_t skip = 0) {
        fail_background_->store(background_only);
        fail_skip_->store(skip);
        fail_read_->store(true);
    }
    void clear_read_failure() { fail_read_->store(false); }
    std::size_t batch_calls() const { return batch_count_->load(); }
    void large_q4_scale(const std::string& name) {
        const std::uint16_t scale = 0x7bff;
        auto& image = *images_.at(name);
        for (std::size_t i = 0; i < image.size(); i += sizeof(block_q4_0))
            std::memcpy(image.data() + i, &scale, sizeof(scale));
    }
    void full_q2_codes(const std::string& name) {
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
    void full_q6_codes(const std::string& name) {
        auto& image = *images_.at(name);
        for (std::size_t i = 0; i < image.size(); ++i)
            image[i] = std::byte(uint8_t(i * 29 + i / 7 + 17));
        const float scales[] = {0.f, 1.f / 1024, -1.f / 512, 1.f / 2048};
        for (std::size_t i = 0; i < image.size(); i += sizeof(block_q6_K)) {
            const auto scale = ggml_fp32_to_fp16(scales[(i / sizeof(block_q6_K)) % 4]);
            std::memcpy(image.data() + i + offsetof(block_q6_K, d), &scale, sizeof(scale));
        }
    }
    void full_iq3_codes(const std::string& name) {
        auto& image = *images_.at(name);
        for (std::size_t i = 0; i < image.size(); ++i)
            image[i] = std::byte(uint8_t(i * 29 + i / 7 + 17));
        const uint16_t scale = 0x3000;
        for (std::size_t i = 0; i < image.size(); i += ggml_type_size(GGML_TYPE_IQ3_S))
            std::memcpy(image.data() + i, &scale, sizeof(scale));
    }
    void full_compact_codes(const std::string& name, ggml_type type) {
        auto& image = *images_.at(name);
        for (std::size_t i = 0; i < image.size(); ++i)
            image[i] = std::byte(uint8_t(i * 29 + i / 7 + 17));
        const uint16_t scale = 0x3000;
        for (std::size_t i = 0; i < image.size(); i += ggml_type_size(type))
            std::memcpy(image.data() + i + (type == GGML_TYPE_PTQ1_0 ? 26 : 0), &scale, sizeof(scale));
    }
    void add(const std::string& name, const std::vector<std::int64_t>& shape, ggml_type type = GGML_TYPE_Q4_0) {
        const auto stride = tyloi::gguf::row_bytes(type, shape.back());
        std::size_t bytes = stride;
        for (std::size_t i = 0; i + 1 < shape.size(); ++i)
            bytes *= shape[i];
        auto image = std::make_shared<std::vector<std::byte>>(bytes);
        for (std::size_t i = 0; i < bytes; ++i)
            (*image)[i] = std::byte((i * 29 + i / 11 + 7) & 63);
        images_.emplace(name, image);
        auto dtype = "GGUF_" + std::string(ggml_type_name(type));
        std::transform(dtype.begin(), dtype.end(), dtype.begin(),
                       [](char c) { return c >= 'a' && c <= 'z' ? char(c - 'a' + 'A') : c; });
        records_.push_back({name, dtype, dtype, shape, bytes});
    }
    void add_dense(const std::string& name, const std::vector<std::int64_t>& shape) {
        std::size_t count = 1;
        for (auto extent : shape)
            count *= extent;
        std::vector<float> values(count);
        for (std::size_t i = 0; i < count; ++i)
            values[i] = std::sin(float(i) * .173f) * .03f;
        const auto payload = ::tyloi::cuda::tensor(values).to(::tyloi::kBFloat16).contiguous();
        const std::uint32_t rank = std::uint32_t(shape.size());
        const auto header = sizeof(rank) + shape.size() * sizeof(int64_t);
        auto image = std::make_shared<std::vector<std::byte>>(header + payload.nbytes());
        std::memcpy(image->data(), &rank, sizeof(rank));
        std::memcpy(image->data() + sizeof(rank), shape.data(), shape.size() * sizeof(int64_t));
        std::memcpy(image->data() + header, payload.data_ptr(), payload.nbytes());
        images_.emplace(name, image);
        records_.push_back({name, "BF16", "BF16", shape, image->size()});
    }
    const std::vector<std::filesystem::path>& source_paths() const noexcept override {
        static const std::vector<std::filesystem::path> value;
        return value;
    }
    std::string_view architecture() const noexcept override { return "test"; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override { return metadata_; }
    const std::vector<tyloi::TensorMetadata>& tensors() const noexcept override { return records_; }
    const tyloi::TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        for (const auto& record : records_)
            if (record.name == name)
                return &record;
        return nullptr;
    }
    TensorReader tensor_reader(std::string_view name) const override {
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
    TensorReader mapped_tensor_reader(std::string_view name) const override {
        return mapped_ ? tensor_reader(name) : TensorReader{};
    }
    TensorBatchReader tensor_batch_reader(std::string_view name) const override {
        if (!batched_)
            return {};
        const auto read = tensor_reader(name);
        return [read, batches = batch_count_, fail = fail_batch_](const std::vector<tyloi::ReadSpan>& spans) {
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
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* target,
                         std::size_t count) const override {
        tensor_reader(name)(offset, target, count);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> value;
        return value;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override { return {}; }
    std::optional<tyloi::ModelGraph> model_graph() const override { return {}; }
    ::tyloi::DenseTensor decoded(const std::string& name) const {
        const auto& shape = *find_tensor(name)->shape;
        auto result =
            ::tyloi::cuda::empty(shape, ::tyloi::TensorOptions().dtype(::tyloi::kFloat32).device(::tyloi::kCPU));
        const auto columns = shape.back(), rows = result.numel() / columns;
        const auto type = tyloi::gguf::quant_type(find_tensor(name)->dtype);
        const auto stride = tyloi::gguf::row_bytes(type, columns);
        for (std::int64_t row = 0; row < rows; ++row)
            tyloi::gguf::decode_row(type, images_.at(name)->data() + row * stride,
                                    result.data_ptr<float>() + row * columns, columns);
        return result;
    }
};

inline ::tyloi::DenseTensor input(std::int64_t tokens, std::int64_t routes, bool routed) {
    auto result = ::tyloi::cuda::empty(routed ? std::vector<std::int64_t>{tokens, routes, 256}
                                              : std::vector<std::int64_t>{tokens, 256},
                                       ::tyloi::TensorOptions().dtype(::tyloi::kFloat32).device(::tyloi::kCPU));
    for (std::int64_t i = 0; i < result.numel(); ++i)
        result.data_ptr<float>()[i] = std::sin(float(i) * .17f) * .1f;
    return result.to(::tyloi::kCUDA);
}

inline ::tyloi::DenseTensor routes(std::int64_t tokens, int rotation) {
    auto result =
        ::tyloi::cuda::empty({tokens, 3}, ::tyloi::TensorOptions().dtype(::tyloi::kInt64).device(::tyloi::kCPU));
    for (std::int64_t i = 0; i < result.numel(); ++i)
        result.data_ptr<std::int64_t>()[i] = (i + rotation) % 3;
    return result.to(::tyloi::kCUDA);
}

inline GgmlQuantizedTensor load(const source::Source& source, const std::string& name, bool gpu = true,
                                std::int64_t first = 0, std::int64_t last = -1, std::int64_t column_first = 0,
                                std::int64_t column_last = -1) {
    return weights::load_gguf(source, name, gpu ? Device(kCUDA, mfq_current_cuda_device()) : Device(kCPU), first, last,
                              column_first, column_last);
}

struct Layer {
    weights::Cache owner;
    std::array<Tensor, 2> gate_up;
    Tensor down;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::int64_t experts = 0, width = 0, hidden = 0;
    Layer(const source::Source& source, const std::string& prefix = {}, bool resident = false,
          const std::array<std::string, 3>& names = {"gate", "up", "down"}) {
        const auto* gate_record = source.find_tensor(prefix + names[0]);
        require(gate_record && gate_record->shape && gate_record->shape->size() == 3,
                "runtime fixture requires a rank-three Gate image");
        const auto& shape = *gate_record->shape;
        experts = shape[0];
        hidden = shape[1];
        width = shape[2];
        owner.begin_load();
        owner.configure(0, {}, false, {});
        auto loader = owner.loader(source, {}, {.target = Device(kCUDA, mfq_current_cuda_device())});
        gate_up[0] = loader.routed(prefix + names[0], 0, experts, hidden, width, "gate");
        gate_up[1] = loader.routed(prefix + names[1], 0, experts, hidden, width, "up");
        down = loader.routed(prefix + names[2], 0, experts, width, hidden, "down");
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
                std::ranges::all_of(std::array{gate_up[0], gate_up[1], down}, [](const Tensor& weight) {
                    return weights::expert_images(weight, weight.device())->resident.defined();
                });
            require(permanent || cache->resident_bytes() == bytes,
                    "runtime fixture failed to seed full resident images");
        }
    }
    const GgmlQuantizedTensor& image(int role) const {
        const auto* bank = (role == 2 ? down : gate_up.at(role)).representation<GgmlExpertBank>();
        require(bank != nullptr, "runtime fixture lost its native GGUF operator metadata");
        return bank->image;
    }
    DenseTensor pairs(const DenseTensor& x, const DenseTensor& ids, float limit) const {
        const auto project = Executor::current().projector(Executor::current_ffn());
        const auto rows = weights::group_expert_rows(ids, experts);
        const auto g = project.run(gate_up[0], x, rows), u = project.run(gate_up[1], x, rows);
        const auto hidden = gguf_combined_contract_detail::Layer::activate(g, u, x.scalar_type(), limit);
        return project.run(down, hidden, rows);
    }
    DenseTensor forward(const DenseTensor& x, const DenseTensor& ids, const DenseTensor& scores,
                        float limit = 0) const {
        if (x.scalar_type() == kFloat16) {
            weights::ExpertBatch batch(gate_up, down, Tensor(ids.to(kInt32).contiguous()), 0, x.size(0),
                                       ::tyloi::ops::MlpActivation::silu_gated, x.size(0) > 32);
            return ::tyloi::ops::Ffn::combine(
                       ::tyloi::ops::Ffn::routed(Tensor(x), Tensor(scores), batch, {.swiglu_limit = limit}),
                       Tensor(scores), {})
                .dense();
        }
        auto result = ::tyloi::ops::routed_activated_pairs(
            gate_up, down, ids, x,
            [&](const DenseTensor& g, const DenseTensor& u) {
                return gguf_combined_contract_detail::Layer::activate(g, u, x.scalar_type(), limit);
            },
            0, static_cast<int>(x.size(0)));
        require(result.defined(), "public activated pairs rejected the runtime fixture");
        return moe_weighted_reduce_cuda(result, scores);
    }
};
inline void check_moe(const DenseTensor& actual, const Layer& banks, const DenseTensor& x, const DenseTensor& ids,
                      const DenseTensor& scores, float limit = 0) {
    const auto expected = moe_weighted_reduce_cuda(banks.pairs(x, ids, limit), scores);
    const auto error = (actual.to(kFloat32) - expected.to(kFloat32)).abs().max().item<float>();
    const auto bound = 1e-5f + expected.abs().max().item<float>() * 1e-4f;
    if (!(std::isfinite(error) && error < bound))
        std::cerr << "routed reference rows=" << x.size(0) << " dtype=" << int(x.scalar_type())
                  << " formats=" << int(banks.image(0).type) << ',' << int(banks.image(1).type) << ','
                  << int(banks.image(2).type) << " clamp=" << limit << " error=" << error << " bound=" << bound << '\n';
    require(std::isfinite(error) && error < bound,
            "public FFN changed the historical separate Gate/Up/Down numerical bound");
}

} // namespace tyloi::cuda::test::gguf_runtime_contract
