#include "engine/backends/metal/executor/executor.h"
#include "engine/backends/metal/native/stream.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/projection/projection.h"
#include "engine/backends/metal/ops/moe.h"
#include "engine/ops/ops.h"
#include "engine/ops/ffn.h"
#include "engine/ops/ple.h"
#include "engine/ops/residual.h"
#include "engine/models/qwen4/model.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/session/snapshot.h"
#include "engine/state/session/sessions.h"
#include "engine/state/session/cache.h"
#include "engine/config.h"
#include "engine/budget.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "engine/residency.h"
#include "engine/weights/loader.h"
#include "backends/metal/storage/mlx/mlx_affine_expert_cache.h"
#include "engine/tensor/encoding/mx/affine.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/weights/memory.h"
#include "engine/weights/moe/spec.h"
#include "engine/weights/tables/rows.h"
#include "engine/tensor/encoding/fp8/channel.h"
#include "ggml-quants.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <future>
#include <iostream>
#include <map>
#include <numeric>
#include <thread>

namespace {
namespace mx = mlx::core;
using namespace tyloi;
const tyloi::tensor::Device device{tyloi::tensor::DeviceType::metal};

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class Source final : public weights::Source {
  public:
    std::vector<weights::TensorMetadata> records;
    std::map<std::string, ggml_type> formats;
    std::map<std::string, std::shared_ptr<std::vector<std::byte>>> images;
    std::shared_ptr<std::atomic<std::size_t>> read_bytes = std::make_shared<std::atomic<std::size_t>>(0);

    std::shared_ptr<std::atomic<std::size_t>> background_reads = std::make_shared<std::atomic<std::size_t>>(0);
    std::shared_ptr<std::atomic<std::size_t>> mapped_reads = std::make_shared<std::atomic<std::size_t>>(0);
    std::shared_ptr<std::atomic<bool>> fail_read = std::make_shared<std::atomic<bool>>(false);
    std::thread::id caller = std::this_thread::get_id();

    void add(const std::string& name, std::vector<std::int64_t> shape, const std::vector<float>& values,
             ggml_type type = GGML_TYPE_Q8_0) {
        const auto width = shape.back();
        const auto rows = values.size() / width;
        const auto stride = ggml_row_size(type, width);
        auto bytes = std::make_shared<std::vector<std::byte>>(rows * stride);
        const auto* traits = ggml_get_type_traits(type);
        if (!traits->from_float_ref || !traits->to_float)
            throw std::invalid_argument("unsupported fixture quantization");
        for (std::size_t row = 0; row < rows; ++row)
            traits->from_float_ref(values.data() + row * width, bytes->data() + row * stride, width);
        std::string dtype;
        switch (type) {
        case GGML_TYPE_Q8_0:
            dtype = "GGUF_Q8_0";
            break;
        case GGML_TYPE_IQ4_XS:
            dtype = "GGUF_IQ4_XS";
            break;
        case GGML_TYPE_Q4_K:
            dtype = "GGUF_Q4_K";
            break;
        case GGML_TYPE_Q5_K:
            dtype = "GGUF_Q5_K";
            break;
        case GGML_TYPE_Q6_K:
            dtype = "GGUF_Q6_K";
            break;
        default:
            throw std::invalid_argument("unexpected fixture dtype");
        }
        formats.emplace(name, type);
        records.push_back({name, dtype, dtype, std::move(shape), bytes->size()});
        images.emplace(name, std::move(bytes));
    }
    std::vector<float> decoded(const std::string& name) const {
        const auto& shape = *find_tensor(name)->shape;
        const auto width = shape.back();
        const auto& bytes = *images.at(name);
        const auto type = formats.at(name);
        const auto stride = ggml_row_size(type, width);
        std::vector<float> result(bytes.size() / stride * width);
        for (std::size_t row = 0; row < bytes.size() / stride; ++row)
            ggml_get_type_traits(type)->to_float(bytes.data() + row * stride, result.data() + row * width, width);
        return result;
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
        for (const auto& entry : records)
            if (entry.name == name)
                return &entry;
        return nullptr;
    }
    TensorReader tensor_reader(std::string_view name) const override {
        return [bytes = images.at(std::string(name)), count = read_bytes, background = background_reads,
                fail = fail_read, caller = caller](std::uint64_t offset, std::byte* out, std::size_t size) {
            if (fail->exchange(false))
                throw std::runtime_error("fixture row read failed");
            if (offset > bytes->size() || size > bytes->size() - offset)
                throw std::out_of_range("weight bridge fixture read");
            std::memcpy(out, bytes->data() + offset, size);
            *count += size;
            if (std::this_thread::get_id() != caller)
                ++*background;
        };
    }
    TensorBatchReader tensor_batch_reader(std::string_view name) const override {
        return [read = tensor_reader(name)](const std::vector<tyloi::encoding::ReadSpan>& spans) {
            for (const auto& span : spans)
                read(span.offset, span.destination, span.size);
        };
    }
    TensorReader mapped_tensor_reader(std::string_view name) const override {
        return
            [read = tensor_reader(name), count = mapped_reads](std::uint64_t offset, std::byte* out, std::size_t size) {
                ++*count;
                read(offset, out, size);
            };
    }
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* out, std::size_t size) const override {
        tensor_reader(name)(offset, out, size);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> empty;
        return empty;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override { return {}; }
};

std::vector<float> values(std::size_t count, float phase) {
    std::vector<float> result(count);
    for (std::size_t i = 0; i < count; ++i)
        result[i] = .1f * std::sin(float(i) * .17f + phase);
    return result;
}

void compare(const tyloi::tensor::Tensor& tensor, const std::vector<float>& expected, float tolerance,
             const char* message) {
    auto actual = mx::contiguous(mx::astype(metal::as_array(tensor), mx::float32));
    actual.eval();
    require(actual.size() == expected.size(), "weight bridge output size differs");
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (!std::isfinite(actual.data<float>()[i]) ||
            std::abs(actual.data<float>()[i] - expected[i]) > tolerance * (1.f + std::abs(expected[i])))
            throw std::runtime_error(message);
}

void rows() {
    constexpr int width = 64, shard_rows = 5;
    Source source;
    source.add("first", {shard_rows, width}, values(shard_rows * width, .2f));
    source.add("second", {3, width}, values(3 * width, 1.2f));
    Residency owner;
    const auto loader = weights::Loader(source, owner, {}, {.target = device});
    auto first = loader.rows("first"), second = loader.rows("second");
    require(source.read_bytes->load() == 0, "row loading read the full table");
    auto row_source = weights::RowReader::source({first, second}, shard_rows);
    weights::RowReader reader(row_source);
    auto stage = reader.stage({1, 4}, device);
    const auto output_alias = stage->output();
    auto decoded = source.decoded("first"), tail = source.decoded("second");
    decoded.insert(decoded.end(), tail.begin(), tail.end());
    auto check = [&](const std::vector<std::int64_t>& ids) {
        stage->upload(ids, {1, 4});
        stage->decode();
        std::vector<float> expected;
        for (auto id : ids)
            expected.insert(expected.end(), decoded.begin() + id * width, decoded.begin() + (id + 1) * width);
        compare(output_alias, expected, 1e-4f, "GGUF row stage returned wrong shard/order or stale alias");
    };
    require(reader.prefetch({7, 1, 7, 5}, {1, 4}, false), "Metal sparse row prefetch declined");
    check({7, 1, 7, 5});
    require(source.background_reads->load() > 0, "Metal prefetch read on the caller thread");
    require(source.mapped_reads->load() > 0, "Metal row loading ignored the mapped read policy");
    const auto bytes = source.read_bytes->load();
    require(bytes == 3 * ggml_row_size(GGML_TYPE_Q8_0, width), "row stage did not deduplicate sparse reads");
    check({5, 7, 1, 1});
    require(source.read_bytes->load() == bytes, "repeated row stage missed the prefix row cache");
    weights::RowPrefetchGroup group;
    require(reader.prefetch({0, 2, 3, 6}, {1, 4}, false, &group), "grouped Metal prefetch declined");
    bool replacement = false;
    try {
        reader.prefetch({1, 2, 3, 6}, {1, 4}, false, &group);
    } catch (const std::logic_error&) {
        replacement = true;
    }
    require(replacement, "row prefetch replaced an unsubmitted group");
    require(group.submit() == 1, "row prefetch group lost its read");
    check({0, 2, 3, 6});
    require(reader.prefetch({0, 2, 3, 6}, {1, 4}, false), "Metal row re-prefetch declined");
    check({6, 3, 2, 0});
    require(reader.prefetch({0, 1, 2, 8}, {1, 4}, false), "invalid row job was not queued");
    bool async_invalid = false;
    try {
        reader.collect({0, 1, 2, 8}, {1, 4}, device);
    } catch (const std::out_of_range&) {
        async_invalid = true;
    }
    require(async_invalid, "row prefetch lost an asynchronous read failure");
    check({7, 1, 7, 5});
    bool invalid = false;
    try {
        stage->upload({0, 1, 2, 8}, {1, 4});
    } catch (const std::out_of_range&) {
        invalid = true;
    }
    require(invalid, "row stage accepted a row outside the final shard");

    weights::GgufRows shared(source, "first", true);
    const auto stride = ggml_row_size(GGML_TYPE_Q8_0, width);
    const auto read = [&] {
        const std::vector<std::int64_t> ids{4, 1, 3, 0, 4, 2};
        std::vector<std::byte> output(ids.size() * stride);
        std::vector<tyloi::encoding::ReadSpan> spans;
        for (std::size_t i = 0; i < ids.size(); ++i)
            spans.push_back({std::uint64_t(ids[i]) * stride, output.data() + i * stride, stride});
        shared.read_rows(spans);
        for (std::size_t i = 0; i < ids.size(); ++i)
            require(std::memcmp(output.data() + i * stride, source.images.at("first")->data() + ids[i] * stride,
                                stride) == 0,
                    "concurrent sparse rows changed ordering or duplicate data");
    };
    auto concurrent = std::async(std::launch::async, read);
    read();
    concurrent.get();

    Residency retry_owner;
    const auto retry_loader = weights::Loader(source, retry_owner, {}, {.target = device});
    weights::RowReader retry(
        weights::RowReader::source({retry_loader.rows("first"), retry_loader.rows("second")}, shard_rows));
    *source.fail_read = true;
    require(retry.prefetch({0, 5}, {1, 2}, false), "parallel shard prefetch declined");
    bool failed_read = false;
    try {
        (void)retry.collect({0, 5}, {1, 2}, device);
    } catch (const std::runtime_error& error) {
        failed_read = std::string(error.what()) == "fixture row read failed";
    }
    require(failed_read, "parallel shard read lost its I/O failure");
    std::vector<float> expected(decoded.begin(), decoded.begin() + width);
    expected.insert(expected.end(), decoded.begin() + shard_rows * width, decoded.begin() + (shard_rows + 1) * width);
    compare(retry.collect({0, 5}, {1, 2}, device), expected, 1e-4f, "parallel shard retry returned partial data");
}

void quantized_row_windows() {
    constexpr int width = 256, shard_rows = 67;
    Source source;
    source.add("first", {shard_rows, width}, values(shard_rows * width, .2f), GGML_TYPE_Q6_K);
    source.add("second", {7, width}, values(7 * width, 1.2f), GGML_TYPE_Q6_K);
    Residency owner;
    const auto loader = weights::Loader(source, owner, {}, {.target = device});
    weights::RowReader reader(weights::RowReader::source({loader.rows("first"), loader.rows("second")}, shard_rows));
    auto decoded = source.decoded("first"), tail = source.decoded("second");
    decoded.insert(decoded.end(), tail.begin(), tail.end());
    for (const int count : {63, 64, 65, 128}) {
        std::vector<std::int64_t> ids;
        std::vector<float> expected;
        for (int i = 0; i < count; ++i) {
            const auto id = (i * 17 + 3) % (shard_rows + 7);
            ids.push_back(id);
            expected.insert(expected.end(), decoded.begin() + id * width, decoded.begin() + (id + 1) * width);
        }
        require(reader.prefetch(ids, {1, count}, false), "quantized row window prefetch declined");
        compare(reader.collect(ids, {1, count}, device), expected, 1e-4f,
                "quantized row window changed decoding or shard order");
        auto stage = reader.stage({1, count}, device);
        const auto alias = stage->output();
        stage->upload(ids, {1, count});
        stage->decode();
        compare(alias, expected, 1e-4f, "quantized row window lost its stage alias");
    }
}

void readout_attention() {
    constexpr int width = 64, heads = 2, tokens = 4;
    const auto qdata = values(heads * tokens * width, .2f), kdata = values(tokens * width, .7f),
               vdata = values(tokens * width, 1.1f);
    const auto q = metal::tensor(mx::array(qdata.data(), {1, heads, tokens, width}));
    const auto k = metal::tensor(mx::array(kdata.data(), {1, 1, tokens, width}));
    const auto v = metal::tensor(mx::array(vdata.data(), {1, 1, tokens, width}));
    const auto positions = metal::tensor(mx::arange(tokens, mx::int32));
    const auto scale = 1.0 / std::sqrt(double(width));
    const auto expected = [&](int first, int count, int prefix) {
        std::vector<float> output(heads * count * width);
        for (int h = 0; h < heads; ++h)
            for (int row = first; row < first + count; ++row) {
                const auto end = prefix ? (row < prefix ? prefix : tokens) : row + 1;
                std::vector<double> scores(end);
                double sum = 0;
                for (int j = 0; j < end; ++j) {
                    double dot = 0;
                    for (int d = 0; d < width; ++d)
                        dot += qdata[(h * tokens + row) * width + d] * kdata[j * width + d];
                    sum += scores[j] = std::exp(dot * scale);
                }
                for (int d = 0; d < width; ++d)
                    for (int j = 0; j < end; ++j)
                        output[(h * count + row - first) * width + d] += float(scores[j] / sum * vdata[j * width + d]);
            }
        return output;
    };
    state::KvView cache;
    cache.visible_key = k;
    cache.visible_value = v;
    ops::AttentionInput input{q, k, v, positions, positions};
    const ops::AttentionConfig config{false, false, 0, scale};
    for (const int prefix : {3, 4}) {
        input.bidirectional_prefix = prefix;
        compare(ops::attention(input, cache, config).value, expected(0, tokens, prefix), 2e-4f,
                "bidirectional state/readout mask differs from CPU attention");
    }
    const auto last_q = ops::slice(q, 2, 3, 4), last_k = ops::slice(k, 2, 3, 4), last_v = ops::slice(v, 2, 3, 4),
               last_pos = ops::slice(positions, 0, 3, 4);
    ops::AttentionInput cached{last_q, last_k, last_v, last_pos, last_pos};
    cached.cache_position = 3;
    cached.bidirectional_prefix = 3;
    compare(ops::attention(cached, cache, config).value, expected(3, 1, 3), 2e-4f,
            "cached decision readout differs from CPU attention");
    cached.bidirectional_prefix = 2;
    bool invalid = false;
    try {
        (void)ops::attention(cached, cache, config);
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    require(invalid, "decision readout accepted a prefix unrelated to its cache");
    input.bidirectional_prefix = 0;
    input.sequential_kv = true;
    compare(ops::attention(input, cache, config).value, expected(0, tokens, 0), 2e-4f,
            "sequential prefill fast path differs from CPU causal attention");
}

void stream_dependencies(metal::Executor& executor) {
    const auto main = mx::default_stream(mx::Device::gpu), other = mx::new_stream(mx::Device::gpu);
    auto source = mx::ones({128}, mx::float32, main);
    source.eval();
    auto branch = mx::add(source, mx::array(2.f), other);
    auto result = metal::tensor(mx::add(branch, source, main));
    const std::vector outputs{metal::as_array(result), branch};
    std::vector<mx::Stream> streams;
    const auto retained = metal::backings(std::span<const mx::array>(outputs), &streams);
    require(!retained.empty(), "lazy graph lost its allocated input backing");
    require(std::find(streams.begin(), streams.end(), main) != streams.end() &&
                std::find(streams.begin(), streams.end(), other) != streams.end(),
            "lazy graph lost an upstream execution stream");
    const auto submitted = metal::tensor(branch);
    executor.submit(std::span<const tyloi::tensor::Tensor>(&submitted, 1));
    // State submission can repeat a root scheduled on a different stream.
    const std::array repeated{submitted, submitted};
    executor.submit(repeated);
    executor.submit(std::span<const tyloi::tensor::Tensor>(&result, 1));
    executor.drain();
    compare(result, std::vector<float>(128, 4.f), 1e-6f, "cross-stream shared graph result differs");
    auto external = mx::add(source, mx::array(7.f), other);
    mx::async_eval({external});
    streams.clear();
    const std::array scheduled{external};
    (void)metal::backings(std::span<const mx::array>(scheduled), &streams);
    require(external.is_available() || std::find(streams.begin(), streams.end(), other) != streams.end(),
            "scheduled graph lost its completion stream");
    const auto external_tensor = metal::tensor(std::move(external));
    executor.submit(std::span<const tyloi::tensor::Tensor>(&external_tensor, 1));
    executor.drain();
    compare(external_tensor, std::vector<float>(128, 8.f), 1e-6f, "scheduled cross-stream state differs");
}

void predictor_workspace(metal::Executor& target) {
    struct Sessions final : state::Sessions {
        bool persistent_prefix_enabled() const noexcept override { return false; }
        state::SessionRestore restore_matching(models::State&, const RestoreSnapshot&, models::Mtp*, const std::string&,
                                               const std::vector<std::int64_t>&, std::size_t, const std::string&,
                                               const std::function<void()>&,
                                               std::span<const tyloi::MediaSpan>) override {
            return {};
        }
        void store(const std::string&, TextSessionState) override {}
        engine::SessionResult control(const engine::SessionCommand&) override { return {}; }
        std::vector<std::pair<std::string, double>> metrics() const override { return {}; }
        std::map<int, std::size_t> device_hot_bytes() const override { return {}; }
        std::uint64_t trim_hot(std::uint64_t) override { return 0; }
        void reserve_ram(std::uint64_t) override {}
    };
    static_assert(!std::is_abstract_v<Sessions>);
    Sessions sessions;
    weights::Memory ledger;
    auto& cache = target.residency();
    cache.begin_load();
    engine::Budget budget(target, ledger, sessions, device);
    target.bind_budget(&budget);
    auto stream = std::make_shared<metal::Stream>(mx::new_stream(mx::Device::gpu));
    metal::Executor predictor(stream);
    {
        auto scope = predictor.enter();
        const std::array growth{std::pair{device, std::size_t(4096)}};
        budget.reserve_graph(growth);
        require(&metal::Executor::current() == &predictor, "graph admission lost the predictor executor");
        weights::Loan loan(cache, 4096);
        loan.transfer_to_current();
        require(loan.transfer_bytes() == 0, "Metal workspace transfer unexpectedly copied storage");
        require(&metal::Executor::current() == &predictor, "workspace loan lost the predictor executor");
        const auto output = metal::tensor(mx::full({128}, 3.f));
        predictor.submit(std::span<const tyloi::tensor::Tensor>(&output, 1));
        loan.finish();
        predictor.drain();
        compare(output, std::vector<float>(128, 3.f), 1e-6f, "predictor workspace output differs");
    }
    require(&metal::Executor::current() == &target, "predictor scope did not restore the target executor");
    cache.retire();
    require(cache.empty(), "retired residency kept expert groups");
    cache.begin_load();
    target.bind_budget(nullptr);
    budget.unbind();
}

void predictor_readout() {
    models::qwen4::Predictor predictor;
    predictor.config.variant = models::qwen4::Variant::preview;
    predictor.config.vocab = 7;
    std::vector<float> matrix(3 * 16);
    for (std::size_t i = 0; i < matrix.size(); ++i)
        matrix[i] = float(int(i % 7) - 3) / 16;
    predictor.draft_output = metal::tensor(mx::array(matrix.data(), {3, 16}));
    predictor.draft_token_ids = metal::tensor(mx::array({1, 3, 5}, mx::int64));
    std::vector<float> input(2 * 16);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = float(int(i % 5) - 2) / 8;
    auto hidden = metal::tensor(mx::array(input.data(), {1, 2, 16}));
    auto logits = metal::as_array(predictor.logits(hidden));
    metal::eval(logits);
    for (int row = 0; row < 2; ++row)
        for (int token = 0; token < 7; ++token) {
            const auto actual = logits.data<float>()[row * 7 + token];
            if (token % 2 == 0) {
                require(std::isinf(actual) && actual < 0, "predictor readout exposed an unmapped token");
            } else {
                float expected = 0;
                for (int column = 0; column < 16; ++column)
                    expected += input[row * 16 + column] * matrix[(token / 2) * 16 + column];
                if (std::abs(actual - expected) >= 1e-5f || !std::isfinite(actual)) {
                    std::cerr << "predictor readout row=" << row << " token=" << token << " actual=" << actual
                              << " expected=" << expected << '\n';
                    throw std::runtime_error("predictor readout remapped a token incorrectly");
                }
            }
        }
}

void prefix_accounting() {
    engine::PrefixCacheConfig prefix;
    prefix.hot_bytes = 1 << 20;
    prefix.disk_bytes = 0;
    engine::SessionCache cache(engine::SessionCacheConfig{}, prefix, {}, true, 0, true);
    auto retained = metal::tensor(mx::ones({1, 128}, mx::float32));
    auto backing = metal::as_array(retained);
    metal::eval(backing);
    for (std::int64_t token : {1, 2}) {
        TextSessionState saved;
        saved.tokens = {token};
        saved.cache_pos = 1;
        auto& blocks = saved.payload.emplace<std::vector<HybridBlockSessionState>>();
        auto& block = blocks.emplace_back();
        block.kind = HybridBlockSessionStateKind::Recurrent;
        block.convolution = retained;
        block.recurrent = retained;
        saved.mtp.emplace();
        saved.mtp->last_target_hidden = ops::copy(retained, tyloi::tensor::Device(tyloi::tensor::kCPU));
        saved.bytes = 3 * retained.nbytes();
        cache.store("", std::move(saved));
    }
    const auto bytes = cache.device_hot_bytes();
    require(bytes.size() == 1 && bytes.at(0) == retained.backing_nbytes(),
            "Metal prefix accounting omitted a backing, counted an alias twice or included CPU storage");
}

void mixed_concatenation() {
    const auto original = mx::reshape(mx::array({1.00395f, -2.015f, .125f, 4.004f, -5.5f, 6.0625f}), {1, 2, 3});
    for (auto first : {mx::float16, mx::bfloat16, mx::float32})
        for (auto second : {mx::float16, mx::bfloat16, mx::float32}) {
            auto left = mx::astype(original, first);
            auto right = mx::astype(original * mx::array(1.25f), second);
            for (const auto target : {device, tyloi::tensor::Device(tyloi::tensor::kCPU)}) {
                std::array<tyloi::tensor::Tensor, 2> values{ops::copy(metal::tensor(left), target),
                                                            ops::copy(metal::tensor(right), target)};
                auto actual = ops::cat(values, 1);
                auto reference =
                    mx::contiguous(mx::astype(mx::concatenate({left, mx::astype(right, first)}, 1), mx::float32));
                metal::eval({reference});
                require(actual.scalar_type() == values.front().scalar_type() && actual.size(1) == 4,
                        "mixed concatenation did not preserve the first tensor's dtype");
                compare(ops::copy(actual, device),
                        std::vector<float>(reference.data<float>(), reference.data<float>() + reference.size()), 1e-6f,
                        "mixed concatenation changed values or row order");
            }
        }
}

void target_capture() {
    for (int groups : {1, 2, 3, 4})
        for (auto dtype : {mx::float16, mx::bfloat16, mx::float32}) {
            constexpr int batch = 2, tokens = 7, hidden = 19;
            const int channels = groups * hidden;
            auto source = mx::astype(mx::reshape(mx::sin(mx::arange(batch * tokens * 2 * channels, mx::float32)),
                                                 {batch, tokens * 2, channels}),
                                     dtype);
            auto view = mx::slice(source, {0, 0, 0}, {batch, tokens * 2, channels}, {1, 2, 1});
            auto host = mx::contiguous(mx::astype(view, mx::float32));
            metal::eval({host});
            std::vector<float> expected(batch * tokens * hidden);
            for (int row = 0; row < batch * tokens; ++row)
                for (int h = 0; h < hidden; ++h) {
                    float sum = 0;
                    for (int group = 0; group < groups; ++group)
                        sum += host.data<float>()[(row * groups + group) * hidden + h];
                    expected[row * hidden + h] = sum / groups;
                }
            for (auto output : {tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16, tyloi::tensor::kFloat32}) {
                auto actual = ops::mean_groups(metal::tensor(view), groups, output);
                auto oracle = mx::contiguous(
                    mx::astype(mx::astype(mx::array(expected.data(), {batch, tokens, hidden}), metal::dtype(output)),
                               mx::float32));
                metal::eval({oracle});
                require(actual.scalar_type() == output, "grouped mean changed the requested dtype");
                compare(actual, std::vector<float>(oracle.data<float>(), oracle.data<float>() + oracle.size()), 1e-6f,
                        "grouped mean differs from CPU accumulation");
            }
            const std::array<std::int64_t, 2> layers{1, 3};
            models::TargetTaps taps(layers, groups, device);
            taps.capture(0, {});
            taps.capture(1, metal::tensor(view));
            taps.capture(3, metal::tensor(view));
            auto captured = taps.finish({});
            require(captured.scalar_type() == tyloi::tensor::kFloat32 && captured.size(2) == hidden * 2,
                    "target capture changed feature dtype or width");
            compare(ops::slice(captured, 2, hidden, hidden * 2), expected, 1e-6f,
                    "target capture changed stream order or strided inputs");
        }
    bool rejected = false;
    try {
        (void)ops::mean_groups(metal::tensor(mx::zeros({1, 2, 5})), 2);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "grouped mean accepted an incomplete stream");
}

void preparation() {
    constexpr int width = 256, streams = 4, channels = width * streams;
    const auto make = [](mx::Shape shape, float phase, mx::Dtype dtype = mx::float32) {
        const auto count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
        const auto data = values(count, phase);
        return metal::tensor(mx::astype(mx::array(data.data(), shape), dtype));
    };
    ops::PleWeights w{make({channels, width}, .1f), make({width, width}, .2f), make({channels}, .3f),
                      make({channels}, .4f),        make({channels}, .5f),     make({channels, 2}, .6f)};
    metal::MlxKernelPreparation preparation(8, 8);
    ops::prepare_ple(w, width, streams, 2, 1e-6);
    ops::Residual residual(
        {make({channels}, .2f), make({32, channels}, .3f), make({channels, 32}, .4f), make({streams, channels}, .5f)},
        {width, streams, 1e-6, false, device});
    require(preparation.size() > 0, "PLE/residual load preparation collected no kernels");
    preparation.finish();
    for (const auto dtype : {mx::float16, mx::bfloat16, mx::float32}) {
        const auto input = make({1, 8, channels}, .6f, dtype);
        const auto embedding = make({1, 8, width}, .7f, mx::float16);
        tyloi::tensor::Tensor unused, history;
        auto full = ops::ple(input, embedding, w, unused, false, width, streams, 2, 1e-6);
        std::vector<tyloi::tensor::Tensor> steps;
        for (int i = 0; i < 8; ++i)
            steps.push_back(ops::ple(ops::slice(input, 1, i, i + 1), ops::slice(embedding, 1, i, i + 1), w, history,
                                     true, width, streams, 2, 1e-6));
        auto expected = mx::astype(metal::as_array(full), mx::float32);
        expected.eval();
        compare(ops::cat(steps, 1),
                std::vector<float>(expected.data<float>(), expected.data<float>() + expected.size()), .004f,
                "prepared PLE incremental history differs from full convolution");
        auto mix = residual.pre(input);
        auto fused = residual.pre_after(mix.mixed, mix.residual, mix.gate);
        auto separate = residual.pre(residual.post(mix.mixed, mix.residual, mix.gate));
        expected = mx::astype(metal::as_array(separate.mixed), mx::float32);
        expected.eval();
        compare(fused.mixed, std::vector<float>(expected.data<float>(), expected.data<float>() + expected.size()),
                .004f, "prepared residual fusion changed the mixed branch");
    }
}

void ple_requests(bool quantized) {
    using namespace models::qwen4;
    constexpr int width = 256, streams = 4, channels = width * streams;
    const auto make = [](mx::Shape shape, float phase) {
        const auto count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
        const auto data = values(count, phase);
        return metal::tensor(mx::array(data.data(), shape));
    };
    const int embedding_width = quantized ? 2 * width : width;
    ops::PleWeights w{make({channels, embedding_width}, .1f),
                      make({width, embedding_width}, .2f),
                      make({channels}, .3f),
                      make({channels}, .4f),
                      make({channels}, .5f),
                      make({channels, 2}, .6f)};
    Source source;
    Residency owner;
    source.add("ple", {32, width}, values(32 * width, .8f), GGML_TYPE_Q6_K);
    const auto loader = weights::Loader(source, owner, {}, {.target = device});
    auto table = quantized ? loader.rows("ple") : make({32, width / 2}, .8f);
    NgramEmbedding embedding({table}, 32, embedding_width / 2, 3, 1, 0, {3, 5, 7}, {0, 16}, {16, 16});
    Ple model(std::move(embedding), w, width, streams, 2, 1e-6);
    const auto ids = [](std::initializer_list<std::int64_t> tokens) {
        const std::vector<std::int64_t> host(tokens);
        return ops::reshape(ops::tensor(host, tyloi::tensor::Device(tyloi::tensor::kCPU)), {1, -1});
    };
    const auto compare_tensor = [&](const tyloi::tensor::Tensor& actual, const tyloi::tensor::Tensor& reference,
                                    const char* message) {
        auto expected = mx::astype(metal::as_array(reference), mx::float32);
        expected.eval();
        compare(actual, std::vector<float>(expected.data<float>(), expected.data<float>() + expected.size()), .006f,
                message);
    };
    std::array<Ple::State, 4> state;
    const auto seed = make({1, 3, channels}, .2f), host = ids({1, 2, 3});
    const auto device_ids = ops::copy(host, device);
    for (auto& lane : state)
        (void)model.forward(lane, seed, device_ids, true, 0, host, 0);
    const auto long_input = make({1, 4, channels}, .7f), short_input = make({1, 2, channels}, .9f);
    const auto long_ids = ids({4, 5, 6, 7}), short_ids = ids({8, 9});
    const std::array rows{Ple::BatchRow{&state[0], long_input, ops::copy(long_ids, device), long_ids, 1, 3},
                          Ple::BatchRow{&state[1], short_input, ops::copy(short_ids, device), short_ids, 1, 3}};
    auto batched = model.forward_batch(rows);
    auto first = model.forward(state[2], rows[0].input, rows[0].ids, true, 1, long_ids, 3);
    auto second = model.forward(state[3], rows[1].input, rows[1].ids, true, 1, short_ids, 3);
    compare_tensor(batched[0], first, "batched PLE changed the long request");
    compare_tensor(batched[1], second, "batched PLE changed the short request");
    model.rollback(state[0], 5);
    model.rollback(state[2], 5);
    model.rollback(state[1], 4);
    model.rollback(state[3], 4);
    for (std::size_t i = 0; i < 2; ++i) {
        compare_tensor(state[i].conv, state[i + 2].conv, "batched PLE retained the wrong convolution prefix");
        require(model.session_context(state[i]).tokens == model.session_context(state[i + 2]).tokens,
                "batched PLE mixed request token history");
    }
    const auto next = make({1, 1, channels}, .5f), next_host = ids({10}), next_ids = ops::copy(next_host, device);
    compare_tensor(model.forward(state[0], next, next_ids, true, 0, next_host, 5),
                   model.forward(state[2], next, next_ids, true, 0, next_host, 5),
                   "batched PLE rollback changed continuation");
    const std::vector<int> parents{-1, 0, 0, 1, 2, 3};
    const std::vector<int64_t> tokens{4, 0, 6, 7, 8, 9};
    for (const int lanes : {1, 3, 5}) {
        std::vector<Ple::State> cache(lanes);
        std::vector<std::vector<int64_t>> lane_tokens(lanes, tokens);
        std::vector<tyloi::tensor::Tensor> input;
        std::vector<Ple::TreeRow> trees;
        for (int lane = 0; lane < lanes; ++lane) {
            (void)model.forward(cache[lane], seed, device_ids, true, 0, host, 0);
            lane_tokens[lane][2] += lane;
            lane_tokens[lane].resize(tokens.size() - lane % 3);
            const auto ancestry = std::span(parents).first(lane_tokens[lane].size());
            input.push_back(make({1, int(lane_tokens[lane].size()), channels}, .4f + lane));
            trees.push_back({&cache[lane], input.back(), lane_tokens[lane], ancestry});
        }
        auto prefetched = model.prefetch_tree_batch(trees);
        if (lanes > 1) {
            std::swap(prefetched.owners[0], prefetched.owners[1]);
            bool rejected = false;
            try {
                (void)model.forward_tree_batch(trees, {}, nullptr, &prefetched);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "PLE accepted a prefetch batch from the wrong request order");
            std::swap(prefetched.owners[0], prefetched.owners[1]);
        }
        tyloi::tensor::Tensor packed_output;
        const auto output = model.forward_tree_batch(trees, lanes == 1 ? tyloi::tensor::Tensor{} : ops::cat(input, 1),
                                                     &packed_output, lanes == 1 ? nullptr : &prefetched);
        compare_tensor(packed_output, ops::cat(output, 1), "packed PLE output changed request row order");
        for (int lane = 0; lane < lanes; ++lane) {
            require(model.session_context(cache[lane]).tokens == std::vector<int64_t>({2, 3}),
                    "PLE tree changed its committed token history");
            for (int node = 0; node < int(lane_tokens[lane].size()); ++node) {
                Ple::State reference;
                (void)model.forward(reference, seed, device_ids, true, 0, host, 0);
                tyloi::tensor::Tensor expected;
                for (const int ancestor : ops::tree_path(parents, node)) {
                    auto token = ids({lane_tokens[lane][ancestor]});
                    expected = model.forward(reference, ops::slice(input[lane], 1, ancestor, ancestor + 1),
                                             ops::copy(token, device), true, 0, token);
                }
                compare_tensor(ops::slice(output[lane], 1, node, node + 1), expected,
                               "PLE tree branch differs from independent sequential execution");
            }
            const int selected = lane == 1 ? -1 : (lane == 2 ? 0 : 4);
            model.resolve_tree(cache[lane], selected);
            Ple::State reference;
            (void)model.forward(reference, seed, device_ids, true, 0, host, 0);
            for (const int ancestor : ops::tree_path(parents, selected)) {
                auto token = ids({lane_tokens[lane][ancestor]});
                (void)model.forward(reference, ops::slice(input[lane], 1, ancestor, ancestor + 1),
                                    ops::copy(token, device), true, 0, token);
            }
            compare_tensor(cache[lane].conv, reference.conv, "PLE tree retained a rejected convolution branch");
            require(model.session_context(cache[lane]).tokens == model.session_context(reference).tokens,
                    "PLE tree retained rejected ngram history");
            compare_tensor(model.forward(cache[lane], next, next_ids, true, 0, next_host),
                           model.forward(reference, next, next_ids, true, 0, next_host),
                           "PLE tree continuation includes rejected state");
        }
    }
}

void projections() {
    constexpr int width = 64, output = 64;
    Source source;
    source.add("q", {output, width}, values(output * width, .2f));
    source.add("k", {output, width}, values(output * width, 1.2f));
    source.add("v", {output, width}, values(output * width, 2.2f));
    Residency owner;
    const auto loader = weights::Loader(source, owner, {}, {.target = device});
    auto group = loader.group({"q", "k", "v"});
    require(ops::grouped(group), "Metal loader failed to retain the grouped projection plan");
    for (int count : {1, 3, 17}) {
        const auto x = values(count * width, .9f);
        auto input = metal::tensor(mx::array(x.data(), {count, width}));
        auto outputs = ops::project_group(input, group);
        for (int p = 0; p < 3; ++p) {
            const auto weight = source.decoded(p == 0 ? "q" : p == 1 ? "k" : "v");
            std::vector<float> expected(count * output);
            for (int r = 0; r < count; ++r)
                for (int o = 0; o < output; ++o)
                    for (int k = 0; k < width; ++k)
                        expected[r * output + o] += x[r * width + k] * weight[o * width + k];
            compare(outputs.at(p), expected, 1e-3f, "grouped projection differs from decoded CPU weights");
        }
    }
    std::swap(group[0], group[1]);
    require(!ops::grouped(group), "reordered weights reused a stale projection plan");
}

void wide_q8_projections() {
    for (const auto [width, output] : {std::pair{2048, 8192}, std::pair{4096, 2048}}) {
        Source source;
        source.add("proj", {output, width}, values(output * width, .2f));
        const auto decoded = source.decoded("proj");
        Residency owner;
        const auto weight = weights::Loader(source, owner, {}, {.target = device}).weight("proj");
        for (const int rows : {2, 3, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 9}) {
            // Exercise both halves of K and reuse each dispatch size with
            // different tails, including a return to the first partial tile.
            std::vector<float> input(rows * width), expected(rows * output);
            for (int r = 0; r < rows; ++r) {
                const int lo = r * 31, hi = width - 1 - lo;
                input[r * width + lo] = 1.f;
                input[r * width + hi] = -.5f;
                for (int o = 0; o < output; ++o)
                    expected[r * output + o] = decoded[o * width + lo] - .5f * decoded[o * width + hi];
            }
            const auto x = metal::tensor(mx::astype(mx::array(input.data(), {rows, width}), mx::bfloat16));
            compare(ops::project(x, weight), expected, .003f, "wide Q8 projection differs from decoded weights");
        }
    }
}

void q8_residual_mixer() {
    constexpr int width = 4 * 2048;
    Source source;
    const auto add = [&](const char* name, int n, int k, float phase) {
        auto data = values(n * k, phase);
        for (auto& v : data)
            v *= .05f;
        source.add(name, {n, k}, data);
    };
    add("lower", 256, width, .2f);
    add("upper", width, 256, .5f);
    add("inject", 4, width, .7f);
    Residency owner;
    const auto loader = weights::Loader(source, owner, {}, {.target = device});
    const auto norm = metal::tensor(mx::zeros({width}, mx::float32));
    const auto lower = loader.weight("lower"), upper = loader.weight("upper"), inject = loader.weight("inject");
    const auto check = [](const tyloi::tensor::Tensor& a, const tyloi::tensor::Tensor& b) {
        require(a.scalar_type() == b.scalar_type(), "Q8 mixer changed activation precision");
        auto ref = mx::contiguous(mx::astype(metal::as_array(b), mx::float32));
        ref.eval();
        compare(a, std::vector<float>(ref.data<float>(), ref.data<float>() + ref.size()), .02f,
                "Q8 mixer differs from unfused gated residual");
    };
    for (const bool final : {false, true}) {
        const ops::ResidualWeights weights{norm, lower, upper, final ? tyloi::tensor::Tensor{} : inject};
        ops::Residual fused(weights, {2048, 4, 1e-6, final, device, true, 1.});
        ops::Residual plain(weights, {2048, 4, 1e-6, final, device, false, 1.});
        for (const int n : {1,  2,  3,   8,   9,   11,  16,  17,   21,   24,   25,   30,   32,   33,   45,
                            64, 65, 128, 167, 256, 512, 513, 1025, 2048, 2049, 2050, 4097, 5120, 8192, 8193}) {
            const auto x = mx::reshape(mx::sin(mx::arange(n * width, mx::float32) * .053f), {1, n, width});
            const auto input = metal::tensor(n % 2 ? x : mx::astype(x, mx::bfloat16));
            const auto expected = plain.pre(input), actual = fused.pre(input);
            check(actual.mixed, expected.mixed);
            require(bool(actual.gate) != final, "Q8 mixer returned an unexpected residual gate");
            if (!final)
                check(actual.gate, expected.gate);
        }
    }
}

void native_dense_ffn() {
    constexpr int width = 1024, hidden = 256;
    Source source;
    source.add("gate", {hidden, width}, values(hidden * width, .2f), GGML_TYPE_Q6_K);
    source.add("up", {hidden, width}, values(hidden * width, 1.2f), GGML_TYPE_Q6_K);
    source.add("down", {width, hidden}, values(hidden * width, 2.2f), GGML_TYPE_Q6_K);
    Residency owner;
    const auto loader = weights::Loader(source, owner, {}, {.target = device});
    const auto group = loader.group({"gate", "up"});
    const auto down = loader.weight("down");
    const auto norm = metal::tensor(mx::ones({width}, mx::float32));
    for (const int count : {1, 2, 5, 8, 12}) {
        const auto x = values(count * width, .9f);
        const auto input = metal::tensor(mx::astype(mx::array(x.data(), {1, count, width}), mx::float16));
        auto actual = ops::Ffn::normalized(input, norm, 1e-6, 0, group, down, ops::MlpActivation::silu_gated, 0);
        require(actual.has_value(), "common FFN missed native normalized Gate/Up/Down");
        const auto normalized =
            ops::rms_norm(input, norm, 1e-6, 0, count <= 8 ? tyloi::tensor::kBFloat16 : tyloi::tensor::kFloat16);
        const auto expected = ops::Ffn::dense(normalized, group, down, ops::MlpActivation::silu_gated, 0);
        auto reference = mx::astype(metal::as_array(expected), mx::float32);
        reference.eval();
        compare(*actual, std::vector<float>(reference.data<float>(), reference.data<float>() + reference.size()), .02f,
                "normalized FFN changed its activation result");
        tyloi::tensor::Tensor projected_input;
        const auto projected = ops::project_group_rms(input, norm, group, 1e-6, 0, projected_input);
        require(projected.size() == 2 &&
                    projected_input.scalar_type() == (count <= 8 ? tyloi::tensor::kBFloat16 : tyloi::tensor::kFloat16),
                "normalized projection missed the native activation type");
        const auto residual =
            ops::Ffn::residual_rms(input, input, norm, 1e-6, 0, group, down, ops::MlpActivation::silu_gated, 0);
        require(residual && residual->scalar_type() == tyloi::tensor::kFloat16,
                "normalized residual FFN changed its public dtype");
    }
}

void channel_fp8_projection() {
    namespace fp8 = encoding::fp8;
    constexpr int width = 128, output = 64;
    for (bool dynamic : {false, true}) {
        const auto layout = fp8::layout(output, width, fp8::ScaleKind::F32, dynamic);
        const auto prefix = fp8::prefix(layout);
        auto bytes = std::make_shared<std::vector<std::byte>>(layout.bytes);
        std::memcpy(bytes->data(), prefix.data(), prefix.size());
        std::fill(bytes->begin() + fp8::header_bytes, bytes->begin() + layout.scales, std::byte{0x38});
        const float scale = .25f;
        for (int i = 0; i < output; ++i)
            std::memcpy(bytes->data() + layout.scales + i * sizeof(float), &scale, sizeof(float));
        Source source;
        source.records.push_back({"weight", std::string(fp8::dtype), std::string(fp8::dtype),
                                  std::vector<std::int64_t>{output, width}, bytes->size()});
        source.images.emplace("weight", bytes);
        Residency owner;
        const auto weight = weights::Loader(source, owner, {}, {.target = device}).weight("weight");
        require(weight.is_encoded(), "channel FP8 loader expanded packed storage");
        const auto input = metal::tensor(mx::ones({3, width}, mx::float16));
        compare(ops::project(input, weight), std::vector<float>(3 * output, width * scale), .01f,
                "common channel FP8 projection differs from channel-scaled weights");
    }
}

void embedding_precision() {
    const auto ids = metal::tensor(mx::array({2, 0, 4}, mx::int64));
    const auto dense = metal::tensor(mx::full({5, 64}, 1.00395f, mx::float32));
    Source source;
    source.add("model.token_embedding.weight", {5, 64}, values(5 * 64, .7f));
    Residency owner;
    auto loader = weights::Loader(source, owner, {}, {.target = device});
    const auto quantized = loader.embedding("model.token_embedding.weight", true);
    const auto decoded = source.decoded("model.token_embedding.weight");
    for (const auto& table : {dense, quantized}) {
        const auto reference = table.is_encoded() ? mx::array(decoded.data(), {5, 64}) : metal::as_array(dense);
        auto selected = mx::take(reference, metal::as_array(ids), 0);
        for (const auto type : {tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16, tyloi::tensor::kFloat32}) {
            const auto actual = ops::embedding(ids, table, type);
            auto expected = mx::astype(mx::astype(selected, metal::dtype(type)), mx::float32);
            expected.eval();
            require(actual.scalar_type() == type, "embedding ignored requested activation precision");
            compare(actual, std::vector<float>(expected.data<float>(), expected.data<float>() + expected.size()), 0.f,
                    "embedding rounded through an intermediate precision");
        }
        require(ops::embedding(ids, table).scalar_type() == tyloi::tensor::kFloat16,
                "embedding changed the default activation precision");
    }
}

void embedding_preparation() {
    Source source;
    source.add("embedding.weight", {64, 256}, values(64 * 256, .7f), GGML_TYPE_Q6_K);
    Residency owner;
    auto loader = weights::Loader(source, owner, {}, {.target = device});
    metal::MlxKernelPreparation preparation(16, 16);
    const auto table = loader.embedding("embedding.weight", true);
    const auto prepared = preparation.size();
    const auto reference = source.decoded("embedding.weight");
    for (const auto type : {tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16, tyloi::tensor::kFloat32})
        for (const int count : {1, 4, 7, 8, 16}) {
            std::vector<std::int32_t> indices(count);
            for (int i = 0; i < count; ++i)
                indices[i] = (i * 7 + 3) % 64;
            const auto ids = metal::tensor(mx::array(indices.data(), {1, count}));
            const auto result = ops::embedding(ids, table, type);
            preparation.add(metal::as_array(result));
            require(preparation.size() == prepared, "embedding load missed an index binding or activation precision");
            auto expected = mx::astype(mx::take(mx::array(reference.data(), {64, 256}), metal::as_array(ids), 0),
                                       metal::dtype(type));
            expected = mx::astype(expected, mx::float32);
            expected.eval();
            compare(result, std::vector<float>(expected.data<float>(), expected.data<float>() + expected.size()), 0.f,
                    "prepared quantized embedding changed selected rows");
        }
    preparation.finish();
}

void dense_projections() {
    constexpr int width = 64, output = 64;
    for (auto dtype : {mx::float16, mx::bfloat16}) {
        std::vector<tyloi::tensor::Tensor> weights;
        for (int p = 0; p < 3; ++p) {
            const auto data = values(output * width, .2f + p);
            weights.push_back(metal::tensor(mx::astype(mx::array(data.data(), {output, width}), dtype)));
        }
        auto group = metal::ops::prepare_projection_group(weights);
        require(ops::grouped(group), "dense projections did not retain the fused plan");
        for (int rows : {1, 4, 17}) {
            const auto data = values(rows * width, .7f);
            auto input = metal::tensor(mx::astype(mx::array(data.data(), {rows, width}), dtype));
            auto projected = ops::project_group(input, group);
            for (std::size_t p = 0; p < weights.size(); ++p) {
                auto reference = mx::astype(metal::as_array(ops::project(input, weights[p])), mx::float32);
                reference.eval();
                compare(projected[p],
                        std::vector<float>(reference.data<float>(), reference.data<float>() + reference.size()), .01f,
                        "dense grouped projection changed output");
            }
        }
        metal::replace(group[0], mx::zeros_like(metal::as_array(group[0])));
        require(!ops::grouped(group), "mutated dense projection reused stale grouped weights");
    }
}

void affine_preloaded_experts() {
    Source source;
    constexpr int experts = 4, width = 256, hidden = 128;
    const std::string prefix = "model.block.0";
    for (int i = 0; i < 3; ++i) {
        const auto name = prefix + ".mlp.experts." + std::array{"gate", "up", "down"}[i] + ".weight";
        const int input = i == 2 ? hidden : width, output = i == 2 ? width : hidden;
        auto x = mx::reshape(mx::sin(mx::arange(experts * input * output, mx::float32) * .013f + i) * .02f,
                             {experts, output, input});
        auto fields = mx::quantize(mx::astype(x, mx::bfloat16), 64, 4, "affine");
        mx::eval(fields);
        tyloi::encoding::MlxAffineLayout layout{{experts, output, input}, "BF16", 4, 64};
        auto bytes = std::make_shared<std::vector<std::byte>>(layout.prefix());
        for (const auto& field : fields) {
            const auto* data = reinterpret_cast<const std::byte*>(field.data<std::uint8_t>());
            bytes->insert(bytes->end(), data, data + field.nbytes());
        }
        source.records.push_back({name, "MLX-AFFINE", "MLX-AFFINE", layout.shape, bytes->size()});
        source.images.emplace(name, std::move(bytes));
    }
    auto plan = metal::MlxAffineExpertCache::plan(source, {prefix});
    const auto full = plan.capacity(), small = plan.minimum();
    auto owner = std::make_shared<metal::MlxAffineExpertCache>(std::move(plan), full, 2);
    auto& cache = *owner;
    metal::MlxAffineExpertCache reference(source, {prefix}, full, 2);
    require(cache.requires_row_admission(), "uninitialized MLX cache bypassed admission");
    cache.preload();
    require(!cache.requires_row_admission(), "preloaded MLX cache still needs admission");
    const auto run = [&](int rows, bool resident) {
        const auto input =
            mx::astype(mx::reshape(mx::cos(mx::arange(rows * width, mx::float32) * .02f), {rows, width}), mx::bfloat16);
        const auto ids = mx::reshape(mx::remainder(mx::arange(rows * 2, mx::int32), mx::array(experts)), {rows, 2});
        const auto scores = mx::full({rows, 2}, .5f, mx::float32);
        const auto before = cache.stats();
        const auto actual = cache.apply_unique_ffn(0, input, ids, scores);
        const auto after = cache.stats();
        if (resident) {
            require(after.hits - before.hits == ids.size(), "preloaded MLX expert hit count differs");
            require(after.bytes_read == before.bytes_read && after.route_sync_seconds == before.route_sync_seconds,
                    "preloaded MLX experts performed routing I/O");
        }
        mx::eval(actual);
        auto activity = cache.expert_activity();
        require(activity.size() == 1 && activity[0].sampled && activity[0].heat[0] > 0, "MLX heat lost a route");
        // Alternate with a checked call on a strict subset of experts.
        // The next resident call must still see all the other addresses.
        const auto checked = cache.apply_ffn(0, input, ids, scores);
        const auto expected = reference.apply_ffn(0, input, ids, scores);
        for (const auto& value : {actual, checked}) {
            require(value.shape() == expected.shape() && value.dtype() == expected.dtype(),
                    "MLX affine FFN output type");
            const auto diff = mx::abs(mx::astype(value, mx::float32) - mx::astype(expected, mx::float32));
            require(mx::max(diff).item<float>() < .0005f, "MLX affine expert outputs disagree");
        }
    };
    for (int rows : {1, 4, 7, 24, 33})
        run(rows, true);
    // This is the unannotated ExpertSpec used by Qwen4. The Metal top-k
    // result itself must identify the corresponding expert bank.
    const auto bank = [&](metal::ExpertRole role, int n, int k) {
        return tyloi::tensor::Tensor{
            std::make_shared<metal::ExpertBank>(owner, 0, role, std::array<std::int64_t, 3>{experts, n, k})};
    };
    const std::array gu{bank(metal::ExpertRole::gate, hidden, width), bank(metal::ExpertRole::up, hidden, width)};
    const auto down = bank(metal::ExpertRole::down, width, hidden);
    auto selected = ops::topk(metal::tensor(mx::reshape(mx::arange(4 * experts, mx::float32), {4, experts})), 2, {});
    require(metal::is_topk_ids(selected.ids, experts) && !metal::is_topk_ids(selected.ids, experts + 1),
            "Metal top-k lost its expert count");
    auto input = metal::tensor(mx::full({4, width}, .05f, mx::bfloat16));
    weights::ExpertBatch batch(gu, down, selected.ids, 0, 4, ops::MlpActivation::silu_gated);
    const auto before = cache.stats();
    auto result = ops::Ffn::routed(input, selected.weights, batch, {});
    mx::eval(metal::as_array(result.values));
    const auto after = cache.stats();
    require(result.reduced && after.hits - before.hits == 8 && after.route_sync_seconds == before.route_sync_seconds,
            "Metal top-k took the admission path");
    metal::replace(selected.ids, mx::zeros({4, 2}, mx::int32));
    require(!metal::is_topk_ids(selected.ids, experts), "replacement ids retained top-k provenance");
    bool rejected = false;
    try {
        cache.apply_ffn(0, mx::zeros({1, width}, mx::bfloat16), mx::full({1, 1}, experts, mx::int32),
                        mx::ones({1, 1}, mx::float32));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "ordinary MLX expert FFN accepted an invalid id");
    cache.set_limit(small);
    require(cache.requires_row_admission(), "shrunk MLX cache bypassed admission");
    run(2, false);
    cache.clear();
    require(cache.requires_row_admission() && !cache.expert_activity()[0].sampled, "MLX cache retained stale state");
    cache.set_limit(full);
    cache.preload();
    run(8, true);
    cache.drain();
    reference.drain();
}

void experts(bool combined, ggml_type type = GGML_TYPE_Q8_0) {
    constexpr int count = 12, tokens = 3, top = 2;
    const int width = type == GGML_TYPE_Q8_0 ? 64 : 256, hidden = width;
    const std::string prefix = "model.layers.0.mlp.experts.";
    const auto gate = values(count * hidden * width, .2f);
    const auto up = values(count * hidden * width, 1.2f);
    const auto down = values(count * width * hidden, 2.2f);
    Source source;
    if (combined) {
        std::vector<float> both;
        for (int e = 0; e < count; ++e) {
            const auto begin = e * hidden * width, end = begin + hidden * width;
            both.insert(both.end(), gate.begin() + begin, gate.begin() + end);
            both.insert(both.end(), up.begin() + begin, up.begin() + end);
        }
        source.add(prefix + "gate_up.weight", {count, 2 * hidden, width}, both, type);
    } else {
        source.add(prefix + "gate.weight", {count, hidden, width}, gate, type);
        source.add(prefix + "up.weight", {count, hidden, width}, up, type);
    }
    source.add(prefix + "down.weight", {count, width, hidden}, down, type);
    Residency owner;
    const auto loader = weights::Loader(source, owner, {}, {.target = device});
    // The slot and model layer need not agree (sparse prefixes, lexical sorting).
    auto gu = loader.routed_gate_up("model.layers.0.mlp", 7, count, hidden, width);
    auto d = loader.routed(prefix + "down.weight", 7, count, width, hidden);
    weights::prepare_experts(gu, d, top, 0);
    auto g = source.decoded(prefix + (combined ? "gate_up.weight" : "gate.weight"));
    auto u = combined ? g : source.decoded(prefix + "up.weight");
    auto dw = source.decoded(prefix + "down.weight");
    const auto x = values(tokens * width, .7f);
    auto input = metal::tensor(mx::array(x.data(), {tokens, width}));
    const float scores[tokens * top]{.3f, .7f, .6f, .4f, .2f, .8f};
    auto weights = metal::tensor(mx::array(scores, {tokens, top}));
    const auto full_budget = owner.budget();
    require(!owner.reserve(2 * sizeof(std::int64_t)) && owner.budget() == full_budget && !weights::cached(d),
            "restoring small session metadata switched a resident expert bank to streaming");
    owner.release_workspace(2 * sizeof(std::int64_t), "kv_growth");
    require(weights::cached(d), "explicit device pressure failed to release expert storage");
    owner.resize(full_budget);
    for (int round = 0; round < 5; ++round) {
        if (round == 1)
            owner.resize(owner.minimum());
        if (round == 4)
            owner.resize(full_budget);
        require(weights::cached(d) == (round > 0 && round < 4),
                "expert admission policy does not follow the physical budget");
        const int rotation = round == 2 ? 6 : 0;
        std::int32_t routes[tokens * top];
        for (int i = 0; i < tokens * top; ++i)
            routes[i] = (i + rotation) % count;
        auto ids = metal::tensor(mx::array(routes, {tokens, top}));
        weights::ExpertBatch batch(gu, d, ids, 0, tokens, ops::MlpActivation::silu_gated, false);
        const auto result = ops::Ffn::routed(input, weights, batch, {});
        require(result.reduced, "cached expert bridge returned unreduced pairs");
        std::vector<float> expected(tokens * width);
        for (int r = 0; r < tokens; ++r)
            for (int k = 0; k < top; ++k) {
                const int e = routes[r * top + k];
                std::vector<float> mid(hidden);
                for (int h = 0; h < hidden; ++h) {
                    float gv = 0, uv = 0;
                    for (int i = 0; i < width; ++i) {
                        gv += x[r * width + i] * g[((combined ? 2 : 1) * e * hidden + h) * width + i];
                        uv += x[r * width + i] * u[((combined ? 2 * e + 1 : e) * hidden + h) * width + i];
                    }
                    mid[h] = gv / (1.f + std::exp(-gv)) * uv;
                }
                for (int o = 0; o < width; ++o)
                    for (int h = 0; h < hidden; ++h)
                        expected[r * width + o] += scores[r * top + k] * mid[h] * dw[(e * width + o) * hidden + h];
            }
        compare(result.values, expected, 8e-4f, "expert segments differ from decoded CPU FFN");
        const auto activity = owner.expert_activity();
        require(activity.size() == 1 && activity.front().layer == 7 && activity.front().device == 0,
                "Metal expert telemetry used a physical slot as the model layer");
        const auto& row = activity.front();
        require(row.sampled && row.heat.size() == count && row.resident.size() == count,
                "Metal expert telemetry is missing a route or resident row");
        for (int id : routes)
            require(row.heat[id] > 0, "routed expert was not counted");
        const auto present = std::count(row.resident.begin(), row.resident.end(), 255);
        require(round == 0 || round == 4 ? present == count : present > 0 && present < count,
                "expert telemetry did not follow the cache budget");
        require(owner.expert_activity().front().heat == row.heat, "snapshot recounted a route");
        const auto unique = ops::Ffn::routed(input, weights, batch, {.unique_per_token = true});
        compare(unique.values, expected, 8e-4f, "unique expert routes differ from decoded CPU FFN");
        owner.drain();
        for (const auto& [name, value] : owner.metrics())
            if (name == "resident_expert_cache_bytes")
                require(value <= owner.budget(), "prepared experts exceeded the physical cache budget");
    }
}
void fused_moe(bool combined, ggml_type upper = GGML_TYPE_Q6_K, ggml_type lower = GGML_TYPE_Q6_K) {
    const bool short_tiles = upper != GGML_TYPE_Q6_K;
    const auto shared_type = short_tiles ? GGML_TYPE_Q8_0 : GGML_TYPE_Q6_K;
    constexpr int count = 16, width = 256, hidden = 256, top = 2;
    const std::string root = "model.layers.0.mlp", prefix = root + ".experts.";
    Source source;
    const auto gate = values(count * hidden * width, .2f);
    const auto up = values(count * hidden * width, 1.2f);
    if (combined) {
        std::vector<float> both;
        for (int e = 0; e < count; ++e) {
            both.insert(both.end(), gate.begin() + e * hidden * width, gate.begin() + (e + 1) * hidden * width);
            both.insert(both.end(), up.begin() + e * hidden * width, up.begin() + (e + 1) * hidden * width);
        }
        source.add(prefix + "gate_up.weight", {count, 2 * hidden, width}, both, upper);
    } else {
        source.add(prefix + "gate.weight", {count, hidden, width}, gate, upper);
        source.add(prefix + "up.weight", {count, hidden, width}, up, upper);
    }
    source.add(prefix + "down.weight", {count, width, hidden}, values(count * width * hidden, 2.2f), lower);
    for (const auto* name : {"gate", "up", "down"})
        source.add(root + ".shared." + name, {width, width}, values(width * width, float(name[0])), shared_type);
    Residency owner;
    const auto loader = weights::Loader(source, owner, {}, {.target = device});
    auto gu = loader.routed_gate_up(root, 0, count, hidden, width);
    auto down = loader.routed(prefix + "down.weight", 0, count, width, hidden);
    const auto router_values = values(count * width, 2.7f), scalar_values = values(width, .3f);
    auto router = metal::tensor(mx::array(router_values.data(), {count, width}));
    auto scalar = metal::tensor(mx::array(scalar_values.data(), {1, width}));
    std::vector<tyloi::tensor::Tensor> shared{loader.weight(root + ".shared.gate"), loader.weight(root + ".shared.up")};
    auto shared_down = loader.weight(root + ".shared.down");
    ops::MoeRouting routing{ops::RouterActivation::softmax, true, false, 1.0};
    auto plan = ops::Ffn::prepare_moe(gu, down, router, top, routing, shared, shared_down, scalar, {});
    require(bool(plan), "eligible public GGUF MoE did not prepare its fused plan");
    auto unnormalized = routing;
    unnormalized.normalize = false;
    require(!ops::Ffn::prepare_moe(gu, down, router, top, unnormalized, shared, shared_down, scalar, {}),
            "fused MoE accepted incompatible routing semantics");
    const auto full_budget = owner.budget();
    // This smaller bank must keep its ordinary plan above 32 rows.
    for (int rows : {1, 2, 3, 4, 5, 8, 16, 17, 24, 32, 33, 64, 65}) {
        if (!short_tiles && rows > 5 && rows != 17)
            continue;
        const auto data = values(rows * width, .7f);
        auto input = metal::tensor(mx::astype(mx::array(data.data(), {rows, width}), mx::bfloat16));
        auto output = plan->forward(input);
        require(bool(output), "resident fused MoE declined an eligible row count");
        auto actual = mx::astype(metal::as_array(*output), mx::float32);
        actual.eval();
        std::vector<float> expected(actual.data<float>(), actual.data<float>() + actual.size());
        const auto activity = owner.expert_activity();
        require(activity.size() == 1 && activity[0].sampled && activity[0].heat.size() == count,
                "fused GGUF routing was not sampled");
        require(std::accumulate(activity[0].heat.begin(), activity[0].heat.end(), 0.f) == rows * top,
                "fused GGUF telemetry lost routes or counted the shared expert");
        require(std::count(activity[0].resident.begin(), activity[0].resident.end(), 255) == count,
                "native GGUF bank reported as streamed");
        output.reset();
        for (const ops::MoeExecution execution : {ops::MoeExecution{true, false}, ops::MoeExecution{true, true}}) {
            auto verified = plan->forward(input, execution);
            require(bool(verified), "resident fused MoE declined verification rows");
            compare(*verified, expected, .015f, "verification expert tiling changed the fused FFN result");
        }
        owner.resize(owner.minimum());
        require(!plan->forward(input), "fused MoE bypassed the reduced cache budget");
        require(!plan->forward(input, {true, true}), "verification tiling bypassed the reduced cache budget");
        auto selected = ops::topk(ops::project(input, router), top, routing);
        weights::ExpertBatch batch(gu, down, selected.ids, 0, rows, ops::MlpActivation::silu_gated);
        auto reference =
            ops::Ffn::routed_shared(input, selected.weights, batch, shared, shared_down, input, scalar, {});
        compare(reference, expected, .015f, "fused MoE differs from budgeted routed/shared execution");
        owner.drain();
        for (const auto& [name, bytes] : owner.metrics())
            if (name == "resident_expert_cache_bytes")
                require(bytes <= owner.budget(), "fused MoE ignored a cache budget transition");
        owner.resize(full_budget);
    }
    auto input = metal::tensor(mx::zeros({1, width}, mx::bfloat16));
    require(bool(plan->forward(input)), "fused MoE did not recover after full budget restoration");
    owner.drain();
}

} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        auto stream = std::make_shared<metal::Stream>(mx::default_stream(mx::Device::gpu));
        metal::Executor executor(stream);
        auto execution = executor.enter();
        rows();
        quantized_row_windows();
        stream_dependencies(executor);
        predictor_workspace(executor);
        predictor_readout();
        prefix_accounting();
        mixed_concatenation();
        target_capture();
        preparation();
        ple_requests(false);
        ple_requests(true);
        readout_attention();
        projections();
        embedding_precision();
        embedding_preparation();
        dense_projections();
        experts(false);
        experts(true);
        experts(false, GGML_TYPE_Q6_K);
        experts(true, GGML_TYPE_Q6_K);
        affine_preloaded_experts();
        fused_moe(false);
        fused_moe(true);
        fused_moe(false, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K);
        fused_moe(true, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K);
        fused_moe(false, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0);
        fused_moe(true, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        wide_q8_projections();
        q8_residual_mixer();
        native_dense_ffn();
        channel_fp8_projection();
        executor.drain();
        std::cout << "Metal public weights: streamed rows, grouped projections, split/fused expert CPU oracles PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
