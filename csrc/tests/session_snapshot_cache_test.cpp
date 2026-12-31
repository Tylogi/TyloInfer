#include "engine/config.h"
#include "engine/memory/host.h"
#include "engine/models/session/cache.h"
#include "engine/models/session/codec.h"
#include "engine/models/source/model.h"
#include "engine/ops/ops.h"
#include "engine/requests/request.h"
#include "engine/state/session/cache.h"
#include "engine/state/session/prefix_cache.h"
#include "engine/state/session/snapshot.h"
#include "engine/state/session/live.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

struct State {
    std::vector<std::int64_t> tokens;
    std::string input_key;
    std::size_t bytes = 0;
};

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class PrefixIdentitySource final : public tyloi::ModelSource {
  public:
    std::string identity;
    std::optional<tyloi::ModelGraph> graph;
    std::vector<std::filesystem::path> paths;
    const std::unordered_map<std::string, std::string> properties;
    const std::vector<tyloi::weights::TensorMetadata> records;
    const std::vector<std::string> blobs;

    std::string_view architecture() const noexcept override { return identity; }
    std::optional<tyloi::ModelGraph> model_graph() const override { return graph; }
    const std::vector<std::filesystem::path>& source_paths() const noexcept override { return paths; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept override { return properties; }
    const std::vector<tyloi::weights::TensorMetadata>& tensors() const noexcept override { return records; }
    const tyloi::weights::TensorMetadata* find_tensor(std::string_view) const noexcept override { return nullptr; }
    void read_range_into(std::string_view, std::uint64_t, std::byte*, std::size_t) const override {
        throw std::runtime_error("identity fixture has no tensor data");
    }
    const std::vector<std::string>& assets() const noexcept override { return blobs; }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override {
        throw std::runtime_error("identity fixture has no assets");
    }
};

void test_prefix_identity_survives_backbone_aliases() {
    for (const auto& [architecture, backbone, codec] : std::vector<std::tuple<std::string, std::string, std::string>>{
             {"qwen4_exp", "qwen4_exp", "qwen4-exp-session"},
             {"qwen4_exp_text", "qwen4_exp", "full-attention-kv"},
             {"qwen4", "qwen4", "full-attention-kv"},
             {"qwen4_text", "qwen4", "full-attention-kv"},
             {"deepseek_v41", "deepseek_v41", "deepseek-v41-session"},
             {"deepseek_v41_text", "deepseek_v41", "full-attention-kv"},
             {"deepseek_v4", "deepseek_v4", "full-attention-kv"},
             {"qwen3_5", "qwen3_5", "full-attention-kv"},
             {"nemotron_h", "nemotron_h", "full-attention-kv"},
             {"hy4_flash", "hy4_flash", "full-attention-kv"},
             {"gemma4", "gemma4", "full-attention-kv"},
             {"sensenova_loop", "sensenova_loop", "full-attention-kv"},
             {"qwen4_moe", "qwen4_moe", "qwen4-session"}}) {
        PrefixIdentitySource source;
        source.identity = architecture;
        for (const auto device : {tyloi::tensor::Device{tyloi::tensor::DeviceType::cuda, 0},
                                  tyloi::tensor::Device{tyloi::tensor::DeviceType::metal, 0}}) {
            const std::string backend = device.is_cuda() ? "cuda" : "metal";
            const auto expected = "mfq-" + backend + "-prefix\ncodec=" + backend + '-' + codec +
                                  "\ncontext=32768\narchitecture=" + architecture + "\nkv=int8\n";
            source.graph.reset();
            require(tyloi::models::prefix_cache_compatibility_key(source, 32768, device, "int8") == expected,
                    "prefix compatibility key changed");
            source.graph.emplace();
            source.graph->architecture = architecture;
            source.graph->backbone = backbone;
            require(tyloi::models::prefix_cache_compatibility_key(source, 32768, device, "int8") == expected,
                    "model graph normalization changed the prefix key");
        }
    }
}

void test_prefix_model_switch() {
    namespace fs = std::filesystem;
    using namespace tyloi::cache;
    const auto root =
        fs::current_path() /
        ("snapshot-switch-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } cleanup{root};
    const auto a = root / "one" / "model.gguf";
    const auto b = root / "two" / "model.gguf";
    fs::create_directories(a.parent_path());
    fs::create_directories(b.parent_path());
    std::ofstream(a, std::ios::binary) << "aaaa";
    std::ofstream(b, std::ios::binary) << "bbbb";
    fs::last_write_time(b, fs::last_write_time(a));
    PrefixIdentitySource source;
    source.identity = "fixture";
    tyloi::engine::PrefixCacheConfig config;
    config.directory = root / "cache";
    config.hot_bytes = 0;
    config.disk_bytes = 4096;
    const tyloi::tensor::Device device{tyloi::tensor::DeviceType::cuda, 0};
    const auto open = [&](const fs::path& path, std::size_t block) {
        config.block_tokens = block;
        source.paths = {path};
        return tyloi::models::make_paged_prefix_cache(source, 4096, true, config, device, false, "int8");
    };
    const std::vector<std::int64_t> tokens{1, 2, 3, 4};
    const auto save = [&](const fs::path& path, std::size_t block, std::uint8_t value) {
        auto cache = open(path, block);
        require(!cache->match(tokens).matched_tokens, "unrelated checkpoint reused the same prefix");
        const auto key =
            cache->store({}, tokens.data(), tokens.size(), std::make_shared<const std::vector<std::uint8_t>>(1, value));
        cache->blocks.flush();
        require(cache->metrics().disk_blocks == 1, "prefix was not saved");
        return key;
    };
    const auto original = save(a, 256, 1);
    const auto other = save(b, 256, 2);
    const auto shorter = save(a, 128, 3);
    for (const auto& [path, block, hash, value] :
         {std::tuple{a, 256, original, 1}, std::tuple{b, 256, other, 2}, std::tuple{a, 128, shorter, 3}}) {
        auto cache = open(path, block);
        auto payload = cache->blocks.load(hash);
        require(payload && payload->at(0) == value, "switching checkpoints lost or replaced a prefix");
    }

    for (const std::size_t page : {256, 128}) {
        PrefixBlockStoreConfig prior;
        config.directory = root / ("legacy-" + std::to_string(page));
        prior.cache_dir = config.directory;
        prior.model_path = a;
        prior.block_size_tokens = page;
        prior.max_hot_bytes = 0;
        prior.max_disk_bytes = config.disk_bytes;
        prior.min_disk_free_bytes = 0;
        source.paths = {a};
        (void)tyloi::models::prefix_cache_compatibility_key(source, 4096, device, "int8", &prior.compatibility_key);
        {
            PagedPrefixCache previous(prior);
            previous.store({}, tokens.data(), tokens.size(), std::make_shared<const std::vector<std::uint8_t>>(1, 7));
            previous.blocks.flush();
        }
        require(!open(b, 256)->match(tokens).matched_tokens, "unrelated legacy prefix was imported");
        require(open(a, 256)->match(tokens).matched_tokens == (page == 256 ? tokens.size() : 0),
                "legacy prefix compatibility check failed");
        require(PagedPrefixCache(prior).match(tokens).matched_tokens == tokens.size(),
                "opening a different page size deleted the legacy prefix");
    }
}

void test_stale_session_payload_is_rejected() {
    SessionBlockWriter writer;
    writer.raw("MFQCUD2\0", 8);
    const auto payload = std::move(writer).finish();
    bool rejected = false;
    try {
        (void)tyloi::models::SessionOps::token_count(payload);
    } catch (const CudaSessionStateError&) {
        rejected = true;
    }
    require(rejected, "stale session payload was accepted by the current codec");
}

const auto same_snapshot = [](const State& left, const State& right) {
    return left.tokens == right.tokens && left.input_key == right.input_key;
};

void test_full_checkpoint_growth() {
    using namespace tyloi;
    using models::SessionOps;
    const auto opts = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    TextSessionState state;
    state.tokens = {1, 2, 3, 4, 5};
    state.cache_pos = 5;
    auto& layer = state.payload.emplace<std::vector<KvSnapshot>>(1).front();
    layer.k = ops::zeros({1, 1, 5, 1}, opts);
    layer.v = ops::zeros({1, 1, 5, 1}, opts);
    layer.destination = tyloi::tensor::Device{tyloi::tensor::kCUDA, 0};
    layer.k.dense().data_ptr<float>()[2] = 3;
    layer.v.dense().data_ptr<float>()[4] = 5;
    layer.capacity = 8;
    const auto tail = SessionOps::encode(state, 3, 1);
    const auto tokens = state.tokens;
    state.tokens.resize(3);
    state.cache_pos = layer.capacity = 3;
    const auto first = SessionOps::encode(state, 3, 0);
    require(SessionOps::partial_blocks(state) && SessionOps::token_count(tail) == 2,
            "full-attention checkpoint omitted its last partial page");
    const auto restored = SessionOps::decode({first, tail}, tokens, 3);
    const auto& kv = std::get<std::vector<KvSnapshot>>(restored.payload).front();
    require(kv.capacity == 8 && kv.k.size(2) == 5 && kv.k.dense().data_ptr<float>()[2] == 3 &&
                kv.v.dense().data_ptr<float>()[4] == 5,
            "growing KV lost a prefix page");
    for (const auto& pages : {std::vector<SessionBlockPayload>{tail, first}, {first, first}}) {
        bool rejected = false;
        try {
            (void)SessionOps::decode(pages, tokens, 3);
        } catch (const CudaSessionStateError&) {
            rejected = true;
        }
        require(rejected, "invalid full-attention page chain was accepted");
    }
}

void test_hybrid_checkpoint_pages(bool recurrent, bool predictor = false) {
    using namespace tyloi;
    using models::SessionOps;
    const auto opts = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    const auto device = tyloi::tensor::Device{tyloi::tensor::kCUDA, 0};
    TextSessionState state;
    state.tokens = {5, 7, 11, 13, 17};
    state.cache_pos = 5;
    auto& layers = state.payload.emplace<std::vector<HybridBlockSessionState>>(2);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto& layer = layers[i];
        layer.kind = HybridBlockSessionStateKind::AttentionConvolution;
        const auto length = i ? 3 : 5;
        auto key = ops::zeros({1, 1, length, 1}, opts);
        auto value = ops::zeros({1, 1, length, 1}, opts);
        for (int row = 0; row < length; ++row) {
            key.dense().data_ptr<float>()[row] = float(1 + i * 10 + row);
            value.dense().data_ptr<float>()[row] = -key.dense().data_ptr<float>()[row];
        }
        layer.full_attention = {std::move(key), std::move(value), i ? 3 : 8, i != 0, device};
        layer.convolution = ops::zeros({1, 2, 3}, opts);
        layer.convolution.dense().data_ptr<float>()[2] = 11.f;
    }
    if (recurrent) {
        auto& layer = layers.emplace_back();
        layer.kind = HybridBlockSessionStateKind::Recurrent;
        layer.convolution = ops::zeros({1, 3, 12}, opts);
        layer.recurrent = ops::zeros({1, 3, 4, 4}, opts);
        layer.convolution.dense().data_ptr<float>()[3] = 17.f;
        layer.recurrent.dense().data_ptr<float>()[13] = 29.f;
        layer.transposed = false;
        layer.recurrent_destination = device;
    }
    if (predictor) {
        auto& draft = state.mtp.emplace();
        draft.cache_pos = state.cache_pos;
        draft.last_target_hidden = ops::zeros({1, 1, 4}, opts);
        ops::fill(draft.last_target_hidden, 21.);
        draft.last_target_hidden_destination = device;
        auto key = ops::zeros({1, 2, 3, 4}, opts);
        auto value = ops::zeros({1, 2, 3, 4}, opts);
        ops::fill(key, 19.);
        ops::fill(value, 23.);
        auto& rings = std::get<std::vector<KvSnapshot>>(draft.payload);
        rings.push_back({std::move(key), std::move(value), 3, true, device});
        auto without = state;
        without.mtp.reset();
        const auto ordinary = SessionOps::encode(without, 3, 1);
        require(!SessionOps::decodable_blocks({ordinary}, true) && SessionOps::checkpoint_needs_update(ordinary, state),
                "ordinary hybrid page satisfied a predictor lookup");
    }
    const auto preceding = SessionOps::encode(state, 3, 0);
    const auto tail = SessionOps::encode(state, 3, 1);
    require(SessionOps::partial_blocks(state) && SessionOps::token_count(tail) == 2 &&
                SessionOps::checkpoint_needs_update(preceding, state) &&
                !SessionOps::checkpoint_needs_update(tail, state),
            "only the final hybrid page should be an exact checkpoint");
    require(SessionOps::decodable_blocks({preceding}) == 0 && SessionOps::decodable_blocks({preceding, tail}) == 2,
            "hybrid prefix selected a block without convolution and ring state");
    const auto hydrated = SessionOps::decode({preceding, tail}, state.tokens, 3);
    const auto& restored = std::get<std::vector<HybridBlockSessionState>>(hydrated.payload);
    require(bool(hydrated.mtp) == predictor, "hybrid prefix predictor presence changed");
    if (predictor) {
        const auto& draft = *hydrated.mtp;
        const auto& ring = std::get<std::vector<KvSnapshot>>(draft.payload).front();
        require(SessionOps::paged_mtp(state) && SessionOps::decodable_blocks({preceding, tail}, true) == 2 &&
                    draft.last_target_hidden_destination == device &&
                    draft.last_target_hidden.dense().data_ptr<float>()[0] == 21.f &&
                    draft.cache_pos == state.cache_pos && ring.ring && ring.capacity == 3 &&
                    ring.target_device() == device && ring.k.dense().data_ptr<float>()[0] == 19.f &&
                    ring.v.dense().data_ptr<float>()[0] == 23.f,
                "hybrid predictor checkpoint changed");
    }
    require(restored.size() == layers.size() && hydrated.tokens == state.tokens, "hybrid prefix shape changed");
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& result = restored[i];
        const auto& source = layers[i];
        if (source.kind == HybridBlockSessionStateKind::Recurrent) {
            require(result.kind == source.kind && !result.transposed && result.recurrent_destination == device &&
                        result.convolution.dense().data_ptr<float>()[3] == 17.f &&
                        result.recurrent.dense().data_ptr<float>()[13] == 29.f,
                    "hybrid recurrence changed");
            auto earlier = state;
            earlier.tokens.resize(3);
            earlier.cache_pos = 3;
            if (earlier.mtp) {
                earlier.mtp->cache_pos = 3;
                earlier.mtp->last_target_hidden = ops::zeros({1, 1, 4}, opts);
            }
            auto& old = std::get<std::vector<HybridBlockSessionState>>(earlier.payload).back();
            old.recurrent = ops::zeros({1, 3, 4, 4}, opts);
            const auto exact = SessionOps::encode(earlier, 3, 0);
            require(SessionOps::decodable_blocks({exact}) == 1, "earlier hybrid exact page is not reusable");
            const auto joined = SessionOps::decode({exact, tail}, state.tokens, 3);
            const auto& final = std::get<std::vector<HybridBlockSessionState>>(joined.payload).back();
            require(final.recurrent.dense().data_ptr<float>()[13] == 29.f,
                    "older exact page overwrote final recurrent state");
            if (predictor)
                require(joined.mtp && joined.mtp->cache_pos == 5 &&
                            joined.mtp->last_target_hidden.dense().data_ptr<float>()[0] == 21.f,
                        "older exact page overwrote the final predictor state");
            continue;
        }
        require(result.kind == source.kind && result.full_attention.ring == source.full_attention.ring &&
                    result.full_attention.capacity == source.full_attention.capacity &&
                    result.full_attention.target_device() == device,
                "hybrid KV metadata changed");
        for (const auto& [a, b] : {std::pair{result.full_attention.k, source.full_attention.k},
                                   std::pair{result.full_attention.v, source.full_attention.v},
                                   std::pair{result.convolution, source.convolution}}) {
            const auto* data = a.dense().data_ptr<float>();
            require(a.device().is_cpu() && a.numel() == b.numel() &&
                        std::equal(data, data + a.numel(), b.dense().data_ptr<float>()),
                    "hybrid prefix tensor changed");
        }
    }
}

void test_latent_checkpoint_pages(bool metal) {
    using namespace tyloi;
    using models::SessionOps;
    const auto cpu = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU);
    TextSessionState state;
    state.tokens = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29};
    state.cache_pos = static_cast<std::int64_t>(state.tokens.size());
    state.decode_position_delta = 2;
    auto& snapshot = state.payload.emplace<models::hy4_flash::Snapshot>();
    snapshot.device =
        tyloi::tensor::Device{metal ? tyloi::tensor::DeviceType::metal : tyloi::tensor::DeviceType::cuda, 0};
    snapshot.engram_context = {19, 23};
    snapshot.layers.resize(2);
    auto& indexed = snapshot.layers[0];
    indexed.kv_capacity = 10;
    indexed.kv_bits = metal ? 0 : 4;
    indexed.kv = ops::zeros({1, 10, 1}, cpu.dtype(metal ? tyloi::tensor::kFloat16 : tyloi::tensor::kInt32));
    indexed.index_capacity = 8;
    indexed.index_group_size = 4;
    indexed.records = ops::zeros({1, 2, 1}, cpu.dtype(metal ? tyloi::tensor::kFloat16 : tyloi::tensor::kInt16));
    if (metal)
        reinterpret_cast<std::uint16_t*>(indexed.kv.dense().data_ptr())[7] = 0x3c00;
    else
        indexed.kv.dense().data_ptr<std::int32_t>()[7] = 321;
    reinterpret_cast<std::int16_t*>(indexed.records.dense().data_ptr())[0] = 37;
    reinterpret_cast<std::int16_t*>(indexed.records.dense().data_ptr())[1] = 41;
    indexed.pending_values = ops::zeros({1, 4, 1}, cpu.dtype(tyloi::tensor::kFloat32));
    indexed.pending_logits = ops::clone(indexed.pending_values);
    indexed.pending_values.dense().data_ptr<float>()[0] = 5;
    indexed.selection = ops::zeros({1, 1, 1}, cpu.dtype(tyloi::tensor::kInt32));
    indexed.selection.dense().data_ptr<std::int32_t>()[0] = 3;
    auto& ring = snapshot.layers[1];
    ring.ring = true;
    ring.kv_capacity = 4;
    ring.kv = ops::zeros({1, 4, 1}, cpu.dtype(tyloi::tensor::kFloat16));
    const auto tail_without_draft = SessionOps::encode(state, 3, 3);
    auto& draft = state.mtp.emplace();
    draft.cache_pos = state.cache_pos;
    draft.last_target_hidden = ops::zeros({1, 1, 3}, cpu.dtype(tyloi::tensor::kFloat32));
    draft.last_target_hidden.dense().data_ptr<float>()[0] = 17;
    const auto first = SessionOps::encode(state, 3, 0);
    const auto second = SessionOps::encode(state, 3, 1);
    const auto third = SessionOps::encode(state, 3, 2);
    const auto tail = SessionOps::encode(state, 3, 3);
    require(SessionOps::token_count(tail) == 1 && SessionOps::decodable_blocks({first, second, third}) == 0 &&
                SessionOps::checkpoint_needs_update(tail_without_draft, state) &&
                !SessionOps::checkpoint_needs_update(tail, state),
            "latent prefix exact boundary was lost");
    auto decoded = SessionOps::decode({first, second, third, tail}, state.tokens, 3);
    const auto& loaded = std::get<models::hy4_flash::Snapshot>(decoded.payload);
    const auto& layer = loaded.layers[0];
    require(loaded.engram_context == snapshot.engram_context && decoded.decode_position_delta == 2 &&
                loaded.device == snapshot.device && layer.kv_bits == indexed.kv_bits && layer.kv.size(1) == 10 &&
                (metal ? reinterpret_cast<const std::uint16_t*>(layer.kv.dense().data_ptr())[7] == 0x3c00
                       : layer.kv.dense().data_ptr<std::int32_t>()[7] == 321) &&
                layer.index_group_size == 4 && layer.index_capacity == 8 && layer.records.size(1) == 2 &&
                reinterpret_cast<const std::int16_t*>(layer.records.dense().data_ptr())[0] == 37 &&
                reinterpret_cast<const std::int16_t*>(layer.records.dense().data_ptr())[1] == 41 &&
                layer.pending_values.dense().data_ptr<float>()[0] == 5 &&
                layer.selection.dense().data_ptr<std::int32_t>()[0] == 3,
            "latent prefix state changed");
    require(loaded.layers[1].ring && loaded.layers[1].kv.size(1) == 4 && decoded.mtp &&
                decoded.mtp->cache_pos == state.cache_pos &&
                decoded.mtp->last_target_hidden_destination == snapshot.device &&
                decoded.mtp->last_target_hidden.dense().data_ptr<float>()[0] == 17,
            "latent ring or predictor state changed");
}

void test_host_snapshots() {
    using namespace tyloi;
    using namespace tyloi::engine;
    PrefixCacheConfig prefix;
    prefix.hot_bytes = 0;
    prefix.disk_bytes = 0;
    prefix.ram_bytes = 96;
    SessionCache cache(SessionCacheConfig{}, prefix, {}, true, 0, true, true);
    require(cache.persistent_prefix_enabled(), "RAM snapshot capability did not enable prefixes");
    const auto snapshot = [](std::int64_t token, bool with_predictor) {
        TextSessionState saved;
        saved.tokens = {token};
        saved.cache_pos = 1;
        auto& blocks = saved.payload.emplace<std::vector<HybridBlockSessionState>>();
        auto& block = blocks.emplace_back();
        block.kind = HybridBlockSessionStateKind::Recurrent;
        block.convolution = ops::zeros(
            {1, 2}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
        block.recurrent = ops::zeros(
            {1, 2, 2}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
        saved.bytes = block.convolution.nbytes() + block.recurrent.nbytes();
        if (with_predictor) {
            saved.mtp.emplace();
            auto& predictor = *saved.mtp;
            predictor.last_target_hidden = ops::zeros(
                {1, 1, 2}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));
            predictor.bytes = predictor.last_target_hidden.nbytes();
            saved.bytes += predictor.bytes;
        }
        return saved;
    };
    const auto metric = [&](const char* key) {
        const auto values = cache.metrics();
        const auto value = std::find_if(values.begin(), values.end(), [&](const auto& v) { return v.first == key; });
        require(value != values.end(), "RAM prefix cache metric is missing");
        return value->second;
    };
    cache.store("", snapshot(1, false));
    cache.store("", snapshot(2, true));
    require(metric("prefix_cache_ram_bytes") == 56.0 && metric("prefix_cache_ram_blocks") == 2.0,
            "resident CPU snapshots were not counted or stored without an explicit session ID");
    for (int i = 0; i < 16; ++i)
        cache.store("", snapshot(2, true));
    require(metric("prefix_cache_ram_bytes") == 56.0 && metric("prefix_cache_ram_blocks") == 2.0,
            "repeated anonymous snapshots displaced another prefix");
    require(metric("prefix_cache_hot_bytes") == 0.0 && metric("prefix_cache_disk_bytes") == 0.0 &&
                cache.device_hot_bytes().empty() && cache.trim_hot(0) == 0,
            "RAM snapshots were charged to another tier");
    SessionCommand budget{};
    budget.kind = SessionCommand::Kind::budget;
    budget.ram_bytes = 32;
    require(cache.control(budget).count == 24 && metric("prefix_cache_ram_bytes") == 32.0,
            "RAM budget did not evict the oldest checkpoint");
    struct UnrelatedCache final : memory::HostCache {
        std::size_t reclaim(std::size_t) override {
            ++calls;
            return 0;
        }
        int calls = 0;
    };
    auto unrelated = std::make_shared<UnrelatedCache>();
    memory::register_host_cache(unrelated);
    cache.reserve_ram(std::numeric_limits<std::uint64_t>::max());
    require(metric("prefix_cache_ram_bytes") == 0 && unrelated->calls == 0,
            "evicting a RAM prefix reclaimed unrelated host caches");
    budget.ram_bytes = 0;
    require(cache.control(budget).count == 0 && !cache.persistent_prefix_enabled(),
            "zero RAM limit did not disable snapshot capture");
    auto enable = budget;
    enable.ram_bytes = 96;
    cache.control(enable);
    require(cache.persistent_prefix_enabled(), "an adjustable zero RAM limit became permanent");
    cache.store("", snapshot(3, false));
    cache.store("", snapshot(3, true));
    auto keyed = snapshot(3, false);
    keyed.input_key = "image";
    cache.store("", std::move(keyed));
    require(metric("prefix_cache_ram_blocks") == 3 && metric("prefix_cache_ram_bytes") == 80,
            "anonymous snapshots ignored predictor state or the input key");
    auto disabled = prefix;
    disabled.enabled = false;
    for (const bool host : {false, true}) {
        SessionCache off({}, disabled, {}, true, 0, !host, host);
        enable.bytes = 96;
        off.control(enable);
        require(!off.persistent_prefix_enabled() && !off.snapshot_enabled(),
                "a budget update re-enabled disabled prefix snapshots");
    }

    tyloi::cache::PrefixBlockStoreConfig storage;
    storage.cache_dir = "session-mixed-memory-test-data";
    storage.compatibility_key = "mixed";
    storage.max_disk_bytes = 0;
    storage.max_hot_bytes = prefix.ram_bytes;
    auto pages = std::make_shared<tyloi::cache::PagedPrefixCache>(storage);
    SessionCache mixed(SessionCacheConfig{}, prefix, pages, true, 0, true);
    auto media = snapshot(3, false);
    media.input_key = "media";
    mixed.store("video", std::move(media));
    const auto value = [&](const char* key) {
        for (const auto& [name, bytes] : mixed.metrics())
            if (name == key)
                return bytes;
        throw std::runtime_error("missing mixed prefix metric");
    };
    require(mixed.prefer_host_capture() && value("prefix_cache_ram_bytes") == 24 && !value("prefix_cache_hot_bytes") &&
                mixed.device_hot_bytes().empty(),
            "non-pageable snapshot was lost or charged to device memory");
    const std::int64_t token = 19;
    const auto page = std::make_shared<const std::vector<std::uint8_t>>(80);
    pages->store({}, &token, 1, page);
    require(value("prefix_cache_ram_bytes") == 24, "text and media overspent their shared RAM budget");
    SessionCommand close{};
    close.kind = SessionCommand::Kind::close;
    close.source = "video";
    require(mixed.control(close).count == 1, "media snapshot was not released");
    pages->store({}, &token, 1, page);
    require(value("prefix_cache_ram_bytes") == 80, "closing a media session did not return the page budget");
    mixed.control(budget);
    require(!mixed.persistent_prefix_enabled() && !value("prefix_cache_ram_bytes"),
            "disabled tiers retained RAM prefixes");
}

void test_paged_checkpoint_tail() {
    using namespace tyloi::cache;
    PrefixBlockStoreConfig config;
    config.cache_dir = "session-snapshot-checkpoint-test-data";
    config.compatibility_key = "checkpoint-tail";
    config.block_size_tokens = 4;
    config.max_disk_bytes = 0;
    config.max_hot_bytes = 4096;
    config.retain_tail_versions = 0;
    PagedPrefixCache cache(config);
    const auto page = [](std::uint8_t exact) { return std::make_shared<const std::vector<std::uint8_t>>(1, exact); };
    const std::vector<std::int64_t> append{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const auto first = cache.store({}, append.data(), 4, page(0));
    const auto short_checkpoint = cache.store(first, append.data() + 4, 3, page(1));
    const auto transfer = cache.store(first, append.data() + 4, 4, page(0));
    const std::int64_t generated = 99;
    cache.store(transfer, &generated, 1, page(1));

    std::vector<BlockHash> checked;
    const auto exact = [&](const BlockHash& hash) {
        checked.push_back(hash);
        const auto payloads = cache.blocks.load_prefix({hash});
        return !payloads.empty() && payloads.front()->front() == 1;
    };
    require(cache.match(append, {}, false).matched_tokens == 8, "transfer matching changed");
    const auto fallback = cache.match_checkpoint(append, {}, 0, exact);
    require(fallback.matched_tokens == 7 && fallback.blocks == std::vector{first, short_checkpoint},
            "full transfer page hid a shorter exact checkpoint");
    require(checked == std::vector{transfer, short_checkpoint}, "checkpoint search reread known ancestors");

    checked.clear();
    require(cache.match_checkpoint(append, {}, 7, exact).blocks.empty() && checked == std::vector{transfer},
            "checkpoint search probed a prefix at or below its bound");

    const auto longer = cache.store(transfer, append.data() + 8, 1, page(1));
    checked.clear();
    const auto longest = cache.match_checkpoint(append, {}, 0, exact);
    require(longest.matched_tokens == 9 && longest.blocks == std::vector{first, transfer, longer} &&
                checked == std::vector{longer},
            "checkpoint search missed the longest usable tail");
}

void test_media_prefix() {
    using namespace tyloi;
    const std::vector<MediaSpan> media{{1, 5, "A", 2}, {7, 11, "A", 2}, {14, 20, "B", 3}};
    const auto saved = media_prefix(media, 14);
    require(saved.size() == 2 && media_position_delta(saved) == -4, "a later video changed the saved prefix offset");
    const auto partial = media_prefix(media, 18);
    require(partial.back().end == 18 && media_position_delta(partial) == -5 && matches_media_prefix(partial, media, 18),
            "incorrect checkpoint inside a frame");
    std::vector<std::int64_t> prompt(21, 42);
    state::LiveSession live;
    live.tokens.assign(prompt.begin(), prompt.begin() + 14);
    live.media_spans = saved;
    const auto matches = [&](const auto& spans) { return live.matches(14, prompt, 14, {}, {}, 0, nullptr, 0, spans); };
    require(matches(media), "appending B invalidated A");
    auto changed = media;
    changed.back().key = "A";
    require(matches(changed) && !matches_media_prefix(partial, changed, 18),
            "repeated media reused the wrong occurrence");
    changed.front().key = "C";
    require(!matches(changed), "identical placeholder tokens reused another video");
    changed = media;
    --changed.back().begin;
    require(!matches(changed), "an additional span overlapped the old prefix");
    changed = media;
    ++changed[1].begin;
    require(!matches(changed), "shifted video group reused the old prefix");
    require(!matches_media_prefix(saved, {}, 14) && !matches_media_prefix({}, media, 14),
            "text and three-axis position histories matched");
}

} // namespace

int main() try {
    test_media_prefix();
    test_stale_session_payload_is_rejected();
    {
        using tyloi::state::LiveSession;
        LiveSession live{{1, 2, 3}, "conversation", "media-key", 7};
        const std::vector<std::int64_t> prompt{1, 2, 3, 4};
        require(live.matches(3, prompt, 3, "conversation", "media-key", 7, nullptr, 0),
                "committed live continuation was not reusable");
        require(!live.matches(0, prompt, 3, "conversation", "media-key", 7, nullptr, 0),
                "reset state retained a live continuation");
        require(!live.matches(3, {1, 9, 3, 4}, 3, "conversation", "media-key", 7, nullptr, 0),
                "edited history reused live storage");
        require(!live.matches(3, {1, 2, 3}, 3, "conversation", "media-key", 7, nullptr, 0),
                "live continuation did not leave a token for logits");
        require(!live.matches(3, prompt, 2, "conversation", "media-key", 7, nullptr, 0),
                "live continuation exceeded the stable prefix boundary");
        require(!live.matches(3, prompt, 3, "another", "media-key", 7, nullptr, 0),
                "live continuation crossed sessions");
        require(!live.matches(3, prompt, 3, "conversation", "changed-media", 7, nullptr, 0),
                "live continuation crossed media identities");
        require(!live.matches(3, prompt, 3, "conversation", "media-key", 8, nullptr, 0),
                "cache invalidation retained a live continuation");
        const auto* predictor = reinterpret_cast<const tyloi::models::Mtp*>(&live);
        require(!live.matches(3, prompt, 3, "conversation", "media-key", 7, predictor, 0),
                "ordinary state reused a speculative continuation");
        live.predictor = predictor;
        live.predictor_position = 2;
        live.last_hidden = tyloi::ops::zeros({1, 1, 2}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU));
        require(live.matches(3, prompt, 3, "conversation", "media-key", 7, predictor, 2),
                "speculative continuation was not reusable");
        require(!live.matches(3, prompt, 3, "conversation", "media-key", 7, predictor, 3),
                "changed predictor boundary reused a live continuation");
        tyloi::engine::SessionCache cache({}, {});
        const auto revision = cache.revision();
        cache.control({tyloi::engine::SessionCommand::Kind::metrics});
        require(cache.revision() == revision, "metrics invalidated live sessions");
        cache.control({tyloi::engine::SessionCommand::Kind::clear});
        require(cache.revision() != revision, "explicit clear retained live sessions");
    }
    test_prefix_identity_survives_backbone_aliases();
    test_prefix_model_switch();
    test_full_checkpoint_growth();
    test_paged_checkpoint_tail();
    test_host_snapshots();
    test_hybrid_checkpoint_pages(false);
    test_hybrid_checkpoint_pages(true);
    test_hybrid_checkpoint_pages(true, true);
    test_latent_checkpoint_pages(false);
    test_latent_checkpoint_pages(true);
    tyloi::engine::SessionSnapshotCache<State> cache({2, 2, 100});
    cache.store("a", {{1}, "", 10}, same_snapshot);
    cache.store("a", {{1, 2}, "", 20}, same_snapshot);
    cache.store("b", {{1}, "", 10}, same_snapshot);

    auto match = cache.find_best("b", {1, 9}, 2, [](const State&) { return true; });
    require(match && match->session_id == "b", "requested session must win ties");
    cache.record_hit(*match);
    require(cache.metrics().hits == 1, "cache hit must be recorded");

    cache.store("a", {{1, 2, 3}, "", 30}, same_snapshot);
    match = cache.find_best("a", {1, 9}, 2, [](const State&) { return true; });
    require(match && match->session_id == "b", "oldest per-session snapshot must be evicted");
    require(cache.fork("a", "c") == 2, "fork must copy retained snapshots");
    require(cache.metrics().sessions == 2, "fork must respect session limit");

    tyloi::engine::SessionSnapshotCache<State> budget({4, 4, 25});
    budget.store("a", {{1}, "", 10}, same_snapshot);
    budget.store("b", {{2}, "", 20}, same_snapshot);
    require(budget.metrics().sessions == 1, "byte budget must evict LRU state");
    require(budget.metrics().bytes == 20, "byte accounting must stay exact");
    require(budget.trim(10) == 20, "trim must release oversized LRU snapshots");
    require(budget.max_bytes() == 25, "trim must preserve the configured limit");
    budget.store("c", {{3}, "", 10}, same_snapshot);
    budget.store("d", {{4}, "", 10}, same_snapshot);
    require(budget.set_limit(10) == 10, "budget shrink must evict the oldest snapshot");
    require(!budget.find_best("c", {3, 9}, 2, [](const State&) { return true; }), "LRU victim must be removed");
    require(budget.find_best("d", {4, 9}, 2, [](const State&) { return true; }).has_value(),
            "newest snapshot must remain");
    require(budget.set_limit(0) == 10 && !budget.enabled(), "zero allowance must empty and disable the hot tier");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
