#include "tests/support/check.h"
#include "engine/models/session/cache.h"
#include "engine/models/session/paged.h"
#include "engine/models/session/ram_session.h"
#include "engine/models/qwen4/session_codec.h"
#include "engine/load.h"
#include "engine/backends/cuda/executor/config.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/state/kv/qsa/session.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/state/session/prefix_cache.h"
#include "engine/io/reader.h"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <system_error>

using tyloi::models::SessionOps;
using tyloi::state::qsa::IndexArchive;
using tyloi::state::qsa::Session;
namespace qwen = tyloi::models::qwen4;

using tyloi::test::require;

tyloi::memory::KvOptions adaptive_qsa_policy(const std::string& placement) {
    tyloi::memory::KvOptions policy;
    policy.placement = placement;
    tyloi::engine::KvLoadOptions options;
    options.placement = placement;
    options.qsa_mode = tyloi::engine::QsaCacheMode::adaptive;
    tyloi::cuda::configure_qsa_kv_memory(policy, options, true);
    require(policy.placement == placement && policy.qsa_ram_bits == 8 && !policy.qsa_fixed_precision,
            "Production adaptive QSA did not select adaptive Affine8 RAM images");
    return policy;
}

void check_session_layout_keys() {
    using namespace tyloi::cuda;
    CudaLoadConfig options;
    const auto standard = session_layout_key(options, true);
    require(standard.empty(), "default single-device prefix key changed");
    options.layer_placement.devices = {0};
    options.layer_placement.prepare(4);
    require(session_layout_key(options, true) == standard, "explicit primary device changed the prefix key");
    require(session_layout_key(options, false) != standard, "different recurrent layouts shared a prefix");
    options.layer_placement.devices = {1};
    options.layer_placement.prepare(4);
    require(session_layout_key(options, true) != standard, "different primary devices shared a prefix");
    options.layer_placement.devices = {0, 1};
    options.layer_placement.prepare(4);
    const auto split = session_layout_key(options, true);
    options.layer_placement.layer_devices = {0, 1, 1, 1};
    require(split != standard && split != session_layout_key(options, true), "layer placements shared a prefix");
    options.layer_placement = {};
    options.tensor_parallel.devices = {0, 1};
    const auto tensor = session_layout_key(options, true);
    options.tensor_parallel.split = {1.0, 3.0};
    require(tensor != standard && tensor != session_layout_key(options, true), "tensor splits shared a prefix");
}

void check_adaptive_qsa_policy() {
    using tyloi::cuda::configure_qsa_kv_memory;
    using tyloi::cuda::qsa_session_key;
    using tyloi::engine::KvLoadOptions;
    using tyloi::engine::QsaCacheMode;
    using tyloi::memory::KvOptions;

    tyloi::memory::KvOptions fixed;
    KvLoadOptions safe;
    safe.allocation = tyloi::engine::KvAllocationMode::safe;
    tyloi::memory::KvOptions reserved;
    configure_qsa_kv_memory(reserved, safe, true);
    require(reserved.preallocate_context && reserved.placement == "ram" && reserved.qsa_ram_bits == 8,
            "Safe sparse KV must reserve canonical RAM storage");
    tyloi::memory::KvOptions dense;
    configure_qsa_kv_memory(dense, safe, false);
    require(dense.preallocate_context && dense.placement == "vram" && !dense.qsa_ram_bits,
            "Safe dense KV must remain in VRAM");
    safe.allocation = tyloi::engine::KvAllocationMode::streaming;
    reserved.placement = "auto_ssd";
    configure_qsa_kv_memory(reserved, safe, true);
    require(!reserved.preallocate_context && reserved.placement == "auto_ssd",
            "Streaming KV must retain its placement without a context reservation");
    configure_qsa_kv_memory(fixed, {}, true);
    require(fixed.qsa_ram_bits == 8 && fixed.qsa_fixed_precision &&
                qsa_session_key(fixed) == ";qsa-ram-session=8-fixed",
            "Default fixed INT8 QSA changed");
    for (const auto* placement : {"ram", "auto", "auto_ssd"})
        require(qsa_session_key(adaptive_qsa_policy(placement)) == ";qsa-ram-session=8",
                "Adaptive QSA must use a distinct prefix identity");

    tyloi::memory::KvOptions vram;
    vram.placement = "vram";
    configure_qsa_kv_memory(vram, {}, true);
    auto inherited_ram = vram;
    inherited_ram.qsa_ram_bits = 8;
    inherited_ram.qsa_fixed_precision = true;
    configure_qsa_kv_memory(inherited_ram, {}, true);
    require(inherited_ram.qsa_ram_bits == 0 && inherited_ram.qsa_fixed_precision,
            "explicit VRAM placement inherited the RAM-only quantized cache");
    KvLoadOptions relative;
    relative.precision.raw = tyloi::state::RawKvPrecision::int8;
    auto default_int8 = tyloi::cuda::kv_memory_options(&relative.precision);
    default_int8.placement = "vram";
    configure_qsa_kv_memory(default_int8, relative, true);
    require(default_int8.qsa_ram_bits == 0 && default_int8.qsa_fixed_precision,
            "default INT8 precision did not reach the resident QSA cache");
    auto relative_ram = tyloi::cuda::kv_memory_options(&relative.precision);
    relative_ram.placement = "ram";
    configure_qsa_kv_memory(relative_ram, relative, true);
    require(relative_ram.qsa_ram_bits == 8 && relative_ram.qsa_fixed_precision,
            "relative INT8 did not select compact QSA RAM storage");
    KvLoadOptions packed;
    packed.precision.turboquant_bits = 8;
    auto turbo = tyloi::cuda::kv_memory_options(&packed.precision);
    turbo.placement = "ram";
    configure_qsa_kv_memory(turbo, packed, true);
    require(!turbo.qsa_ram_bits && !turbo.qsa_fixed_precision, "TurboQuant was incorrectly routed through compact QSA");
    require(vram.placement == "vram" && !vram.qsa_ram_bits, "Default VRAM KV was moved into RAM");
    KvLoadOptions adaptive;
    adaptive.qsa_mode = QsaCacheMode::adaptive;
    bool rejected = false;
    try {
        configure_qsa_kv_memory(vram, adaptive, true);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && vram.placement == "vram" && !vram.qsa_ram_bits,
            "Explicit adaptive mode must not change VRAM placement");

    KvLoadOptions automatic;
    automatic.qsa_mode = QsaCacheMode::automatic;
    auto automatic_policy = tyloi::cuda::kv_memory_options();
    automatic_policy.placement = "ram";
    configure_qsa_kv_memory(automatic_policy, automatic, true);
    require(automatic_policy.qsa_ram_bits == 8 && automatic_policy.qsa_fixed_precision,
            "Typed automatic mode did not select fixed Affine8 RAM images");
    KvLoadOptions adaptive_mode;
    adaptive_mode.qsa_mode = QsaCacheMode::adaptive;
    auto adaptive_policy = tyloi::cuda::kv_memory_options();
    adaptive_policy.placement = "ram";
    configure_qsa_kv_memory(adaptive_policy, adaptive_mode, true);
    require(adaptive_policy.qsa_ram_bits == 8 && !adaptive_policy.qsa_fixed_precision,
            "Typed adaptive mode did not select adaptive Affine8 RAM images");
}

void failed_restore(tyloi::cuda::QsaTqCache& runtime, const Session& state, bool borrow) {
    auto broken = state;
    const auto id = std::min<std::size_t>(513, broken.index.size() - 1);
    broken.index[id] = std::make_shared<IndexArchive>();
    broken.index[id]->resident = std::make_shared<const std::vector<std::uint8_t>>(1);
    bool rejected = false;
    try {
        runtime.restore_session(broken, borrow);
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected && runtime.stats().resident_bytes == 0, "Failed prefix restore retained partial RAM KV");
}
void same(const tyloi::tensor::DenseTensor& a, const tyloi::tensor::DenseTensor& b) {
    require(a.sizes() == b.sizes() && !std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()),
            "Compressed prefix changed exact index selection or attention output");
}

void index_archive_slices(const std::filesystem::path& directory) {
    constexpr std::size_t width = 128, raw = 8 * width, stride = 2 * (width + 2), length = raw + stride, padding = 13;
    auto payload = std::make_shared<std::vector<std::uint8_t>>(padding + length + 9);
    for (std::size_t i = 0; i < payload->size(); ++i)
        (*payload)[i] = std::uint8_t(i * 29 + 7);
    std::vector<std::uint8_t> output(stride + 8, 0xa5);
    const auto verify = [&] {
        require(std::equal(output.begin() + 4, output.end() - 4, payload->begin() + padding + raw),
                "Index suffix bytes changed");
        for (int i = 0; i < 4; ++i)
            require(output[i] == 0xa5 && output[output.size() - 1 - i] == 0xa5,
                    "Index slice overwrote destination guards");
    };
    IndexArchive archive;
    archive.resident = std::make_shared<const std::vector<std::uint8_t>>(payload->begin() + padding,
                                                                         payload->begin() + padding + length);
    archive.read_slice_into(raw, output.data() + 4, stride, length);
    verify();
    auto source = std::make_shared<tyloinfer::qsa::RamKvReadSource>();
    source->bytes = payload->size();
    unsigned direct = 0, vector = 0;
    source->read_range = [&](std::size_t, std::size_t) -> std::vector<std::uint8_t> {
        ++vector;
        throw std::runtime_error("Direct index slice allocated a full archive");
    };
    source->read_range_into = [&](std::size_t at, std::uint8_t* destination, std::size_t count) {
        ++direct;
        require(at == padding + raw && count == stride, "Index restore read its unused FP32 companion");
        std::memcpy(destination, payload->data() + at, count);
    };
    archive.bind(source, padding, length);
    archive.read_slice_into(raw, output.data() + 4, stride, length);
    verify();
    require(direct == 1 && vector == 0, "Index slice did not use direct retained I/O");
    for (int bad = 0; bad < 3; ++bad) {
        bool rejected = false;
        try {
            if (bad == 0)
                archive.read_slice_into(length, output.data() + 4, 1, length);
            if (bad == 1)
                archive.read_slice_into(raw, nullptr, stride, length);
            if (bad == 2)
                archive.read_slice_into(raw, output.data() + 4, stride, length + 1);
        } catch (const std::exception&) {
            rejected = true;
        }
        require(rejected && direct == 1 && vector == 0, "Invalid index slice reached its reader");
    }
    archive.read_slice_into(length, nullptr, 0, length);
    require(direct == 1, "Empty index slice performed I/O");
    source->bytes = padding + length - 1;
    bool truncated = false;
    try {
        archive.read_slice_into(raw, output.data() + 4, stride, length);
    } catch (const std::out_of_range&) {
        truncated = true;
    }
    require(truncated && direct == 1, "Truncated retained index extent was accepted");
    source->bytes = payload->size();
    source->read_range_into = {};
    source->read_range = [&](std::size_t at, std::size_t count) {
        ++vector;
        require(at == padding + raw && count == stride, "Vector-only index reader received the wrong slice");
        return std::vector<std::uint8_t>(payload->begin() + at, payload->begin() + at + count);
    };
    archive.read_slice_into(raw, output.data() + 4, stride, length);
    verify();
    require(vector == 1, "Vector-only reader was not retained");
    tyloi::cache::QsaKvStoreConfig config;
    config.directory = directory.string();
    config.buffer_bytes = config.budget_bytes = 4096;
    auto store = std::make_shared<tyloi::cache::QsaKvStore>(config);
    IndexArchive session;
    session.store = store;
    session.block = store->write({payload->begin() + padding, payload->begin() + padding + length});
    store->flush();
    session.read_slice_into(raw, output.data() + 4, stride, length);
    verify();
    std::cout << "Index archive slices: exact INT16 suffix, direct/vector/session/resident sources, full geometry and "
                 "destination bounds PASS\n";
}
void run(int bits, size_t page, const std::filesystem::path& directory,
         const tyloi::memory::KvOptions* adaptive = nullptr) {
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    constexpr int heads = 6, kh = 2, width = 63, iw = 7, length = 160, prefix = 129;
    tyloi::cuda::QsaTqCache runtime(length, heads, kh, width, 1, iw, 32, f,
                                    adaptive && adaptive->placement == "auto_ssd",
                                    adaptive ? adaptive->qsa_ram_bits : std::optional<int>{bits},
                                    adaptive ? (directory / "session-kv").string() : std::string{},
                                    adaptive ? adaptive->qsa_fixed_precision : true);
    require(runtime.supports_session(), "RAM QSA policy did not support sessions");
    std::vector<float> kv(length * kh * width), raw_data(length * iw), query_data(length * heads * width),
        iq_data(length * iw);
    for (size_t i = 0; i < kv.size(); ++i)
        kv[i] = .13f * std::sin(float(i) * .017f);
    for (size_t i = 0; i < raw_data.size(); ++i) {
        raw_data[i] = std::sin(float(i) * .071f);
        iq_data[i] = std::cos(float(i) * .029f);
    }
    for (size_t i = 0; i < query_data.size(); ++i)
        query_data[i] = .2f * std::cos(float(i) * .011f);
    auto values = ::tyloi::cuda::tensor(kv, f).reshape({1, length, kh, width}),
         raw = ::tyloi::cuda::tensor(raw_data, f).reshape({1, length, iw});
    auto query = ::tyloi::cuda::tensor(query_data, f).reshape({1, length, heads, width}).permute({0, 2, 1, 3});
    auto iq = ::tyloi::cuda::tensor(iq_data, f).reshape({1, length, 1, iw});
    const auto pool = [](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
    const auto append = [&](int begin, int count) {
        auto positions =
            ::tyloi::cuda::arange(begin, begin + count, f.dtype(tyloi::tensor::kInt64)).reshape({1, count});
        return runtime
            .forward(query.narrow(2, begin, count), values.narrow(1, begin, count), values.narrow(1, begin, count),
                     iq.narrow(1, begin, count), raw.narrow(1, begin, count), positions, pool, false,
                     ::tyloi::cuda::zeros({1, count, heads, width}, f))
            .to(tyloi::tensor::kCPU)
            .contiguous();
    };
    append(0, prefix);
    TextSessionState state;
    state.cache_pos = prefix;
    for (int i = 0; i < prefix; ++i)
        state.tokens.push_back(i + 1);
    std::vector<qwen::LayerSnapshot> layers(3);
    layers[0].ram = runtime.capture_session(prefix);
    require(layers[0].ram && layers[0].ram->ram_bits == bits, "QSA session lost its canonical precision");
    layers[1].convolution = ::tyloi::cuda::full({1, 3, 7}, .25, f);
    layers[1].recurrent = ::tyloi::cuda::full({2, 5, 5}, .125, f);
    layers[1].ple_convolution = ::tyloi::cuda::full({1, 2, 7}, .375, f);
    layers[1].ple_tokens = {11, 19};
    layers[1].ple_batch = 1;
    layers[2].keys = ::tyloi::cuda::full({1, prefix, 13}, .25, f);
    layers[2].values = ::tyloi::cuda::full({1, prefix, 13}, .5, f);
    layers[2].index = ::tyloi::cuda::full({1, prefix, 7}, .75, f);
    auto& target = state.payload.emplace<qwen::Snapshot>();
    target.variant = qwen::Variant::preview;
    target.layers = std::move(layers);
    target.positions = ::tyloi::cuda::arange(prefix, f.dtype(tyloi::tensor::kInt64)).reshape({1, prefix});
    state.mtp.emplace();
    state.mtp->cache_pos = prefix;
    state.mtp->last_target_hidden = ::tyloi::cuda::zeros({1, 1, 5}, f);
    qwen::LayerSnapshot head;
    auto head_cache = runtime.capture_session(prefix);
    for (auto& archive : head_cache->index)
        archive = std::make_shared<IndexArchive>(*archive);
    head.ram = std::move(head_cache);
    auto& predictor = state.mtp->payload.emplace<qwen::MtpSnapshot>();
    predictor.variant = qwen::Variant::preview;
    predictor.layers.push_back(std::move(head));
    predictor.positions.push_back(target.positions.dense().clone());
    predictor.lengths.push_back(prefix);
    const auto expected = append(prefix, 3);
    {
        auto sliced = *std::get<qwen::Snapshot>(state.payload).layers[0].ram;
        auto reads = std::make_shared<std::size_t>(0);
        for (auto& archive : sliced.index) {
            const auto bytes = archive->read();
            auto reader = std::make_shared<tyloinfer::qsa::RamKvReadSource>();
            reader->bytes = bytes->size();
            reader->read_range_into = [bytes, reads](std::size_t at, std::uint8_t* destination, std::size_t count) {
                require(at == 8 * iw && count == 2 * (iw + 2), "Borrowed index restore requested unused FP32 data");
                ++*reads;
                std::memcpy(destination, bytes->data() + at, count);
            };
            archive = std::make_shared<IndexArchive>();
            archive->bind(reader, 0, bytes->size());
        }
        runtime.reset();
        runtime.restore_session(sliced, true);
        same(expected, append(prefix, 3));
        require(*reads == sliced.index.size(), "Borrowed index restore did not read each exact INT16 slice once");
    }
    std::vector<SessionBlockPayload> payloads;
    for (size_t i = 0; i < (prefix + page - 1) / page; ++i)
        payloads.push_back(SessionOps::encode(state, page, i));
    auto decoded = SessionOps::decode(payloads, state.tokens, page);
    auto packed = std::get<qwen::Snapshot>(decoded.payload).layers[0].ram;
    require(packed && packed->kv->blocks.front().image && !packed->kv->blocks.front().backing,
            "Standalone codec lost its resident payload");
    runtime.reset();
    failed_restore(runtime, *packed, false);
    runtime.reset();
    runtime.restore_session(*packed, false);
    same(expected, append(prefix, 3));
    require(decoded.mtp && std::get<qwen::MtpSnapshot>(decoded.mtp->payload).layers.size() == 1 &&
                std::get<qwen::MtpSnapshot>(decoded.mtp->payload).layers[0].ram,
            "Compressed native MTP prefix omitted its head KV");
    runtime.reset();
    runtime.restore_session(*std::get<qwen::MtpSnapshot>(decoded.mtp->payload).layers[0].ram, false);
    same(expected, append(prefix, 3));
    {
        // A normal checkpoint may already be on SSD when the same token
        // boundary gains MTP state in disposable RAM. Read the new version
        // before RAM pressure eventually writes it to the same SSD key.
        auto ordinary = state;
        ordinary.mtp.reset();
        tyloi::cache::PrefixBlockStoreConfig upgrade;
        upgrade.cache_dir = directory / "ram-upgrade";
        upgrade.compatibility_key = "mtp-upgrade-" + std::to_string(bits) + "-" + std::to_string(page);
        upgrade.block_size_tokens = page;
        upgrade.max_disk_bytes = upgrade.max_hot_bytes = 8 << 20;
        upgrade.max_pending_bytes = 0;
        upgrade.min_disk_free_bytes = 0;
        upgrade.spill_hot_on_eviction = true;
        tyloi::cache::PagedPrefixCache cache(upgrade);
        cache.blocks.clear();
        std::vector<tyloi::cache::BlockHash> blocks;
        tyloi::cache::BlockHash parent{};
        for (size_t i = 0; i < payloads.size(); ++i) {
            const auto at = i * page, count = std::min(page, state.tokens.size() - at);
            parent = cache.store(parent, state.tokens.data() + at, count, SessionOps::encode(ordinary, page, i));
            blocks.push_back(parent);
        }
        cache.blocks.trim_hot();
        cache.blocks.flush();
        const auto previous = cache.blocks.borrow(blocks.back());
        require(bool(previous), "Missing ordinary SSD checkpoint");
        const auto i = payloads.size() - 1, at = i * page, count = state.tokens.size() - at;
        cache.replace(i ? blocks[i - 1] : tyloi::cache::BlockHash{}, state.tokens.data() + at, count, payloads.back());
        require(!cache.blocks.borrow(blocks.back()), "RAM MTP upgrade borrowed an obsolete ordinary SSD checkpoint");
        auto prompt = state.tokens;
        prompt.push_back(999);
        auto upgraded = SessionOps::load_prefix(cache.blocks, blocks, prompt, true);
        require(upgraded.mtp && upgraded.mtp->cache_pos == prefix && upgraded.tokens.size() == prefix &&
                    std::get<qwen::MtpSnapshot>(upgraded.mtp->payload).layers.size() == 1 &&
                    std::get<qwen::MtpSnapshot>(upgraded.mtp->payload).layers[0].ram,
                "Deferred RAM MTP checkpoint was lost behind an older SSD file");
        runtime.reset();
        runtime.restore_session(*std::get<qwen::MtpSnapshot>(upgraded.mtp->payload).layers[0].ram, false);
        same(expected, append(prefix, 3));
        cache.blocks.trim_hot();
        cache.blocks.flush();
        const auto current = cache.blocks.borrow(blocks.back());
        require(current && current != previous && current->payload_bytes > previous->payload_bytes,
                "RAM MTP upgrade did not become the new durable file version");
        std::cout << "RAM MTP upgrade supersedes older SSD checkpoint without eager persistence PASS bits=" << bits
                  << " page=" << page << "\n";
    }
    tyloi::cache::PrefixBlockStoreConfig cfg;
    cfg.cache_dir = directory;
    cfg.compatibility_key = "packed-prefix-" + std::to_string(bits) + "-" + std::to_string(page);
    const auto base_key = cfg.compatibility_key;
    if (adaptive)
        cfg.compatibility_key += tyloi::cuda::qsa_session_key(*adaptive);
    cfg.block_size_tokens = page;
    cfg.max_disk_bytes = 8 << 20;
    cfg.max_hot_bytes = 0;
    cfg.max_pending_bytes = 0;
    cfg.min_disk_free_bytes = 0;
    tyloi::cache::PagedPrefixCache cache(cfg);
    std::vector<tyloi::cache::BlockHash> blocks;
    tyloi::cache::BlockHash parent{};
    cache.blocks.clear();
    for (size_t i = 0; i < payloads.size(); ++i) {
        const auto at = i * page, count = std::min(page, state.tokens.size() - at);
        parent = cache.store(parent, state.tokens.data() + at, count, payloads[i]);
        blocks.push_back(parent);
    }
    cache.blocks.flush();
    if (adaptive) {
        auto fixed = *adaptive;
        fixed.qsa_fixed_precision = true;
        auto fixed_config = cfg;
        fixed_config.compatibility_key = base_key + tyloi::cuda::qsa_session_key(fixed);
        tyloi::cache::PagedPrefixCache fixed_cache(fixed_config);
        require(fixed_cache.blocks.compatibility_hash() != cache.blocks.compatibility_hash() &&
                    fixed_cache.blocks.metrics().disk_blocks == 0 && !fixed_cache.blocks.borrow(blocks.back()),
                "Fixed INT8 policy saw adaptive QSA prefix pages");
    }
    auto prompt = state.tokens;
    prompt.push_back(999);
    const auto previous_disk_hits = cache.blocks.metrics().disk_hits;
    auto imported = SessionOps::load_prefix(cache.blocks, blocks, prompt, true);
    require(imported.tokens == state.tokens, "Streamed prefix selected the wrong recurrent boundary");
    require(cache.blocks.metrics().disk_hits == previous_disk_hits + blocks.size(),
            "SSD prefix did not count its restored pages");
    auto restored = std::get<qwen::Snapshot>(imported.payload).layers[0].ram;
    require(restored->resident_bytes() < packed->resident_bytes(), "SSD prefix retained duplicate RAM payloads");
    for (size_t i = 0; i < restored->kv->blocks.size(); ++i)
        require(!restored->kv->blocks[i].image && restored->kv->blocks[i].backing && !restored->index[i]->resident,
                "SSD prefix failed to attach immutable ranges");
    {
        // Compare the original codec with the common encoding entry on real
        // borrowed files, including the exact recurrent/MTP checkpoint. Count
        // underlying positional reads, not callbacks or logical KV requests.
        std::map<const tyloi::io::FileRangeReader*, std::shared_ptr<const tyloi::io::FileRangeReader>> readers;
        const auto collect = [&](const auto& layers) {
            for (const auto& layer : layers)
                if (layer.ram)
                    for (const auto& block : layer.ram->kv->blocks)
                        if (block.backing && block.backing->source && block.backing->source->file_reader) {
                            const auto& reader = block.backing->source->file_reader;
                            readers.try_emplace(reader.get(), reader);
                        }
        };
        collect(std::get<qwen::Snapshot>(imported.payload).layers);
        if (imported.mtp)
            collect(std::get<qwen::MtpSnapshot>(imported.mtp->payload).layers);
        require(!readers.empty(), "Prefix encoding fixture has no actual borrowed file readers");
        const auto calls = [&] {
            std::uint64_t total = 0;
            for (const auto& [_, reader] : readers)
                total += reader->stats().calls;
            return total;
        };
        const auto index = payloads.size() - 1;
        const auto before = calls();
        const auto reference = qwen::encode_block(imported, page, index);
        const auto middle = calls();
        const auto encoded = SessionOps::encode(imported, page, index);
        const auto after = calls();
        require(reference && encoded && *reference == *encoded && *encoded == *payloads[index],
                "Shared sequential prefix reads changed borrowed checkpoint bytes");
        require(middle > before && after > middle && after - middle < middle - before,
                "Shared prefix encoding did not coalesce actual small file reads");
    }
    const auto previous = cache.blocks.borrow(blocks.front());
    cache.replace({}, state.tokens.data(), page, payloads.front());
    cache.blocks.flush();
    require(cache.blocks.borrow(blocks.front()) != previous, "Prefix replacement reused a stale file lease");
    for (size_t start = 0; start < size_t(prefix); start += page) {
        const auto first = start / 4, last = std::min(start + page, size_t(prefix)) / 4;
        for (auto id = first; id < last; ++id) {
            const auto& b = restored->kv->blocks[id].backing;
            const auto& index = restored->index[id];
            require(b && b->source && b->source == restored->kv->blocks[first].backing->source &&
                        b->source == index->source && index->offset == b->offset + b->key_bytes + b->value_bytes,
                    "Prefix page did not share its immutable KV/index range reader");
        }
    }
    runtime.reset();
    runtime.restore_session(*restored, false);
    same(expected, append(prefix, 3));
    require(bool(std::get<qwen::MtpSnapshot>(imported.mtp->payload).layers[0].ram->kv->blocks.front().backing),
            "SSD prefix did not retain the MTP head KV");
    bool clear_blocked = false;
    try {
        cache.blocks.clear();
    } catch (const std::system_error& error) {
        clear_blocked = error.code() == std::errc::device_or_resource_busy;
    }
    require(clear_blocked, "Prefix clear did not protect active SSD readers");
    runtime.reset();
    runtime.restore_session(*restored, true);
    {
        tyloi::cuda::QsaTqCache peer(length, heads, kh, width, 1, iw, 32, f,
                                     adaptive && adaptive->placement == "auto_ssd",
                                     adaptive ? adaptive->qsa_ram_bits : std::optional<int>{bits},
                                     adaptive ? (directory / "peer-kv").string() : std::string{},
                                     adaptive ? adaptive->qsa_fixed_precision : true);
        peer.restore_session(*restored, true);
        const auto original = runtime.ram()->snapshot(prefix / 4), shared = peer.ram()->snapshot(prefix / 4);
        std::size_t shared_bytes = 0;
        for (std::size_t id = 0; id < shared->blocks.size(); ++id)
            if (original->blocks[id].image) {
                const auto& image = shared->blocks[id].image;
                require(image && image->shared_prefix_allocation && image->key == original->blocks[id].image->key &&
                            image->value == original->blocks[id].image->value,
                        "Prefix restore duplicated resident encoded KV");
                shared_bytes += image->bytes();
            }
        require(shared_bytes > 0, "Prefix restore did not reuse any resident encoded KV");
        runtime.reset();
        auto positions = ::tyloi::cuda::arange(prefix, prefix + 3, f.dtype(tyloi::tensor::kInt64)).reshape({1, 3});
        const auto output = peer.forward(query.narrow(2, prefix, 3), values.narrow(1, prefix, 3),
                                         values.narrow(1, prefix, 3), iq.narrow(1, prefix, 3), raw.narrow(1, prefix, 3),
                                         positions, pool, false, ::tyloi::cuda::zeros({1, 3, heads, width}, f))
                                .to(tyloi::tensor::kCPU)
                                .contiguous();
        same(expected, output);
    }
    runtime.restore_session(*restored, true);
    same(expected, append(prefix, 3));
    runtime.reset();
    runtime.restore_session(*std::get<qwen::MtpSnapshot>(imported.mtp->payload).layers[0].ram, true);
    same(expected, append(prefix, 3));
    require(cache.metrics().writes == payloads.size() + 1, "Prefix reuse wrote pages beyond the explicit replacement");
    auto truncated = std::make_shared<std::vector<uint8_t>>(*payloads.back());
    truncated->resize(truncated->size() - 1);
    payloads.back() = truncated;
    bool rejected = false;
    try {
        (void)SessionOps::decode(payloads, state.tokens, page);
    } catch (const CudaSessionStateError&) {
        rejected = true;
    }
    require(rejected, "Truncated packed prefix was accepted");
    if (!adaptive || adaptive->placement != "auto_ssd") {
        auto snapshot = runtime.capture_session(prefix + 3);
        auto archive = snapshot->index.back();
        require(bool(archive->resident), "New index archive did not retain its RAM image");
        auto reader = archive->read();
        const auto capacity = reader->capacity(), charged = tyloi::cuda::tensor_host_bytes.load();
        archive->resident.reset();
        require(tyloi::cuda::tensor_host_bytes.load() == charged && reader->size() == 8 * iw + 2 * (iw + 2),
                "Index archive released its charge while a reader retained the image");
        reader.reset();
        require(tyloi::cuda::tensor_host_bytes.load() == charged - capacity,
                "Index archive did not release its host charge with the last reader");
    }
    std::cout << "Packed QSA prefix, exact INT16 index, unaligned pages, retained SSD file and continuation PASS bits="
              << bits << " page=" << page << "\n";
}
void pressure(const std::filesystem::path& directory) {
    // The physical cap includes pinned slabs and staging, alongside the encoded KV.
    constexpr std::size_t cap = 8 << 20;
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    tyloi::memory::KvOptions policy;
    policy.placement = "auto_ssd";
    policy.ram_limit_set = true;
    policy.ram_limit = cap;
    executor.init_kv(policy, true);
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    constexpr int n = 8192, heads = 6, kh = 2, width = 63, iw = 4;
    tyloi::cuda::QsaTqCache runtime(n + 16, heads, kh, width, 1, iw, 64, f, true, 16, (directory / "session").string());
    const auto append = [&](int start, int count) {
        auto values = ::tyloi::cuda::full({1, count, kh, width}, .03125, f),
             query = ::tyloi::cuda::zeros({1, heads, count, width}, f.dtype(tyloi::tensor::kFloat16));
        auto raw = ::tyloi::cuda::zeros({1, count, iw}, f), iq = ::tyloi::cuda::zeros({1, count, 1, iw}, f);
        auto positions =
            ::tyloi::cuda::arange(start, start + count, f.dtype(tyloi::tensor::kInt64)).reshape({1, count});
        const auto pool = [](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
        auto destination = ::tyloi::cuda::empty({1, count, heads, width}, f);
        return runtime
            .forward(query, values, values, iq, raw, positions, pool, false,
                     ::tyloi::cuda::zeros({1, count, heads, width}, f), destination)
            .to(tyloi::tensor::kCPU)
            .contiguous();
    };
    append(0, n);
    runtime.wait();
    TextSessionState state;
    state.cache_pos = n;
    for (int i = 0; i < n; ++i)
        state.tokens.push_back(i + 1);
    qwen::LayerSnapshot layer;
    layer.ram = runtime.capture_session(n);
    std::array<size_t, 4> tiers{};
    for (const auto& b : layer.ram->kv->blocks)
        ++tiers[unsigned(b.tier)];
    require(tiers[0] && tiers[1] && tiers[2] && tiers[3], "Pressure prefix did not cover all four real RAM/SSD tiers");
    auto& target = state.payload.emplace<qwen::Snapshot>();
    target.variant = qwen::Variant::preview;
    target.layers.push_back(std::move(layer));
    target.positions = ::tyloi::cuda::arange(n, f.dtype(tyloi::tensor::kInt64)).reshape({1, n});
    const auto expected = append(n, 3);
    const auto expected_continuation = append(n + 3, 12);
    tyloi::cache::PrefixBlockStoreConfig cfg;
    cfg.cache_dir = directory / "prefix";
    cfg.compatibility_key = "four-real-tiers";
    cfg.block_size_tokens = 256;
    cfg.max_disk_bytes = 64 << 20;
    cfg.max_hot_bytes = 0;
    cfg.max_pending_bytes = 0;
    cfg.min_disk_free_bytes = 0;
    tyloi::cache::PagedPrefixCache cache(cfg);
    tyloi::cache::BlockHash parent{};
    std::vector<tyloi::cache::BlockHash> blocks;
    for (size_t i = 0; i < n / 256; ++i) {
        parent = cache.store(parent, state.tokens.data() + i * 256, 256, SessionOps::encode(state, 256, i));
        blocks.push_back(parent);
    }
    cache.blocks.flush();
    auto prompt = state.tokens;
    prompt.push_back(999);
    auto restored = SessionOps::load_prefix(cache.blocks, blocks, prompt, true);
    auto snapshot = std::get<qwen::Snapshot>(restored.payload).layers[0].ram;
    runtime.reset();
    failed_restore(runtime, *snapshot, true);
    runtime.reset();
    runtime.restore_session(*snapshot, true);
    same(expected, append(n, 3));
    runtime.wait();
    same(expected_continuation, append(n + 3, 12));
    runtime.wait();
    require(runtime.stats().resident_bytes <= cap, "Prefix restore exceeded the RAM pressure budget");
    std::cout << "Real mixed FP16/A8/TQ4/session-SSD prefix restore under RAM budget PASS\n";
}
void shared_codec(bool fingerprints = false) {
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    tyloi::cuda::QsaTqCache first(160, 6, 2, 63, 1, 4, 64, f, false, 4, {}, true),
        second(160, 12, 4, 257, 1, 4, 64, f, false, 4, {}, true);
    const auto append = [&](auto& cache, int begin, int count, int heads, int kh, int width, float value) {
        auto kv = ::tyloi::cuda::full({1, count, kh, width}, value, f),
             query = ::tyloi::cuda::zeros({1, heads, count, width}, f.dtype(tyloi::tensor::kFloat16));
        auto raw = ::tyloi::cuda::zeros({1, count, 4}, f), iq = ::tyloi::cuda::zeros({1, count, 1, 4}, f);
        const auto pool = [](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
        auto pos = ::tyloi::cuda::arange(begin, begin + count, f.dtype(tyloi::tensor::kInt64)).reshape({1, count});
        auto result =
            cache.forward(query, kv, kv, iq, raw, pos, pool, false, ::tyloi::cuda::zeros({1, count, heads, width}, f))
                .to(tyloi::tensor::kCPU)
                .contiguous();
        double error = 0, energy = 0;
        for (int64_t i = 0; i < result.numel(); ++i) {
            const double x = result.template data_ptr<float>()[i], expected = .5f * value;
            require(std::isfinite(x), "Shared codec produced a nonfinite value");
            error += (x - expected) * (x - expected);
            energy += expected * expected;
        }
        require(error < std::max(energy, 1e-30) * .02, "Shared codec lost constant-value reconstruction");
        if (fingerprints) {
            uint64_t hash = 1469598103934665603ULL;
            const auto* bytes = static_cast<const uint8_t*>(result.data_ptr());
            for (size_t i = 0; i < result.nbytes(); ++i) {
                hash ^= bytes[i];
                hash *= 1099511628211ULL;
            }
            std::cout << "QSA shared codec sample start=" << begin << " heads=" << heads << " width=" << width
                      << " checksum=" << hash << "\n";
        }
    };
    append(first, 0, 128, 6, 2, 63, .03125f);
    append(second, 0, 128, 12, 4, 257, -.0625f);
    append(first, 128, 4, 6, 2, 63, .03125f);
    append(second, 128, 8, 12, 4, 257, -.0625f);
    std::cout << "Shared codec across live caches with different geometry and M4/M8 continuation PASS\n";
}
void large_tq4_prefill(int heads = 6, int kh = 2, int width = 63) {
    const auto f = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    constexpr int n = 8192, iw = 4;
    tyloi::cuda::QsaTqCache runtime(n + 16, heads, kh, width, 1, iw, 64, f, false, 4, {}, true);
    const auto append = [&](int start, int count) {
        auto values = ::tyloi::cuda::full({1, count, kh, width}, .03125, f),
             query = ::tyloi::cuda::zeros({1, heads, count, width}, f.dtype(tyloi::tensor::kFloat16));
        auto raw = ::tyloi::cuda::zeros({1, count, iw}, f), iq = ::tyloi::cuda::zeros({1, count, 1, iw}, f);
        auto positions =
            ::tyloi::cuda::arange(start, start + count, f.dtype(tyloi::tensor::kInt64)).reshape({1, count});
        const auto pool = [](const auto& x, const auto&) { return x.slice(1, 0, x.size(1), 4).contiguous(); };
        return runtime
            .forward(query, values, values, iq, raw, positions, pool, false,
                     ::tyloi::cuda::zeros({1, count, heads, width}, f))
            .to(tyloi::tensor::kCPU)
            .contiguous();
    };
    append(0, n);
    runtime.wait();
    require(runtime.stats().blocks_per_tier[0] == n / 4,
            "Forced TQ4 append did not actually encode all completed KV blocks");
    const auto result = append(n, 4);
    for (int64_t i = 0; i < result.numel(); ++i)
        require(std::isfinite(result.data_ptr<float>()[i]) && std::abs(result.data_ptr<float>()[i] - .015625f) < .001f,
                "Large TQ4 append lost constant-value reconstruction");
    std::cout << "8192-token forced TQ4 encoding and M4 continuation PASS kv_heads=" << kh << " width=" << width
              << "\n";
}
void check_exact_page_boundaries() {
    Session session;
    session.tokens = 2;
    session.kv = std::make_shared<tyloinfer::qsa::RamKvSnapshot>();
    for (size_t count : {1, 2}) {
        SessionBlockWriter writer;
        try {
            tyloi::models::write_ram_page(writer, session, 0, count, true);
        } catch (const CudaSessionStateError& error) {
            require(std::string(error.what()) == (count == 1 ? "incomplete exact QSA prefix" : "missing QSA raw tail"),
                    "Unexpected exact page validation error");
            continue;
        }
        throw std::runtime_error("Accepted an incomplete exact QSA page");
    }
}

int main(int argc, char** argv) try {
    check_exact_page_boundaries();
    check_session_layout_keys();
    check_adaptive_qsa_policy();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    const auto directory =
        argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::current_path() / "packed-prefix-test-data";
    if (argc > 2 && std::string(argv[2]) == "shared-codec") {
        shared_codec(true);
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "large-tq4") {
        large_tq4_prefill();
        large_tq4_prefill(24, 4, 256);
        return 0;
    }
    const auto verify_adaptive = [&] {
        for (const auto* placement : {"ram", "auto_ssd"}) {
            const auto policy = adaptive_qsa_policy(placement);
            run(*policy.qsa_ram_bits, 64, directory / placement, &policy);
        }
    };
    if (argc > 2 && std::string(argv[2]) == "adaptive-policy") {
        verify_adaptive();
        return 0;
    }
    index_archive_slices(directory / "index-slices");
    for (int bits : {16, 8, 4})
        for (size_t page : {size_t(64), size_t(65)})
            run(bits, page, directory);
    verify_adaptive();
    pressure(directory / "pressure");
    shared_codec();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
