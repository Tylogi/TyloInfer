#include "tests/support/check.h"
#include "qsa_reader_fixture.h"
#include "engine/state/kv/qsa/ram_store.h"
#include "engine/state/kv/qsa_sequence.h"
#include "engine/state/disk_budget.h"
#include "engine/io/read_window.h"
#if defined(TYLOINFER_TEST_PREFIX_BORROW)
#include "engine/state/session/prefix_cache.h"
#endif
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <system_error>

using tyloi::test::require;

namespace tq = tyloinfer::qsa;
tyloi::encoding::qsa::RamKvImagePtr allocate(const tyloi::encoding::qsa::MicroblockImage& input) {
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(input.key);
    bytes->insert(bytes->end(), input.value.begin(), input.value.end());
    auto image = std::make_shared<tyloi::encoding::qsa::RamKvImage>();
    image->owner = bytes;
    image->key = bytes->data();
    image->value = bytes->data() + input.key.size();
    image->key_bytes = input.key.size();
    image->value_bytes = input.value.size();
    image->key_bits = input.key_bits;
    image->value_bits = input.value_bits;
    image->key_state_bits = input.key_state_bits;
    image->value_state_bits = input.value_state_bits;
    return image;
}
tyloi::encoding::qsa::RamKvImagePtr image(unsigned seed, int bytes = 1024, unsigned bits = 0) {
    tyloi::encoding::qsa::MicroblockImage src;
    src.key.resize(bytes / 2);
    src.value.resize(bytes / 2);
    for (int i = 0; i < bytes / 2; ++i) {
        src.key[i] = std::uint8_t(i * 29 + seed);
        src.value[i] = std::uint8_t(i * 13 + seed + 7);
    }
    src.key_bits = src.value_bits = std::uint8_t(bits);
    return allocate(src);
}
std::vector<tyloi::encoding::qsa::RamKvImagePtr> encode(const std::vector<tyloi::encoding::qsa::RamKvImagePtr>& input,
                                                        tq::RamKvTier tier) {
    std::vector<tyloi::encoding::qsa::RamKvImagePtr> result;
    for (const auto& old : input) {
        tyloi::encoding::qsa::MicroblockImage src;
        const auto bytes = tier == tq::RamKvTier::Affine8 ? 256 : 128;
        src.key.assign(old->key, old->key + bytes);
        src.value.assign(old->value, old->value + bytes);
        src.key_bits = src.value_bits = tier == tq::RamKvTier::Affine8 ? 254 : 4;
        result.push_back(allocate(src));
    }
    return result;
}
std::shared_ptr<tyloi::cache::QsaKvStore> disk(const std::filesystem::path& path) {
    tyloi::cache::QsaKvStoreConfig c;
    c.directory = path.string();
    c.buffer_bytes = c.budget_bytes = 64 << 10;
    return std::make_shared<tyloi::cache::QsaKvStore>(c);
}
void check_backed_eviction(const std::filesystem::path& root) {
    tq::RamKvStoreConfig config;
    config.pressure.ssd_enabled = config.prefix_enabled = true;
    config.session_ssd = disk(root);
    tq::RamKvStore store(
        config, allocate,
        [](const auto&, auto) -> std::vector<tyloi::encoding::qsa::RamKvImagePtr> {
            throw std::runtime_error("Eviction with a durable backing invoked the codec");
        },
        [](const auto&) {});
    auto backing = std::make_shared<tq::RamKvBacking>();
    backing->key_bytes = backing->value_bytes = 512;
    backing->tier = tq::RamKvTier::Fp16;
    tyloi::test::reader(*backing).read_range = [](std::size_t, std::size_t) -> std::vector<std::uint8_t> {
        throw std::runtime_error("Eviction read the durable backing");
    };
    const std::array<std::size_t, 3> sizes{1024, 512, 256};
    store.append(image(1), sizes, 1);
    store.append(image(2), sizes, 2, backing);
    store.append_at_tier(image(3, 256, 4), sizes, tq::RamKvTier::Tq4, 3, backing);
    store.append(image(4), sizes, 4, backing);
    auto lease = store.resident(1);
    const auto old_generation = store.generation(2);
    const auto plan = store.evict_backed(store.stats().ram_bytes - 256);
    if (!plan.fits() || !store.resident(0) || !store.resident(1) || store.resident(2) || !store.resident(3) ||
        store.generation(2) <= old_generation || store.backing(2) != backing || store.stats().ssd_written_bytes)
        throw std::runtime_error("Backed eviction changed unbacked, leased or hotter KV images");
}
void check_pressure_spill_preserves_precision(const std::filesystem::path& root) {
    tq::RamKvStoreConfig config;
    config.pressure.ssd_enabled = true;
    config.session_ssd = disk(root);
    tq::RamKvStore store(
        config, allocate,
        [](const auto&, auto) -> std::vector<tyloi::encoding::qsa::RamKvImagePtr> {
            throw std::runtime_error("A partial precision batch was sent to the codec");
        },
        [](const auto&) {});
    const std::array<std::size_t, 3> sizes{1024, 512, 256};
    store.append(image(1), sizes, 1);
    store.append(image(2), sizes, 2);
    const auto expected = store.source(0).read();
    const auto version = store.generation(0);
    if (store.maintain(1024, true).fits())
        throw std::runtime_error("Fixture did not reach the protected partial batch");
    if (!store.spill_preserving_precision(1024).fits() || store.resident(0) || !store.resident(1) ||
        store.backing(0)->tier != tq::RamKvTier::Fp16 || store.generation(0) != version)
        throw std::runtime_error("Exact spill did not preserve the cold block version and tier");
    const auto recalled = store.source(0).read();
    if (recalled.key != expected.key || recalled.value != expected.value)
        throw std::runtime_error("Exact spill changed the cold block bytes");
    auto restore = store.snapshot(2);
    restore->blocks[0].tier = tq::RamKvTier::Fp16;
    store.restore(*restore, 1024, true, false);
    const auto restored = store.source(0).read();
    if (store.resident(0) || !store.resident(1) || store.backing(0) != restore->blocks[0].backing ||
        restored.key != expected.key || restored.value != expected.value)
        throw std::runtime_error("Tight prefix restore changed the durable cold block");
}
void check_fixed_precision(const std::filesystem::path& root) {
    for (unsigned tier = 0; tier < 3; ++tier) {
        const unsigned tag = tier == 0 ? 0 : tier == 1 ? 254 : 4;
        const int bytes = 1024 >> tier;
        for (bool ssd : {false, true}) {
            tq::RamKvStoreConfig cfg;
            cfg.pressure.canonical_tier = tq::RamKvTier(tier);
            cfg.pressure.adaptive_precision = false;
            cfg.pressure.ssd_enabled = ssd;
            if (ssd)
                cfg.session_ssd = disk(root / std::to_string(tier));
            tq::RamKvStore store(
                cfg, allocate,
                [](const auto&, auto) -> std::vector<tyloi::encoding::qsa::RamKvImagePtr> {
                    throw std::runtime_error("Fixed precision invoked a quantization codec");
                },
                [](const auto&) {});
            for (unsigned i = 0; i < 16; ++i)
                store.append(image(i, bytes, tag), {1024, 512, 256}, i);
            if (store.stats().resident_target_bytes != std::size_t(16 * bytes))
                throw std::runtime_error("Fixed precision used an adaptive RAM target");
            const auto plan = store.maintain(0);
            if (plan.fits() != ssd || store.stats().quantized_blocks)
                throw std::runtime_error("Fixed precision changed instead of preserving storage");
            if (ssd)
                for (unsigned i = 0; i < 16; ++i) {
                    const auto original = store.read(i, 0, false);
                    if (original->key_bits != tag || original->value_bits != tag ||
                        original->bytes() != std::size_t(bytes) || original->key[0] != std::uint8_t(i))
                        throw std::runtime_error("Fixed SSD recall changed the original image");
                }
        }
    }
    std::cout << "Fixed FP16/Affine8/TQ4: no silent demotion, original-precision SSD spill/recall PASS\n";
}
void check_deferred_reads(const std::filesystem::path& root) {
    tq::RamKvStoreConfig cfg;
    cfg.pressure.canonical_tier = tq::RamKvTier::Tq4;
    cfg.pressure.ssd_enabled = true;
    cfg.prefix_enabled = true;
    cfg.session_ssd = disk(root);
    bool device_waiting = false;
    unsigned allocations = 0, encodes = 0;
    tq::RamKvStore store(
        cfg,
        [&](const auto& source) {
            if (device_waiting)
                throw std::runtime_error("Backend allocation while graph waits for CPU");
            ++allocations;
            return allocate(source);
        },
        [&](const auto& source, auto tier) {
            if (device_waiting)
                throw std::runtime_error("Backend encoding while graph waits for CPU");
            ++encodes;
            return encode(source, tier);
        },
        [](const auto&) {});
    store.append(image(19, 256, 4), {1024, 512, 256}, 1);
    require(store.stats().resident_target_bytes == 256);
    store.truncate(0);
    require(store.stats().resident_target_bytes == 0);
    store.append(image(19, 256, 4), {1024, 512, 256}, 1);
    require(store.maintain(0).fits() && store.graph_reads_supported());
    store.touch({0}, 90);
    const auto source = store.source(0);
    const auto before_allocations = allocations, before_encodes = encodes;
    device_waiting = true;
    const auto bytes = store.read_cpu(source);
    device_waiting = false;
    require(bytes.key.front() == 19 && !store.resident(0));
    require(allocations == before_allocations && encodes == before_encodes && store.stats().ssd_read_bytes == 256);
    const auto reads = cfg.session_ssd->stats().read_bytes;
    store.admit_read(0, source.generation, bytes, 0);
    store.admit_read(0, source.generation, bytes, 255);
    require(allocations == before_allocations && !store.resident(0));
    store.append_at_tier(image(23, 1024, 0), {1024, 512, 256}, tq::RamKvTier::Fp16, 1);
    store.admit_read(0, source.generation, bytes, 1024);
    require(allocations == before_allocations && !store.resident(0) && store.stats().ram_bytes == 1024);
    store.truncate(1);
    store.append(image(31, 256, 4), {1024, 512, 256}, 1);
    tyloi::encoding::qsa::RamKvImage borrowed;
    borrowed.key = bytes.key.data();
    borrowed.value = bytes.value.data();
    borrowed.key_bytes = bytes.key.size();
    borrowed.value_bytes = bytes.value.size();
    borrowed.key_bits = bytes.key_bits;
    borrowed.value_bits = bytes.value_bits;
    borrowed.key_state_bits = bytes.key_state_bits;
    borrowed.value_state_bits = bytes.value_state_bits;
    store.admit_read(0, source.generation, borrowed, 256, false);
    require(allocations == before_allocations && !store.resident(0) && store.resident(1));
    {
        auto selected = store.lease({1}, 40);
        store.admit_read(0, source.generation, bytes, 256);
        require(allocations == before_allocations && !store.resident(0));
    }
    store.admit_read(0, source.generation, bytes, 256);
    require(store.resident(0) && store.resident(0)->key[0] == 19 && store.stats().promoted_blocks == 1);
    require(allocations == before_allocations + 1 && !store.resident(1));
    store.truncate(1);
    require(cfg.session_ssd->stats().read_bytes == reads && store.stats().ssd_read_bytes == 256);
    require(store.maintain(0).fits());
    const auto old = store.source(0);
    device_waiting = true;
    const auto stale = store.read_cpu(old);
    device_waiting = false;
    store.truncate(0);
    store.append(image(71, 256, 4), {1024, 512, 256}, 99);
    store.admit_read(0, old.generation, stale, 256);
    require(store.resident(0)->key[0] == 71);
    store.truncate(0);
    auto fp16 = std::make_shared<tq::RamKvBacking>();
    fp16->key_bytes = fp16->value_bytes = 512;
    fp16->tier = tq::RamKvTier::Fp16;
    tyloi::test::reader(*fp16).read_range = [](std::size_t, std::size_t) {
        return std::vector<std::uint8_t>(1024, 37);
    };
    store.append(image(37, 256, 4), {1024, 512, 256}, 1, fp16);
    require(store.maintain(0).fits() && store.graph_reads_supported());
    const auto packed = store.snapshot(1);
    store.truncate(0);
    require(store.graph_reads_supported());
    store.restore(*packed, 0, true);
    require(store.graph_reads_supported());
    const auto original = store.read(0, 256);
    require(original->key[0] == 37 && original->key_bits == 0 && original->bytes() == 1024);
    require(!store.resident(0) && store.graph_reads_supported());
    require(store.maintain(0).fits() && store.graph_reads_supported());
    store.truncate(0);
    require(store.graph_reads_supported());
    std::cout << "Deferred SSD reads: no backend allocation/encoding, single read/admission, stale generation and "
                 "original-precision prefix eligibility PASS\n";
}
void check_session_read_window(const std::filesystem::path& root) {
    tyloi::cache::QsaKvStoreConfig cfg;
    cfg.directory = (root / "windows").string();
    cfg.buffer_bytes = cfg.budget_bytes = 8192;
    tyloi::cache::QsaKvStore store(cfg);
    std::vector<tyloi::cache::QsaKvStore::BlockPtr> blocks;
    for (unsigned i = 0; i < 96; ++i)
        blocks.push_back(store.write(std::vector<std::uint8_t>(1024, std::uint8_t(i))));
    store.flush();
    std::vector<std::vector<std::uint8_t>> destinations(49, std::vector<std::uint8_t>(1056, 0xc7));
    std::vector<tyloi::cache::QsaKvStore::ReadRequest> requests;
    for (unsigned i = 0; i < 48; ++i)
        requests.push_back({blocks[2 * i], destinations[i].data() + 16, 1024});
    requests.push_back({blocks[0], destinations.back().data() + 16, 1024});
    std::reverse(requests.begin(), requests.end());
    require(!tyloi::io::ScopedFileReadWindow::read_ahead_enabled());
    const auto before = store.stats();
    store.read_into_batch(requests);
    const auto random = store.stats();
    {
        tyloi::io::ScopedFileReadWindow recovery;
        require(tyloi::io::ScopedFileReadWindow::read_ahead_enabled());
        {
            tyloi::io::ScopedFileReadWindow nested(false);
            require(!tyloi::io::ScopedFileReadWindow::read_ahead_enabled());
        }
        require(tyloi::io::ScopedFileReadWindow::read_ahead_enabled());
        store.read_into_batch(requests);
    }
    const auto sequential = store.stats();
    require(!tyloi::io::ScopedFileReadWindow::read_ahead_enabled());
    require(sequential.reads - random.reads < random.reads - before.reads);
    require(sequential.read_bytes - random.read_bytes <= 2 * requests.size() * 1024);
    for (unsigned i = 0; i < destinations.size(); ++i) {
        const auto expected = i < 48 ? std::uint8_t(2 * i) : 0;
        for (unsigned at = 0; at < 1056; ++at)
            require(destinations[i][at] == (at < 16 || at >= 1040 ? 0xc7 : expected));
    }
    auto invalid = requests;
    invalid.back().bytes++;
    const auto reads = store.stats().reads;
    try {
        tyloi::io::ScopedFileReadWindow recovery;
        store.read_into_batch(invalid);
        require(false);
    } catch (const std::invalid_argument&) {
    }
    require(store.stats().reads == reads);
    std::cout << "Session recovery: exact gaps/duplicates/reversed destinations/guards, bounded amplification, nested "
                 "disable and prevalidation PASS\n";
}

void check_shared_read_source(const std::filesystem::path& root) {
    auto data = std::make_shared<std::vector<std::uint8_t>>(541, 17);
    std::fill(data->begin() + 7, data->begin() + 136, 31);
    std::fill(data->begin() + 136, data->begin() + 263, 53);
    std::fill(data->begin() + 277, data->begin() + 406, 71);
    std::fill(data->begin() + 406, data->begin() + 533, 89);
    std::size_t vectors = 0, direct = 0;
    auto source = std::make_shared<tq::RamKvReadSource>();
    source->bytes = data->size();
    source->read_range = [data, &vectors](std::size_t at, std::size_t n) {
        ++vectors;
        return std::vector<std::uint8_t>(data->begin() + at, data->begin() + at + n);
    };
    source->read_range_into = [data, &direct](std::size_t at, std::uint8_t* out, std::size_t n) {
        ++direct;
        std::memcpy(out, data->data() + at, n);
    };
    tq::RamKvSnapshot state;
    for (const auto at : {std::size_t(7), std::size_t(277)}) {
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->source = source;
        backing->offset = at;
        backing->key_bytes = 129;
        backing->value_bytes = 127;
        backing->key_bits = backing->value_bits = 4;
        backing->tier = tq::RamKvTier::Tq4;
        state.blocks.push_back({{}, backing, {1024, 512, 256}, 0, at, tq::RamKvTier::Ssd});
    }
    auto cfg = tq::RamKvStoreConfig{};
    cfg.pressure.ssd_enabled = cfg.prefix_enabled = true;
    cfg.session_ssd = disk(root);
    tq::RamKvStore store(cfg, allocate, encode, [](const auto&) {});
    store.restore(state, 0, true);
    require(!vectors && !direct);
    require(store.backing(0)->source == store.backing(1)->source);
    std::weak_ptr<const tq::RamKvReadSource> retained = source;
    source.reset();
    data.reset();
    state.blocks.clear();
    for (std::size_t id = 0; id < 2; ++id) {
        std::vector<std::uint8_t> output(273, 0xa5);
        const auto block = store.source(id);
        store.read_cpu_into(block, output.data(), 271);
        require(direct == id + 1 && !vectors && output[0] == (id ? 71 : 31) && output[128] == output[0]);
        require(output[144] == (id ? 89 : 53) && output[270] == output[144] && output[271] == 0xa5 &&
                output[272] == 0xa5);
        try {
            store.read_cpu_into(block, output.data(), 270);
            require(false);
        } catch (const std::out_of_range&) {
        }
    }
    {
        const auto owner = retained.lock();
        const auto before = direct;
        owner->read_into(owner->bytes, nullptr, 0);
        require(direct == before);
        require(owner->read(owner->bytes, 0).empty());
        try {
            owner->read_into(0, nullptr, 1);
            require(false);
        } catch (const std::invalid_argument&) {
        }
        try {
            owner->read(SIZE_MAX, 1);
            require(false);
        } catch (const std::out_of_range&) {
        }
        try {
            owner->read(owner->bytes - 1, 2);
            require(false);
        } catch (const std::out_of_range&) {
        }
        auto fallback = *owner;
        fallback.read_range_into = {};
        std::vector<std::uint8_t> output(256);
        fallback.read_into(7, output.data(), output.size());
        require(vectors == 1 && output[0] == 31 && output[255] == 53);
        fallback.read_range = [](std::size_t, std::size_t) { return std::vector<std::uint8_t>(1); };
        try {
            fallback.read(7, 256);
            require(false);
        } catch (const std::runtime_error&) {
        }
        try {
            fallback.read_into(7, output.data(), 256);
            require(false);
        } catch (const std::runtime_error&) {
        }
        tq::RamKvReadSource only_direct = *owner;
        only_direct.read_range = {};
        require(only_direct.read(277, 256).front() == 71);
    }
    store.truncate(0);
    require(retained.expired());
    std::cout << "Shared immutable byte sources, independent slices, retained lifetime, padded direct/vector reads and "
                 "bounds PASS\n";
}
void check_mixed_precision_recall(const std::filesystem::path& root) {
    for (unsigned tier = 0; tier < 3; ++tier) {
        const auto size = tier == 0 ? 1024 : tier == 1 ? 512 : 256, bits = tier == 0 ? 0 : tier == 1 ? 254 : 4;
        auto original = image(43, size, bits);
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->key_bytes = backing->value_bytes = size / 2;
        backing->key_bits = backing->value_bits = bits;
        backing->tier = tq::RamKvTier(tier);
        const auto data = std::make_shared<std::vector<std::uint8_t>>(original->key, original->key + size / 2);
        data->insert(data->end(), original->value, original->value + size / 2);
        tyloi::test::reader(*backing).read_range = [data](std::size_t, std::size_t) { return *data; };
        tq::RamKvStoreConfig cfg;
        cfg.pressure.canonical_tier = tq::RamKvTier::Tq4;
        cfg.pressure.quantize_tokens = 4;
        cfg.pressure.ssd_enabled = true;
        cfg.prefix_enabled = true;
        cfg.session_ssd = disk(root / std::to_string(tier));
        unsigned encodes = 0, allocations = 0;
        tq::RamKvStore store(
            cfg,
            [&](const auto& input) {
                ++allocations;
                return allocate(input);
            },
            [&](const auto& input, auto target) {
                ++encodes;
                return encode(input, target);
            },
            [](const auto&) {});
        tq::RamKvSnapshot state;
        state.blocks.push_back({{}, backing, {1024, 512, 256}, 0, 1, tq::RamKvTier::Ssd});
        store.restore(state, 0, true);
        const auto source = store.source(0);
        const auto raw = store.read_cpu(source);
        const auto before = allocations;
        store.admit_read(0, source.generation, raw, size - 1);
        require(allocations == before && !store.resident(0));
        auto recalled = store.read(0, size - 1, false);
        require(recalled->bytes() == size && recalled->key_bits == bits &&
                !std::memcmp(recalled->key, original->key, size / 2));
        require(!std::memcmp(recalled->value, original->value, size / 2) && !encodes &&
                !store.stats().ssd_written_bytes);
        store.admit_read(0, source.generation, raw, size);
        require(store.resident(0)->bytes() == size && store.stats().tokens[tier] == 4 &&
                store.generation(0) == source.generation);
        require(store.graph_reads_supported() && !encodes);
        if (tier < 2) {
            const auto promoted = store.generation(0);
            require(store.maintain(256, false).fits() && store.stats().tokens[2] == 4);
            const auto compact = store.generation(0);
            require(compact > promoted);
            require(store.maintain(0).fits() && store.generation(0) > compact);
            require(store.backing(0) == backing && !store.stats().ssd_written_bytes);
            store.admit_read(0, compact, raw, size);
            require(!store.resident(0));
        }
    }
    std::cout << "Mixed FP16/Affine8/TQ4 SSD recall: original bytes, no fitting/copy, actual tier budget, promotion "
                 "and precision-version invalidation PASS\n";
}
void check_sparse_restore_batches(const std::filesystem::path& root) {
    tq::RamKvStoreConfig config;
    config.pressure.canonical_tier = tq::RamKvTier::Tq4;
    config.pressure.ssd_enabled = true;
    config.session_ssd = disk(root);
    constexpr std::size_t blocks = 4096, batch = 512, budget = batch * 2048;
    tq::RamKvSnapshot snapshot;
    for (std::size_t id = 0; id < blocks; ++id) {
        if (id % 8 == 0)
            snapshot.blocks.push_back(
                {image(unsigned(id), 4096, 254), {}, {8192, 4096, 2048}, 0, id, tq::RamKvTier::Affine8});
        else {
            auto backing = std::make_shared<tq::RamKvBacking>();
            backing->key_bytes = backing->value_bytes = 1024;
            backing->key_bits = backing->value_bits = 4;
            backing->tier = tq::RamKvTier::Tq4;
            tyloi::test::reader(*backing).read_range = [](std::size_t, std::size_t) -> std::vector<std::uint8_t> {
                throw std::runtime_error("Sparse restore read an SSD-only block");
            };
            snapshot.blocks.push_back({{}, backing, {8192, 4096, 2048}, 0, id, tq::RamKvTier::Ssd});
        }
    }
    std::size_t live = 0, peak = 0, codec_calls = 0, largest = 0, visited = 0, published = 0;
    bool recording = false, reject = false, fail = false;
    struct Counted {
        std::shared_ptr<const void> owner;
        std::size_t bytes;
        std::size_t* live;
        ~Counted() { *live -= bytes; }
    };
    const auto counted = [&](const tyloi::encoding::qsa::MicroblockImage& input) {
        auto result = std::make_shared<tyloi::encoding::qsa::RamKvImage>(*allocate(input));
        const auto bytes = result->bytes();
        live += bytes;
        peak = std::max(peak, live);
        result->owner = std::shared_ptr<Counted>(new Counted{result->owner, bytes, &live});
        return result;
    };
    const auto encode_batch = [&](const auto& input, tq::RamKvTier tier) {
        ++codec_calls;
        largest = std::max(largest, input.size());
        require(input.size() <= batch);
        std::vector<tyloi::encoding::qsa::RamKvImagePtr> result;
        for (const auto& source : input) {
            const auto value = image(source->key[0], tier == tq::RamKvTier::Affine8 ? 4096 : 2048,
                                     tier == tq::RamKvTier::Affine8 ? 254 : 4);
            tyloi::encoding::qsa::MicroblockImage bytes;
            bytes.key.assign(value->key, value->key + value->key_bytes);
            bytes.value.assign(value->value, value->value + value->value_bytes);
            bytes.key_bits = value->key_bits;
            bytes.value_bits = value->value_bits;
            result.push_back(counted(bytes));
        }
        return result;
    };
    tq::RamKvStore store(config, counted, encode_batch, [&](const auto& changes) {
        if (recording) {
            if (reject)
                throw std::runtime_error("Sparse restore publication failure");
            for (const auto& change : changes)
                require(change.id == published++);
        }
    });
    const auto observer = [&](std::size_t id) {
        require(id == visited++ && store.stats().blocks <= id);
        if (fail && id == 1024)
            throw std::runtime_error("Sparse restore companion read failure");
    };
    const auto restore = [&] {
        recording = false;
        store.truncate(0);
        visited = published = codec_calls = largest = 0;
        recording = true;
        store.restore(snapshot, budget, true, false, observer);
        recording = false;
    };
    restore();
    if (codec_calls > 2)
        throw std::runtime_error("Sparse restore submitted too many codec batches: " + std::to_string(codec_calls));
    require(largest == batch && visited == blocks && published == blocks);
    require(store.stats().ram_bytes == budget && store.stats().tokens[2] == batch * 4 &&
            store.stats().tokens[3] == (blocks - batch) * 4);
    require(store.stats().ssd_written_bytes == 0 && peak <= budget + batch * (8192 + 4096));
    for (std::size_t id = 0; id < blocks; ++id)
        if (id % 8 == 0) {
            const auto expected = image(unsigned(id), 2048, 4), actual = store.resident(id);
            require(actual && actual->key_bytes == expected->key_bytes && actual->value_bytes == expected->value_bytes);
            require(!std::memcmp(actual->key, expected->key, actual->key_bytes) &&
                    !std::memcmp(actual->value, expected->value, actual->value_bytes));
        }
    fail = true;
    try {
        restore();
        require(false);
    } catch (const std::runtime_error&) {
    }
    require(store.stats().blocks <= visited && live == 0);
    fail = false;
    reject = true;
    try {
        restore();
        require(false);
    } catch (const std::runtime_error&) {
    }
    require(store.stats().blocks == 0 && live == 0);
    reject = false;
    restore();
    require(store.stats().blocks == blocks);
    recording = false;
    store.truncate(0);
    require(live == 0);
    // Both foreground callbacks may enter shared resource admission. Reenter
    // a method that takes both store locks to verify payload staging has left
    // them, then check that an interrupted batch publishes no images.
    const auto foreground = [&](bool reject_encode) {
        visited = published = codec_calls = largest = 0;
        recording = true;
        std::size_t allocated = 0;
        store.restore_foreground(
            snapshot, budget, true, observer,
            [&](const auto& bytes, std::size_t remaining) {
                require(remaining && remaining <= batch);
                if (!allocated++)
                    store.reserve_metadata(blocks);
                return counted(bytes);
            },
            [&](const auto& source, tq::RamKvTier tier) {
                store.reserve_metadata(blocks);
                if (reject_encode)
                    throw std::runtime_error("Injected foreground codec failure");
                return encode_batch(source, tier);
            },
            0);
        require(allocated == batch);
    };
    try {
        foreground(true);
        require(false);
    } catch (const std::runtime_error&) {
    }
    require(!published && !live && !store.stats().blocks);
    foreground(false);
    require(published == blocks && visited == blocks && largest == batch && store.stats().ram_bytes == budget &&
            store.stats().tokens[3] == (blocks - batch) * 4);
    recording = false;
    store.truncate(0);
    require(live == 0);
    std::cout << "Sparse restore batches: bounded codec calls/temporary bytes, ordered observers/publication, exact "
                 "data and failure/retry PASS\n";
}
void check_restore_observer(const std::filesystem::path& root) {
    tq::RamKvStoreConfig config;
    config.pressure.canonical_tier = tq::RamKvTier::Tq4;
    config.pressure.ssd_enabled = true;
    config.prefix_enabled = true;
    config.session_ssd = disk(root);
    unsigned reads = 0;
    bool fail = false;
    tq::RamKvSnapshot snapshot;
    for (unsigned id = 0; id < 513; ++id) {
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->key_bytes = backing->value_bytes = 128;
        backing->key_bits = backing->value_bits = 4;
        backing->tier = tq::RamKvTier::Tq4;
        tyloi::test::reader(*backing).read_range = [&, id](std::size_t, std::size_t) {
            ++reads;
            return std::vector<std::uint8_t>(256, std::uint8_t(id));
        };
        snapshot.blocks.push_back({{}, backing, {1024, 512, 256}, 0, id, tq::RamKvTier::Tq4});
    }
    bool reject = false;
    std::size_t publications = 0;
    tq::RamKvStore store(config, allocate, encode, [&](const auto& changes) {
        if (changes.empty())
            return;
        if (reject)
            throw std::runtime_error("Injected restore publication failure");
        ++publications;
    });
    std::size_t visited = 0;
    const auto observer = [&](std::size_t id) {
        require(id == visited++);
        // Observers run outside the entry mutex, even for SSD-only blocks.
        require(store.stats().blocks <= id);
        if (fail && id == 512)
            throw std::runtime_error("Injected companion archive failure");
    };
    store.restore(snapshot, 0, true, false, observer);
    require(visited == 513 && reads == 0 && store.stats().tokens[3] == 513 * 4 && publications == 2);
    visited = 0;
    std::size_t allocations = 0;
    const auto batched = [&](const auto& bytes, std::size_t remaining) {
        require(remaining == (allocations < 512 ? 512 - allocations : 1));
        ++allocations;
        return allocate(bytes);
    };
    store.restore(snapshot, 0, true, false, observer, batched);
    require(allocations == 0 && visited == 513 && reads == 0);
    visited = 0;
    store.restore(snapshot, 513 * 256, true, false, observer, batched);
    require(allocations == 513 && reads == 513 && visited == 513);
    reads = 0;
    visited = 0;
    store.restore(snapshot, 513 * 256, true, false, observer);
    require(visited == 513 && reads == 513 && store.resident(512)->key[0] == 0);
    fail = true;
    visited = 0;
    try {
        store.restore(snapshot, 513 * 256, true, false, observer);
        require(false);
    } catch (const std::runtime_error&) {
    }
    require(store.stats().blocks == 512);
    fail = false;
    visited = 0;
    store.restore(snapshot, 513 * 256, true, false, observer);
    require(visited == 513 && store.stats().blocks == 513 && store.resident(17)->key[0] == 17);
    store.truncate(0);
    reject = true;
    visited = 0;
    try {
        store.restore(snapshot, 513 * 256, true, false, observer);
        require(false);
    } catch (const std::runtime_error&) {
    }
    require(store.stats().blocks == 0 && store.stats().ram_bytes == 0);
    reject = false;
    visited = 0;
    store.restore(snapshot, 513 * 256, true, false, observer);
    require(visited == 513 && store.stats().blocks == 513 && store.maintain(0).fits());
    std::cout << "Interleaved restore: ordered RAM/SSD observers, no needless SSD reads, failure/retry PASS\n";
}
void check_admit_view(const std::filesystem::path& root) {
    for (unsigned tier = 0; tier < 3; ++tier) {
        const std::size_t size = tier == 0 ? 1024 : tier == 1 ? 512 : 256, kb = size / 2 - 3, vb = size - kb;
        std::vector<std::uint8_t> payload(size + 11, 31);
        std::fill(payload.begin() + kb + 11, payload.end(), 73);
        tyloi::encoding::qsa::RamKvImage view;
        view.key = payload.data();
        view.value = payload.data() + kb + 11;
        view.key_bytes = kb;
        view.value_bytes = vb;
        view.key_bits = view.value_bits = tier == 0 ? 0 : tier == 1 ? 254 : 4;
        view.key_state_bits = 14;
        view.value_state_bits = 16;
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->tier = tq::RamKvTier(tier);
        backing->key_bytes = kb;
        backing->value_bytes = vb;
        backing->key_bits = view.key_bits;
        backing->value_bits = view.value_bits;
        backing->key_state_bits = 14;
        backing->value_state_bits = 16;
        tyloi::test::reader(*backing).read_range = [kb, vb](std::size_t, std::size_t) {
            std::vector<std::uint8_t> bytes(kb + vb, 31);
            std::fill(bytes.begin() + kb, bytes.end(), 73);
            return bytes;
        };
        tq::RamKvStoreConfig config;
        config.pressure.ssd_enabled = true;
        config.session_ssd = disk(root / std::to_string(tier));
        unsigned allocations = 0;
        bool skip = false, fail = false, reject = false;
        tq::RamKvStore store(
            config,
            [](const auto&) -> tyloi::encoding::qsa::RamKvImagePtr {
                throw std::runtime_error("Deferred view admission used temporary K/V arrays");
            },
            encode,
            [&](const auto&) {
                if (reject)
                    throw std::runtime_error("View publication failure");
            },
            [&](const tyloi::encoding::qsa::RamKvImage& source) -> tyloi::encoding::qsa::RamKvImagePtr {
                require(source.key == view.key && source.value == view.value && source.key_state_bits == 14);
                if (skip)
                    return {};
                ++allocations;
                if (fail)
                    throw std::runtime_error("View allocator failure");
                auto bytes = std::make_shared<std::vector<std::uint8_t>>(source.bytes());
                std::memcpy(bytes->data(), source.key, kb);
                std::memcpy(bytes->data() + kb, source.value, vb);
                auto result = std::make_shared<tyloi::encoding::qsa::RamKvImage>(source);
                result->owner = bytes;
                result->key = bytes->data();
                result->value = bytes->data() + kb;
                return result;
            });
        tq::RamKvSnapshot snapshot;
        snapshot.blocks.push_back({{}, backing, {1024, 512, 256}, 0, 10, tq::RamKvTier::Ssd});
        store.restore(snapshot, 0, true);
        const auto generation = store.generation(0);
        store.admit_read(0, generation, view, size - 1);
        store.admit_read(0, generation + 1, view, size);
        require(allocations == 0 && !store.resident(0));
        skip = true;
        store.admit_read(0, generation, view, size);
        skip = false;
        if (allocations || store.resident(0) || store.backing(0) != backing || store.generation(0) != generation)
            throw std::runtime_error("Optional promotion without a reusable slot changed its SSD source");
        fail = true;
        try {
            store.admit_read(0, generation, view, size);
            require(false);
        } catch (const std::runtime_error&) {
        }
        require(allocations == 1 && !store.resident(0) && store.stats().ram_bytes == 0);
        fail = false;
        reject = true;
        try {
            store.admit_read(0, generation, view, size);
            require(false);
        } catch (const std::runtime_error&) {
        }
        require(allocations == 2 && !store.resident(0) && store.generation(0) == generation);
        reject = false;
        store.admit_read(0, generation, view, size);
        require(allocations == 3 && store.stats().tokens[tier] == 4 && store.stats().ram_bytes == size);
        const auto resident = store.resident(0);
        require(resident->key[0] == 31 && resident->value[0] == 73 && resident->key_state_bits == 14 &&
                resident->value_state_bits == 16);
    }
    std::cout << "Direct admission views: original padded spans, all precisions, no temporary arrays, "
                 "stale/budget/failure publication PASS\n";
}
tq::RamKvStoreConfig read_config(const std::filesystem::path& root, bool borrowed) {
    tq::RamKvStoreConfig cfg;
    cfg.pressure.canonical_tier = tq::RamKvTier::Tq4;
    cfg.pressure.ssd_enabled = true;
    cfg.prefix_enabled = borrowed;
    tyloi::cache::QsaKvStoreConfig disk_config;
    disk_config.directory = (root / (borrowed ? "prefix" : "session")).string();
    disk_config.buffer_bytes = disk_config.budget_bytes = 4096;
    cfg.session_ssd = std::make_shared<tyloi::cache::QsaKvStore>(disk_config);
    return cfg;
}

void check_read_views(const std::filesystem::path& root) {
    for (bool borrowed : {false, true}) {
        const auto cfg = read_config(root, borrowed);
        bool waiting = false, fail = false;
        unsigned allocations = 0;
        std::size_t backing_capacity = 0;
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->key_bytes = backing->value_bytes = 128;
        backing->key_bits = backing->value_bits = 4;
        backing->tier = tq::RamKvTier::Tq4;
        tyloi::test::reader(*backing).read_range = [&](std::size_t, std::size_t) {
            std::vector<std::uint8_t> bytes;
            bytes.reserve(4096);
            bytes.resize(256, 19);
            std::fill(bytes.begin() + 128, bytes.end(), 26);
            backing_capacity = bytes.capacity();
            return bytes;
        };
        tq::RamKvStore store(
            cfg,
            [&](const auto& source) {
                if (waiting)
                    throw std::runtime_error("Backend allocation during retained CPU read");
                ++allocations;
                return allocate(source);
            },
            encode,
            [&](const auto&) {
                if (fail)
                    throw std::runtime_error("View publication failed");
            });
        store.append(image(19, 256, 4), {1024, 512, 256}, 1, borrowed ? backing : nullptr);
        require(store.maintain(0).fits());
        cfg.session_ssd->flush();
        auto source = store.source(0);
        const auto allocated = allocations;
        std::size_t retained = 0;
        waiting = true;
        auto view = store.read_cpu_view(source, &retained);
        waiting = false;
        require(allocations == allocated && view.owner && retained >= view.bytes());
        if (borrowed)
            require(retained == backing_capacity && retained > view.bytes());
        require(view.key_bytes == 128 && view.value_bytes == 128 && view.value == view.key + 128);
        require(view.key[0] == 19 && view.value[0] == 26 && view.key_bits == 4 && view.value_bits == 4);
        require(store.stats().ssd_read_bytes == 256);
        store.admit_read(0, source.generation, view, 255);
        require(allocations == allocated && !store.resident(0));
        fail = true;
        try {
            store.admit_read(0, source.generation, view, 256);
            require(false);
        } catch (const std::runtime_error&) {
        }
        require(!store.resident(0) && store.stats().ram_bytes == 0 && store.stats().promoted_blocks == 0);
        fail = false;
        store.admit_read(0, source.generation, view, 256);
        require(store.resident(0)->key[0] == 19 && store.resident(0)->value[0] == 26);
        const auto before = store.stats().ssd_read_bytes;
        auto resident_source = store.source(0);
        std::size_t resident_charge = 99;
        auto resident_view = store.read_cpu_view(resident_source, &resident_charge);
        require(!resident_charge && resident_view.key == resident_source.image->key &&
                store.stats().ssd_read_bytes == before);
        auto weak = std::weak_ptr<const void>(view.owner);
        store.truncate(0);
        source = {};
        resident_source = {};
        backing.reset();
        require(view.key[0] == 19 && resident_view.value[0] == 26 && !weak.expired());
        view = {};
        if (borrowed)
            require(weak.expired());
        tq::RamKvSnapshotBlock invalid;
        retained = 99;
        try {
            store.read_cpu_view(invalid, &retained);
            require(false);
        } catch (const std::runtime_error&) {
        }
        require(!retained && store.stats().ssd_read_bytes == before);
    }
    std::cout << "Retained CPU KV views: session/prefix lifetime, allocation capacity, resident accounting and failed "
                 "admission PASS\n";
}
void check_read_into(const std::filesystem::path& root) {
    for (bool borrowed : {false, true}) {
        const auto cfg = read_config(root, borrowed);
        tyloi::encoding::qsa::MicroblockImage raw;
        raw.key.assign(129, 37);
        raw.value.assign(127, 53);
        raw.key_bits = raw.value_bits = 4;
        raw.key_state_bits = 14;
        raw.value_state_bits = 12;
        auto original = allocate(raw);
        unsigned allocations = 0, direct_reads = 0, vector_reads = 0;
        bool fail = false;
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->key_bytes = 129;
        backing->value_bytes = 127;
        backing->key_bits = backing->value_bits = 4;
        backing->key_state_bits = 14;
        backing->value_state_bits = 12;
        backing->tier = tq::RamKvTier::Tq4;
        tyloi::test::reader(*backing).read_range = [&](std::size_t, std::size_t) {
            ++vector_reads;
            std::vector<std::uint8_t> bytes(256, 37);
            std::fill(bytes.begin() + 129, bytes.end(), 53);
            return bytes;
        };
        tyloi::test::reader(*backing).read_range_into = [&](std::size_t, std::uint8_t* output, std::size_t count) {
            require(count == 256);
            ++direct_reads;
            std::fill(output, output + 129, 37);
            std::fill(output + 129, output + count, 53);
        };
        tq::RamKvStore store(
            cfg,
            [&](const auto& source) {
                ++allocations;
                return allocate(source);
            },
            encode,
            [&](const auto&) {
                if (fail)
                    throw std::runtime_error("Direct read publication failed");
            });
        store.append(original, {256, 256, 256}, 1, borrowed ? backing : nullptr);
        original.reset();
        require(store.maintain(0).fits());
        cfg.session_ssd->flush();
        const auto source = store.source(0);
        auto buffer = std::make_shared<std::vector<std::uint8_t>>(273, 0x6a);
        const auto reads = store.stats().ssd_read_bytes;
        try {
            store.read_cpu_into(source, buffer->data(), 270);
            require(false);
        } catch (const std::out_of_range&) {
        }
        require(store.stats().ssd_read_bytes == reads && buffer->front() == 0x6a);
        store.read_cpu_into(source, buffer->data(), buffer->size());
        require(!vector_reads && direct_reads == unsigned(borrowed));
        require(buffer->at(128) == 37 && buffer->at(144) == 53 && buffer->at(270) == 53);
        require(buffer->at(271) == 0x6a && buffer->at(272) == 0x6a && !allocations);
        require(store.stats().ssd_read_bytes == 256);
        auto image = std::make_shared<tyloi::encoding::qsa::RamKvImage>();
        image->owner = buffer;
        image->key = buffer->data();
        image->value = buffer->data() + 144;
        image->key_bytes = 129;
        image->value_bytes = 127;
        image->key_bits = image->value_bits = 4;
        image->key_state_bits = 14;
        image->value_state_bits = 12;
        fail = true;
        try {
            store.admit_read(0, source.generation, image, 256);
            require(false);
        } catch (const std::runtime_error&) {
        }
        require(!store.resident(0) && store.stats().ram_bytes == 0 && !allocations);
        fail = false;
        store.admit_read(0, source.generation, image, 256);
        require(store.resident(0) == image && !allocations && store.stats().promoted_blocks == 1);
        std::vector<std::uint8_t> resident(273, 0x6a);
        store.read_cpu_into(store.source(0), resident.data(), resident.size());
        require(std::equal(resident.begin(), resident.begin() + 129, buffer->begin()));
        require(std::equal(resident.begin() + 144, resident.begin() + 271, buffer->begin() + 144));
        require(resident[271] == 0x6a && resident[272] == 0x6a && store.stats().ssd_read_bytes == 256);
    }
    std::cout << "Direct CPU KV reads: session/prefix, padded K/V, bounded writes and allocation-free admission PASS\n";
}
void check_batch_reads(const std::filesystem::path& root) {
    tyloi::cache::QsaKvStoreConfig cfg;
    cfg.directory = root.string();
    cfg.buffer_bytes = cfg.budget_bytes = 4096;
    auto file = std::make_shared<tyloi::cache::QsaKvStore>(cfg);
    std::vector<tyloi::cache::QsaKvStore::BlockPtr> blocks;
    for (unsigned i = 0; i < 9; ++i)
        blocks.push_back(file->write(std::vector<std::uint8_t>(129 + i, std::uint8_t(31 + i))));
    file->flush();
    const auto before = file->stats();
    std::vector<std::vector<std::uint8_t>> outputs(9, std::vector<std::uint8_t>(160, 0xa7));
    std::vector<tyloi::cache::QsaKvStore::ReadRequest> reads;
    for (unsigned i = 9; i-- > 0;)
        reads.push_back({blocks[i], outputs[i].data(), 129 + i});
    auto invalid = reads;
    invalid.back().bytes--;
    try {
        file->read_into_batch(invalid);
        require(false);
    } catch (const std::invalid_argument&) {
    }
    require(file->stats().reads == before.reads && outputs.back().front() == 0xa7);
    file->read_into_batch(reads);
    require(file->stats().reads == before.reads + 1);
    require(file->stats().read_bytes - before.read_bytes == 9 * 129 + 36);
    for (unsigned i = 0; i < 9; ++i) {
        require(std::all_of(outputs[i].begin(), outputs[i].begin() + 129 + i, [&](auto b) { return b == 31 + i; }));
        require(outputs[i][129 + i] == 0xa7);
    }
    // Duplicates and gaps retain their own destinations without reading gaps.
    std::vector<std::uint8_t> duplicate(129), gap(137);
    file->read_into_batch(
        {{blocks[0], duplicate.data(), 129}, {blocks[8], gap.data(), 137}, {blocks[0], outputs[0].data(), 129}});
    require(duplicate.front() == 31 && gap.back() == 39);

    const auto group_size = std::size_t{4};
    const auto row_bytes = std::size_t{16};
    tyloi::cache::QsaKvSequence sequence(file, row_bytes, group_size);
    std::vector<std::uint8_t> rows(19 * row_bytes);
    for (std::size_t row = 0; row < 19; ++row)
        std::fill_n(rows.data() + row * row_bytes, row_bytes, std::uint8_t(row));
    sequence.append(rows.data(), 19);
    const auto open_tail = sequence.snapshot();
    sequence.seal_tail();
    file->flush();
    const auto sealed = sequence.snapshot();
    std::vector<std::uint8_t> gathered(16 * row_bytes, 0xa7);
    const std::vector<std::size_t> selected{3, 0, 2, 4, 4};
    const std::array<std::uint8_t, 14> expected{12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11, 16, 16};
    for (const auto* snapshot : {&open_tail, &sealed}) {
        require(snapshot->read_groups(selected, 17, gathered.data(), gathered.size()) == expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
            require(std::all_of(gathered.begin() + i * row_bytes, gathered.begin() + (i + 1) * row_bytes,
                                [&](auto value) { return value == expected[i]; }));
        require(gathered[expected.size() * row_bytes] == 0xa7);
        require(snapshot->read_groups({1, 2}, 10, gathered.data(), gathered.size()) == 6);
        require(gathered[5 * row_bytes] == 9 && gathered[6 * row_bytes] == 2);
    }
    try {
        sealed.read_groups({4}, 16, gathered.data(), gathered.size());
        require(false);
    } catch (const std::out_of_range&) {
    }
    try {
        sealed.read_groups({0, 1}, 19, gathered.data(), row_bytes);
        require(false);
    } catch (const std::out_of_range&) {
    }

    tq::RamKvStoreConfig ram;
    ram.pressure.canonical_tier = tq::RamKvTier::Tq4;
    tq::RamKvStore store(ram, allocate, encode, [](const auto&) {});
    tq::RamKvSnapshotBlock resident;
    resident.image = image(11, 256, 4);
    tq::RamKvSnapshotBlock session;
    auto backing = std::make_shared<tq::RamKvBacking>();
    backing->store = file;
    backing->block = blocks[1];
    backing->key_bytes = 67;
    backing->value_bytes = 63;
    backing->key_bits = backing->value_bits = 4;
    session.backing = backing;
    session.tier = tq::RamKvTier::Ssd;
    tq::RamKvSnapshotBlock prefix;
    auto borrowed = std::make_shared<tq::RamKvBacking>(*backing);
    unsigned prefix_reads = 0;
    auto& reader = tyloi::test::reader(*borrowed);
    reader.read_range_into = [&](std::size_t, std::uint8_t* p, std::size_t n) {
        ++prefix_reads;
        std::fill(p, p + n, 55);
    };
    prefix.backing = borrowed;
    prefix.tier = tq::RamKvTier::Ssd;
    std::vector<std::uint8_t> a(258, 0xa7), b(145, 0xa7), c(145, 0xa7);
    auto requests = std::vector<tq::RamKvReadInto>{
        {&resident, a.data(), a.size()}, {&session, b.data(), b.size()}, {&prefix, c.data(), c.size()}};
    auto undersized = requests;
    undersized.back().capacity = 142;
    try {
        store.read_cpu_into_batch(undersized);
        require(false);
    } catch (const std::out_of_range&) {
    }
    require(a.front() == 0xa7 && !prefix_reads && !store.stats().ssd_read_bytes);
    store.read_cpu_into_batch(requests);
    require(a[0] == 11 && a[128] == 18 && a[256] == 0xa7);
    require(b[66] == 32 && b[80] == 32 && b[142] == 32 && b[143] == 0xa7);
    require(c[66] == 55 && c[80] == 55 && c[142] == 55 && c[143] == 0xa7);
    require(prefix_reads == 1 && store.stats().ssd_read_bytes == 260);
    store.read_cpu_into_batch({});
    file->read_into_batch({});
    std::cout << "Batched original KV reads: contiguous coalescing, reversed order, duplicates, mixed "
                 "RAM/session/prefix and padding PASS\n";
}
void check_bulk_touches(const std::filesystem::path& root) {
    tq::RamKvStoreConfig cfg;
    cfg.pressure.canonical_tier = tq::RamKvTier::Tq4;
    cfg.pressure.ssd_enabled = true;
    cfg.session_ssd = disk(root);
    tq::RamKvStore store(cfg, allocate, encode, [](const auto&) {});
    constexpr unsigned count = 257;
    std::vector<std::uint64_t> accesses(count);
    for (unsigned id = 0; id < count; ++id) {
        accesses[id] = id % 11;
        store.append(image(id, 256, 4), {1024, 512, 256}, accesses[id]);
    }
    for (unsigned round = 0; round < 96; ++round) {
        std::vector<std::size_t> ids;
        for (unsigned i = 0; i <= round % 64; ++i)
            ids.push_back((i * 193 + round * 7) % count);
        ids.push_back(ids.front());
        const auto epoch = 2 + (round * 29) % 73;
        if (round % 2) {
            const auto leases = store.lease(ids, epoch);
            require(leases.size() == ids.size());
            for (unsigned i = 0; i < ids.size(); ++i)
                require(leases[i].id == ids[i] && leases[i].image == store.resident(ids[i]));
        } else
            store.touch(ids, epoch);
        for (auto id : ids)
            accesses[id] = std::max(accesses[id], std::uint64_t(epoch));
        const auto snapshot = store.snapshot(count);
        for (unsigned id = 0; id < count; ++id)
            require(snapshot->blocks[id].access == accesses[id]);
    }
    try {
        store.touch({0, count}, 10000);
        require(false);
    } catch (const std::out_of_range&) {
    }
    try {
        (void)store.lease({1, count}, 10000);
        require(false);
    } catch (const std::out_of_range&) {
    }
    std::vector<std::size_t> order;
    for (unsigned id = 0; id < count; ++id)
        order.push_back(id);
    std::sort(order.begin(), order.end(),
              [&](auto a, auto b) { return accesses[a] != accesses[b] ? accesses[a] < accesses[b] : a < b; });
    for (unsigned i = 0; i < count; ++i) {
        require(store.maintain((count - i - 1) * 256).fits());
        require(!store.resident(order[i]));
        if (i + 1 < count)
            require(store.resident(order[i + 1]));
    }
    store.truncate(0);
    store.append(image(19, 256, 4), {1024, 512, 256}, 1);
    store.touch({0, 0}, 90);
    require(store.maintain(0).fits());
    require(store.read(0, 256)->key[0] == 19 && store.resident(0));
    std::cout << "Bulk RAM leases: duplicate/order preservation, interleaved and old epochs, invalid IDs, exact LRU "
                 "ties and ID reuse PASS\n";
}
void check_random_prefix_batch() {
    auto source = std::make_shared<tq::RamKvReadSource>();
    source->bytes = 1024;
    std::vector<std::uint8_t> bytes(1024);
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = std::uint8_t(i * 13 + 7);
    unsigned single = 0, batches = 0;
    std::size_t transferred = 0;
    source->read_range_into = [&](std::size_t offset, std::uint8_t* destination, std::size_t count) {
        ++single;
        transferred += count;
        std::memcpy(destination, bytes.data() + offset, count);
    };
    const auto read_batch = [&](const std::vector<tyloi::encoding::ReadSpan>& spans) {
        ++batches;
        for (const auto& span : spans) {
            transferred += span.size;
            std::memcpy(span.destination, bytes.data() + span.offset, span.size);
        }
    };
    source->read_ranges_into = read_batch;
    tq::RamKvStoreConfig config;
    tq::RamKvStore store(config, allocate, encode, [](const auto&) {});
    std::vector<tq::RamKvSnapshotBlock> blocks(3);
    std::vector<std::vector<std::uint8_t>> output(3, std::vector<std::uint8_t>(64, 0xa5));
    std::vector<tq::RamKvReadInto> reads;
    for (std::size_t at = 0; at < blocks.size(); ++at) {
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->source = source;
        backing->offset = at == 0 ? 700 : at == 1 ? 100 : 700;
        backing->key_bytes = 17;
        backing->value_bytes = 19;
        backing->key_bits = backing->value_bits = 4;
        blocks[at].backing = backing;
        blocks[at].tier = tq::RamKvTier::Ssd;
        reads.push_back({&blocks[at], output[at].data(), 64});
    }
    auto invalid = reads;
    invalid.back().capacity = 50;
    try {
        store.read_cpu_into_batch(invalid, false);
        require(false);
    } catch (const std::out_of_range&) {
    }
    require(!single && !batches && !transferred && output[0][0] == 0xa5);
    store.read_cpu_into_batch(reads, false);
    require(single == 0 && batches == 1 && transferred == 108 && store.stats().ssd_read_bytes == 108);
    for (std::size_t at = 0; at < reads.size(); ++at) {
        const auto offset = blocks[at].backing->offset;
        require(std::equal(output[at].begin(), output[at].begin() + 17, bytes.begin() + offset));
        require(std::equal(output[at].begin() + 32, output[at].begin() + 51, bytes.begin() + offset + 17));
        require(output[at][51] == 0xa5 && output[at].back() == 0xa5);
    }
    source->read_ranges_into = {};
    store.read_cpu_into_batch(reads, false);
    require(single == 3 && batches == 1 && transferred == 216);
    const auto before = single;
    std::vector<tyloi::encoding::ReadSpan> bad{{0, reinterpret_cast<std::byte*>(output[0].data()), 1}, {0, nullptr, 1}};
    try {
        source->read_into_batch(bad);
        require(false);
    } catch (const std::invalid_argument&) {
    }
    require(single == before);
    source->read_ranges_into = [](const auto&) { throw std::runtime_error("expected batch source error"); };
    try {
        store.read_cpu_into_batch(reads, false);
        require(false);
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()) == "expected batch source error");
    }
    require(store.stats().ssd_read_bytes == 216);
    source->read_ranges_into = read_batch;
    tq::RamKvSnapshot snapshot;
    snapshot.blocks = blocks;
    for (auto& block : snapshot.blocks)
        block.bytes = {144, 72, 36};
    std::size_t restored = 0;
    store.restore_reserved(
        snapshot, 108, false,
        [&](std::size_t id) {
            require(id == restored);
            ++restored;
        },
        [](const auto& layout, std::size_t remaining) {
            require(layout.key_bytes == 17 && layout.value_bytes == 19 && remaining > 0);
            auto storage = std::make_shared<std::vector<std::uint8_t>>(64, 0xa5);
            auto image = std::make_shared<tyloi::encoding::qsa::RamKvImage>(layout);
            image->owner = storage;
            image->key = storage->data();
            image->value = storage->data() + 32;
            return image;
        });
    require(restored == blocks.size() && batches == 2 && single == before && transferred == 324);
    require(store.stats().ssd_read_bytes == 216 && store.stats().ram_bytes == 108);
    for (std::size_t id = 0; id < blocks.size(); ++id) {
        const auto image = store.resident(id);
        const auto offset = blocks[id].backing->offset;
        require(std::equal(image->key, image->key + 17, bytes.data() + offset));
        require(std::equal(image->value, image->value + 19, bytes.data() + offset + 17));
        require(image->value[19] == 0xa5);
    }
    std::cout << "Random prefix batch exact ranges/duplicates/padding, prevalidation, legacy fallback and failure "
                 "propagation PASS\n";
}
void check_shared_prefix_restore() {
    tq::RamKvStoreConfig config;
    config.pressure.canonical_tier = tq::RamKvTier::Tq4;
    config.pressure.adaptive_precision = false;
    config.pressure.quantize_tokens = 4;
    tq::RamKvStore original(config, allocate, encode, [](const auto&) {});
    const std::array<std::size_t, 3> sizes{1024, 512, 256};
    for (unsigned i = 0; i < 3; ++i)
        original.append(image(10 + i, 256, 4), sizes, i);
    auto subset = original.snapshot(2, 1);
    require(subset->blocks.size() == 2 && subset->blocks[0].image == original.resident(1));
    auto backing = std::make_shared<tq::RamKvBacking>();
    backing->key_bytes = backing->value_bytes = 128;
    backing->key_bits = backing->value_bits = 4;
    backing->tier = tq::RamKvTier::Tq4;
    tyloi::test::reader(*backing).read_range = [](std::size_t, std::size_t count) {
        return std::vector<std::uint8_t>(count, 0x3a);
    };
    subset->bind_prefix(0, backing);
    require(!original.backing(0) && original.backing(1) == backing && !original.backing(2));
    subset = original.snapshot(2, 1);
    std::vector<tyloi::encoding::qsa::RamKvImagePtr> shared;
    for (const auto& block : subset->blocks) {
        auto lease = std::make_shared<tyloi::encoding::qsa::RamKvImage>(*block.image);
        lease->shared_prefix_allocation = true;
        shared.push_back(std::move(lease));
    }
    unsigned allocations = 0, encodes = 0, reservations = 0;
    tq::RamKvStore restored(
        config,
        [&](const auto& image) {
            ++allocations;
            return allocate(image);
        },
        [&](const auto& images, auto tier) {
            ++encodes;
            return encode(images, tier);
        },
        [](const auto&) {});
    restored.restore_foreground(
        *subset, 0, false, {}, {},
        [&](const auto& images, auto tier) {
            ++encodes;
            return encode(images, tier);
        },
        0,
        [&](const auto&, std::size_t) -> tyloi::encoding::qsa::RamKvImagePtr {
            ++reservations;
            throw std::runtime_error("Shared prefix requested another allocation");
        },
        &shared);
    require(!allocations && !encodes && !reservations);
    require(restored.resident(0) == shared[0] && restored.resident(1) == shared[1]);
    require(restored.stats().ram_bytes == 512 && restored.stats().shared_prefix_ram_bytes == 512);
    restored.relocate([](const auto& images) {
        std::vector<tq::RamKvRelocation> changed;
        for (std::size_t i = 0; i < images.size(); ++i) {
            auto lease = std::make_shared<tyloi::encoding::qsa::RamKvImage>(*images[i]);
            lease->shared_prefix_allocation = false;
            changed.push_back({i, std::move(lease)});
        }
        return changed;
    });
    require(restored.stats().ram_bytes == 512 && restored.stats().shared_prefix_ram_bytes == 0);
    restored.truncate(0);
    require(restored.stats().ram_bytes == 0 && restored.stats().shared_prefix_ram_bytes == 0);
    try {
        original.snapshot(3, 1);
        require(false);
    } catch (const std::out_of_range&) {
    }
}
void check_shared_prefix_registry(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const auto path = directory / "prefix.bin";
    {
        std::ofstream output(path, std::ios::binary);
        const std::array<char, 512> data{};
        output.write(data.data(), data.size());
    }
    auto reader = std::make_shared<tq::RamKvReadSource>();
    reader->bytes = 512;
    reader->file_reader = std::make_shared<tyloi::io::FileRangeReader>(path, tyloi::io::FileReadMode::Buffered);
    auto backing = std::make_shared<tq::RamKvBacking>();
    backing->source = reader;
    backing->key_bytes = backing->value_bytes = 128;
    backing->key_bits = backing->value_bits = 4;
    backing->tier = tq::RamKvTier::Tq4;
    tq::RamKvSnapshot source, resident;
    source.blocks.push_back({{}, backing, {1024, 512, 256}, 3, 0, tq::RamKvTier::Tq4});
    resident = source;
    resident.blocks[0].image = image(19, 256, 4);
    const std::weak_ptr<const void> allocation = resident.blocks[0].image->owner;
    tq::RamKvPrefixImages registry;
    registry.remember(source, resident);
    auto lease = registry.find(source.blocks[0]);
    require(lease && lease != resident.blocks[0].image && lease->shared_prefix_allocation);
    require(lease->key == resident.blocks[0].image->key && lease->owner == resident.blocks[0].image->owner);
    auto second = source;
    second.blocks[0].image = lease;
    registry.remember(source, second);
    second.blocks.clear();
    lease.reset();
    lease = registry.find(source.blocks[0]);
    require(lease && lease->key == resident.blocks[0].image->key && lease->shared_prefix_allocation);
    auto changed = source.blocks[0];
    auto altered = std::make_shared<tq::RamKvBacking>(*backing);
    changed.backing = altered;
    altered->key_state_bits = 14;
    require(!registry.find(changed));
    altered->key_state_bits = 16;
    altered->offset = 256;
    require(!registry.find(changed));
    altered->offset = 0;
    auto other = std::make_shared<tq::RamKvReadSource>(*reader);
    other->file_reader = std::make_shared<tyloi::io::FileRangeReader>(path, tyloi::io::FileReadMode::Buffered);
    altered->source = other;
    require(!registry.find(changed));
    resident.blocks.clear();
    require(!allocation.expired());
    require(lease->key[0] == 19);
    lease.reset();
    require(allocation.expired());
    require(!registry.find(source.blocks[0]));
}
void check_relocation() {
    bool fail = false;
    std::vector<tq::RamKvChange> published;
    tq::RamKvStore store({}, allocate, encode, [&](const auto& changes) {
        if (fail)
            throw std::runtime_error("relocation publication failure");
        published = changes;
    });
    for (unsigned i = 0; i < 4; ++i)
        store.append(image(31 + i, 256, 4), {1024, 512, 256}, 7 + i);
    published.clear();
    const auto before = store.snapshot(4);
    const auto stats = store.stats();
    const auto relocate = [](const auto& images) {
        return std::vector<tq::RamKvRelocation>{
            {1,
             allocate(tyloi::encoding::qsa::MicroblockImage{
                 std::vector<std::uint8_t>(images[1]->key, images[1]->key + images[1]->key_bytes),
                 std::vector<std::uint8_t>(images[1]->value, images[1]->value + images[1]->value_bytes),
                 images[1]->key_bits, images[1]->value_bits, images[1]->key_state_bits, images[1]->value_state_bits})}};
    };
    fail = true;
    try {
        store.relocate(relocate);
        require(false);
    } catch (const std::runtime_error&) {
    }
    require(store.resident(1) == before->blocks[1].image && store.stats().ram_bytes == stats.ram_bytes);
    fail = false;
    require(store.relocate(relocate) == 1);
    const auto after = store.snapshot(4);
    for (unsigned i = 0; i < 4; ++i) {
        require(after->blocks[i].generation == before->blocks[i].generation &&
                after->blocks[i].access == before->blocks[i].access);
        require(after->blocks[i].tier == before->blocks[i].tier &&
                after->blocks[i].read().key == before->blocks[i].read().key);
    }
    require(after->blocks[1].image != before->blocks[1].image && published.size() == 1 &&
            published[0].previous == before->blocks[1].image && published[0].image == after->blocks[1].image);
    require(store.stats().tokens == stats.tokens && store.stats().ram_bytes == stats.ram_bytes);
    try {
        store.relocate(
            [](const auto& images) { return std::vector<tq::RamKvRelocation>{{0, images[0]}, {0, images[0]}}; });
        require(false);
    } catch (const std::invalid_argument&) {
    }
    try {
        store.relocate([](const auto&) { return std::vector<tq::RamKvRelocation>{{0, image(1, 512, 4)}}; });
        require(false);
    } catch (const std::invalid_argument&) {
    }
    require(store.resident(1) == after->blocks[1].image && store.stats().ram_bytes == stats.ram_bytes);
    std::cout << "Immutable RAM relocation: exact encoding, generations, LRU, old reader lifetime and publication "
                 "failure/retry PASS\n";
}
void check_native_file_batch(const std::filesystem::path& root, bool packed = false) {
    std::filesystem::create_directories(root);
    std::array<std::vector<std::uint8_t>, 3> data;
    std::array<std::shared_ptr<tq::RamKvReadSource>, 3> sources;
    for (unsigned i = 0; i < data.size(); ++i) {
        data[i].resize(4096);
        for (unsigned j = 0; j < data[i].size(); ++j)
            data[i][j] = std::uint8_t(i * 59 + j * 7);
        const auto path = root / std::to_string(i);
        {
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(data[i].data()), data[i].size());
        }
        sources[i] = std::make_shared<tq::RamKvReadSource>();
        sources[i]->bytes = data[i].size() - 31;
        sources[i]->file_reader = std::make_shared<tyloi::io::FileRangeReader>(path, tyloi::io::FileReadMode::Buffered);
        sources[i]->file_offset = 31;
    }
    tq::RamKvStore store({}, allocate, encode, [](const auto&) {});
    const auto read_batch = [&](const std::vector<tq::RamKvReadInto>& requests, bool sequential) {
        if (packed)
            store.read_packed_cpu_into_batch(requests, sequential);
        else
            store.read_cpu_into_batch(requests, sequential);
    };
    std::vector<tq::RamKvSnapshotBlock> blocks(137);
    std::vector<std::array<std::uint8_t, 66>> output(blocks.size());
    std::vector<tq::RamKvReadInto> reads;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        output[i].fill(0xa5);
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->source = sources[i % 3];
        backing->offset = (i * 53) % 3000;
        backing->key_bytes = 17;
        backing->value_bytes = 19;
        backing->key_bits = backing->value_bits = 4;
        blocks[i].backing = backing;
        blocks[i].tier = tq::RamKvTier::Ssd;
        reads.push_back({&blocks[i], output[i].data() + 1, 64});
    }
    for (bool sequential : {false, true}) {
        for (auto& bytes : output)
            bytes.fill(0xa5);
        const auto before = store.stats().ssd_read_bytes;
        read_batch(reads, sequential);
        require(store.stats().ssd_read_bytes - before == blocks.size() * 36);
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            const auto offset = 31 + blocks[i].backing->offset;
            const auto& input = data[i % 3];
            require(output[i].front() == 0xa5 && output[i].back() == 0xa5);
            require(std::equal(output[i].begin() + 1, output[i].begin() + 18, input.begin() + offset));
            require(std::equal(output[i].begin() + (packed ? 18 : 33), output[i].begin() + (packed ? 37 : 52),
                               input.begin() + offset + 17));
        }
    }
    const auto scalar = sources[0]->read(3, 37);
    require(std::equal(scalar.begin(), scalar.end(), data[0].begin() + 34));
    sources[0]->file_offset = UINT64_MAX;
    try {
        read_batch(reads, false);
        require(false);
    } catch (const std::out_of_range&) {
    }
    require(store.stats().ssd_read_bytes == blocks.size() * 72);
    std::cout << "Retained multi-file QSA batch, unaligned K/V, exact accounting and offset overflow PASS\n";
}
void check_sequential_file_reads(const std::filesystem::path& root, bool packed = false) {
    std::filesystem::create_directories(root);
    std::array<std::vector<std::uint8_t>, 3> data;
    std::array<std::shared_ptr<tq::RamKvReadSource>, 3> sources;
    for (std::size_t file = 0; file < data.size(); ++file) {
        data[file].resize(4096);
        for (std::size_t i = 0; i < data[file].size(); ++i)
            data[file][i] = std::uint8_t(file * 59 + i * 7);
        const auto path = root / std::to_string(file);
        {
            std::ofstream stream(path, std::ios::binary);
            stream.write(reinterpret_cast<const char*>(data[file].data()), data[file].size());
        }
        sources[file] = std::make_shared<tq::RamKvReadSource>();
        sources[file]->bytes = data[file].size() - 31;
        sources[file]->file_reader =
            std::make_shared<tyloi::io::FileRangeReader>(path, tyloi::io::FileReadMode::Buffered);
        sources[file]->file_offset = 31;
    }
    tq::RamKvStore store({}, allocate, encode, [](const auto&) {});
    const auto read_batch = [&](const std::vector<tq::RamKvReadInto>& requests, bool sequential) {
        if (packed)
            store.read_packed_cpu_into_batch(requests, sequential);
        else
            store.read_cpu_into_batch(requests, sequential);
    };
    std::vector<tq::RamKvSnapshotBlock> blocks(3 * 65);
    std::vector<std::array<std::uint8_t, 66>> output(blocks.size());
    std::vector<tq::RamKvReadInto> reads;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        if (i % 65 == 64) {
            tyloi::encoding::qsa::MicroblockImage src;
            src.key.assign(17, std::uint8_t(i));
            src.value.assign(19, std::uint8_t(i + 7));
            blocks[i].image = allocate(src);
        } else {
            auto backing = std::make_shared<tq::RamKvBacking>();
            backing->source = sources[i / 65];
            backing->offset = (i % 65) * 44;
            backing->key_bytes = 17;
            backing->value_bytes = 19;
            backing->key_bits = backing->value_bits = 4;
            blocks[i].backing = backing;
            blocks[i].tier = tq::RamKvTier::Ssd;
        }
        reads.push_back({&blocks[i], output[i].data() + 1, 64});
    }
    const auto check = [&] {
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            const auto* key =
                blocks[i].image ? blocks[i].image->key : data[i / 65].data() + 31 + blocks[i].backing->offset;
            const auto* value = blocks[i].image ? blocks[i].image->value : key + 17;
            require(output[i].front() == 0xa5 && output[i].back() == 0xa5);
            require(std::equal(output[i].begin() + 1, output[i].begin() + 18, key));
            require(std::equal(output[i].begin() + (packed ? 18 : 33), output[i].begin() + (packed ? 37 : 52), value));
        }
    };
    for (auto& bytes : output)
        bytes.fill(0xa5);
    read_batch(reads, true);
    check();
    require(store.stats().ssd_read_bytes == 3 * 64 * 36);
    tyloi::io::FileReadStats file_stats;
    for (const auto& source : sources)
        tyloi::io::add_file_read_stats(file_stats, source->file_reader->stats());
    require(file_stats.calls == 3 && file_stats.logical_bytes >= 3 * 64 * 36 &&
            file_stats.logical_bytes <= 2 * 3 * 64 * 36);
    require(tq::RamKvStore::sequential_read_workspace(reads.size()) >=
            reads.size() * sizeof(tyloi::encoding::ReadSpan));
    try {
        (void)tq::RamKvStore::sequential_read_workspace(SIZE_MAX);
        require(false);
    } catch (const std::overflow_error&) {
    }
    // Unordered destinations use the original serial scatter path.
    std::reverse(reads.begin(), reads.end());
    for (auto& bytes : output)
        bytes.fill(0xa5);
    read_batch(reads, true);
    check();
    std::reverse(reads.begin(), reads.end());
    // Overlapping destinations preserve the last writer in caller order.
    auto first = reads[0], last = reads[65];
    last.destination = first.destination;
    read_batch({first, last}, true);
    require(std::equal(output[0].begin() + 1, output[0].begin() + 18, data[1].begin() + 31));
    require(std::equal(output[0].begin() + (packed ? 18 : 33), output[0].begin() + (packed ? 37 : 52),
                       data[1].begin() + 48));
    // A failed native read joins every worker before destinations are reused.
    std::filesystem::resize_file(root / "1", 32);
    const auto before_failure = store.stats().ssd_read_bytes;
    try {
        read_batch(reads, true);
        require(false);
    } catch (const std::runtime_error&) {
    }
    const auto after_failure = store.stats().ssd_read_bytes;
    require(after_failure >= before_failure && after_failure - before_failure <= 2 * 64 * 36);
    {
        std::ofstream stream(root / "1", std::ios::binary | std::ios::trunc);
        stream.write(reinterpret_cast<const char*>(data[1].data()), data[1].size());
    }
    for (auto& bytes : output)
        bytes.fill(0xa5);
    read_batch(reads, true);
    check();
    require(store.stats().ssd_read_bytes - after_failure == 3 * 64 * 36);
    std::cout << "Sequential file KV: bounded gapped reads, mixed RAM, scatter order and failure/retry PASS\n";
}
void check_batched_ssd(const std::filesystem::path& root) {
    std::vector<std::future<void>> jobs;
    for (unsigned layer = 0; layer < 3; ++layer)
        jobs.push_back(std::async(std::launch::async, [&, layer] {
            tyloi::cache::QsaKvStoreConfig cfg;
            cfg.directory = (root / std::to_string(layer)).string();
            cfg.buffer_bytes = cfg.budget_bytes = 8192;
            tyloi::cache::QsaKvStore store(cfg);
            using Ref = tyloi::cache::QsaKvStore::BlockPtr;
            std::vector<Ref> initial, replacements, retained;
            const auto payload = [&](unsigned id) {
                return std::vector<std::uint8_t>(256 + 128 * (id % 3), std::uint8_t(id + layer * 19));
            };
            std::size_t total = 0;
            for (unsigned id = 0; id < 192; ++id) {
                auto bytes = payload(id);
                total += bytes.size();
                initial.push_back(store.write(std::move(bytes)));
            }
            store.flush();
            for (unsigned id = 0; id < 192; ++id)
                if (id % 2)
                    retained.push_back(initial[id]);
                else
                    initial[id].reset();
            auto reader = std::async(std::launch::async, [&] {
                for (unsigned round = 0; round < 4; ++round)
                    for (unsigned id = 0; id < retained.size(); ++id)
                        require(*store.read(retained[id]) == payload(2 * id + 1));
            });
            // Reuse differently positioned holes while another thread reads the
            // surviving blocks through this same descriptor's seek cursor.
            for (unsigned id = 192; id < 384; ++id) {
                auto bytes = payload(id);
                total += bytes.size();
                replacements.push_back(store.write(std::move(bytes)));
            }
            store.flush();
            reader.get();
            for (unsigned id = 0; id < replacements.size(); ++id)
                require(*store.read(replacements[id]) == payload(192 + id));
            require(store.stats().written_bytes == total && !store.stats().pending_bytes && !store.stats().hot_bytes);
            initial.clear();
            retained.clear();
            replacements.clear();
            auto restarted = store.write(payload(997));
            store.flush();
            require(*store.read(restarted) == payload(997));
        }));
    for (auto& job : jobs)
        job.get();
    // Reserve the entire volume through the real download reservation API.
    // An asynchronous batch must propagate that failure through flush().
    const auto budget = root / "blocked-budget";
    std::filesystem::create_directories(budget);
    const auto lease_path = budget / "blocked.lease";
    {
        std::ofstream file(lease_path, std::ios::binary);
        file << '#' << tyloi::cache::disk_volume(root) << ' ' << std::numeric_limits<std::uint64_t>::max();
    }
    tyloi::cache::DiskBudgetLock lease(lease_path);
    require(lease.locked());
    tyloi::cache::QsaKvStoreConfig config;
    config.directory = (root / "blocked").string();
    config.budget_directory = budget;
    config.buffer_bytes = config.budget_bytes = 64 << 10;
    tyloi::cache::QsaKvStore blocked(config);
    bool failed = false;
    try {
        (void)blocked.write(std::vector<std::uint8_t>(256, 7));
        blocked.flush();
    } catch (const std::runtime_error&) {
        failed = true;
    }
    require(failed && !blocked.stats().written_bytes);
    std::cout
        << "Batched SSD mixed sizes, reused holes, concurrent stores/readers, restart and disk-budget failure PASS\n";
}
#if defined(TYLOINFER_TEST_PREFIX_BORROW)
void check_prefix_reclamation(const std::filesystem::path& root) {
    require(!tyloi::cache::make_ram_prefix_reclaimer({}));
    for (bool ssd : {false, true}) {
        tyloi::cache::PrefixBlockStoreConfig cfg;
        cfg.cache_dir = root / (ssd ? "ssd" : "ram");
        cfg.compatibility_key = "ram-pressure";
        cfg.block_size_tokens = 4;
        cfg.max_hot_bytes = 1024;
        cfg.max_disk_bytes = ssd ? 1 << 20 : 0;
        cfg.spill_hot_on_eviction = true;
        cfg.min_disk_free_bytes = 0;
        auto cache = std::make_shared<tyloi::cache::PagedPrefixCache>(cfg);
        auto reclaim = tyloi::cache::make_ram_prefix_reclaimer(cache);
        std::vector<tyloi::cache::BlockHash> hashes;
        for (int i = 0; i < 4; ++i) {
            const std::int64_t tokens[]{i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 3};
            hashes.push_back(
                cache->store({}, tokens, 4, std::make_shared<std::vector<std::uint8_t>>(256, std::uint8_t(i))));
        }
        cache->blocks.pin(hashes);
        require(cache->metrics().hot_bytes == 1024);
        require(reclaim(0) == 0 && cache->metrics().hot_bytes == 1024);
        require(reclaim(300) == 512 && cache->metrics().hot_bytes == 512);
        require(reclaim(4096) == 512 && cache->metrics().hot_bytes == 0);
        for (int i = 0; i < 4; ++i) {
            const auto bytes = cache->blocks.load(hashes[i]);
            if (bool(bytes) != ssd) {
                const auto state = cache->metrics();
                throw std::runtime_error("prefix pressure restore mismatch: ssd=" + std::to_string(ssd) + " block=" +
                                         std::to_string(i) + " disk_bytes=" + std::to_string(state.disk_bytes) +
                                         " failed_writes=" + std::to_string(state.failed_writes));
            }
            if (bytes)
                require(*bytes == std::vector<std::uint8_t>(256, std::uint8_t(i)));
        }
        std::weak_ptr<tyloi::cache::PagedPrefixCache> weak = cache;
        cache.reset();
        require(weak.expired() && reclaim(1024) == 0);
    }
    std::cout << "RAM prefix pressure: partial/full LRU eviction, SSD spill, RAM-only discard and weak lifetime PASS\n";
}
#endif
void check_indexed_precision_planning() {
    unsigned cases = 0;
    for (const auto canonical : {tq::RamKvTier::Fp16, tq::RamKvTier::Affine8, tq::RamKvTier::Tq4})
        for (int pins = 0; pins < 3; ++pins)
            for (const auto budget : {std::size_t(0), std::size_t(10000), std::size_t(35000), std::size_t(70000)}) {
                tq::RamKvStoreConfig cfg;
                cfg.pressure.canonical_tier = canonical;
                cfg.pressure.quantize_tokens = 16;
                bool recording = false;
                std::vector<std::pair<std::size_t, tq::RamKvTier>> changes, expected_changes;
                tq::RamKvStore store(cfg, allocate, encode, [&](const auto& rows) {
                    if (recording)
                        for (const auto& row : rows)
                            changes.emplace_back(row.id, row.tier);
                });
                std::vector<tq::RamPressureBlock> blocks;
                std::vector<tyloi::encoding::qsa::RamKvImagePtr> readers;
                for (std::size_t id = 0; id < 96; ++id) {
                    const auto tier = tq::RamKvTier(id % 3);
                    const auto access = id * 17 % 101;
                    auto value = image(unsigned(id), 1024 >> unsigned(tier),
                                       tier == tq::RamKvTier::Fp16      ? 0
                                       : tier == tq::RamKvTier::Affine8 ? 254
                                                                        : 4);
                    store.append_at_tier(value, {1024, 512, 256}, tier, access);
                    const bool pinned = pins == 2 || (pins == 1 && id % 7 != 0);
                    if (pinned)
                        readers.push_back(value);
                    blocks.push_back({id, access, 4, tier, {1024, 512, 256}, pinned});
                }
                const std::vector<std::size_t> touched{2, 7, 7, 14, 21, 25, 42, 61, 80};
                store.touch(touched, 300);
                for (const auto id : touched)
                    blocks[id].last_access = 300;
                const auto expected = tq::plan_ram_pressure(blocks, budget, cfg.pressure);
                for (const auto& action : expected.actions)
                    for (const auto id : action.blocks)
                        expected_changes.emplace_back(id, action.to);
                recording = true;
                const auto actual = store.maintain(budget, false);
                require(changes == expected_changes);
                require(actual.ram_bytes == expected.ram_bytes && actual.tokens == expected.tokens);
                require(actual.minimum_fp16 == expected.minimum_fp16 &&
                        actual.minimum_affine8 == expected.minimum_affine8);
                require(actual.needs_ssd == expected.needs_ssd && actual.needs_readers == expected.needs_readers);
                ++cases;
            }
    std::cout
        << "Indexed mixed precision planning matches full reference: multi-stage batches/touch order/readers/floors "
        << cases << " cases PASS\n";
}
void check_protected_floor_planning() {
    for (const auto canonical : {tq::RamKvTier::Fp16, tq::RamKvTier::Affine8, tq::RamKvTier::Tq4})
        for (int pin_mode = 0; pin_mode < 3; ++pin_mode)
            for (const auto budget : {std::size_t(0), std::size_t(1024), std::size_t(16384)}) {
                tq::RamKvStoreConfig cfg;
                cfg.pressure.canonical_tier = canonical;
                cfg.pressure.quantize_tokens = 16;
                tq::RamKvStore store(cfg, allocate, encode, [](const auto&) {});
                std::vector<tq::RamPressureBlock> blocks;
                std::vector<tyloi::encoding::qsa::RamKvImagePtr> readers;
                for (std::size_t id = 0; id < 22; ++id) {
                    // Both higher tiers contain less than a complete conversion
                    // batch. The cold TQ4 population includes optional readers.
                    const auto tier = id < 3   ? tq::RamKvTier::Fp16
                                      : id < 6 ? tq::RamKvTier::Affine8
                                               : tq::RamKvTier::Tq4;
                    const auto bytes = tier == tq::RamKvTier::Fp16 ? 1024 : tier == tq::RamKvTier::Affine8 ? 512 : 256;
                    auto value = image(unsigned(id), bytes,
                                       tier == tq::RamKvTier::Fp16      ? 0
                                       : tier == tq::RamKvTier::Affine8 ? 254
                                                                        : 4);
                    store.append_at_tier(value, {1024, 512, 256}, tier, id);
                    const bool pinned = pin_mode == 2 || (pin_mode == 1 && id % 2 == 0);
                    if (pinned)
                        readers.push_back(value);
                    blocks.push_back({id, id, 4, tier, {1024, 512, 256}, pinned});
                }
                const auto expected = tq::plan_ram_pressure(blocks, budget, cfg.pressure);
                const auto actual = store.maintain(budget, false);
                require(expected.actions.empty() && actual.actions.empty());
                require(actual.ram_bytes == expected.ram_bytes && actual.tokens == expected.tokens);
                require(actual.minimum_fp16 == expected.minimum_fp16 &&
                        actual.minimum_affine8 == expected.minimum_affine8);
                require(actual.needs_ssd == expected.needs_ssd && actual.needs_readers == expected.needs_readers);
                require(store.stats().quantized_blocks == 0 && store.stats().spilled_blocks == 0);
            }
    std::cout << "Protected precision floors: RAM-only planning, partial batches and reader eligibility PASS\n";
}
int main(int argc, char** argv) try {
    check_indexed_precision_planning();
    check_protected_floor_planning();
    {
        tq::RamKvStoreConfig config;
        config.pressure.canonical_tier = tq::RamKvTier::Tq4;
        tq::RamKvStore store(config, allocate, encode, [](const auto&) {});
        for (unsigned id = 0; id < 257; ++id)
            store.append(image(id, 256, 4), {1024, 512, 256}, id);
        const auto snapshot = store.snapshot(257);
        const auto generation = store.generation(0);
        const auto resident = store.resident(17);
        const auto before_reserve = store.stats();
        store.reserve_metadata(4096);
        store.reserve_metadata(128);
        require(store.stats().blocks == before_reserve.blocks && store.stats().ram_bytes == before_reserve.ram_bytes);
        require(store.generation(0) == generation && store.resident(17) == resident);
        store.touch({17}, 5000);
        require(store.lease({17}, 5001).front().image == resident);
        require(store.release_idle_metadata() == 0 && store.stats().blocks == 257);
        store.truncate(0);
        require(store.release_idle_metadata() > 0 && !store.release_idle_metadata());
        store.reserve_metadata(4096);
        require(store.stats().blocks == 0 && store.stats().ram_bytes == 0 && store.release_idle_metadata() > 0);
        require(snapshot->blocks[17].read().key.front() == 17);
        // An append preference must not reject a checkpoint which fits the
        // real RAM cap when its current format has no lower tier available.
        store.restore(*snapshot, 257 * 256, false, false, {}, {}, 256);
        require(store.stats().blocks == 257 && store.generation(0) > generation && store.resident(17)->key[0] == 17);
        store.truncate(0);
        require(store.release_idle_metadata() > 0);
        std::cout << "Idle metadata returns capacity without changing active data, snapshot readers or rollback "
                     "generations PASS\n";
    }
    if (argc != 2)
        throw std::invalid_argument("Supply the test SSD directory");
    // CTest reuses its output directory. Old durable prefix files must not
    // turn a fresh hot-cache fixture into a cold, already persisted cache.
    const auto parent = std::filesystem::path(argv[1]);
    std::filesystem::create_directories(parent);
    std::filesystem::path root;
    for (std::size_t id = 0;; ++id) {
        // Short names also keep the two SHA-256 path components below the
        // Windows path limit in a nested CMake build directory.
        root = parent / ("r" + std::to_string(id));
        if (std::filesystem::create_directory(root))
            break;
    }
    check_fixed_precision(root / "fixed-precision");
    check_backed_eviction(root / "backed-eviction");
    check_pressure_spill_preserves_precision(root / "exact-pressure-spill");
    check_deferred_reads(root / "deferred");
    check_session_read_window(root / "session-window");
    check_native_file_batch(root / "packed-native-files", true);
    check_sequential_file_reads(root / "packed-sequential-files", true);
    check_shared_read_source(root / "shared-reader");
    check_mixed_precision_recall(root / "mixed-recall");
    check_read_views(root / "read-views");
    check_restore_observer(root / "restore-observer");
    check_sparse_restore_batches(root / "sparse-restore");
    check_read_into(root / "read-into");
    check_batch_reads(root / "batch-reads");
    check_random_prefix_batch();
    check_shared_prefix_restore();
    check_shared_prefix_registry(root / "shared-registry");
    check_relocation();
    check_native_file_batch(root / "native-files");
    check_sequential_file_reads(root / "sequential-files");
    check_admit_view(root / "admit-view");
    check_bulk_touches(root / "bulk-touches");
    check_batched_ssd(root / "batch-io");
#if defined(TYLOINFER_TEST_PREFIX_BORROW)
    check_prefix_reclamation(root / "prefix-pressure");
#endif
    {
        std::promise<void> started, resume;
        auto started_future = started.get_future();
        auto resume_future = resume.get_future().share();
        tq::RamKvStoreConfig config;
        tq::RamKvStore live_floor(
            config, allocate,
            [&](const auto& input, auto tier) {
                started.set_value();
                resume_future.wait();
                return encode(input, tier);
            },
            [](const auto&) {});
        for (unsigned i = 0; i < 32; ++i)
            live_floor.append(image(i), {1024, 512, 256}, 1);
        for (unsigned i = 0; i < 608; ++i)
            live_floor.append_at_tier(image(i, 512, 254), {1024, 512, 256}, tq::RamKvTier::Affine8, 1);
        auto work =
            std::async(std::launch::async, [&] { return live_floor.maintain(32 * 1024 + 96 * 512 + 512 * 256); });
        started_future.wait();
        live_floor.append(image(99), {1024, 512, 256}, 2);
        resume.set_value();
        const auto result = work.get();
        const auto usage = live_floor.stats();
        // An append cannot raise a budget-capped floor by increasing SSD
        // history. Publish the affordable batch while retaining the new row.
        require(usage.tokens[0] == 33 * 4 && usage.tokens[1] == 96 * 4 && usage.tokens[2] == 512 * 4);
        require(!result.fits() && !result.needs_readers && usage.ram_bytes == 32 * 1024 + 96 * 512 + 512 * 256 + 1024 &&
                live_floor.resident(640)->key[0] == 99);
    }
    {
        tq::RamKvSnapshot snapshot;
        snapshot.blocks.push_back({image(13), {}, {1024, 512, 256}, 0, 1, tq::RamKvTier::Ssd});
        tq::RamKvStoreConfig config;
        config.pressure.canonical_tier = tq::RamKvTier::Tq4;
        tq::RamKvStore imported(config, allocate, encode, [](const auto&) {});
        imported.restore(snapshot, 256, false);
        require(imported.resident(0)->key_bits == 4 && imported.resident(0)->bytes() == 256);
    }
    auto session = disk(root / "session"), prefix = disk(root / "prefix");
    {
        tq::RamKvStoreConfig config;
        config.pressure.canonical_tier = tq::RamKvTier::Tq4;
        config.pressure.ssd_enabled = true;
        config.session_ssd = disk(root / "selected-leases");
        tq::RamKvStore selected(config, allocate, encode, [](const auto&) {});
        for (unsigned id = 0; id < 3; ++id)
            selected.append(image(id + 7, 256, 4), {1024, 512, 256}, 1);
        auto leases = selected.lease({0, 1}, 10);
        require(leases.size() == 2 && leases[0].generation == selected.generation(0));
        const auto pressure = selected.maintain(256);
        require(!pressure.fits() && pressure.needs_readers && selected.resident(0) && selected.resident(1) &&
                !selected.resident(2));
        try {
            (void)selected.lease({0, 3}, 100);
            require(false);
        } catch (const std::out_of_range&) {
        }
        leases.clear();
        require(selected.maintain(256).fits());
        require(!selected.resident(0) && selected.resident(1));
        leases = selected.lease({0, 1, 1}, 20);
        require(leases.size() == 2 && leases[0].id == 1 && leases[1].image == leases[0].image);
        const auto old = leases[0].generation;
        selected.truncate(0);
        selected.append(image(19, 256, 4), {1024, 512, 256}, 1);
        require(leases[0].image->key[0] == 8 && selected.resident(0)->key[0] == 19 && selected.generation(0) > old);
    }
    {
        tq::RamKvStoreConfig config;
        config.pressure.canonical_tier = tq::RamKvTier::Tq4;
        config.pressure.ssd_enabled = true;
        config.session_ssd = disk(root / "index-publication");
        bool reject = false;
        tq::RamKvStore indexed(config, allocate, encode, [&](const auto&) {
            if (reject)
                throw std::runtime_error("reject index publication");
        });
        indexed.append(image(7, 256, 4), {1024, 512, 256}, 1);
        indexed.append(image(8, 256, 4), {1024, 512, 256}, 1);
        require(indexed.maintain(256).fits());
        indexed.touch({0}, 2);
        reject = true;
        try {
            (void)indexed.read(0, 256);
            require(false);
        } catch (const std::runtime_error&) {
        }
        require(!indexed.resident(0) && indexed.resident(1));
        reject = false;
        require(indexed.read(0, 256)->key[0] == 7 && !indexed.resident(1));
        indexed.truncate(0);
        indexed.append(image(9, 256, 4), {1024, 512, 256}, 1);
        indexed.touch({0}, 3);
        require(indexed.maintain(0).fits());
        require(indexed.read(0, 256)->key[0] == 9);
    }
    {
        std::promise<void> started, resume;
        auto ready = started.get_future();
        auto resumed = resume.get_future().share();
        std::atomic<bool> first{true};
        auto seed = image(77, 256, 4);
        auto packet = std::vector<uint8_t>(seed->key, seed->key + seed->key_bytes);
        packet.insert(packet.end(), seed->value, seed->value + seed->value_bytes);
        seed.reset();
        auto backing = std::make_shared<tq::RamKvBacking>();
        backing->key_bytes = backing->value_bytes = 128;
        backing->key_bits = backing->value_bits = 4;
        backing->tier = tq::RamKvTier::Tq4;
        tyloi::test::reader(*backing).read_range = [&](std::size_t, std::size_t) {
            if (first.exchange(false)) {
                started.set_value();
                resumed.wait();
            }
            return packet;
        };
        tq::RamKvStoreConfig config;
        config.pressure.canonical_tier = tq::RamKvTier::Tq4;
        config.pressure.ssd_enabled = true;
        config.prefix_enabled = true;
        config.session_ssd = session;
        tq::RamKvStore indexed(config, allocate, encode, [](const auto&) {});
        indexed.append(image(77, 256, 4), {1024, 512, 256}, 1, backing);
        indexed.append(image(77, 256, 4), {1024, 512, 256}, 1, backing);
        require(indexed.maintain(256).fits());
        indexed.touch({0}, 2);
        const auto generation = indexed.generation(0);
        auto read = std::async(std::launch::async, [&] { return indexed.read(0, 256); });
        ready.wait();
        auto optional =
            std::async(std::launch::async, [&] { indexed.admit_read(0, generation, image(77, 256, 4), 512, false); });
        const auto skipped = optional.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
        indexed.touch({0}, 50);
        resume.set_value();
        optional.get();
        auto image = read.get();
        if (!skipped)
            throw std::runtime_error("Optional SSD recall waited for RAM maintenance");
        indexed.touch({0}, 60);
        indexed.touch({1}, 40);
        (void)indexed.read(1, 256);
        require(indexed.resident(0) == image && !indexed.resident(1));
    }
    auto first = image(0);
    std::vector<std::uint8_t> packed(first->key, first->key + first->key_bytes);
    packed.insert(packed.end(), first->value, first->value + first->value_bytes);
    auto backing = std::make_shared<tq::RamKvBacking>();
    backing->store = prefix;
    backing->block = prefix->write(packed);
    backing->key_bytes = backing->value_bytes = 512;
    backing->key_bits = backing->value_bits = 0;
    backing->tier = tq::RamKvTier::Fp16;
    prefix->flush();
    tq::RamKvStoreConfig c;
    c.pressure.ssd_enabled = true;
    c.prefix_enabled = true;
    c.session_ssd = session;
    std::size_t publications = 0;
    bool fail = false;
    tq::RamKvStore store(c, allocate, encode, [&](const auto& changes) {
        if (fail)
            throw std::runtime_error("publication failure");
        publications += changes.size();
    });
    for (unsigned id = 0; id < 10240; ++id)
        require(store.append(image(id), {1024, 512, 256}, 1, id == 0 ? backing : nullptr) == id);
    first.reset();
    const auto before = store.stats();
    require(before.ram_bytes == 10240 * 1024 && before.tokens[0] == 40960);
    const auto result = store.maintain(2 << 20);
    const auto after = store.stats();
    require(result.fits() && result.ram_bytes == after.ram_bytes && after.ram_bytes <= 2 << 20);
    require(after.tokens[0] >= result.minimum_fp16 && after.tokens[1] >= result.minimum_affine8 && after.tokens[3] > 0);
    require(after.tokens[0] < result.minimum_fp16 + 2048 && after.tokens[1] < result.minimum_affine8 + 2048);
    {
        auto snapshot = store.snapshot(10240);
        auto restore_config = c;
        restore_config.session_ssd = disk(root / "restore-policy");
        tq::RamKvStore restored(restore_config, allocate, encode, [](const auto&) {});
        restored.restore(*snapshot, 1536 << 10, true);
        const auto stats = restored.stats();
        require(stats.blocks == 10240 && stats.ram_bytes <= 1536 << 10);
        const auto restored_policy = restored.maintain(1536 << 10);
        require(restored_policy.fits() && stats.tokens[0] >= restored_policy.minimum_fp16 &&
                stats.tokens[1] >= restored_policy.minimum_affine8 && stats.tokens[3] > 0);
        require(restored.read(0, 0, false)->key[0] == 0);
        try {
            restored.restore(*snapshot, 64 << 10, true);
            require(false);
        } catch (const std::runtime_error&) {
        }
        require(restored.stats().blocks == 10240);
    }
    require(after.prefix_reused_bytes == 256 && store.backing(0) == backing);
    require(!store.resident(0));
    session->flush();
    require(session->stats().written_bytes == after.ssd_written_bytes);
    // Borrowed prefix storage is kept alive without any second SSD write.
    const auto prefix_written = prefix->stats().written_bytes;
    prefix.reset();
    backing.reset();
    store.touch({0}, 100);
    const auto saved = store.stats();
    auto restored = store.read(0, 2 << 20);
    require(restored && restored->key[0] == 0 && restored->value[0] == 7);
    require(store.resident(0) && store.stats().ram_bytes <= 2 << 20 && store.stats().promoted_blocks == 1);
    require(store.stats().spilled_blocks > saved.spilled_blocks);
    require(store.backing(0)->store->stats().written_bytes == prefix_written);
    restored.reset();
    // A caller-held reader cannot be quantized or selected as an admission victim.
    const auto pinned = store.resident(0);
    store.touch({0}, 0);
    store.maintain(1 << 20);
    require(store.resident(0) == pinned);
    const auto old_generation = store.generation(0);
    const auto offered_prefix = store.backing(0);
    require(offered_prefix);
    store.truncate(0);
    require(store.stats().ram_bytes == 0);
    store.append(image(17), {1024, 512, 256}, 1);
    require(store.generation(0) > old_generation);
    fail = true;
    try {
        store.append(image(18), {1024, 512, 256}, 1);
        require(false);
    } catch (const std::runtime_error&) {
    }
    require(store.stats().blocks == 1 && store.resident(0)->key[0] == 17);
    fail = false;
    // With prefix disabled, an offered prefix extent is ignored. Spilling
    // and re-reading use only this session's SSD store.
    tq::RamKvStoreConfig fixed;
    fixed.pressure.canonical_tier = tq::RamKvTier::Tq4;
    fixed.pressure.ssd_enabled = true;
    fixed.session_ssd = session;
    tq::RamKvStore no_prefix(fixed, allocate, encode, [](const auto&) {});
    no_prefix.append(image(9, 256, 4), {1024, 512, 256}, 1, offered_prefix);
    require(!no_prefix.backing(0));
    require(no_prefix.maintain(0).fits());
    require(no_prefix.backing(0)->store == session);
    require(no_prefix.read(0, 0)->key[0] == 9 && !no_prefix.resident(0));
    require(no_prefix.stats().prefix_reused_bytes == 0);
    {
        auto affine8 = fixed;
        affine8.pressure.canonical_tier = tq::RamKvTier::Affine8;
        affine8.pressure.adaptive_precision = false;
        const auto unexpected_encode = [](const auto&, auto) -> std::vector<tyloi::encoding::qsa::RamKvImagePtr> {
            throw std::logic_error("Fixed INT8 KV invoked the re-encoder");
        };
        tq::RamKvStore source(affine8, allocate, unexpected_encode, [](const auto&) {});
        for (unsigned i = 0; i < 4; ++i)
            source.append(image(31 + i, 512, 254), {1024, 512, 256}, i);
        if (!source.maintain(1024).fits() || source.stats().tokens[1] != 8 || source.stats().tokens[3] != 8)
            throw std::runtime_error("Fixed INT8 fixture did not fill its RAM and SSD tiers");
        for (std::size_t id = 0; id < 2; ++id) {
            source.touch({id}, 100 + id);
            const auto cold = source.source(id);
            if (cold.tier != tq::RamKvTier::Ssd || !cold.backing || cold.backing->tier != tq::RamKvTier::Affine8)
                throw std::runtime_error("Fixed INT8 fixture did not retain an Affine8 SSD block");
            const auto packed = source.read_cpu(cold);
            source.admit_read(id, cold.generation, packed, 1024);
            const auto hot = source.resident(id);
            const auto victim = source.source(id + 2);
            const auto usage = source.stats();
            if (!hot || hot->key[0] != 31 + id || hot->key_bits != 254 || victim.image ||
                victim.tier != tq::RamKvTier::Ssd || !victim.backing ||
                victim.backing->tier != tq::RamKvTier::Affine8 || usage.ram_bytes != 1024 ||
                usage.tokens != std::array<std::uint64_t, 4>{0, 8, 0, 8} || usage.promoted_blocks != id + 1)
                throw std::runtime_error("Fixed INT8 admission evicted the wrong LRU entry or changed tier accounting");
        }
        const auto snapshot = source.snapshot(4);
        tq::RamKvStore restored(affine8, allocate, unexpected_encode, [](const auto&) {});
        restored.restore(*snapshot, 0, false);
        const auto recalled = restored.read(3, 0, false);
        require(restored.stats().tokens[3] == 16 && recalled->key_bits == 254 && recalled->key[0] == 34);
    }
    // New online blocks accumulate in Affine8. A TQ4 target consumes one
    // complete2048-token batch and leaves the partial next batch untouched.
    tq::RamKvStoreConfig batched;
    batched.pressure.canonical_tier = tq::RamKvTier::Tq4;
    tq::RamKvStore pending(batched, allocate, encode, [](const auto&) {});
    for (unsigned i = 0; i < 513; ++i)
        pending.append_at_tier(image(i, 512, 254), {1024, 512, 256}, tq::RamKvTier::Affine8, i);
    const auto batch = pending.maintain(512 * 256 + 512);
    require(batch.fits() && pending.stats().tokens[1] == 4 && pending.stats().tokens[2] == 2048);
    require((batch.tokens == std::array<std::uint64_t, 4>{0, 4, 2048, 0}));
    require(pending.stats().quantized_blocks == 512 && pending.resident(512)->key_bits == 254);
    pending.truncate(0);
    const auto empty = pending.maintain(0);
    require(empty.fits() && empty.ram_bytes == 0 && (empty.tokens == std::array<std::uint64_t, 4>{}));
    // A touch while the background codec runs invalidates its LRU decision.
    std::mutex mutex;
    std::condition_variable cv;
    bool entered = false, resume = false;
    tq::RamKvStoreConfig tiny;
    tiny.pressure.quantize_tokens = 4;
    tq::RamKvStore concurrent(
        tiny, allocate,
        [&](const auto& src, auto tier) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                entered = true;
                cv.notify_all();
                cv.wait(lock, [&] { return resume; });
            }
            return encode(src, tier);
        },
        [](const auto&) {});
    for (unsigned i = 0; i < 4; ++i)
        concurrent.append(image(i), {1024, 512, 256}, 1);
    auto task = std::async(std::launch::async, [&] { return concurrent.maintain(2048); });
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return entered; });
    }
    concurrent.touch({0, 1, 2, 3}, 200);
    {
        std::lock_guard<std::mutex> lock(mutex);
        resume = true;
        cv.notify_all();
    }
    const auto interrupted = task.get();
    require(!interrupted.fits() && interrupted.ram_bytes == 4096 && interrupted.needs_readers);
    require(concurrent.stats().quantized_blocks == 0);
    // Growth during a completed batch requires another plan. It must not be
    // reported as an impossible protected-floor budget while savings remain.
    entered = false;
    resume = false;
    tq::RamKvStore growing(
        tiny, allocate,
        [&](const auto& src, auto tier) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                entered = true;
                cv.notify_all();
                cv.wait(lock, [&] { return resume; });
            }
            return encode(src, tier);
        },
        [](const auto&) {});
    for (unsigned i = 0; i < 4; ++i)
        growing.append(image(i), {1024, 512, 256}, 1);
    auto growth = std::async(std::launch::async, [&] { return growing.maintain(3072); });
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return entered; });
    }
    growing.append(image(55), {1024, 512, 256}, 2);
    {
        std::lock_guard<std::mutex> lock(mutex);
        resume = true;
        cv.notify_all();
    }
    require(growth.get().fits() && growing.stats().ram_bytes <= 3072 && growing.stats().blocks == 5);
    // An optional TQ4 conversion target must never spill SSD data when a
    // concurrent append leaves less than one complete next codec batch.
    entered = false;
    resume = false;
    auto optional_config = fixed;
    optional_config.pressure.quantize_tokens = 2048;
    tq::RamKvStore optional(
        optional_config, allocate,
        [&](const auto& src, auto tier) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                entered = true;
                cv.notify_all();
                cv.wait(lock, [&] { return resume; });
            }
            return encode(src, tier);
        },
        [](const auto&) {});
    for (unsigned i = 0; i < 512; ++i)
        optional.append_at_tier(image(i, 512, 254), {1024, 512, 256}, tq::RamKvTier::Affine8, i);
    auto conversion = std::async(std::launch::async, [&] { return optional.maintain(512 * 256, false); });
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return entered; });
    }
    optional.append_at_tier(image(99, 512, 254), {1024, 512, 256}, tq::RamKvTier::Affine8, 1024);
    {
        std::lock_guard<std::mutex> lock(mutex);
        resume = true;
        cv.notify_all();
    }
    const auto partial = conversion.get();
    require(!partial.fits() && optional.stats().tokens[1] == 4 && optional.stats().tokens[2] == 2048);
    require(optional.stats().spilled_blocks == 0 && optional.stats().ssd_written_bytes == 0);
    require(optional.maintain(512 * 256 + 512).fits());
#if defined(TYLOINFER_TEST_PREFIX_BORROW)
    // The borrowed range survives replacement and cache destruction. Clear
    // succeeds after every QSA owner releases the file lease.
    tyloi::cache::PrefixBlockStoreConfig paged_config;
    paged_config.cache_dir = root / "paged";
    paged_config.compatibility_key = "qsa-ram-range-test";
    paged_config.block_size_tokens = 4;
    paged_config.min_disk_free_bytes = 0;
    const std::int64_t tokens[]{11, 12, 13, 14};
    tyloi::cache::BlockHash hash{};
    {
        auto paged = std::make_unique<tyloi::cache::PagedPrefixCache>(paged_config);
        auto packed_image = image(37, 256, 4);
        auto payload = std::make_shared<std::vector<std::uint8_t>>(4096, 0x6a);
        std::memcpy(payload->data() + 101, packed_image->key, 128);
        std::memcpy(payload->data() + 229, packed_image->value, 128);
        hash = paged->store({}, tokens, 4, payload);
        paged->blocks.flush();
        auto range = paged->blocks.borrow(hash);
        require(range && range->payload_bytes == payload->size());
        require(range->read_range(101, 256) ==
                std::vector<std::uint8_t>(payload->begin() + 101, payload->begin() + 357));
        try {
            range->read_range(4090, 7);
            require(false);
        } catch (const std::out_of_range&) {
        }
        auto borrowed = std::make_shared<tq::RamKvBacking>();
        borrowed->key_bytes = borrowed->value_bytes = 128;
        borrowed->key_bits = borrowed->value_bits = 4;
        borrowed->tier = tq::RamKvTier::Tq4;
        tyloi::test::reader(*borrowed).read_range = [range](std::size_t, std::size_t) {
            return range->read_range(101, 256);
        };
        auto borrowed_config = fixed;
        borrowed_config.prefix_enabled = true;
        tq::RamKvStore borrowed_store(borrowed_config, allocate, encode, [](const auto&) {});
        borrowed_store.append(packed_image, {1024, 512, 256}, 1, borrowed);
        packed_image.reset();
        const auto session_bytes = session->stats().written_bytes;
        require(borrowed_store.maintain(0).fits() && borrowed_store.stats().prefix_reused_bytes == 256);
        require(borrowed_store.stats().ssd_written_bytes == 0 && session->stats().written_bytes == session_bytes);
        auto replacement = std::make_shared<std::vector<std::uint8_t>>(4096, 0x55);
        paged->replace({}, tokens, 4, replacement);
        paged->blocks.flush();
        require(paged->blocks.borrow(hash)->read_range(101, 1)[0] == 0x55);
        bool clear_blocked = false;
        try {
            paged->blocks.clear();
        } catch (const std::system_error& error) {
            if (error.code() != std::errc::device_or_resource_busy)
                throw;
            clear_blocked = true;
        }
        require(clear_blocked);
        require(paged->blocks.borrow(hash)->read_range(101, 1)[0] == 0x55);
        std::vector<std::uint8_t> original_key(128), original_value(128);
        require(range->read_ranges_into);
        range->read_ranges_into({{229, reinterpret_cast<std::byte*>(original_value.data()), 128},
                                 {101, reinterpret_cast<std::byte*>(original_key.data()), 128}});
        require(original_key[0] == 37 && original_value[0] == 44);
        require(std::equal(original_key.begin(), original_key.end(), payload->begin() + 101) &&
                std::equal(original_value.begin(), original_value.end(), payload->begin() + 229));
        paged.reset();
        payload.reset();
        range.reset();
        borrowed.reset();
        auto borrowed_image = borrowed_store.read(0, 0, false);
        require(borrowed_image->key[0] == 37 && borrowed_image->value[0] == 44);
        require(!borrowed_store.resident(0) && borrowed_store.stats().ssd_read_bytes == 256);
        auto snapshot = borrowed_store.snapshot(1);
        const auto captured_generation = borrowed_store.generation(0);
        borrowed_store.truncate(0);
        borrowed_store.restore(*snapshot, 0, true);
        require(borrowed_store.stats().blocks == 1 && borrowed_store.generation(0) > captured_generation);
        require(borrowed_store.stats().ssd_written_bytes == 0 && borrowed_store.read(0, 0, false)->key[0] == 37);
        tq::RamKvStore session_only(fixed, allocate, encode, [](const auto&) {});
        session_only.restore(*snapshot, 0, false);
        require(session_only.backing(0)->store == session && session_only.stats().ssd_written_bytes == 256);
        require(session_only.stats().prefix_reused_bytes == 0 && session_only.read(0, 0, false)->key[0] == 37);
        // Publish a prefix backing to an immutable live version. A later reset
        // and ID reuse must never attach that old backing to the new KV block.
        tq::RamKvStore live(fixed, allocate, encode, [](const auto&) {});
        live.append(image(37, 256, 4), {1024, 512, 256}, 1);
        auto live_snapshot = live.snapshot(1);
        auto durable = snapshot->blocks[0].backing;
        live_snapshot->bind_prefix(0, durable);
        require(live.backing(0) == durable && !live_snapshot->blocks[0].image);
        const auto written = session->stats().written_bytes;
        require(live.maintain(0).fits() && live.stats().ssd_written_bytes == 0 &&
                session->stats().written_bytes == written);
        live.truncate(0);
        live.append(image(9, 256, 4), {1024, 512, 256}, 2);
        live_snapshot->bind_prefix(0, durable);
        require(!live.backing(0) && live.resident(0)->key[0] == 9);
    }
    tyloi::cache::PagedPrefixCache reopened(paged_config);
    require(reopened.blocks.borrow(hash));
    reopened.blocks.clear();
    require(!reopened.blocks.borrow(hash) && reopened.metrics().disk_blocks == 0);
#endif
    std::cout << "QSA RAM pressure execution, real SSD/prefix reuse, hot promotion, reader leases, rollback "
                 "generations and concurrent touch PASS publications="
              << publications << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
