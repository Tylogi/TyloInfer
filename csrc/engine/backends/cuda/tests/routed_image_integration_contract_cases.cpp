#include "engine/ops/ffn.h"
#include "routed_expert_cases.h"
#include "engine/weights/moe/profile.h"

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed_stage.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/ops/ops.h"
#include "engine/weights/moe/spec.h"
#include "engine/weights/moe/cost.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "routed_resident_overlap_cases.h"
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/residency.h"
#include "engine/weights/loader.h"

#include <limits>
#include <map>
#include <mutex>

namespace tyloi::cuda::test {
namespace routed_image_integration_detail {
using resident_overlap_detail::require;

struct Settings {
    std::map<std::string, std::optional<std::string>> previous;
    void set(const char* key, const char* value) {
        if (!previous.contains(key))
            previous.emplace(key, env_value(key));
        env_set(key, value);
    }
    ~Settings() {
        for (const auto& [key, value] : previous)
            if (value)
                env_set(key.c_str(), value->c_str());
            else
                env_clear(key.c_str());
    }
};

struct Image {
    std::int64_t experts, output, input;
    std::size_t row_bytes;
    std::vector<std::uint8_t> rows;
    std::size_t bytes() const { return experts * output * row_bytes; }
    void copy(std::uint64_t offset, std::byte* destination, std::size_t count) const {
        if (offset > bytes() || count > bytes() - offset)
            throw std::out_of_range("image integration source range");
        while (count) {
            const auto row = offset / row_bytes;
            const auto expert = row / output;
            const auto within = offset % row_bytes;
            const auto length = std::min(count, row_bytes - within);
            std::memcpy(destination, rows.data() + (expert * 2 + row % 2) * row_bytes + within, length);
            offset += length;
            destination += length;
            count -= length;
        }
    }
};

struct Reads {
    struct Entry {
        std::uint64_t offset;
        std::size_t bytes;
    };
    mutable std::mutex mutex;
    std::map<std::string, std::vector<Entry>> ranges;
    std::map<std::string, std::size_t> batches, single;
    std::size_t count() const {
        std::lock_guard lock(mutex);
        std::size_t count = 0;
        for (const auto& [name, entries] : ranges)
            count += entries.size();
        return count;
    }
};

class Source final : public source::Source {
  public:
    std::vector<TensorMetadata> records;
    std::map<std::string, std::shared_ptr<Image>> images;
    std::shared_ptr<Reads> reads = std::make_shared<Reads>();

    void add(const std::string& name, int experts, int output, int input, int role) {
        auto image = std::make_shared<Image>();
        image->experts = experts;
        image->output = output;
        image->input = input;
        image->row_bytes = ggml_row_size(GGML_TYPE_Q4_0, input);
        image->rows.resize(experts * 2 * image->row_bytes);
        std::vector<float> row(input);
        for (int expert = 0; expert < experts; ++expert)
            for (int parity = 0; parity < 2; ++parity) {
                for (int column = 0; column < input; ++column)
                    row[column] = float(1 + role + expert + parity + column % 5) / 8192.f;
                quantize_row_q4_0_ref(
                    row.data(),
                    reinterpret_cast<block_q4_0*>(image->rows.data() + (expert * 2 + parity) * image->row_bytes),
                    input);
            }
        records.push_back(
            {name, "GGUF_Q4_0", "GGUF_Q4_0", std::vector<std::int64_t>{experts, output, input}, image->bytes()});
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
    const std::vector<TensorMetadata>& tensors() const noexcept override { return records; }
    const TensorMetadata* find_tensor(std::string_view name) const noexcept override {
        for (const auto& record : records)
            if (record.name == name)
                return &record;
        return nullptr;
    }
    TensorReader tensor_reader(std::string_view name) const override {
        return [image = images.at(std::string(name)), log = reads,
                name = std::string(name)](std::uint64_t offset, std::byte* output, std::size_t size) {
            image->copy(offset, output, size);
            std::lock_guard lock(log->mutex);
            ++log->single[name];
            log->ranges[name].push_back({offset, size});
        };
    }
    TensorBatchReader tensor_batch_reader(std::string_view name) const override {
        return [image = images.at(std::string(name)), log = reads,
                name = std::string(name)](const std::vector<ReadSpan>& spans) {
            for (const auto& span : spans)
                image->copy(span.offset, span.destination, span.size);
            std::lock_guard lock(log->mutex);
            ++log->batches[name];
            for (const auto& span : spans)
                log->ranges[name].push_back({span.offset, span.size});
        };
    }
    void read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                         std::size_t size) const override {
        tensor_reader(name)(offset, output, size);
    }
    const std::vector<std::string>& assets() const noexcept override {
        static const std::vector<std::string> empty;
        return empty;
    }
    bool has_asset(std::string_view) const noexcept override { return false; }
    std::vector<std::byte> read_asset(std::string_view) const override {
        throw std::out_of_range("image integration source asset");
    }
};

struct Layer {
    Source source;
    Residency owner;
    std::array<Tensor, 3> projections;
    std::array<const weights::RoutedExpertBank*, 3> banks{};
    std::array<std::string, 3> names;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    weights::RoutedExpertCache::ResidentViews preloaded;
    static constexpr const char* unused = "model.block.0.unrelated.rank_three.weight";

    Layer(Device device, int experts, int width, int hidden, bool preload = false) {
        const std::string prefix = preload ? "predictor.experts." : "model.block.0.mlp.experts.";
        const std::array<std::string, 3> roles{"gate", "up", "down"};
        for (int role = 0; role < 3; ++role) {
            names[role] = prefix + roles[role] + ".weight";
            source.add(names[role], experts, role == 2 ? width : hidden, role == 2 ? hidden : width, role);
        }
        source.add(unused, 2, 7, 256, 7);
        owner.begin_load();
        owner.configure(8192, {}, false, {});
        const auto loader = tyloi::weights::Loader(source, owner, {}, {.target = device});
        for (int role = 0; role < 3; ++role) {
            projections[role] = loader.routed(names[role], 0, experts, role == 2 ? width : hidden,
                                              role == 2 ? hidden : width, roles[role]);
            banks[role] = weights::expert_images(projections[role], device);
            require(banks[role] && !banks[role]->resident.defined(),
                    "image integration Loader did not select automatic expert placement");
        }
        cache = banks[0]->cache;
        require(banks[1]->cache == cache && banks[2]->cache == cache,
                "image integration Loader split one layer across cache owners");
        owner.resize(preload ? cache->cache_demand() : 0);
        if (preload) {
            cache->prime_sources(device, 0, {});
            cuda::Executor::current().drain();
            preloaded = cache->pin_resident_views(banks);
            require(preloaded.residency != nullptr, "preloaded reference lacks stable device expert images");
        }
    }
    std::size_t payload() const {
        std::size_t bytes = 0;
        for (const auto* bank : banks)
            bytes += bank->total_bytes();
        return bytes;
    }
    DenseTensor run(const DenseTensor& input, const DenseTensor& ids, const DenseTensor& scores, bool prefill) const {
        const std::array gate_up{projections[0], projections[1]};
        weights::ExpertBatch batch(gate_up, projections[2], Tensor(ids), 0, input.size(0),
                                   ::tyloi::ops::MlpActivation::silu_gated, prefill);
        ::tyloi::ops::ExpertSpec spec;
        spec.layer = 0;
        spec.swiglu_limit = .01;
        return ::tyloi::ops::Ffn::combine(::tyloi::ops::Ffn::routed(Tensor(input), Tensor(scores), batch, spec),
                                          Tensor(scores), {})
            .dense();
    }
};

double metric(const weights::RoutedExpertCache& cache, const char* name) {
    for (const auto& [key, value] : cache.metrics())
        if (key == name)
            return value;
    throw std::runtime_error(std::string("image integration missing metric: ") + name);
}

void exact(const DenseTensor& actual, const DenseTensor& expected, const char* message) {
    const auto left = actual.to(kCPU).contiguous(), right = expected.to(kCPU).contiguous();
    require(left.scalar_type() == right.scalar_type() && left.sizes() == right.sizes() &&
                left.nbytes() == right.nbytes() && std::memcmp(left.data_ptr(), right.data_ptr(), left.nbytes()) == 0,
            message);
    const auto values = left.to(kFloat32);
    bool nonzero = false;
    for (std::int64_t i = 0; i < values.numel(); ++i) {
        const auto value = values.data_ptr<float>()[i];
        require(std::isfinite(value), "image integration produced nonfinite output");
        nonzero |= value != 0;
    }
    require(nonzero, "image integration fixture produced only zero output");
}

DenseTensor inputs(int tokens, int width, Device device) {
    auto host = cuda::empty({tokens, width}, TensorOptions{}.device(kCPU).dtype(kFloat32));
    for (std::int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<float>()[i] = (4.f + float(i % 11) / 256.f) / float(width);
    return host.to(device, kFloat16);
}

DenseTensor routes(int tokens, int experts, int rotation, Device device) {
    auto host = cuda::empty({tokens, 3}, TensorOptions{}.device(kCPU).dtype(kInt32));
    for (std::int64_t i = 0; i < host.numel(); ++i)
        host.data_ptr<std::int32_t>()[i] = (i + rotation) % experts;
    return host.to(device);
}

void once_per_expert(const Layer& layer, int experts, bool one_batch) {
    const auto& reads = *layer.source.reads;
    std::lock_guard lock(reads.mutex);
    for (int role = 0; role < 3; ++role) {
        const auto found = reads.ranges.find(layer.names[role]);
        require(found != reads.ranges.end() && found->second.size() == std::size_t(experts),
                "startup or FFN omitted an expert image or read one more than once");
        auto ranges = found->second;
        std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
        for (int expert = 0; expert < experts; ++expert)
            require(ranges[expert].offset == layer.banks[role]->offset(expert) &&
                        ranges[expert].bytes == layer.banks[role]->bytes(expert),
                    "public source batch crossed an expert image boundary");
        const auto batch = reads.batches.find(layer.names[role]);
        require(batch != reads.batches.end() && batch->second > 0 && (!one_batch || batch->second == 1) &&
                    !reads.single.contains(layer.names[role]),
                "public startup failed to batch one role or used the scalar reader");
    }
    require(!reads.ranges.contains(Layer::unused) && !reads.batches.contains(Layer::unused) &&
                !reads.single.contains(Layer::unused),
            "routed startup read an unrelated rank-three tensor");
}

void prefill_and_startup(Executor& executor, Device device) {
    Settings settings;
    settings.set("TYLOINFER_MOE_HOST_CACHE_BYTES", "16777216");
    settings.set("TYLOINFER_MOE_DIRECT_RAM", "0");
    settings.set("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
    // Keep the same gathered MMQ math for preloaded and streamed images.
    settings.set("TYLOINFER_GGUF_PREFILL_DIRECT", "0");
    for (const auto shape : {std::array{64, 7, 256, 640}, std::array{129, 17, 4096, 128}}) {
        const auto [tokens, experts, width, hidden] = shape;
        Layer reference(device, experts, width, hidden, true);
        executor.drain();
        const auto input = inputs(tokens, width, device);
        const auto scores = cuda::full({tokens, 3}, .3, input.options().dtype(kFloat32));
        for (const bool startup : {false, true}) {
            Layer streamed(device, experts, width, hidden);
            require(streamed.source.reads->count() == 0,
                    "streamed Loader read payload before startup or expert selection");
            if (startup) {
                streamed.cache->prime_sources(device, 0, {});
                once_per_expert(streamed, experts, true);
                require(metric(*streamed.cache, "ram_expert_payload_bytes") == streamed.payload() &&
                            streamed.cache->resident_bytes() == 0,
                        "zero-VRAM startup did not retain precisely its registered expert images in RAM");
            }
            for (int rotation : {0, 2}) {
                const auto ids = routes(tokens, experts, rotation, device);
                // Every reference image was uploaded and completed before
                // the FFN starts. Only storage readiness differs here.
                const auto expected = reference.run(input, ids, scores, true).clone();
                executor.drain();
                DenseTensor scalar_copy;
                for (const auto* native : {"0", "2"}) {
                    settings.set("TYLOINFER_MOE_NATIVE_DMA_BATCH", native);
                    const auto transferred = streamed.cache->streamed_bytes();
                    const auto actual = streamed.run(input, ids, scores, true);
                    const auto label = "pageable FFN M" + std::to_string(tokens) +
                                       " startup=" + std::to_string(startup) + " rotation=" + std::to_string(rotation) +
                                       " dma=" + native;
                    exact(actual, expected, (label + " changed preloaded full-layer output bits").c_str());
                    if (*native == '0')
                        scalar_copy = actual.clone();
                    else
                        exact(actual, scalar_copy, (label + " changed scalar-copy output bits").c_str());
                    require(streamed.cache->streamed_bytes() - transferred == streamed.payload(),
                            "phased FFN did not upload precisely one image per selected expert and role");
                    require(streamed.cache->resident_bytes() == 0,
                            "pageable FFN admitted its temporary expert images to VRAM");
                    once_per_expert(streamed, experts, startup);
                }
            }
            require(metric(*streamed.cache, "ram_expert_pinned_reserved_bytes") == 0,
                    "pageable FFN fixture unexpectedly used retained pinned source images");
        }
    }
}

template <class Work> void capture(DecodeWindow& window, Work work) {
    auto recording = window.begin_capture();
    while (recording->next()) {
        bool warm;
        try {
            work();
            warm = recording->finish();
        } catch (...) {
            if (!recording->retry(std::current_exception()))
                throw;
            warm = true;
        }
        if (warm) {
            recording->pause();
            recording->resume();
        }
    }
    recording->complete();
}

std::array<std::uintptr_t, 3> host_addresses(const Layer& layer, int expert) {
    std::size_t pageable = 0;
    const auto owners = layer.cache->retain_ram_expert(layer.banks, expert, pageable);
    require(owners[0] && owners[1] && owners[2] && pageable == 0,
            "compaction fixture lost a complete pinned RAM expert");
    return {reinterpret_cast<std::uintptr_t>(owners[0].get()), reinterpret_cast<std::uintptr_t>(owners[1].get()),
            reinterpret_cast<std::uintptr_t>(owners[2].get())};
}

void compact_then_replay(Executor& executor, Device device) {
    int mapping = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapping, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapping) {
        std::cout << "SKIP compacted source Graph replay: mapped host allocations unavailable\n";
        return;
    }
    Settings settings;
    settings.set("TYLOINFER_MOE_HOST_CACHE_BYTES", "134217728");
    settings.set("TYLOINFER_MOE_DIRECT_RAM", "1");
    settings.set("TYLOINFER_MOE_RAM_PIN_GIB", "0.125");
    settings.set("TYLOINFER_MOE_RAM_PIN_RESERVE_GIB", "0");
    settings.set("TYLOINFER_MOE_RAM_PCIE_FRACTION", "1");
    settings.set("TYLOINFER_ROUTED_RESIDENT_OVERLAP", "0");
    settings.set("TYLOINFER_ROUTED_GRAPH_DMA", "0");
    // Real Q4_0 matrices are 9 MiB each: seven fill the first 64 MiB
    // arena, while the two last-role images occupy the second arena.
    constexpr int experts = 3, width = 4096;
    Layer layer(device, experts, width, width);
    layer.cache->prime_sources(device, 0, {});
    once_per_expert(layer, experts, true);
    executor.drain();
    constexpr std::size_t arena_bytes = std::size_t{64} << 20;
    require(metric(*layer.cache, "ram_expert_payload_bytes") == layer.payload() &&
                metric(*layer.cache, "ram_expert_pinned_reserved_bytes") == 2 * arena_bytes &&
                metric(*layer.cache, "ram_expert_physical_bytes") == 2 * arena_bytes,
            "compaction fixture did not populate two pinned source arenas");
    std::size_t group_bytes = 0;
    for (const auto* bank : layer.banks)
        group_bytes += weights::routed_upload_stride(bank->bytes(0));
    layer.cache->resize(group_bytes);
    const std::array<std::int64_t, 1> duplicate{0};
    for (const auto* bank : layer.banks) {
        const weights::PrefillExpertResidency preserve;
        auto images = layer.cache->prepare(*bank, duplicate);
        images.wait_for_uploads();
        images.retire();
    }
    executor.drain();
    const auto original = host_addresses(layer, 1);
    auto input = inputs(1, width, device);
    auto ids = cuda::zeros({1, 1}, input.options().dtype(kInt32));
    auto scores = cuda::full({1, 1}, 1., input.options().dtype(kFloat32));
    auto output = cuda::empty_like(input);
    DecodeWindow window(mfq_current_cuda_stream());
    // Capture with the already resident expert. Warmup then retains no idle
    // upload lease for either unique Down image that must move below.
    capture(window, [&] { output.copy_(layer.run(input, ids, scores, false)); });
    ids.fill_(1);
    window.run();
    const auto expected = output.clone();
    executor.drain();
    // Occupy the one-expert graph slot with another identity, requiring a
    // new upload from the relocated source on the final replay.
    ids.fill_(2);
    window.run();
    executor.drain();
    const auto read_count = layer.source.reads->count();
    const auto physical = metric(*layer.cache, "ram_expert_physical_bytes");
    const auto released = layer.cache->reclaim_duplicates(1);
    require(released >= arena_bytes && metric(*layer.cache, "ram_expert_physical_bytes") == physical - released &&
                metric(*layer.cache, "ram_expert_pinned_reserved_bytes") == arena_bytes,
            "duplicate reclamation did not release the fragmented pinned backing");
    const auto relocated = host_addresses(layer, 1);
    require(relocated[2] != original[2], "compaction fixture did not relocate the Graph's Down source");
    require(metric(*layer.cache, "ram_expert_duplicate_payload_bytes") > 0,
            "bounded compaction unnecessarily removed every unrelated GPU mirror");
    ids.fill_(1);
    window.run();
    executor.drain();
    exact(output, expected, "Graph replay after source compaction changed full-layer output bits");
    require(layer.source.reads->count() == read_count && layer.cache->uncovered_bytes(device) == 0,
            "Graph replay after source compaction reread or lost a unique source image");
    const auto& registry = RoutedGraphRegistry::of(window);
    require(registry.layers.size() == 1, "compaction fixture created an unexpected Graph stage count");
    const auto stage = registry.layers.begin()->second;
    require(stage->down_copy.has_value(), "compaction fixture lost its Down upload packet");
    const auto& copy = *stage->down_copy;
    const auto* header = copy.packet.data_ptr<std::uint64_t>();
    require(header[0] <= copy.capacity, "compaction replay exceeded its descriptor capacity");
    void* mapped_source = nullptr;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped_source, reinterpret_cast<void*>(relocated[2]), 0));
    const auto descriptors =
        std::span(reinterpret_cast<const MoeMappedCopyDescriptor*>(header + 4), std::size_t(header[0]));
    require(std::any_of(descriptors.begin(), descriptors.end(),
                        [&](const auto& descriptor) {
                            return descriptor.source == reinterpret_cast<std::uintptr_t>(mapped_source) &&
                                   descriptor.bytes == layer.banks[2]->bytes(1);
                        }),
            "Graph replay reused its old pinned pointer instead of the relocated source");

    const auto ram = metric(*layer.cache, "ram_expert_payload_bytes");
    const auto unique = metric(*layer.cache, "ram_expert_unique_payload_bytes");
    const auto device_bytes = layer.cache->resident_bytes();
    std::size_t pageable = 0;
    auto owners = layer.cache->retain_ram_expert(layer.banks, 1, pageable);
    require(owners[0] && owners[1] && owners[2] && pageable == 0 && unique > 0,
            "demotion fixture needs a pinned arena with unique RAM images");
    layer.cache->reclaim_pinned(std::numeric_limits<std::size_t>::max());
    require(metric(*layer.cache, "ram_expert_pinned_reserved_bytes") == arena_bytes &&
                host_addresses(layer, 1) == relocated,
            "pinned reclamation moved an arena with retained readers");
    owners = {};
    {
        const HostRegistrationBlock active_window;
        require(layer.cache->reclaim_pinned(arena_bytes) == 0 &&
                    metric(*layer.cache, "ram_expert_pinned_reserved_bytes") == arena_bytes,
                "pinned reclamation demoted storage during an active graph window");
    }

    require(layer.cache->reclaim_pinned(arena_bytes) >= arena_bytes &&
                metric(*layer.cache, "ram_expert_pinned_reserved_bytes") == 0 &&
                metric(*layer.cache, "ram_expert_payload_bytes") == ram &&
                metric(*layer.cache, "ram_expert_unique_payload_bytes") == unique &&
                layer.cache->resident_bytes() == device_bytes && layer.cache->uncovered_bytes(device) == 0,
            "pinned reclamation did not preserve cache charges and unique images on pageable RAM");
    owners = layer.cache->retain_ram_expert(layer.banks, 1, pageable);
    std::size_t expected_pageable = 0;
    for (const auto* bank : layer.banks)
        expected_pageable += bank->bytes(1);
    require(owners[0] && owners[1] && owners[2] && pageable == expected_pageable,
            "demoted images did not become ordinary readable RAM sources");
    for (std::int64_t id : {2, 1}) {
        ids.fill_(id);
        window.run();
        executor.drain();
    }
    exact(output, expected, "Graph replay after pinned demotion changed full-layer output bits");
    require(layer.source.reads->count() == read_count, "Graph replay after pinned demotion reread its sources");
}

} // namespace routed_image_integration_detail

void verify_routed_image_integration_contract(Executor& executor) {
    const Device device(kCUDA, mfq_current_cuda_device());
    auto mode = Executor::current_ffn();
    mode.batch_serial = false;
    const auto execution = executor.enter(mode);
    routed_image_integration_detail::prefill_and_startup(executor, device);
    routed_image_integration_detail::compact_then_replay(executor, device);
    std::cout << "Public expert images: pageable 21-image/partial-tail FFN bit parity, batched startup, unrelated "
                 "tensor exclusion and compacted/demoted-source Graph replay PASS\n";
}

} // namespace tyloi::cuda::test
