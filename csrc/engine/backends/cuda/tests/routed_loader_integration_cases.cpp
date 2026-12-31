#include "engine/weights/loader.h"
#include "routed_loader_integration_cases.h"
#include "engine/weights/moe/profile.h"

#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/ops/ops.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/moe/metrics.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/weights/tables/tq.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/backends/cuda/executor/residency/tq/routed.h"

#include "routed_expert_cases.h"
#include "engine/error.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/models/common/load.h"
#include "engine/models/common/moe.h"
#include "engine/residency.h"
#include "engine/tensor/encoding/dense/blob.h"
#include "engine/weights/moe/spec.h"


namespace tyloi::cuda::test {

void RoutedLoaderSource::add_dense(std::string name, const tensor::DenseTensor& data) {
    if (!data.data_ptr())
        throw std::runtime_error("Routed loader fixture tensor has no CPU storage");
    auto shape = data.sizes().vec();
    const auto header = encoding::dense::prefix(shape);
    Bytes bytes(header.size() + data.nbytes());
    std::memcpy(bytes.data(), header.data(), header.size());
    std::memcpy(bytes.data() + header.size(), data.data_ptr(), data.nbytes());
    add(std::move(name), data.scalar_type() == tensor::kFloat16 ? "F16" : "F32", std::move(shape), std::move(bytes));
}

void RoutedLoaderSource::add(std::string name, const std::string& dtype, std::vector<std::int64_t> shape, Bytes bytes) {
    records_.push_back({name, dtype, dtype, std::move(shape), bytes.size()});
    images_.emplace(std::move(name), std::make_shared<const Bytes>(std::move(bytes)));
}
const std::vector<std::filesystem::path>& RoutedLoaderSource::source_paths() const noexcept { return paths_; }
const std::unordered_map<std::string, std::string>& RoutedLoaderSource::metadata() const noexcept { return metadata_; }
const std::vector<weights::TensorMetadata>& RoutedLoaderSource::tensors() const noexcept { return records_; }
const weights::TensorMetadata* RoutedLoaderSource::find_tensor(std::string_view name) const noexcept {
    for (const auto& record : records_)
        if (record.name == name)
            return &record;
    return nullptr;
}
RoutedLoaderSource::TensorReader RoutedLoaderSource::tensor_reader(std::string_view name) const {
    return [bytes = images_.at(std::string(name)), reads = reads_](std::uint64_t offset, std::byte* output,
                                                                   std::size_t size) {
        if (offset > bytes->size() || size > bytes->size() - offset)
            throw std::out_of_range("routed Loader fixture read exceeds its tensor");
        std::memcpy(output, bytes->data() + offset, size);
        reads->fetch_add(1, std::memory_order_relaxed);
    };
}
std::size_t RoutedLoaderSource::reads() const noexcept { return reads_->load(std::memory_order_relaxed); }
long RoutedLoaderSource::image_owners(const std::string& name) const { return images_.at(name).use_count(); }
void RoutedLoaderSource::read_range_into(std::string_view name, std::uint64_t offset, std::byte* output,
                                         std::size_t size) const {
    tensor_reader(name)(offset, output, size);
}
const std::vector<std::string>& RoutedLoaderSource::assets() const noexcept { return assets_; }
bool RoutedLoaderSource::has_asset(std::string_view) const noexcept { return false; }
std::vector<std::byte> RoutedLoaderSource::read_asset(std::string_view) const {
    throw std::out_of_range("routed Loader fixture has no assets");
}

void verify_routed_host_only_budget(tensor::Device device, const std::shared_ptr<encoding::TqTable>& table,
                                    Executor& executor) {
    const auto require = [](bool value, const char* message) {
        if (!value)
            throw std::runtime_error(message);
    };
    const auto add = [&](const std::shared_ptr<weights::RoutedExpertCache>& cache, std::size_t bytes, bool permanent,
                         int failure = 0) {
        auto bank = std::make_shared<weights::RoutedExpertBank>();
        bank->cache = cache;
        bank->target = device;
        bank->experts = 1;
        bank->expert_bytes = bytes;
        bank->placement = weights::RoutedSourcePlacement::host_only;
        bank->source_id = cache->register_source(
            bank,
            [failure](std::uint64_t, std::byte* output, std::size_t bytes) {
                if (failure == 1)
                    throw std::runtime_error("host-only injected read failure");
                std::memset(output, 0x37, bytes);
            },
            {}, permanent,
            [failure] {
                if (failure == 2)
                    throw std::runtime_error("host-only injected view failure");
            });
        return bank;
    };
    const auto metric = [&](const weights::RoutedExpertCache& cache, const char* name) {
        const auto metrics = cache.metrics();
        const auto found = std::ranges::find(metrics, name, &std::pair<std::string, double>::first);
        require(found != metrics.end(), "host-only budget metric is missing");
        return found->second;
    };
    for (const bool existing : {false, true}) {
        auto cache = std::make_shared<weights::RoutedExpertCache>(64 << 10, existing ? 4096 : 4095, 0);
        // Host-only wins over a simultaneous permanent request. Fixed CPU
        // bytes consume the same finite RAM budget as ordinary cached images.
        auto first = existing ? add(cache, 4096, true) : std::shared_ptr<weights::RoutedExpertBank>{};
        const auto expected = existing ? 4096 : 0;
        require(metric(*cache, "ram_expert_payload_bytes") == expected &&
                    metric(*cache, "ram_expert_physical_bytes") == expected,
                "fixed CPU source allocation is missing from RAM accounting");
        bool rejected = false;
        try {
            (void)add(cache, existing ? 1 : 4096, false);
        } catch (const engine::ResourceExhausted&) {
            rejected = true;
        }
        require(rejected, "host-only registration exceeded its RAM budget");
        require(metric(*cache, "ram_expert_payload_bytes") == expected &&
                    metric(*cache, "ram_expert_physical_bytes") == expected && cache->resident_bytes() == 0 &&
                    cache->cache_demand() == 0 && cache->streamed_bytes() == 0,
                "failed host-only registration leaked accounting or uploaded a permanent image");
        require(metric(*cache, "ram_expert_payload_bytes") <= metric(*cache, "ram_expert_cache_budget_bytes"),
                "fixed CPU bytes escaped the shared RAM budget");
    }
    for (const int failure : {1, 2})
        for (const bool shared_cap : {false, true}) {
            auto cache = std::make_shared<weights::RoutedExpertCache>(64 << 10, 4096, 0);
            // An empty cache can reduce its current cap to zero without probing
            // process memory or allocating the requested reservation. Registration
            // then must not enlarge that cap when its own reservation rolls back.
            if (shared_cap)
                cache->share_host(std::numeric_limits<std::size_t>::max());
            const auto budget = metric(*cache, "ram_expert_cache_budget_bytes");
            require(budget == (shared_cap ? 0 : 4096), "host budget fixture did not reduce the current cap");
            bool rejected = false;
            try {
                (void)add(cache, 4096, true, failure);
            } catch (const std::runtime_error& error) {
                rejected = std::string(error.what()) ==
                           (failure == 1 ? "host-only injected read failure" : "host-only injected view failure");
            }
            require(rejected && metric(*cache, "ram_expert_payload_bytes") == 0 &&
                        metric(*cache, "ram_expert_physical_bytes") == 0 &&
                        metric(*cache, "ram_expert_cache_budget_bytes") == budget && cache->cache_demand() == 0,
                    "failed fixed CPU read/view publication retained memory or reserved budget");
            if (shared_cap)
                cache->share_host(0);
            const auto retry = add(cache, 4096, true);
            require(retry->valid() && retry->host_only() && !retry->resident.defined() &&
                        metric(*cache, "ram_expert_payload_bytes") == 4096 &&
                        metric(*cache, "ram_expert_physical_bytes") == 4096 && cache->resident_bytes() == 0,
                    "fixed CPU source registration could not recover after read/view failure");
        }
    // Metadata is already cached, so the injected error occurs when TQ's bank
    // publication asks the common cache to materialize its fixed CPU payload.
    const auto wire = std::make_shared<RoutedLoaderSource::Bytes>(table->slice_rows(0, 256));
    const auto fail_read = std::make_shared<std::atomic_bool>(false);
    const auto segment = std::make_shared<encoding::TqRows>(
        wire->size(), [wire, fail_read](std::uint64_t offset, std::byte* output, std::size_t bytes) {
            if (fail_read->load(std::memory_order_relaxed))
                throw std::runtime_error("host-only injected TQ failure");
            if (offset > wire->size() || bytes > wire->size() - offset)
                throw std::out_of_range("host-only TQ fixture source bounds");
            std::memcpy(output, wire->data() + offset, bytes);
        });
    const auto source = std::make_shared<encoding::TqTable>(std::vector{segment}, 256, 256, wire->size());
    source->prepare_routed_metadata();
    const auto bytes = (weights::tq_image_bytes(source->expert_layout(0, 256)) + 15) & ~std::size_t{15};
    auto cache = std::make_shared<weights::RoutedExpertCache>(bytes, bytes, 0);
    auto tq = std::make_shared<TqCache>(cache, executor.tq());
    fail_read->store(true, std::memory_order_relaxed);
    bool rejected = false;
    try {
        (void)tq->add(source, 256, true, "host-only.retry", true);
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()) == "host-only injected TQ failure";
    }
    require(rejected && metric(*cache, "ram_expert_payload_bytes") == 0 &&
                metric(*cache, "ram_expert_physical_bytes") == 0 &&
                metric(*cache, "ram_expert_cache_budget_bytes") == bytes,
            "failed TQ host-only publication retained a partial bank or reserved RAM");
    fail_read->store(false, std::memory_order_relaxed);
    const auto id = tq->add(source, 256, true, "host-only.retry", true);
    const auto* bank = tq->expert_images(id, device.index);
    require(id == 1 && bank && bank->valid() && bank->host_only() && !bank->resident.defined() &&
                !tq->resident_views(id, device.index).defined() && tq->expert_images(id, device.index) == bank &&
                cache->resident_bytes() == 0 && metric(*cache, "ram_expert_payload_bytes") == bank->total_bytes(),
            "TQ host-only publication retry retained an empty bank or permanent GPU views");
}

void verify_late_residency(tensor::Device device, Executor& executor) {
    constexpr std::size_t bytes = 2 * 128 * sizeof(block_q8_0);
    for (bool automatic : {true, false}) {
        RoutedLoaderSource source;
        for (const char* name : {"base.weight", "late.weight"})
            source.add(name, "GGUF_Q8_0", {2, 128, 32}, RoutedLoaderSource::Bytes(bytes, 0x41));
        Residency owner;
        owner.begin_load();
        owner.configure(automatic ? 0 : bytes, {}, false, {});
        auto loader = tyloi::weights::Loader(source, owner, {}, {.target = device});
        const auto base = loader.routed("base.weight", 0, 2, 128, 32);
        const auto* first = weights::expert_images(base, device);
        if (!first)
            throw std::runtime_error("missing initial expert storage");
        const auto cache = first->cache;
        owner.finalize();
        owner.prepare(Residency::Stage::loaded, device, nullptr, 0);
        executor.drain();
        if (cache->budget() != bytes || cache->resident_bytes() != bytes)
            throw std::runtime_error("initial bank did not fill the cache");

        if (automatic) {
            auto failed = std::make_shared<weights::RoutedExpertBank>();
            failed->cache = cache;
            failed->target = device;
            failed->experts = 2;
            failed->expert_bytes = bytes / 2;
            failed->name = "failed.weight";
            bool rejected = false;
            try {
                auto transaction = owner.begin_source_registration();
                failed->source_id = cache->register_source(
                    failed,
                    [](std::uint64_t, std::byte*, std::size_t) { throw std::runtime_error("registration failure"); },
                    {});
                transaction.commit();
            } catch (const std::runtime_error& e) {
                rejected = std::string_view(e.what()) == "registration failure";
            }
            if (!rejected || cache->budget() != bytes || cache->resident_bytes() != bytes ||
                cache->cache_demand() != bytes)
                throw std::runtime_error("failed addition changed the previous cache allocation");
        }

        auto transaction = owner.begin_source_registration();
        const auto late = loader.routed("late.weight", 1, 2, 128, 32);
        transaction.commit();
        executor.drain();
        const auto expected = automatic ? 2 * bytes : bytes;
        if (cache->budget() != expected || cache->resident_bytes() != expected || cache->cache_demand() != 2 * bytes)
            throw std::runtime_error("late bank did not respect automatic or explicit cache sizing");
        const std::array banks{first, weights::expert_images(late, device)};
        if (bool(cache->pin_resident_views(banks).residency) != automatic)
            throw std::runtime_error("graph addresses do not reflect late bank residency");
    }
}

void verify_optional_source_registration(tensor::Device device, Executor& executor) {
    const auto require = [](bool value, const char* message) {
        if (!value)
            throw std::runtime_error(message);
    };
    const std::array<std::int64_t, 2> ids{0, 1};
    for (const bool room : {true, false}) {
        // No device capacity: optional startup must use the finite RAM tier,
        // and leave an uncovered source legal when neither tier can fit it.
        constexpr std::size_t image_bytes = 128 * sizeof(block_q8_0);
        RoutedLoaderSource source;
        RoutedLoaderSource::Bytes bytes(2 * image_bytes);
        std::memset(bytes.data(), 0x40, image_bytes);
        std::memset(bytes.data() + image_bytes, 0x41, image_bytes);
        source.add("late.optional", "GGUF_Q8_0", {2, 128, 32}, std::move(bytes));
        Residency owner;
        owner.begin_load();
        owner.configure(1, {}, false, {});
        auto loader = tyloi::weights::Loader(source, owner, {}, {.target = device});
        auto registration = owner.begin_source_registration();
        const auto value = loader.routed("late.optional", 0, 2, 128, 32);
        const auto* bank = weights::expert_images(value, device);
        require(bank != nullptr, "optional source has no shared image provider");
        const auto cache = bank->cache;
        cache->resize(0);
        cache->share_host(room ? 0 : SIZE_MAX);
        const auto source_reads = source.reads();
        registration.commit();
        require(cache->resident_bytes() == 0 && cache->cache_demand() == 2 * image_bytes && !bank->resident.defined(),
                "optional source commit changed device placement or demand");
        if (room) {
            const auto initialized_reads = source.reads();
            require(initialized_reads > source_reads && cache->uncovered_bytes(device) == 0,
                    "optional source commit did not warm its available RAM tier");
            auto images = cache->prepare(*bank, ids);
            images.wait_for_uploads();
            for (std::size_t i = 0; i < ids.size(); ++i) {
                const auto image = images.images.at(i).to(tensor::kCPU);
                require(image.data_ptr<std::uint8_t>()[0] == 0x40 + i &&
                            image.data_ptr<std::uint8_t>()[image_bytes - 1] == 0x40 + i,
                        "optional source commit changed cached image bytes");
            }
            images.retire();
            require(source.reads() == initialized_reads, "warmed optional source reread its file on first prepare");
        } else {
            require(source.reads() == source_reads && cache->uncovered_bytes(device) == 2 * image_bytes,
                    "optional source without capacity was read or incorrectly required resident");
        }
        // Commit closes the one-time initialization permission in both cases.
        auto next = owner.begin_source_registration();
        next.commit();
        executor.drain();
    }
}

void verify_required_source_registration(Residency& owner, const std::shared_ptr<weights::RoutedExpertCache>& storage,
                                         std::span<const weights::RoutedExpertBank* const> old_banks,
                                         tensor::Device device, Executor& executor) {
    const auto require = [](bool value, const char* message) {
        if (!value)
            throw std::runtime_error(message);
    };
    // Earlier loader cases also registered ordinary sources. Establish the
    // same complete initial coverage as startup before sealing this fixture.
    storage->prime_sources(device, 0, {});
    for (const auto* bank : old_banks) {
        std::vector<std::int64_t> ids(bank->experts);
        std::iota(ids.begin(), ids.end(), 0);
        auto images = storage->prepare(*bank, ids);
        images.wait_for_uploads();
        images.retire();
    }
    executor.drain();
    storage->require_resident(device);
    const auto add = [&](const char* name, const std::shared_ptr<std::atomic_size_t>& reads,
                         const std::shared_ptr<std::atomic_bool>& reject, std::size_t image_bytes = 4096) {
        auto bank = std::make_shared<weights::RoutedExpertBank>();
        bank->cache = storage;
        bank->target = device;
        bank->experts = 2;
        bank->expert_bytes = static_cast<std::int64_t>(image_bytes);
        bank->name = name;
        bank->source_id =
            storage->register_source(bank,
                                     [reads, reject](std::uint64_t offset, std::byte* output, std::size_t bytes) {
                                         ++*reads;
                                         if (*reject)
                                             throw std::runtime_error("late source injected read failure");
                                         std::memset(output, 0x70 + offset / 4096, bytes);
                                     },
                                     {});
        return bank;
    };
    const std::array<std::int64_t, 2> ids{0, 1};
    const auto reads = std::make_shared<std::atomic_size_t>(0);
    const auto reject = std::make_shared<std::atomic_bool>(false);
    std::shared_ptr<weights::RoutedExpertBank> late;
    {
        auto registration = owner.begin_source_registration();
        late = add("late.success", reads, reject);
        registration.commit();
    }
    require(*reads > 0 && storage->uncovered_bytes(device) == 0,
            "sealed source transaction did not initialize the new bank");
    *reject = true;
    const auto before_read = reads->load();
    {
        auto images = storage->prepare(*late, ids);
        images.wait_for_uploads();
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto value = images.images.at(i).to(tensor::kCPU);
            require(value.data_ptr<std::uint8_t>()[0] == 0x70 + i && value.data_ptr<std::uint8_t>()[4095] == 0x70 + i,
                    "late source changed resident image bytes");
        }
        images.retire();
    }
    require(reads->load() == before_read, "committed required source reread its file");
    const auto resident = storage->resident_bytes(), demand = storage->cache_demand(), budget = storage->budget();
    const auto partial_reads = std::make_shared<std::atomic_size_t>(0);
    const auto allow = std::make_shared<std::atomic_bool>(false);
    std::shared_ptr<weights::RoutedExpertBank> retired;
    bool failed = false;
    try {
        auto registration = owner.begin_source_registration();
        retired = add("late.partial", partial_reads, allow);
        {
            auto images = storage->prepare(*retired, ids);
            images.wait_for_uploads();
            images.retire();
        }
        auto bad = add("late.failed", std::make_shared<std::atomic_size_t>(0), reject);
        registration.commit();
    } catch (const std::runtime_error& error) {
        failed = std::string(error.what()) == "late source injected read failure";
    }
    executor.drain();
    require(storage->budget() == budget, "failed registration did not restore the routed cache budget");
    require(failed && *partial_reads > 0 && storage->resident_bytes() == resident &&
                storage->cache_demand() == demand && storage->uncovered_bytes(device) == 0,
            "failed required source transaction changed old coverage or retained partial images");
    failed = false;
    try {
        (void)storage->prepare(*retired, ids);
    } catch (const std::runtime_error& error) {
        failed = std::string(error.what()).find("forbids source reads") != std::string::npos;
    }
    require(failed, "source registration read permission survived rollback");
    {
        auto registration = owner.begin_source_registration();
        auto retried = add("late.retry", std::make_shared<std::atomic_size_t>(0), allow);
        registration.commit();
        require(retried->source_id > retired->source_id && storage->uncovered_bytes(device) == 0,
                "required source retry reused retired IDs or lost coverage");
    }
    // An image larger than the configured RAM cap cannot fit once VRAM is
    // zero. Its metadata exercises refusal without allocating that payload.
    storage->resize(0);
    std::size_t host_budget = 0;
    for (const auto& [name, bytes] : storage->metrics())
        if (name == "ram_expert_cache_budget_bytes")
            host_budget = static_cast<std::size_t>(bytes);
    require(host_budget < std::size_t(INT64_MAX / 2), "required source fixture RAM budget overflows");
    require(storage->uncovered_bytes(device) == 0, "capacity fixture lost an existing required source");
    const auto capacity_demand = storage->cache_demand();
    failed = false;
    try {
        auto registration = owner.begin_source_registration();
        auto excess = add("late.no-room", std::make_shared<std::atomic_size_t>(0), allow, host_budget + 1);
        registration.commit();
    } catch (const engine::ResourceExhausted&) {
        failed = true;
    }
    require(failed && storage->cache_demand() == capacity_demand && storage->uncovered_bytes(device) == 0,
            "capacity failure displaced an old unique required image");
    storage->reclaim(SIZE_MAX);
    failed = false;
    {
        auto registration = owner.begin_source_registration();
        try {
            (void)storage->prepare(*late, ids);
        } catch (const std::runtime_error& error) {
            failed = std::string(error.what()).find("forbids source reads") != std::string::npos;
        }
    }
    require(failed && reads->load() == before_read, "new source transaction allowed an old required source miss");
}

void verify_routed_loader_integration(const std::shared_ptr<encoding::TqTable>& table, Executor& executor) {
    constexpr int width = 256, experts = 4, routes = 2;
    using Bytes = RoutedLoaderSource::Bytes;
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    const auto options = tensor::TensorOptions{}.device(device).dtype(tensor::kFloat16);
    const std::string prefix = "model.block.0.mlp.";
    const auto require = [](bool value, const char* message) {
        if (!value)
            throw std::runtime_error(message);
    };
    struct ProfileScope {
        CudaProfiler& active;
        CudaProfiler saved;
        explicit ProfileScope(CudaProfiler& profiler) : active(profiler), saved(std::move(profiler)) {
            active = {};
            active.enabled = true;
        }
        ~ProfileScope() {
            active.reset();
            active = std::move(saved);
        }
        std::int64_t calls(const char* name) const {
            const auto found = active.stats.find(name);
            return found == active.stats.end() ? 0 : found->second.calls;
        }
    };
    struct Case {
        std::vector<int> gate_up;
        int down;
        bool offloaded = false;
        bool grouped_wave = false;
    };
    std::vector<Case> cases{{{0, 1}, 0, false, true}, {{1, 0}, 1}, {{1, 1}, 1}, {{1}, 0}, {{1}, 1}};
    cases.push_back({{0, 0}, 0, true});
    cases.push_back({{1, 1}, 1, true});
    bool checked_required_registration = false;
    for (const auto& test : cases) {
        RoutedLoaderSource source;
        const auto add_bank = [&](std::string role, int kind, int outputs, std::string_view root = {}) {
            constexpr int columns = width;
            const auto name = (root.empty() ? prefix : std::string(root)) + "experts." + role + ".weight";
            const std::vector<std::int64_t> shape{experts, outputs, columns};
            if (kind == 1) {
                std::vector<std::int64_t> selected(experts);
                std::iota(selected.begin(), selected.end(), 0);
                const auto images = table->slice_experts(selected, outputs);
                Bytes wire(64 + experts * 16);
                std::memcpy(wire.data(), "RTQEXP01", 8);
                for (const auto [offset, value] : std::array<std::pair<int, int>, 5>{
                         {{8, 1}, {12, experts}, {16, outputs}, {20, columns}, {24, 16}}})
                    encoding::TqLayout::integer(wire.data() + offset, value, 4);
                for (int expert = 0; expert < experts; ++expert) {
                    encoding::TqLayout::integer(wire.data() + 64 + expert * 16, wire.size(), 8);
                    encoding::TqLayout::integer(wire.data() + 72 + expert * 16, images[expert].size(), 8);
                    wire.insert(wire.end(), images[expert].begin(), images[expert].end());
                }
                source.add(name, "TQ", shape, std::move(wire));
                return;
            }
            const auto stride = ggml_row_size(GGML_TYPE_Q8_0, columns);
            Bytes wire(experts * outputs * stride);
            std::vector<float> row(columns);
            for (int expert = 0; expert < experts; ++expert)
                for (int output = 0; output < outputs; ++output) {
                    for (int column = 0; column < columns; ++column)
                        row[column] = .015f + .001f * ((expert + output + column) % 7);
                    quantize_row_q8_0_ref(
                        row.data(), reinterpret_cast<block_q8_0*>(wire.data() + (expert * outputs + output) * stride),
                        columns);
                }
            source.add(name, "GGUF_Q8_0", shape, std::move(wire));
        };
        if (test.gate_up.size() == 1)
            add_bank("gate_up", test.gate_up[0], 2 * width);
        else {
            add_bank("gate", test.gate_up[0], width);
            add_bank("up", test.gate_up[1], width);
        }
        add_bank("down", test.down, width);
        const auto host = tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat16);
        for (const auto* role : {"gate", "up", "down"})
            source.add_dense(prefix + "shared_expert." + role + ".weight", cuda::full({width, width}, .01, host));
        auto router = cuda::empty({experts, width}, host.dtype(tensor::kFloat32));
        if (test.grouped_wave) {
            router.zero_();
            const std::array<std::array<int, 2>, 3> routed{{{1, 2}, {0, 2}, {0, 1}}};
            for (std::size_t feature = 0; feature < routed.size(); ++feature)
                for (std::size_t j = 0; j < 2; ++j)
                    router.data_ptr<float>()[routed[feature][j] * width + feature] = 2.f - float(j);
        } else {
            for (int expert = 0; expert < experts; ++expert)
                router.narrow(0, expert, 1).fill_(.01 * (expert + 1));
        }
        source.add_dense(prefix + "router.weight", router);
        Residency owner;
        const std::size_t cache_budget = test.offloaded ? 8 << 20 : 256 << 10;
        owner.begin_load();
        owner.configure(cache_budget, {}, false, {});
        auto loader = tyloi::weights::Loader(source, owner, {}, {.target = device});
        auto model = ::load_moe_weights(loader, prefix, {.layer = 0, .cpu_offloaded = test.offloaded});
        model.top_k = routes;
        weights::prepare_experts(model.gate_up, model.down, routes, 0);
        const auto* down_images = weights::expert_images(model.down, device);
        require(down_images != nullptr, "Loader Down has no public image provider");
        const auto storage = down_images->cache;
        std::vector<const weights::RoutedExpertBank*> banks;
        for (const auto& bank : model.gate_up) {
            const auto* images = weights::expert_images(bank, device);
            require(images && images->cache == storage, "Loader split the routed cache owner");
            banks.push_back(images);
        }
        banks.push_back(down_images);
        std::size_t source_bytes = 0;
        for (const auto* bank : banks) {
            require(bank->host_only() == test.offloaded, "Loader lost the requested expert source placement");
            source_bytes += bank->total_bytes();
        }
        const auto metric = [&](const char* name) {
            const auto metrics = storage->metrics();
            const auto found = std::ranges::find(metrics, name, &std::pair<std::string, double>::first);
            require(found != metrics.end(), "host-only fixture metric is missing");
            return found->second;
        };
        const auto verify_host_only = [&] {
            if (!test.offloaded)
                return;
            require(storage->resident_bytes() == 0 && storage->cache_demand() == 0 &&
                        storage->lendable_bytes(device) == 0,
                    "host-only expert bytes entered the resident cache or its loan demand");
            require(metric("ram_expert_payload_bytes") >= source_bytes &&
                        metric("ram_expert_unique_payload_bytes") >= source_bytes &&
                        metric("ram_expert_physical_bytes") >= source_bytes,
                    "host-only expert source storage was not charged to RAM");
            require(metric("ram_expert_payload_bytes") <= metric("ram_expert_cache_budget_bytes"),
                    "host-only expert sources exceeded their shared RAM budget");
            require(!storage->pin_resident_views(banks).residency, "host-only experts acquired fixed Graph residency");
        };
        if (test.offloaded) {
            // The public request owns this journal. GPU cache demand and
            // budget can both be zero while fixed CPU routes still need heat.
            storage->resize(0);
            const auto ids = cuda::tensor(std::vector<std::int32_t>{0},
                                          tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt32))
                                 .reshape({1, 1});
            require(storage->budget() == 0 && storage->cache_demand() == 0 && storage->has_streamed_sources(),
                    "host-only public route fixture must have no GPU cache demand");
            for (const int completion : {0, 1, 2}) {
                storage->observe_routes(banks, ids, 0, 1, false, 0, 1);
                storage->admit_routes(device, 0);
                require(!storage->admission_due(), "initial host-only route sample was not settled");
                {
                    Residency::Routes request;
                    const std::array rows{1};
                    require(request.begin_prefill(owner, rows),
                            "public prefill skipped a host-only pool with zero GPU demand");
                    storage->observe_routes(banks, ids, 0, 1, true, 0, 1);
                    if (completion != 2)
                        request.finish_prefill(completion == 1);
                }
                require(storage->admission_due() == (completion == 1),
                        "public host-only prefill committed missing or cancelled route heat");
                {
                    Residency::Routes next;
                    const std::array rows{1};
                    require(next.begin_prefill(owner, rows), "public host-only prefill could not restart");
                    next.finish_prefill(false);
                }
                require(storage->resident_bytes() == 0 && storage->streamed_bytes() == 0 &&
                            metric("ram_expert_payload_bytes") == source_bytes,
                        "public host-only route bookkeeping moved its fixed CPU sources");
            }
            storage->resize(cache_budget);
        }
        const auto startup_uploads = storage->streamed_bytes();
        storage->prime_sources(device, 0, {});
        if (test.offloaded) {
            verify_host_only();
            require(storage->streamed_bytes() == startup_uploads, "startup uploaded unselected host-only experts");
        }
        tensor::DenseTensor loan_expected;
        for (const int tokens : test.offloaded ? std::vector<int>{1, 3, 64} : std::vector<int>{3, 64}) {
            const bool check_deferred = test.offloaded && tokens == 3 && test.gate_up.size() == 2 &&
                                        test.gate_up[0] == 1 && test.gate_up[1] == 1 && test.down == 1;
            auto mode = Executor::current_ffn();
            if (tokens > 32 || check_deferred)
                mode.batch_serial = false;
            auto execution = executor.enter(mode);
            auto input = cuda::full({tokens, width}, .0125, options);
            if (test.grouped_wave && tokens == 64) {
                input.narrow(0, 0, 40).narrow(1, 0, 1).fill_(.125);
                input.narrow(0, 40, 14).narrow(1, 1, 1).fill_(.125);
                input.narrow(0, 54, 10).narrow(1, 2, 1).fill_(.125);
            }
            auto project = executor.projector(Executor::current_ffn());
            const auto selected = tyloi::ops::topk(
                tensor::Tensor(project.run(model.router, input.to(tensor::kFloat32))), routes, model.routing);
            const auto ids = selected.ids.dense(), scores = selected.weights.dense();
            const auto host_ids = ids.cpu();
            std::vector<std::int32_t> unique(host_ids.data_ptr<std::int32_t>(),
                                             host_ids.data_ptr<std::int32_t>() + host_ids.numel());
            std::sort(unique.begin(), unique.end());
            unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
            require(unique.size() < experts, "Loader fixture must leave experts unselected");
            std::size_t selected_bytes = 0;
            for (const auto* bank : banks)
                for (const auto expert : unique)
                    selected_bytes += bank->bytes(expert);
            auto packed = project.run(model.gate_up[0], input, ids);
            if (model.gate_up.size() == 2)
                packed = cuda::cat({packed, project.run(model.gate_up[1], input, ids)}, -1).contiguous();
            const auto hidden = moe_swiglu_split_cuda(packed);
            const auto expected = (moe_weighted_reduce_cuda(project.run(model.down, hidden, ids), scores) +
                                   models::mlp(model.shared, tensor::Tensor(input)).dense())
                                      .to(tensor::kFloat32)
                                      .cpu();
            if (test.offloaded && tokens == 1)
                loan_expected = expected;
            float expected_peak = 0;
            for (std::int64_t i = 0; i < expected.numel(); ++i)
                expected_peak = std::max(expected_peak, std::abs(expected.data_ptr<float>()[i]));
            const auto check_output = [&](const tensor::DenseTensor& output) {
                const auto actual = output.to(tensor::kFloat32).cpu();
                require(actual.sizes() == expected.sizes(), "Loader/model/FFN output shape differs");
                for (std::int64_t i = 0; i < expected.numel(); ++i)
                    require(std::isfinite(actual.data_ptr<float>()[i]) &&
                                std::abs(actual.data_ptr<float>()[i] - expected.data_ptr<float>()[i]) <=
                                    (test.offloaded ? std::max(1e-5f, 4.f / 1024.f * expected_peak)
                                                    : std::max(1e-5f, .02f * std::abs(expected.data_ptr<float>()[i]))),
                            "Loader/model/FFN mixed projection arithmetic differs");
            };
            const auto check_heat = [&](auto run) {
                const std::array request_rows{tokens};
                weights::PrefillRouteJournal journal(request_rows);
                storage->attach_prefill(journal);
                try {
                    run();
                    executor.drain();
                } catch (...) {
                    storage->detach_prefill(journal);
                    throw;
                }
                storage->detach_prefill(journal);
                const auto heat = journal.refill_heat(0, false);
                require(heat.scores.size() == experts, "Loader/model routes were missing or observed twice");
                const auto host_ids = ids.cpu();
                for (int expert = 0; expert < experts; ++expert)
                    require(std::abs(heat.scores[expert] -
                                     weights::expert_prefill_usage(
                                         std::count(host_ids.data_ptr<std::int32_t>(),
                                                    host_ids.data_ptr<std::int32_t>() + host_ids.numel(), expert),
                                         tokens)) < 1e-6f,
                            "Loader/model route heat differs");
            };
            const auto run = [&] { return models::moe(model, tensor::Tensor(input)).dense(); };
            const auto check_request = [&](auto work, bool replay = false) {
                const auto reads = source.reads();
                const auto transferred = storage->streamed_bytes();
                check_heat(work);
                if (!test.offloaded)
                    return;
                verify_host_only();
                require(source.reads() == reads, "repeated offloaded request reread its fixed CPU source");
                const auto uploaded = storage->streamed_bytes() - transferred;
                // Graph upload slots may reuse images from the preceding replay.
                // Eager/PP have no retained device images and upload each selected
                // expert once per projection, regardless of route multiplicity.
                require(replay ? uploaded <= selected_bytes : uploaded == selected_bytes,
                        "offloaded execution uploaded unselected or repeated expert images");
            };
            if (tokens > 32) {
                // Use existing execution ranges to check that the model call
                // reaches the shared multi-projection PP pipeline. A declined
                // PP call followed by individual projections must also fail.
                ProfileScope profile(executor.profiler());
                executor.drain();
                storage->resize(0);
                storage->resize(cache_budget);
                if (test.grouped_wave) {
                    std::array<std::size_t, experts> counts{};
                    for (std::int64_t i = 0; i < host_ids.numel(); ++i)
                        ++counts.at(host_ids.data_ptr<std::int32_t>()[i]);
                    require(counts == std::array<std::size_t, experts>{24, 50, 54, 0},
                            "mixed Loader fixture did not permute unequal expert groups");
                    std::size_t capacity = 0, initial = 0;
                    const std::array<std::int64_t, 2> seeded{0, 2};
                    for (const auto* bank : banks) {
                        for (int expert = 0; expert < 3; ++expert)
                            capacity += weights::routed_upload_stride(bank->bytes(expert));
                        for (const auto expert : seeded)
                            initial += weights::routed_upload_stride(bank->bytes(expert));
                    }
                    storage->resize(capacity);
                    storage->set_learning(true);
                    for (const auto* bank : banks) {
                        auto loaded = storage->prepare(*bank, seeded);
                        loaded.wait_for_uploads();
                        loaded.retire();
                    }
                    executor.drain();
                    require(storage->resident_bytes() == initial,
                            "mixed Loader fixture could not seed the two-expert startup split");
                }
                const auto transferred = storage->streamed_bytes();
                check_request([&] { check_output(run()); });
                const auto calls = [&](const char* name) { return profile.calls(name); };
                const auto common = calls("moe.prefill");
                const auto gate_up = calls("tq.moe.gu"), down = calls("tq.moe.down");
                require((common == 1 && gate_up == 0 && down == 0) || (common == 0 && gate_up > 0 && gate_up == down),
                        "Loader/model M64 did not execute the shared prefill pipeline");
                require(!calls("moe.gguf_gate_up") && !calls("moe.gguf_up") && !calls("moe.gguf_gate") &&
                            !calls("moe.gguf_down"),
                        "Loader/model M64 fell back after declining multi-projection prefill");
                if (test.grouped_wave) {
                    require(calls("moe.prefill.wave") == 2, "mixed Loader prefill did not split its startup wave");
                    const auto* gate = model.gate_up.front().representation<GgmlExpertBank>();
                    const auto* down = model.down.representation<GgmlExpertBank>();
                    require(gate != nullptr, "mixed Loader grouped fixture lost its GGUF gate");
                    const auto available = [&](const GgmlExpertBank* bank) {
                        return bank && gguf::grouped_routed_scratch(bank->image, 54, tensor::kFloat16, device.index)
                                           .has_value();
                    };
                    require(calls("moe.prefill.grouped_projection") == int(available(gate)) + int(available(down)),
                            "mixed Loader did not execute the available wave-wide math in each role");
                }
                require(storage->streamed_bytes() > transferred, "Loader/model M64 did not upload its cold experts");
                if (test.offloaded)
                    check_request([&] { check_output(run()); });
                continue;
            }
            if (check_deferred) {
                ProfileScope profile(executor.profiler());
                check_request([&] { check_output(run()); });
                const bool delayed = executor.options().ffn.delayed_readback;
                require(profile.calls("tq.moe.routes.deferred") == int(delayed) &&
                            profile.calls("tq.moe.routes") == int(!delayed),
                        "TQ eager FFN did not consume the available shared route ticket once");
            } else {
                check_request([&] { check_output(run()); });
            }
            if (test.offloaded)
                check_request([&] { check_output(run()); });
            auto output = cuda::empty_like(input);
            DecodeWindow window(mfq_current_cuda_stream());
            auto capture = window.begin_capture();
            while (capture->next()) {
                bool warm;
                try {
                    output.copy_(run());
                    warm = capture->finish();
                } catch (...) {
                    if (!capture->retry(std::current_exception()))
                        throw;
                    warm = true;
                }
                if (warm) {
                    capture->pause();
                    capture->resume();
                }
            }
            capture->complete();
            capture.reset();
            require(window.valid() && window.nodes(), "Loader/model Graph capture is missing");
            executor.drain();
            storage->resize(0);
            storage->resize(cache_budget);
            check_request([&] { window.run(); }, true);
            check_output(output);
            if (test.offloaded) {
                check_request([&] { window.run(); }, true);
                check_output(output);
            }
        }
        if (test.offloaded) {
            executor.drain();
            const auto reads = source.reads();
            const auto transferred = storage->streamed_bytes();
            const std::array<std::uint16_t, experts> ranks{3, 2, 1, 0};
            const std::array<std::int64_t, 2> selected{3, 2};
            const std::array<std::size_t, experts> counts{0, 0, 1, 1};
            const auto sample = cuda::tensor(std::vector<std::int32_t>{3, 2},
                                             tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt32))
                                    .reshape({1, 2});
            const std::array request_rows{1};
            weights::PrefillRouteJournal journal(request_rows);
            storage->attach_prefill(journal);
            try {
                storage->observe_routes(banks, sample, 0, 1, true, 0, 1);
                require(storage->refine_startup_prefill(banks, selected, counts, 1) == 0,
                        "startup refinement admitted a host-only expert");
            } catch (...) {
                storage->detach_prefill(journal);
                throw;
            }
            storage->detach_prefill(journal);
            storage->begin_routes(1);
            storage->observe_routes(banks, sample, 0, 1, false, 0, 1);
            storage->commit_routes(std::array<std::uint8_t, 1>{1}, true);
            storage->prime_sources(device, 0, {experts, ranks});
            storage->admit_routes(device, 0);
            storage->restore_decode(device, 0, true);
            storage->reclaim(source_bytes);
            storage->share_host(source_bytes);
            storage->share_host(0);
            verify_host_only();
            require(storage->streamed_bytes() == transferred && source.reads() == reads,
                    "residency policy reread or uploaded fixed CPU sources");

            // A separate ordinary byte image makes an actual shared-pool loan
            // possible. Returning it with host-only prompt heat must preserve
            // the original identity rather than promote an offloaded expert.
            auto loan_bank = std::make_shared<weights::RoutedExpertBank>();
            loan_bank->cache = storage;
            loan_bank->target = device;
            loan_bank->experts = 1;
            loan_bank->expert_bytes = 4096;
            loan_bank->name = "workspace.fixture";
            loan_bank->source_id = storage->register_source(
                loan_bank,
                [](std::uint64_t, std::byte* output, std::size_t bytes) { std::memset(output, 0x51, bytes); }, {});
            {
                auto image = storage->prepare(*loan_bank, std::array<std::int64_t, 1>{0});
                image.wait_for_uploads();
                image.retire();
            }
            executor.drain();
            require(storage->resident_bytes() == 4096, "workspace fixture did not admit its ordinary source");
            auto borrowed = storage->take_workspace(device, 4096);
            require(!borrowed.empty() && storage->resident_bytes() == 0,
                    "host-only placement fixture did not exercise a real workspace loan");
            try {
                storage->admit_routes(device, 0);
                storage->restore_decode(device, 0, true);
                require(storage->resident_bytes() == 0, "workspace loan admitted a host-only expert");
                std::vector<std::pair<void*, std::size_t>> writes;
                for (const auto& owner : borrowed) {
                    writes.emplace_back(owner->base, owner->bytes);
                    TYLOINFER_NATIVE_CUDA_CHECK(
                        cudaMemsetAsync(owner->base, 0xa5, owner->bytes, cuda::current_stream(device.index).stream()));
                }
                executor.drain();
                storage->return_workspace(weights::WorkspaceRegions{writes}, &journal);
                borrowed.clear();
            } catch (...) {
                borrowed.clear();
                storage->return_workspace(std::nullopt);
                throw;
            }
            storage->restore_decode(device, 0, true);
            const auto after_loan = models::moe(model, tensor::Tensor(cuda::full({1, width}, .0125, options))).dense();
            resident_overlap_detail::close(after_loan, loan_expected);
            executor.drain();
            require(storage->resident_bytes() <= 4096 && storage->cache_demand() == 4096 &&
                        !storage->pin_resident_views(banks).residency && source.reads() == reads &&
                        metric("ram_expert_unique_payload_bytes") >= source_bytes,
                    "workspace return promoted or discarded a fixed CPU expert source");
        }
        if (test.grouped_wave && test.gate_up.front() == 0 && test.gate_up.back() == 1) {
            constexpr auto draft = "predictor.block.0.mlp.";
            const std::string gate = std::string(draft) + "experts.gate.weight";
            const std::string up = std::string(draft) + "experts.up.weight";
            const std::string missing = std::string(draft) + "experts.down.weight";
            add_bank("gate", 0, width, draft);
            add_bank("up", 1, width, draft);
            const auto gate_owners = source.image_owners(gate), up_owners = source.image_owners(up);
            const auto resident = storage->resident_bytes(), demand = storage->cache_demand();
            const auto permanent = metric("routed_permanent_expert_bytes");
            const auto source_reads = metric("ssd_expert_bytes_read");
            const auto old_id = down_images->source_id;
            std::array<std::weak_ptr<const tensor::TensorImpl>, 2> retired;
            std::array<std::uint32_t, 2> rolled_back{};
            std::shared_ptr<TqCache> tq;
            std::uint64_t retired_tq = 0;
            bool failed = false;
            try {
                auto registration = owner.begin_source_registration();
                const auto g = loader.routed(gate, 0, experts, width, width);
                const auto u = loader.routed(up, 0, experts, width, width);
                const auto* gguf_bank = weights::expert_images(g, device);
                const auto* tq_bank = weights::expert_images(u, device);
                require(gguf_bank && tq_bank && !gguf_bank->resident.defined() && !tq_bank->resident.defined() &&
                            metric("ssd_expert_bytes_read") == source_reads,
                        "staged predictor sources eagerly read or pinned expert payloads");
                const auto& representation = *u.representation<TqBank>();
                tq = representation.cache;
                retired_tq = representation.source_id;
                rolled_back = {gguf_bank->source_id, tq_bank->source_id};
                retired = {g.implementation(), u.implementation()};
                (void)loader.routed(missing, 0, experts, width, width);
                registration.commit();
            } catch (const std::runtime_error& error) {
                failed = std::string(error.what()) == "missing tensor: " + missing;
            }
            executor.drain();
            require(failed && retired[0].expired() && retired[1].expired() &&
                        source.image_owners(gate) == gate_owners && source.image_owners(up) == up_owners &&
                        storage->resident_bytes() == resident && storage->cache_demand() == demand &&
                        metric("routed_permanent_expert_bytes") == permanent,
                    "failed packed weight load retained a source or charged its backing");
            require(tq && retired_tq, "staged TQ source was not created before failure");
            bool removed = false;
            try {
                (void)tq->expert_images(retired_tq, device.index);
            } catch (const std::out_of_range&) {
                removed = true;
            }
            require(removed && weights::expert_images(model.down, device) == down_images &&
                        down_images->source_id == old_id,
                    "source rollback changed a previously published bank or kept the staged ID live");
            auto retry = owner.begin_source_registration();
            const auto g = loader.routed(gate, 0, experts, width, width);
            const auto u = loader.routed(up, 0, experts, width, width);
            retry.commit();
            const auto* gguf_bank = weights::expert_images(g, device);
            const auto* tq_bank = weights::expert_images(u, device);
            const auto demand_bytes = [](const weights::RoutedExpertBank& bank) {
                std::size_t bytes = 0;
                for (std::int64_t expert = 0; expert < bank.experts; ++expert)
                    bytes += weights::routed_upload_stride(bank.bytes(expert));
                return bytes;
            };
            require(gguf_bank && tq_bank && gguf_bank->source_id > rolled_back[1] &&
                        tq_bank->source_id > gguf_bank->source_id &&
                        metric("routed_permanent_expert_bytes") == permanent &&
                        storage->cache_demand() == demand + demand_bytes(*gguf_bank) + demand_bytes(*tq_bank),
                    "packed weight retry reused retired IDs or committed the wrong bytes");
            const auto initialized_reads = metric("ssd_expert_bytes_read");
            require(initialized_reads > source_reads, "packed weight commit did not warm its new sources");
            std::array<std::int64_t, experts> ids{};
            std::iota(ids.begin(), ids.end(), 0);
            for (const auto* bank : {gguf_bank, tq_bank}) {
                auto images = storage->prepare(*bank, ids);
                images.wait_for_uploads();
                images.retire();
            }
            executor.drain();
            require(metric("ssd_expert_bytes_read") == initialized_reads &&
                        weights::expert_images(model.down, device) == down_images && down_images->source_id == old_id,
                    "committed packed sources reread payloads or changed old source ownership");
        }
        if (!test.offloaded && !checked_required_registration) {
            verify_required_source_registration(owner, storage, banks, device, executor);
            checked_required_registration = true;
        }
    }
    verify_optional_source_registration(device, executor);
    verify_late_residency(device, executor);
    verify_routed_host_only_budget(device, table, executor);
    std::cout << "Source/Loader/model/FFN mixed projections, M1/M3 eager/Graph, M64 shared PP, fixed CPU source "
                 "placement/RAM budget, one heat sample and packed weight transaction PASS\n";
}

} // namespace tyloi::cuda::test
