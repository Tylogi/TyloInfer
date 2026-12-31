#include "engine/weights/moe/lru.h"
#include "engine/weights/moe/policy.h"
#include "engine/tensor/encoding/readers/tq_rows.h"
#include "engine/weights/tables/tq.h"
#include "engine/backends/metal/native/memory.h"
#include "engine/backends/metal/native/indirect.h"
#include "mlx_tq_expert_cache_internal.h"
#include "mlx_expert_segment_cache_internal.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/native/allocation.h"
#include "engine/backends/metal/ops/tq_rows.h"
#include "mlx_moe_ops.h"
#include "engine/backends/metal/native/resident_allocations.h"
#include "mlx_resource_telemetry.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "mlx_expert_activity.h"
#include "engine/backends/metal/native/tq_pool.h"
#include "engine/memory/parallel.h"

#include <mlx/allocator.h>
#include "engine/weights/source/meta.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <future>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_set>

namespace tyloi::metal {
namespace {
using namespace mlx::core;
using Clock = std::chrono::steady_clock;

using tq_cache_detail::aligned;

std::size_t add_bytes(std::size_t left, std::size_t right) {
    if (left > SIZE_MAX - right)
        throw std::overflow_error("TQ cache allocation is too large");
    return left + right;
}

std::size_t page_aligned_bytes(std::size_t bytes, std::size_t page) { return add_bytes(bytes, page - 1) / page * page; }

struct SourceBank {
    std::string name;
    weights::Source::TensorReader reader;
    weights::Source::TensorBatchReader batch_reader;
    std::vector<MlxMappedTqRows::PackedRows> ranges;
    std::vector<std::uint64_t> descriptors;
    std::vector<std::uint8_t> scales;
    int rows = 0, width = 0, input = 0, experts = 0, group_size = 0, columns = 0;
    Dtype scale_dtype = uint8;
    std::size_t nbytes = 0;
};

void source_metadata(SourceBank& bank, const weights::Source::TensorReader& read, std::size_t size,
                     const std::vector<std::int64_t>& shape) {
    if (shape.size() != 3 ||
        std::any_of(shape.begin(), shape.end(), [](auto value) { return value <= 0 || value > INT_MAX; }) ||
        shape[0] > INT_MAX / shape[1])
        throw std::invalid_argument("invalid TQ expert bank geometry");
    if (size < 64)
        throw std::invalid_argument("truncated TQ expert bank");
    std::array<std::uint8_t, 64> header{};
    read(0, reinterpret_cast<std::byte*>(header.data()), header.size());
    const bool container = !std::memcmp(header.data(), "RTQEXP01", 8);
    std::vector<std::pair<std::size_t, std::size_t>> segments;
    if (container) {
        const auto count = encoding::TqLayout::integer(header.data() + 12, 4);
        const auto outputs = encoding::TqLayout::integer(header.data() + 16, 4);
        const auto width = encoding::TqLayout::integer(header.data() + 20, 4);
        if (encoding::TqLayout::integer(header.data() + 8, 4) != 1 || count != std::uint64_t(shape[0]) ||
            outputs != std::uint64_t(shape[1]) || width != std::uint64_t(shape[2]) || count > (size - 64) / 16 ||
            encoding::TqLayout::integer(header.data() + 24, 4) != 16 ||
            encoding::TqLayout::integer(header.data() + 28, 4) ||
            std::any_of(header.begin() + 32, header.end(), [](auto value) { return value != 0; }))
            throw std::invalid_argument("invalid TQ expert container header");
        std::vector<std::uint8_t> directory(std::size_t(count) * 16);
        read(64, reinterpret_cast<std::byte*>(directory.data()), directory.size());
        std::size_t end = 64 + directory.size();
        for (std::size_t i = 0; i < count; ++i) {
            const auto offset = encoding::TqLayout::integer(directory.data() + i * 16, 8);
            const auto bytes = encoding::TqLayout::integer(directory.data() + i * 16 + 8, 8);
            if (offset != end || offset > size || bytes < 64 || bytes > size - offset)
                throw std::invalid_argument("invalid TQ expert container span");
            segments.emplace_back(std::size_t(offset), std::size_t(bytes));
            end = std::size_t(offset + bytes);
        }
        if (end != size)
            throw std::invalid_argument("TQ expert container length differs");
    } else
        segments.emplace_back(0, size);

    struct Segment {
        encoding::TqLayout layout;
        std::vector<std::uint8_t> metadata;
    };
    std::vector<Segment> parsed;
    bank.experts = int(shape[0]);
    bank.input = int(shape[2]);
    bank.rows = int(shape[0] * shape[1]);
    if (bank.rows > INT_MAX - bank.experts)
        throw std::overflow_error("TQ expert descriptors exceed backend limits");
    bank.descriptors.reserve(std::size_t(bank.rows) + bank.experts);
    int stored_width = 0;
    int group_size = INT_MAX;
    std::optional<bool> columns;
    std::size_t payload_bytes = 0;
    for (const auto& [offset, bytes] : segments) {
        read(offset, reinterpret_cast<std::byte*>(header.data()), header.size());
        const encoding::TqLayout layout(header.data(), bytes);
        const auto experts = container ? std::int64_t(1) : shape[0];
        if (layout.width > INT_MAX || layout.rows > INT_MAX || layout.width < std::uint64_t(shape[2]) ||
            layout.rows != std::uint64_t(experts) * std::uint64_t(shape[1]) ||
            (stored_width && stored_width != int(layout.width)))
            throw std::invalid_argument("TQ expert bank row count differs");
        stored_width = int(layout.width);
        if (columns && *columns != layout.columns)
            throw std::invalid_argument("TQ expert scale layouts differ");
        columns = layout.columns;
        if (!layout.columns)
            group_size = std::min(group_size, int(layout.gs));
        std::vector<std::uint8_t> metadata(layout.packed);
        std::memcpy(metadata.data(), header.data(), header.size());
        read(offset + 64, reinterpret_cast<std::byte*>(metadata.data() + 64), metadata.size() - 64);
        std::uint64_t next = 0;
        for (std::int64_t expert = 0; expert < experts; ++expert) {
            const auto begin = next;
            for (std::int64_t row = 0; row < shape[1]; ++row) {
                const auto d =
                    encoding::TqLayout::integer(metadata.data() + 64 + std::size_t(expert * shape[1] + row) * 8, 8);
                if (!layout.valid_descriptor(d) || layout.offset(d) != next)
                    throw std::invalid_argument("invalid TQ expert row descriptor");
                bank.descriptors.push_back(layout.rebase(d, next - begin));
                next += std::uint64_t(layout.width) * (((d >> 32) & 7) + 1) / 32;
            }
            if (next > layout.packed_bytes / 4 || offset + layout.packed > SIZE_MAX - begin * 4)
                throw std::invalid_argument("TQ expert payload range differs");
            bank.ranges.push_back({offset + layout.packed + std::size_t(begin * 4), std::size_t((next - begin) * 4)});
        }
        if (next * 4 != layout.packed_bytes)
            throw std::invalid_argument("TQ expert payload length differs");
        payload_bytes = add_bytes(payload_bytes, layout.packed_bytes);
        parsed.push_back({layout, std::move(metadata)});
    }
    bank.width = stored_width;
    const bool flat = !container;
    bank.columns = *columns ? (flat ? 1 : 2) : 0;
    bank.group_size = *columns ? (flat ? 512 : int(shape[1])) : group_size;
    const auto groups = *columns ? std::size_t(0) : (std::size_t(stored_width) + group_size - 1) / group_size;
    const bool expanded = !*columns && (!flat || group_size >= 256);
    const auto factors = *columns   ? std::size_t(stored_width) * (flat ? 1 : std::size_t(shape[0]))
                         : expanded ? std::size_t(bank.rows) * groups
                                    : parsed.front().layout.scale_bytes;
    if (factors > INT_MAX)
        throw std::overflow_error("TQ expert scales exceed backend limits");
    bank.scale_dtype = *columns ? float16 : expanded ? float32 : uint8;
    const auto element_bytes = *columns ? std::size_t(2) : expanded ? std::size_t(4) : std::size_t(1);
    bank.scales.resize(factors * element_bytes);
    static const auto relative = [] {
        std::array<float, 16> values{};
        for (int i = 0; i < 16; ++i)
            values[i] = float(float16_t(std::exp2(-2.f + 4.f * i / 15.f)));
        return values;
    }();
    std::size_t destination_row = 0, destination_scale = 0;
    for (const auto& segment : parsed) {
        const auto& layout = segment.layout;
        const auto* source = segment.metadata.data() + layout.scales;
        if (*columns) {
            for (int col = 0; col < stored_width; ++col) {
                const auto value = encoding::TqLayout::integer(source + col * 2, 2);
                if (!value || (value & 0x8000) || (value & 0x7c00) == 0x7c00)
                    throw std::invalid_argument("invalid TQ expert column scale");
            }
            std::memcpy(bank.scales.data() + destination_scale, source, std::size_t(stored_width) * 2);
            destination_scale += std::size_t(stored_width) * 2;
        } else if (!expanded) {
            std::memcpy(bank.scales.data(), source, layout.scale_bytes);
        } else {
            for (std::size_t row = 0; row < layout.rows; ++row) {
                const auto descriptor = encoding::TqLayout::integer(segment.metadata.data() + 64 + row * 8, 8);
                const float anchor = float(std::bit_cast<float16_t>(std::uint16_t(descriptor >> 40)));
                for (std::size_t group = 0; group < groups; ++group) {
                    const auto index = row * layout.groups + group * group_size / layout.gs;
                    const auto code = (source[index / 2] >> ((index & 1) * 4)) & 15;
                    const float value = anchor * relative[code];
                    std::memcpy(bank.scales.data() + ((destination_row + row) * groups + group) * 4, &value,
                                sizeof(value));
                }
            }
        }
        destination_row += layout.rows;
    }
    bank.descriptors.resize(std::size_t(bank.rows) + bank.experts, 0);
    bank.nbytes =
        flat ? add_bytes(add_bytes(size - parsed.front().layout.scale_bytes, bank.scales.size()),
                         std::size_t(bank.experts) * 8)
             : add_bytes(add_bytes(add_bytes(64, payload_bytes), bank.descriptors.size() * 8), bank.scales.size());
}

std::vector<array> resident_routes(const array& resident, const array& ids, int experts) {
    static const auto kernel =
        fast::metal_kernel("tyloinfer_tq_resident_routes", {"resident", "ids"}, {"hit", "present", "missing"}, R"METAL(
uint route = thread_position_in_grid.x;
if (route >= uint(ids_shape[1])) return;
int expert = ids[route];
bool cached = expert >= 0 && expert < EXPERTS && resident[expert] != 0;
hit[route] = cached;
present[route] = cached ? expert : -1;
missing[route] = cached ? -1 : expert;
)METAL");
    return kernel({resident, ids}, {ids.shape(), ids.shape(), ids.shape()}, {bool_, int32, int32},
                  {int(ids.size()), 1, 1}, {32, 1, 1}, {{"EXPERTS", experts}}, std::nullopt, false, {});
}

} // namespace

void MlxTqExpertWeights::prepare(int top_k, float limit, bool gelu) const {
    auto* preparation = MlxKernelPreparation::current();
    if (!preparation)
        return;
    if (top_k < 1 || top_k > gate.experts())
        throw std::invalid_argument("invalid TQ preparation route count");
    auto rows_to_prepare = preparation->row_buckets();
    const auto maximum = *std::max_element(rows_to_prepare.begin(), rows_to_prepare.end());
    for (const int factor : {3, 9, 32, 64, 128}) {
        const auto boundary = (std::int64_t(gate.experts()) * factor + top_k - 1) / top_k;
        for (const auto requested : {boundary, std::max<std::int64_t>(256, boundary)}) {
            const int rows = int(std::min<std::int64_t>(maximum, requested));
            if (std::find(rows_to_prepare.begin(), rows_to_prepare.end(), rows) == rows_to_prepare.end())
                rows_to_prepare.push_back(rows);
        }
    }
    preparation->collect([&] {
        for (const int rows : rows_to_prepare) {
            const auto ids = zeros({rows, top_k}, int32);
            const auto input = zeros({rows, gate.input_size()}, float16);
            const auto hidden = gate.swiglu(up, input, ids, limit, gelu);
            preparation->add(hidden);
            preparation->add(down.routed_matmul(hidden, ids));
            preparation->add(down.routed_matmul_reduce(hidden, ids, full({rows, top_k}, 1.f / top_k, float32)));
            if (rows <= 16)
                preparation->add(routed_ffn(input, ids, full({rows, top_k}, 1.f / top_k, float32), limit, gelu));
            if (rows >= 2 && rows <= 16) {
                std::vector<int> routes(rows * top_k);
                for (std::size_t row = 0; row < routes.size(); ++row)
                    routes[row] = int(row) % top_k;
                const auto plan = make_tq_reuse_plan(routes, rows, top_k, gate.experts());
                if (plan) {
                    const auto reused_ids = array(routes.begin(), {rows, top_k}, int32);
                    const auto reused = gate.swiglu(up, input, reused_ids, limit, gelu, &*plan);
                    preparation->add(reused);
                    preparation->add(down.routed_matmul(reused, reused_ids, &*plan));
                    preparation->add(down.routed_matmul_reduce(reused, reused_ids,
                                                               full({rows, top_k}, 1.f / top_k, float32), &*plan));
                }
                if (gate.experts() > 1) {
                    routes.back() = top_k < gate.experts() ? top_k : 0;
                    if (const auto mixed = make_tq_reuse_plan(routes, rows, top_k, gate.experts())) {
                        const auto mixed_ids = array(routes.begin(), {rows, top_k}, int32);
                        const auto values = gate.swiglu(up, input, mixed_ids, limit, gelu, &*mixed);
                        preparation->add(values);
                        preparation->add(down.routed_matmul(values, mixed_ids, &*mixed));
                        preparation->add(down.routed_matmul_reduce(values, mixed_ids,
                                                                   full({rows, top_k}, 1.f / top_k, float32), &*mixed));
                    }
                }
            }
        }
    });
}

std::optional<array> MlxTqExpertWeights::reuse_plan(const array& ids) const {
    if (gate.experts() <= 1 || gate.input_size() < 1024 || down.input_size() < 1024)
        return std::nullopt;
    return make_tq_reuse_plan(ids, gate.experts());
}

array MlxTqExpertWeights::routed_ffn(const array& input, const array& ids, const array& weights, float limit, bool gelu,
                                     const array* reuse) const {
    const auto device_reuse = reuse ? std::nullopt : reuse_plan(ids);
    if (device_reuse)
        reuse = &*device_reuse;
    return down.routed_down(gate.swiglu_for_down(up, down, input, ids, limit, gelu, reuse), ids, weights, reuse);
}

struct MlxTqExpertCache::Plan::Data {
    struct Layer {
        std::array<SourceBank, 3> banks;
        int experts = 0;
    };
    std::vector<Layer> layers;
    std::array<std::size_t, 3> largest{}, capacity{}, chunk{};
    std::size_t metadata = 0, backing = 0, minimum = 0, maximum = 0;
    int io_workers = 0;
    bool parallel_reads = false;
};

MlxTqExpertCache::Plan::Plan(std::unique_ptr<Data> data) : data_(std::move(data)) {}
MlxTqExpertCache::Plan::~Plan() = default;
MlxTqExpertCache::Plan::Plan(Plan&&) noexcept = default;
MlxTqExpertCache::Plan& MlxTqExpertCache::Plan::operator=(Plan&&) noexcept = default;
std::size_t MlxTqExpertCache::Plan::minimum() const noexcept { return data_ ? data_->minimum : 0; }
std::size_t MlxTqExpertCache::Plan::maximum() const noexcept { return data_ ? data_->maximum : 0; }

MlxTqExpertCache::Plan MlxTqExpertCache::plan(const weights::Source& source, const std::vector<std::string>& prefixes,
                                              int io_workers) {
    if (prefixes.empty() || prefixes.size() > std::size_t(UINT32_MAX) || io_workers < 1)
        throw std::invalid_argument("invalid TQ expert cache configuration");
    auto data = std::make_unique<Plan::Data>();
    data->io_workers = io_workers;
    data->parallel_reads = source.supports_parallel_tensor_reads();
    std::array<tyloi::weights::Metadata, 2> manifests{tyloi::weights::Metadata::object(),
                                                      tyloi::weights::Metadata::object()};
    const std::array<const char*, 2> keys{"tq_row_shards", "tq.segments"};
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto found = source.metadata().find(keys[i]);
        if (found == source.metadata().end())
            continue;
        manifests[i] = tyloi::weights::Metadata::parse(found->second);
        if (!manifests[i].is_object())
            throw std::invalid_argument("invalid TQ row-shard manifest");
    }
    data->layers.resize(prefixes.size());
    for (std::size_t i = 0; i < prefixes.size(); ++i) {
        auto& layer = data->layers[i];
        for (int p = 0; p < 3; ++p) {
            auto& bank = layer.banks[p];
            bank.name = prefixes[i] + ".mlp.experts." + std::array<const char*, 3>{"gate", "up", "down"}[p] + ".weight";
            for (const auto& manifest : manifests)
                if (manifest.contains(bank.name))
                    throw std::invalid_argument("TQ expert cache requires one physical bank per projection");
            const auto* record = source.find_tensor(bank.name);
            if (!record || record->dtype != "TQ" || record->nbytes > SIZE_MAX)
                throw std::invalid_argument("TQ expert cache requires three TQ banks per layer");
            const auto shape = tyloi::weights::tq_shape(source, bank.name);
            bank.reader = source.tensor_reader(bank.name);
            if (!bank.reader)
                throw weights::TensorReaderUnsupported("TQ expert bank has no retained reader");
            bank.batch_reader = source.tensor_batch_reader(bank.name);
            source_metadata(bank, bank.reader, std::size_t(record->nbytes), shape);
            if (p && layer.experts != bank.experts)
                throw std::invalid_argument("invalid TQ expert bank geometry");
            layer.experts = bank.experts;
            // Reserve MLX's cached-buffer upper bound, then measure actual
            // backing before admitting the expert pools.
            data->metadata = add_bytes(
                data->metadata, add_bytes(segment_metadata_reservation(bank.descriptors.size() * sizeof(std::uint64_t)),
                                          segment_metadata_reservation(bank.scales.size())));
            data->backing = add_bytes(data->backing, std::size_t(record->nbytes));
            for (const auto& range : bank.ranges)
                data->largest[p] = std::max(data->largest[p], aligned(range.bytes));
        }
        const auto& gate = layer.banks[0];
        const auto& up = layer.banks[1];
        const auto& down = layer.banks[2];
        if (gate.input != up.input || gate.rows != up.rows || down.input != gate.rows / gate.experts ||
            down.rows / down.experts != gate.input)
            throw std::invalid_argument("TQ expert Gate/Up/Down dimensions differ");
    }
    const auto page = tyloi::metal::pool_page();
    const auto device_limit =
        std::size_t(mlx::core::metal::device(mlx::core::Device::gpu).mtl_device()->maxBufferLength()) / page * page;
    for (int p = 0; p < 3; ++p) {
        std::size_t layer_max = 0;
        for (const auto& layer : data->layers) {
            std::size_t bytes = 0;
            for (const auto& range : layer.banks[p].ranges)
                bytes = add_bytes(bytes, aligned(range.bytes));
            layer_max = std::max(layer_max, bytes);
        }
        data->chunk[p] = std::min(device_limit, std::max(page, page_aligned_bytes(layer_max, page)));
        std::size_t packed = 0;
        for (const auto& layer : data->layers)
            for (const auto& range : layer.banks[p].ranges) {
                const auto size = aligned(range.bytes);
                if (size > data->chunk[p])
                    throw std::invalid_argument("TQ expert exceeds the Metal chunk size");
                if (size > data->chunk[p] - packed % data->chunk[p])
                    packed = add_bytes(packed, data->chunk[p] - packed % data->chunk[p]);
                packed = add_bytes(packed, size);
            }
        data->capacity[p] = page_aligned_bytes(packed, page);
        data->minimum = add_bytes(data->minimum, page_aligned_bytes(data->largest[p], page));
        data->maximum = add_bytes(data->maximum, data->capacity[p]);
    }
    data->minimum = add_bytes(data->minimum, data->metadata);
    data->maximum = add_bytes(data->maximum, data->metadata);
    return Plan(std::move(data));
}

struct MlxTqExpertCache::Impl {
    struct Bank {
        std::string name;
        weights::Source::TensorReader reader;
        weights::Source::TensorBatchReader batch_reader;
        std::vector<MlxMappedTqRows::PackedRows> ranges;
        std::optional<MlxTqWeight> weight;
    };
    struct Layer {
        std::array<Bank, 3> banks;
        std::unique_ptr<MlxTqExpertWeights> weights;
        int experts = 0, cached = 0;
        ExpertHeat heat;
    };
    struct Entry {
        std::size_t layer = 0;
        int expert = 0;
        std::array<tyloi::metal::TqRange, 3> allocations;
        bool prefetched = false;
    };
    struct Read {
        Bank* bank;
        std::string record;
        std::size_t offset;
        std::vector<std::span<std::byte>> destinations;
        std::size_t bytes = 0;
        std::vector<int> experts;
        int projection = 0;
    };
    struct HotRoute {
        std::size_t layer;
        array ids;
    };
    struct ResidentWork {
        array values, routes;
        bool has_misses = true;
    };

    Impl(tq_cache_detail::LegacyPlan data, std::size_t budget) : parallel_reads(true), io_workers(data.io_workers) {
        backing = data.backing;
        bank_largest = data.largest;
        bank_capacity = data.capacity;
        for (int p = 0; p < 3; ++p)
            pools[p].chunk_bytes = data.chunk[p];
        layers.resize(data.layers.size());
        for (std::size_t i = 0; i < layers.size(); ++i) {
            auto& layer = layers[i];
            layer.experts = data.layers[i].experts;
            for (int p = 0; p < 3; ++p) {
                auto& bank = layer.banks[p];
                auto& prepared = data.layers[i].banks[p];
                bank.name = std::move(prepared.name);
                bank.batch_reader = std::move(prepared.reader);
                bank.ranges = std::move(prepared.ranges);
                bank.weight = std::move(prepared.weight);
            }
        }
        measure_metadata();
        metadata = physical_metadata;
        const auto capacities = pool_capacities(budget);
        allocated = metadata;
        for (int p = 0; p < 3; ++p) {
            pools[p].allocate_storage(capacities[p]);
            allocated += pools[p].capacity;
            for (auto& layer : layers)
                layer.banks[p].weight->words_ = tyloi::metal::tensor(pools[p].words);
        }
        for (auto& layer : layers) {
            layer.weights = std::make_unique<MlxTqExpertWeights>(
                MlxTqExpertWeights{*layer.banks[0].weight, *layer.banks[1].weight, *layer.banks[2].weight});
            const auto& weights = *layer.weights;
            if (weights.gate.input_size() != weights.up.input_size() ||
                weights.gate.output_size() != weights.up.output_size() ||
                weights.down.input_size() != weights.gate.output_size() ||
                weights.down.output_size() != weights.gate.input_size())
                throw std::invalid_argument("TQ expert Gate/Up/Down dimensions differ");
        }
        retain_pools(allocated);
        requested_limit = budget;
        resources.set({0, 0, allocated.load(), backing, 0});
    }

    Impl(Plan::Data data, std::size_t budget) : parallel_reads(data.parallel_reads), io_workers(data.io_workers) {
        if (budget < data.minimum)
            throw std::invalid_argument("TQ expert cache budget cannot hold its metadata and one expert");
        metadata = data.metadata;
        backing = data.backing;
        bank_largest = data.largest;
        bank_capacity = data.capacity;
        for (int p = 0; p < 3; ++p)
            pools[p].chunk_bytes = data.chunk[p];
        layers.resize(data.layers.size());
        for (std::size_t i = 0; i < layers.size(); ++i) {
            auto& layer = layers[i];
            layer.experts = data.layers[i].experts;
            for (int p = 0; p < 3; ++p) {
                auto& bank = layer.banks[p];
                auto& prepared = data.layers[i].banks[p];
                bank.name = std::move(prepared.name);
                bank.reader = std::move(prepared.reader);
                bank.batch_reader = std::move(prepared.batch_reader);
                bank.ranges = std::move(prepared.ranges);
                auto descriptors = array(allocator::malloc(prepared.descriptors.size() * 8),
                                         Shape{int(prepared.descriptors.size())}, uint64);
                std::memcpy(descriptors.data<std::uint64_t>(), prepared.descriptors.data(),
                            prepared.descriptors.size() * 8);
                const auto scale_bytes = prepared.scale_dtype == float32   ? 4U
                                         : prepared.scale_dtype == float16 ? 2U
                                                                           : 1U;
                auto scales = array(allocator::malloc(prepared.scales.size()),
                                    Shape{int(prepared.scales.size() / scale_bytes)}, prepared.scale_dtype);
                std::memcpy(scales.data<std::uint8_t>(), prepared.scales.data(), prepared.scales.size());
                tyloi::metal::AllocationScope::record(descriptors);
                tyloi::metal::AllocationScope::record(scales);
                auto placeholder = descriptors;
                bank.weight = MlxTqWeight(std::move(placeholder), std::move(descriptors), std::move(scales),
                                          prepared.rows, prepared.width, prepared.input, prepared.experts,
                                          prepared.group_size, prepared.columns, prepared.nbytes, true);
            }
        }
        measure_metadata();
        if (physical_metadata > metadata)
            throw std::runtime_error("TQ metadata backing exceeds its planned reservation");
        metadata = physical_metadata;
        const auto capacities = pool_capacities(budget);
        allocated = metadata;
        for (int p = 0; p < 3; ++p) {
            pools[p].allocate_storage(capacities[p]);
            allocated += pools[p].capacity;
            for (auto& layer : layers)
                layer.banks[p].weight->words_ = tyloi::metal::tensor(pools[p].words);
        }
        for (auto& layer : layers) {
            layer.weights = std::make_unique<MlxTqExpertWeights>(
                MlxTqExpertWeights{*layer.banks[0].weight, *layer.banks[1].weight, *layer.banks[2].weight});
        }
        retain_pools(allocated);
        requested_limit = budget;
        resources.set({0, 0, allocated.load(), backing, 0});
    }

    std::array<std::size_t, 3> pool_capacities(std::size_t budget) const {
        std::array<std::size_t, 3> smallest{}, capacity{};
        const auto page = tyloi::metal::pool_page();
        const auto device_limit =
            std::size_t(mlx::core::metal::device(mlx::core::Device::gpu).mtl_device()->maxBufferLength()) / page * page;
        for (int p = 0; p < 3; ++p) {
            smallest[p] = (bank_largest[p] + page - 1) / page * page;
            capacity[p] = bank_capacity[p];
            if (smallest[p] > capacity[p])
                throw std::invalid_argument("TQ expert pool exceeds the Metal buffer size limit");
        }
        const auto minimum = std::accumulate(smallest.begin(), smallest.end(), std::size_t{0});
        if (budget < metadata || budget - metadata < minimum)
            throw std::invalid_argument("TQ expert cache budget cannot hold its metadata and one expert");
        const auto maximum = std::accumulate(capacity.begin(), capacity.end(), std::size_t{0});
        if (budget - metadata >= maximum)
            return capacity;
        const auto extra = budget - metadata - minimum, room = maximum - minimum;
        std::array<std::size_t, 3> result;
        for (int p = 0; p < 3; ++p) {
            result[p] = smallest[p] +
                        std::size_t(static_cast<long double>(extra) * (capacity[p] - smallest[p]) / room) / page * page;
        }
        return result;
    }

    void retain_pools(std::size_t budget) {
        std::vector<array> buffers;
        for (const auto& pool : pools)
            buffers.insert(buffers.end(), pool.chunks.begin(), pool.chunks.end());
        if (pool_residency)
            pool_residency->update_arrays(buffers, budget);
        else
            pool_residency = tyloi::metal::ResidentAllocations::retain_arrays(buffers, budget, true);
        for (auto& pool : pools) {
            pool.lifetime->residency = pool_residency;
            register_indirect_weight_pool(pool.words, pool_residency);
        }
    }

    void bind_pools() {
        for (auto& layer : layers) {
            for (int p = 0; p < 3; ++p)
                layer.banks[p].weight->words_ = tyloi::metal::tensor(pools[p].words);
            layer.weights = std::make_unique<MlxTqExpertWeights>(
                MlxTqExpertWeights{*layer.banks[0].weight, *layer.banks[1].weight, *layer.banks[2].weight});
        }
        for (const auto& [key, item] : entries.entries())
            for (int projection = 0; projection < 3; ++projection) {
                const auto& entry = item.value;
                auto descriptors = tyloi::metal::as_array(layers[entry.layer].banks[projection].weight->descriptors_);
                descriptors.data<std::uint64_t>()[layers[entry.layer].banks[projection].weight->rows_ + entry.expert] =
                    pools[projection].address(entry.allocations[projection].offset);
            }
    }

    void release_pools() {
        pool_residency.reset();
        for (auto& pool : pools) {
            pool.words = array(0, uint32);
            pool.data = nullptr;
            pool.capacity = 0;
            pool.lifetime.reset();
            pool.chunks.clear();
            pool.storage.reset();
            pool.free.clear();
            pool.sizes.clear();
        }
        bind_pools();
        tyloi::metal::clear_cache();
        allocated = metadata;
        resources.set({0, 0, metadata, backing, 0});
    }

    void allocate_pools(const std::array<std::size_t, 3>& capacities) {
        std::size_t bytes = metadata;
        for (int p = 0; p < 3; ++p) {
            pools[p].allocate_storage(capacities[p]);
            bytes += pools[p].capacity;
        }
        bind_pools();
        retain_pools(bytes);
        allocated = bytes;
        resources.set({0, 0, bytes, backing, 0});
        preload_complete();
    }

    std::size_t set_limit(std::size_t budget) {
        std::lock_guard lock(execution);
        return resize(budget, false);
    }

    std::size_t trim(std::size_t budget) {
        std::lock_guard lock(execution);
        if (budget >= allocated)
            return 0;
        auto minimum = metadata;
        for (auto bytes : bank_largest)
            minimum += (bytes + tyloi::metal::pool_page() - 1) / tyloi::metal::pool_page() * tyloi::metal::pool_page();
        return resize(std::max(minimum, budget), true);
    }

    std::size_t resize(std::size_t budget, bool preserve_ceiling) {
        const auto capacities = pool_capacities(budget);
        std::array<std::size_t, 3> previous;
        for (int p = 0; p < 3; ++p)
            previous[p] = pools[p].capacity;
        if (capacities == previous) {
            if (!preserve_ceiling)
                requested_limit = budget;
            return 0;
        }
        finish_prefill();
        finish_pending();
        bool reusable = true;
        for (int p = 0; p < 3; ++p)
            reusable &= pools[p].storage && capacities[p] <= pools[p].storage->bytes;
        if (reusable) {
            const auto before = allocated.load();
            const std::vector<std::uint64_t> priority(entries.keys().begin(), entries.keys().end());
            for (const auto key : priority) {
                auto entry = entries.find(key);
                if (!entry)
                    continue;
                for (int p = 0; p < 3; ++p) {
                    const auto range = entry->allocations[p];
                    if (range.offset <= capacities[p] && range.bytes <= capacities[p] - range.offset)
                        continue;
                    auto target = pools[p].relocate(range, capacities[p]);
                    while (!target) {
                        const auto victim = *entries.oldest();
                        const bool current = victim == key;
                        if (current && compact(p, capacities[p])) {
                            target = entry->allocations[p];
                            break;
                        }
                        erase(victim);
                        evictions.fetch_add(1, std::memory_order_relaxed);
                        if (current) {
                            entry = nullptr;
                            break;
                        }
                        target = pools[p].relocate(range, capacities[p]);
                    }
                    if (!entry)
                        break;
                    entry->allocations[p] = *target;
                    auto descriptors = tyloi::metal::as_array(layers[entry->layer].banks[p].weight->descriptors_);
                    descriptors.data<std::uint64_t>()[layers[entry->layer].banks[p].weight->rows_ + entry->expert] =
                        pools[p].address(target->offset);
                }
            }

            for (auto& layer : layers) {
                layer.weights.reset();
                for (auto& bank : layer.banks)
                    bank.weight->words_ = tyloi::metal::tensor(array(0, uint32));
            }
            for (auto& pool : pools) {
                pool.words = array(0, uint32);
                pool.lifetime.reset();
            }
            try {
                for (int p = 0; p < 3; ++p)
                    pools[p].bind_storage(capacities[p]);
                bind_pools();
                retain_pools(budget);
            } catch (...) {
                const auto failure = std::current_exception();
                for (int p = 0; p < 3; ++p)
                    pools[p].bind_storage(previous[p]);
                bind_pools();
                retain_pools(before);
                rebuild_free_ranges();
                std::rethrow_exception(failure);
            }
            rebuild_free_ranges();
            for (int p = 0; p < 3; ++p)
                pools[p].discard_tail(previous[p]);
            allocated = metadata + std::accumulate(capacities.begin(), capacities.end(), std::size_t{0});
            resources.set({0, 0, allocated.load(), backing, 0});
            if (!preserve_ceiling)
                requested_limit = budget;
            preload_complete();
            return before > allocated ? before - allocated : 0;
        }
        while (!entries.empty())
            erase(*entries.oldest());
        const auto before = allocated.load();
        release_pools();
        try {
            allocate_pools(capacities);
        } catch (...) {
            const auto failure = std::current_exception();
            release_pools();
            allocate_pools(previous);
            std::rethrow_exception(failure);
        }
        if (!preserve_ceiling)
            requested_limit = budget;
        return before > allocated ? before - allocated : 0;
    }

    void rebuild_free_ranges() {
        for (int p = 0; p < 3; ++p) {
            std::vector<tyloi::metal::TqRange> live;
            for (const auto& [key, entry] : entries.entries())
                live.push_back(entry.value.allocations[p]);
            std::sort(live.begin(), live.end(), [](const auto a, const auto b) { return a.offset < b.offset; });
            auto& pool = pools[p];
            pool.free.clear();
            pool.sizes.clear();
            std::size_t offset = 0;
            for (const auto range : live) {
                if (range.offset > offset)
                    pool.insert_free(offset, range.offset - offset);
                offset = range.offset + range.bytes;
            }
            if (offset < pool.capacity)
                pool.insert_free(offset, pool.capacity - offset);
        }
    }

    void erase(std::uint64_t key) {
        const auto entry = entries.find(key);
        --layers[entry->layer].cached;
        for (int p = 0; p < 3; ++p) {
            pools[p].release(entry->allocations[p]);
            used.fetch_sub(entry->allocations[p].bytes, std::memory_order_relaxed);
        }
        entries.erase(key);
        cached.store(entries.entries().size(), std::memory_order_relaxed);
    }

    void record_hot_route(const HotRoute& route) {
        auto& layer = layers[route.layer];
        layer.heat.observe(route.ids, layer.experts);
        std::array<bool, 1024> selected{};
        const auto* ids = route.ids.data<int>();
        for (int row = 0; row < route.ids.shape(0); ++row)
            for (int col = 0; col < route.ids.shape(1); ++col) {
                const auto expert = ids[row * route.ids.strides(0) + col * route.ids.strides(1)];
                if (expert >= 0 && expert < layer.experts)
                    selected[expert] = true;
            }
        std::uint64_t count = 0;
        for (int expert = 0; expert < layer.experts; ++expert)
            if (selected[expert]) {
                ++count;
                const auto key = (std::uint64_t(route.layer) << 32) | std::uint32_t(expert);
                if (!entries.get(key))
                    throw std::logic_error("TQ hot route was evicted before completion");
            }
        requests.fetch_add(count, std::memory_order_relaxed);
        hits.fetch_add(count, std::memory_order_relaxed);
    }

    void drain_completed() {
        std::erase_if(hot_routes, [&](const auto& route) {
            if (!route.ids.is_available())
                return false;
            record_hot_route(route);
            return true;
        });
        std::erase_if(hot_outputs, [](const auto& output) { return output.is_available(); });
    }

    void finish_pending(const array* extra = nullptr) {
        auto pending = hot_outputs;
        if (pending_output)
            pending.push_back(*pending_output);
        if (extra)
            pending.push_back(*extra);
        for (const auto& route : hot_routes)
            pending.push_back(route.ids);
        try {
            if (!pending.empty()) {
                if (resident_work) {
                    for (auto& value : pending) {
                        if (value.status() == array::unscheduled)
                            throw std::logic_error("TQ route dependency was not submitted");
                        value.wait();
                    }
                } else
                    mlx::core::eval(pending);
            }
        } catch (...) {
            const auto failure = std::current_exception();
            try {
                synchronize(default_stream(mlx::core::Device::gpu));
            } catch (...) {
                std::rethrow_exception(failure);
            }
            pending_output.reset();
            hot_outputs.clear();
            hot_routes.clear();
            std::rethrow_exception(failure);
        }
        for (const auto& route : hot_routes)
            record_hot_route(route);
        pending_output.reset();
        hot_outputs.clear();
        hot_routes.clear();
    }

    void preload_complete() {
        for (int p = 0; p < 3; ++p)
            if (pools[p].capacity < bank_capacity[p])
                return;
        try {
            for (std::size_t index = 0; index < layers.size(); ++index) {
                std::vector<int> ids(layers[index].experts);
                std::iota(ids.begin(), ids.end(), 0);
                apply_locked(
                    index, array(ids.begin(), Shape{1, int(ids.size())}),
                    [](const auto&, const array*) { return array(0); }, true);
            }
            finish_pending();
        } catch (...) {
            const auto failure = std::current_exception();
            try {
                finish_pending();
            } catch (...) {
                std::rethrow_exception(failure);
            }
            while (!entries.empty())
                erase(*entries.oldest());
            std::rethrow_exception(failure);
        }
    }

    bool compact(int projection, std::size_t limit = SIZE_MAX) {
        if (resident_work)
            resident_work->values.wait();
        std::vector<Entry*> sorted;
        for (const auto& [key, entry] : entries.entries())
            sorted.push_back(entries.find(key));
        std::sort(sorted.begin(), sorted.end(), [&](auto* a, auto* b) {
            return a->allocations[projection].offset < b->allocations[projection].offset;
        });
        std::size_t next = 0;
        auto& pool = pools[projection];
        limit = std::min(limit, pool.capacity);
        for (const auto* entry : sorted) {
            const auto bytes = entry->allocations[projection].bytes;
            if (bytes > pool.chunk_bytes - next % pool.chunk_bytes)
                next = (next / pool.chunk_bytes + 1) * pool.chunk_bytes;
            if (next > limit || bytes > limit - next)
                return false;
            next += bytes;
        }
        next = 0;
        for (auto* entry : sorted) {
            auto& span = entry->allocations[projection];
            if (span.bytes > pool.chunk_bytes - next % pool.chunk_bytes)
                next = (next / pool.chunk_bytes + 1) * pool.chunk_bytes;
            if (next > pool.capacity || span.bytes > pool.capacity - next)
                throw std::runtime_error("TQ compacted working set exceeds the chunked pool");
            if (span.offset != next)
                std::memmove(pool.data + next, pool.data + span.offset, span.bytes);
            span.offset = next;
            auto descriptors = tyloi::metal::as_array(layers[entry->layer].banks[projection].weight->descriptors_);
            descriptors.data<std::uint64_t>()[layers[entry->layer].banks[projection].weight->rows_ + entry->expert] =
                pool.address(next);
            next += span.bytes;
        }
        pool.free.clear();
        pool.sizes.clear();
        next = 0;
        for (const auto* entry : sorted) {
            const auto range = entry->allocations[projection];
            if (range.offset > next)
                pool.insert_free(next, range.offset - next);
            next = range.offset + range.bytes;
        }
        if (next < pool.capacity)
            pool.insert_free(next, pool.capacity - next);
        return true;
    }

    struct PrefillDemand {
        std::atomic<bool> known{false};
        std::vector<std::uint8_t> wanted, loaded;
        explicit PrefillDemand(int experts) : wanted(experts, 0), loaded(experts * 3, 0) {}
    };

    struct PrefillRead {
        std::size_t layer;
        std::vector<std::uint64_t> added;
        std::shared_ptr<PrefillDemand> demand;
        std::future<void> done;
    };

    ~Impl() {
        try {
            finish_prefill();
        } catch (...) {
        }
    }

    void admit(std::size_t index, const std::vector<int>& active,
               const std::unordered_set<std::uint64_t>& protected_keys, bool scan, bool preload,
               std::vector<std::uint64_t>& added, bool allow_compact) {
        auto& layer = layers[index];
        added.reserve(added.size() + active.size());
        for (const int expert : active) {
            if (!preload)
                requests.fetch_add(1, std::memory_order_relaxed);
            const auto key = (std::uint64_t(index) << 32) | std::uint32_t(expert);
            auto found = entries.find(key);
            if (found) {
                if (!preload)
                    hits.fetch_add(1, std::memory_order_relaxed);
                if (allow_compact || !preload) {
                    if (!(scan && found->prefetched))
                        entries.get(key);
                    if (!preload)
                        found->prefetched = false;
                }
                continue;
            }
            if (!preload)
                misses.fetch_add(1, std::memory_order_relaxed);
            std::array<std::size_t, 3> sizes;
            for (int p = 0; p < 3; ++p)
                sizes[p] = aligned(layer.banks[p].ranges[expert].bytes);
            auto fits = [&] {
                for (int p = 0; p < 3; ++p)
                    if (!pools[p].fits(sizes[p]))
                        return false;
                return true;
            };
            while (!fits()) {
                const auto victim = entries.oldest_unless([&](auto key) { return protected_keys.contains(key); });
                if (!victim) {
                    if (!allow_compact)
                        return;
                    for (int p = 0; p < 3; ++p)
                        compact(p);
                    if (!fits())
                        throw std::runtime_error("TQ expert cache working set is fragmented");
                    break;
                }
                erase(*victim);
                evictions.fetch_add(1, std::memory_order_relaxed);
            }
            std::size_t bytes = 0;
            for (const auto size : sizes) {
                if (size > SIZE_MAX - bytes)
                    throw std::overflow_error("TQ cache allocation is too large");
                bytes += size;
            }
            Entry entry{index, expert, {}};
            int taken = 0;
            try {
                for (; taken < 3; ++taken) {
                    entry.allocations[taken] = pools[taken].take(sizes[taken]);
                    used.fetch_add(sizes[taken], std::memory_order_relaxed);
                }
                entries.put(key, entry, bytes, scan);
                ++layer.cached;
            } catch (...) {
                for (int p = 0; p < taken; ++p) {
                    pools[p].release(entry.allocations[p]);
                    used.fetch_sub(sizes[p], std::memory_order_relaxed);
                }
                throw;
            }
            added.push_back(key);
        }
        if (allow_compact && resident_work)
            resident_work->has_misses = !added.empty();
    }

    std::vector<Read> reads_for(std::size_t index, const std::vector<std::uint64_t>& added, bool track = false) {
        auto& layer = layers[index];
        std::array<std::vector<Read>, 3> pending;
        for (const auto key : added) {
            const auto& entry = entries.at(key);
            for (int p = 0; p < 3; ++p) {
                const auto range = layer.banks[p].ranges[entry.expert];
                pending[p].push_back({&layer.banks[p],
                                      layer.banks[p].name,
                                      range.offset,
                                      {{pools[p].data + entry.allocations[p].offset, range.bytes}},
                                      range.bytes,
                                      track ? std::vector<int>{entry.expert} : std::vector<int>{},
                                      p});
            }
        }
        std::vector<Read> reads;
        for (auto& bank : pending)
            for (auto& read : bank) {
                if (!reads.empty() && reads.back().record == read.record &&
                    reads.back().offset + reads.back().bytes == read.offset &&
                    (!track || reads.back().bytes + read.bytes <= (32u << 20))) {
                    reads.back().destinations.push_back(read.destinations.front());
                    reads.back().bytes += read.bytes;
                    if (track)
                        reads.back().experts.insert(reads.back().experts.end(), read.experts.begin(),
                                                    read.experts.end());
                } else
                    reads.push_back(std::move(read));
            }
        return reads;
    }

    std::size_t read_packed(const Read& read) {
        const auto transfer = [&] {
            std::uint64_t offset = read.offset;
            if (read.bank->batch_reader) {
                std::vector<encoding::ReadSpan> spans;
                spans.reserve(read.destinations.size());
                for (const auto destination : read.destinations) {
                    spans.push_back({offset, destination.data(), destination.size()});
                    offset += destination.size();
                }
                read.bank->batch_reader(spans);
            } else {
                for (const auto destination : read.destinations) {
                    read.bank->reader(offset, destination.data(), destination.size());
                    offset += destination.size();
                }
            }
        };
        if (parallel_reads)
            transfer();
        else {
            std::lock_guard lock(reader_mutex);
            transfer();
        }
        return read.bank->batch_reader ? 1 : read.destinations.size();
    }

    void finish_prefill(std::size_t current = SIZE_MAX, const std::vector<int>* active = nullptr) {
        if (!prefill_read)
            return;
        auto job = std::move(*prefill_read);
        prefill_read.reset();
        if (job.layer == current && active)
            for (const auto expert : *active)
                job.demand->wanted.at(expert) = 1;
        job.demand->known.store(true, std::memory_order_release);
        try {
            job.done.get();
            for (const auto key : job.added) {
                auto found = entries.find(key);
                if (!found)
                    throw std::logic_error("in-flight prefetch entry was evicted");
                if (job.layer != current || !active ||
                    !std::binary_search(active->begin(), active->end(), found->expert)) {
                    erase(key);
                    continue;
                }
                const auto& entry = *found;
                for (int p = 0; p < 3; ++p)
                    if (!job.demand->loaded.at(entry.expert * 3 + p))
                        throw std::logic_error("required expert prefetch was skipped");
                for (int p = 0; p < 3; ++p) {
                    auto descriptors = tyloi::metal::as_array(layers[job.layer].banks[p].weight->descriptors_);
                    descriptors.data<std::uint64_t>()[layers[job.layer].banks[p].weight->rows_ + entry.expert] =
                        pools[p].address(entry.allocations[p].offset);
                }
            }
        } catch (...) {
            for (const auto key : job.added)
                if (entries.find(key))
                    erase(key);
            throw;
        }
    }

    void start_prefill(std::size_t current, std::size_t next) {
        if (prefill_read || current == next || next >= layers.size())
            throw std::logic_error("invalid TQ prefill lookahead transition");
        std::unordered_set<std::uint64_t> protected_keys;
        for (const auto layer : {current, next})
            for (int e = 0; e < layers[layer].experts; ++e)
                protected_keys.insert((std::uint64_t(layer) << 32) | std::uint32_t(e));
        std::vector<int> active(layers[next].experts);
        std::iota(active.begin(), active.end(), 0);
        std::vector<std::uint64_t> added;
        try {
            admit(next, active, protected_keys, true, true, added, false);
            if (added.empty())
                return;
            for (const auto key : added)
                entries.at(key).prefetched = true;
            cached.store(entries.entries().size(), std::memory_order_relaxed);
            auto reads = reads_for(next, added, true);
            auto demand = std::make_shared<PrefillDemand>(layers[next].experts);
            auto done = std::async(std::launch::async, [this, demand, reads = std::move(reads)] {
                const auto started = Clock::now();
                workers.run(0, reads.size(), 1, io_workers, [&](auto first, auto last) {
                    for (auto i = first; i < last; ++i) {
                        const auto& read = reads[i];
                        if (demand->known.load(std::memory_order_acquire) &&
                            std::none_of(read.experts.begin(), read.experts.end(),
                                         [&](int expert) { return demand->wanted[expert] != 0; }))
                            continue;
                        const auto calls = read_packed(read);
                        for (const auto expert : read.experts)
                            demand->loaded[expert * 3 + read.projection] = 1;
                        bytes_read.fetch_add(read.bytes, std::memory_order_relaxed);
                        prefill_bytes_read.fetch_add(read.bytes, std::memory_order_relaxed);
                        read_calls.fetch_add(calls, std::memory_order_relaxed);
                    }
                });
                io_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count());
            });
            prefill_read.emplace(PrefillRead{next, std::move(added), std::move(demand), std::move(done)});
            prefill_read_batches.fetch_add(1, std::memory_order_relaxed);
        } catch (...) {
            for (const auto key : added)
                if (entries.find(key))
                    erase(key);
            throw;
        }
    }

    array apply(std::size_t index, const array& route_ids,
                const std::function<array(const MlxTqExpertWeights&, const array*)>& operation,
                const std::function<void(const MlxTqExpertWeights&, const array*)>* stage = nullptr,
                const array* parallel = nullptr) {
        std::lock_guard lock(execution);
        return apply_locked(index, route_ids, operation, false, stage, parallel);
    }

    array apply_locked(std::size_t index, const array& route_ids,
                       const std::function<array(const MlxTqExpertWeights&, const array*)>& operation, bool preload,
                       const std::function<void(const MlxTqExpertWeights&, const array*)>* stage = nullptr,
                       const array* parallel = nullptr) {
        if (index >= layers.size() || route_ids.ndim() != 2 || route_ids.size() == 0 ||
            (route_ids.dtype() != int32 && route_ids.dtype() != uint32))
            throw std::invalid_argument("invalid TQ expert cache route window");
        auto& layer = layers[index];
        const bool scan = !preload && route_ids.shape(0) > 16;
        const auto next =
            lookahead && lookahead->first == index ? std::optional<std::size_t>(lookahead->second) : std::nullopt;
        lookahead.reset();
        drain_completed();
        if (!preload && !next && !prefill_read && layer.cached == layer.experts && layer.experts <= 1024 &&
            route_ids.dtype() == int32 && hot_outputs.size() < 256 && hot_routes.size() < 256) {
            try {
                const auto started = Clock::now();
                const auto reuse = layer.weights->reuse_plan(route_ids);
                auto output = operation(*layer.weights, reuse ? &*reuse : nullptr);
                hot_outputs.push_back(output);
                hot_routes.push_back({index, route_ids});
                graph_ns.fetch_add(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count());
                return output;
            } catch (...) {
                const auto failure = std::current_exception();
                try {
                    finish_pending();
                } catch (...) {
                }
                std::rethrow_exception(failure);
            }
        }
        const auto sync_start = Clock::now();
        auto host = resident_work ? resident_work->routes : contiguous(astype(route_ids, int32));
        finish_pending(&host);
        if (!preload)
            layer.heat.observe(host, layer.experts);
        route_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - sync_start).count());
        const auto prepared_from = Clock::now();
        std::vector<int> active;
        for (std::size_t row = 0; row < host.size(); ++row) {
            const int expert = host.data<int>()[row];
            if (expert >= 0 && expert < layer.experts)
                active.push_back(expert);
        }
        std::sort(active.begin(), active.end());
        active.erase(std::unique(active.begin(), active.end()), active.end());
        finish_prefill(index, &active);
        std::unordered_set<std::uint64_t> protected_keys;
        std::array<std::size_t, 3> required{};
        for (const int expert : active) {
            protected_keys.insert((std::uint64_t(index) << 32) | std::uint32_t(expert));
            for (int p = 0; p < 3; ++p)
                required[p] += aligned(layer.banks[p].ranges[expert].bytes);
        }
        for (int p = 0; p < 3; ++p)
            if (required[p] > pools[p].capacity)
                throw std::runtime_error("TQ expert cache budget cannot hold this routed window");
        std::vector<std::uint64_t> added;
        added.reserve(active.size());
        std::optional<array> reuse;
        bool stage_started = false;
        try {
            admit(index, active, protected_keys, scan, preload, added, true);
            auto reads = reads_for(index, added);
            std::size_t gate_up_reads = 0;
            for (const auto& read : reads)
                if (read.record != layer.banks[2].name)
                    ++gate_up_reads;
            if (!preload)
                reuse = make_tq_reuse_plan({host.data<int>(), host.size()}, route_ids.shape(0), route_ids.shape(1),
                                           layer.experts);
            const auto started = Clock::now();
            prepare_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(started - prepared_from).count());
            const auto read_range = [&](std::int64_t first, std::int64_t last) {
                for (auto r = first; r < last; ++r) {
                    const auto& read = reads[r];
                    const auto calls = read_packed(read);
                    bytes_read.fetch_add(read.bytes, std::memory_order_relaxed);
                    read_calls.fetch_add(calls, std::memory_order_relaxed);
                }
            };
            const auto publish_offsets = [&](int first, int last) {
                for (const auto key : added) {
                    const auto& entry = entries.at(key);
                    for (int p = first; p < last; ++p) {
                        auto descriptors = tyloi::metal::as_array(layer.banks[p].weight->descriptors_);
                        descriptors.data<std::uint64_t>()[layer.banks[p].weight->rows_ + entry.expert] =
                            pools[p].address(entry.allocations[p].offset);
                    }
                }
            };
            if (stage && !preload && gate_up_reads < reads.size()) {
                if (parallel && !parallel->is_available()) {
                    stage_started = true;
                    const auto graph_started = Clock::now();
                    async_eval({*parallel});
                    graph_ns.fetch_add(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - graph_started).count());
                }
                const auto read_started = Clock::now();
                workers.run_staged(reads.size(), gate_up_reads, io_workers, read_range, [&] {
                    publish_offsets(0, 2);
                    stage_started = true;
                    const auto graph_started = Clock::now();
                    (*stage)(*layer.weights, reuse ? &*reuse : nullptr);
                    graph_ns.fetch_add(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - graph_started).count());
                });
                io_ns.fetch_add(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - read_started).count());
                overlapped_read_batches.fetch_add(1, std::memory_order_relaxed);
                publish_offsets(2, 3);
            } else {
                const auto read_started = Clock::now();
                workers.run(0, reads.size(), 1, io_workers, read_range);
                io_ns.fetch_add(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - read_started).count());
                publish_offsets(0, 3);
            }
            const auto read_done = Clock::now();
            cached.store(entries.entries().size(), std::memory_order_relaxed);
            prepare_ns.fetch_add(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - read_done).count());
        } catch (...) {
            if (stage_started) {
                const auto failure = std::current_exception();
                try {
                    synchronize(default_stream(mlx::core::Device::gpu));
                } catch (...) {
                }
                for (auto key : added)
                    if (entries.find(key))
                        erase(key);
                std::rethrow_exception(failure);
            }
            for (auto key : added)
                if (entries.find(key))
                    erase(key);
            throw;
        }
        try {
            const auto started = Clock::now();
            auto output = operation(*layer.weights, reuse ? &*reuse : nullptr);
            graph_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count());
            pending_output = output;
            if (next) {
                async_eval({output});
                start_prefill(index, *next);
            }
            return output;
        } catch (...) {
            const auto failure = std::current_exception();
            try {
                synchronize(default_stream(mlx::core::Device::gpu));
            } catch (...) {
            }
            std::rethrow_exception(failure);
        }
    }

    array apply_ffn(std::size_t index, const array& input, const array& ids, const array& route_weights, float limit,
                    bool gelu, const array* parallel) {
        std::lock_guard lock(execution);
        if (index >= layers.size() || ids.ndim() != 2 || ids.size() == 0 ||
            (ids.dtype() != int32 && ids.dtype() != uint32))
            throw std::invalid_argument("invalid TQ expert cache route window");
        auto& layer = layers[index];
        const bool partial =
            !prefill_read && ids.ndim() == 2 && ids.shape(0) == 1 && layer.cached > 0 && layer.cached < layer.experts;
        std::optional<MlxTqFfnIntermediate> early, hidden;
        std::optional<array> early_pairs;
        std::optional<array> hit_mask, missing_ids;
        try {
            if (partial) {
                std::vector<std::uint8_t> resident(layer.experts, 0);
                for (int expert = 0; expert < layer.experts; ++expert)
                    resident[expert] = entries.find((std::uint64_t(index) << 32) | std::uint32_t(expert)) != nullptr;
                auto host = contiguous(astype(ids, int32));
                auto masks = resident_routes(array(resident.begin(), Shape{layer.experts}, uint8), host, layer.experts);
                hit_mask = std::move(masks[0]);
                const auto present_ids = std::move(masks[1]);
                missing_ids = std::move(masks[2]);
                auto prerequisites = hot_outputs;
                if (pending_output)
                    prerequisites.push_back(*pending_output);
                for (const auto& route : hot_routes)
                    prerequisites.push_back(route.ids);
                prerequisites.push_back(host);
                async_eval(prerequisites);
                early = layer.weights->gate.swiglu_for_down(layer.weights->up, layer.weights->down, input, present_ids,
                                                            limit, gelu);
                if (early->column_prepared)
                    early_pairs = layer.weights->down.routed_down_pairs(*early, present_ids);
                resident_work.emplace(ResidentWork{early_pairs ? *early_pairs : early->values, host});
                async_eval({resident_work->values});
            }
            const auto make_hidden = [&](const MlxTqExpertWeights& bank, const array* reuse) {
                if (!hidden) {
                    if (early && !resident_work->has_misses) {
                        hidden = *early;
                        return hidden->values;
                    }
                    hidden = bank.gate.swiglu_for_down(bank.up, bank.down, input, missing_ids ? *missing_ids : ids,
                                                       limit, gelu, partial ? nullptr : reuse);
                    if (early) {
                        if (hidden->column_prepared != early->column_prepared)
                            throw std::logic_error("TQ intermediate layouts differ");
                        if (!early_pairs)
                            hidden->values = where(expand_dims(*hit_mask, -1), early->values, hidden->values);
                    }
                }
                return hidden->values;
            };
            const std::function<void(const MlxTqExpertWeights&, const array*)> stage =
                [&](const auto& bank, const array* reuse) { async_eval({make_hidden(bank, reuse)}); };
            auto result = apply_locked(
                index, ids,
                [&](const auto& bank, const array* reuse) {
                    make_hidden(bank, reuse);
                    if (early_pairs) {
                        auto pairs = resident_work->has_misses
                                         ? where(expand_dims(*hit_mask, -1), *early_pairs,
                                                 bank.down.routed_down_pairs(*hidden, *missing_ids))
                                         : *early_pairs;
                        return moe_weighted_reduce(pairs, route_weights);
                    }
                    return bank.down.routed_down(*hidden, ids, route_weights, reuse);
                },
                false, &stage, parallel);
            resident_work.reset();
            return result;
        } catch (...) {
            const auto failure = std::current_exception();
            try {
                if (resident_work)
                    synchronize(default_stream(mlx::core::Device::gpu));
            } catch (...) {
            }
            resident_work.reset();
            std::rethrow_exception(failure);
        }
    }

    std::optional<PrefillRead> prefill_read;
    std::optional<std::pair<std::size_t, std::size_t>> lookahead;
    bool parallel_reads = true;
    std::mutex reader_mutex;
    int io_workers;
    tyloi::memory::HostParallelPool workers{{}, false};
    std::mutex execution;
    std::vector<Layer> layers;
    std::array<tyloi::metal::TqPool, 3> pools;
    tyloi::weights::Lru<std::uint64_t, Entry> entries{std::nullopt};
    std::optional<array> pending_output;
    std::optional<ResidentWork> resident_work;
    std::vector<array> hot_outputs;
    std::vector<HotRoute> hot_routes;
    void measure_metadata() {
        physical_metadata = 0;
        for (const auto& layer : layers)
            for (const auto& bank : layer.banks) {
                physical_metadata = add_bytes(physical_metadata, bank.weight->descriptors_.backing_nbytes());
                physical_metadata = add_bytes(physical_metadata, bank.weight->scales_.backing_nbytes());
            }
    }
    std::size_t metadata = 0, physical_metadata = 0, backing = 0;
    std::array<std::size_t, 3> bank_largest{}, bank_capacity{};
    std::shared_ptr<tyloi::metal::ResidentAllocations> pool_residency;
    std::atomic<std::size_t> allocated{0}, requested_limit{0};
    std::atomic<std::uint64_t> requests{0}, hits{0}, misses{0}, evictions{0}, bytes_read{0}, read_calls{0};
    std::atomic<std::uint64_t> overlapped_read_batches{0};
    std::atomic<std::uint64_t> prefill_read_batches{0}, prefill_bytes_read{0};
    std::atomic<std::uint64_t> io_ns{0}, route_ns{0}, prepare_ns{0}, graph_ns{0};
    std::atomic<std::size_t> used{0}, cached{0};
    MlxResourceTelemetry resources;
};

void MlxTqExpertCache::load_legacy(tq_cache_detail::LegacyPlan data, std::size_t budget) {
    impl_ = std::make_shared<Impl>(std::move(data), budget);
    try {
        impl_->preload_complete();
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            drain();
        } catch (...) {
            std::terminate();
        }
        std::rethrow_exception(failure);
    }
}

MlxTqExpertCache::MlxTqExpertCache(Plan plan, std::size_t budget) {
    if (!plan.data_)
        throw std::invalid_argument("TQ expert cache plan is empty");
    impl_ = std::make_shared<Impl>(std::move(*plan.data_), budget);
}

MlxTqExpertCache::MlxTqExpertCache(const weights::Source& source, const std::vector<std::string>& prefixes,
                                   std::size_t budget, int io_workers)
    : MlxTqExpertCache(plan(source, prefixes, io_workers), budget) {
    try {
        impl_->preload_complete();
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            drain();
        } catch (...) {
            std::terminate();
        }
        std::rethrow_exception(failure);
    }
}

array MlxTqExpertCache::apply(std::size_t layer, const array& ids,
                              const std::function<array(const MlxTqExpertWeights&)>& operation) {
    return impl_->apply(layer, ids, [&](const auto& weights, const array*) { return operation(weights); });
}

array MlxTqExpertCache::apply(std::size_t layer, const array& ids,
                              const std::function<array(const MlxTqExpertWeights&, const array*)>& operation) {
    return impl_->apply(layer, ids, operation);
}

array MlxTqExpertCache::apply(std::size_t layer, const array& ids,
                              const std::function<array(const MlxTqExpertWeights&, const array*)>& gate_up,
                              const std::function<array(const MlxTqExpertWeights&, const array&, const array*)>& down,
                              const array* parallel) {
    std::optional<array> intermediate;
    const std::function<void(const MlxTqExpertWeights&, const array*)> stage = [&](const auto& weights,
                                                                                   const array* reuse) {
        intermediate = gate_up(weights, reuse);
        async_eval({*intermediate});
    };
    return impl_->apply(
        layer, ids,
        [&](const auto& weights, const array* reuse) {
            auto hidden = intermediate ? *intermediate : gate_up(weights, reuse);
            return down(weights, hidden, reuse);
        },
        &stage, parallel);
}

array MlxTqExpertCache::apply_ffn(std::size_t layer, const array& input, const array& ids, const array& weights,
                                  float limit, bool gelu, const array* parallel) {
    return impl_->apply_ffn(layer, input, ids, weights, limit, gelu, parallel);
}

weights::ExpertActivitySnapshot MlxTqExpertCache::expert_activity() const {
    std::lock_guard lock(impl_->execution);
    impl_->drain_completed();
    weights::ExpertActivitySnapshot rows;
    rows.reserve(impl_->layers.size());
    for (const auto& layer : impl_->layers)
        rows.push_back(layer.heat.snapshot(layer.experts));
    for (const auto& [key, entry] : impl_->entries.entries())
        rows[key >> 32].resident[std::uint32_t(key)] = 255;
    return rows;
}

MlxTqExpertCacheStats MlxTqExpertCache::stats() const {
    std::lock_guard lock(impl_->execution);
    impl_->drain_completed();
    std::size_t pinned = 0;
    for (const auto& pool : impl_->pools)
        if (pool.storage)
            pinned += pool.storage->locked_bytes;
    return {impl_->requests.load(),
            impl_->hits.load(),
            impl_->misses.load(),
            impl_->evictions.load(),
            impl_->bytes_read.load(),
            impl_->read_calls.load(),
            impl_->cached.load(),
            impl_->used.load(),
            impl_->allocated.load() - impl_->metadata + impl_->physical_metadata,
            impl_->io_ns.load() * 1e-9,
            impl_->route_ns.load() * 1e-9,
            impl_->prepare_ns.load() * 1e-9,
            impl_->graph_ns.load() * 1e-9,
            impl_->physical_metadata,
            impl_->overlapped_read_batches.load(),
            pinned,
            impl_->prefill_read_batches.load(),
            impl_->prefill_bytes_read.load()};
}
std::size_t MlxTqExpertCache::limit_bytes() const noexcept { return impl_->requested_limit.load(); }
std::size_t MlxTqExpertCache::minimum() const {
    auto bytes = impl_->metadata;
    for (const auto size : impl_->bank_largest)
        bytes = add_bytes(bytes, page_aligned_bytes(size, tyloi::metal::pool_page()));
    return bytes;
}
std::size_t MlxTqExpertCache::maximum() const {
    auto bytes = impl_->metadata;
    for (const auto size : impl_->bank_capacity)
        bytes = add_bytes(bytes, size);
    return bytes;
}
std::size_t MlxTqExpertCache::backing_bytes() const noexcept { return impl_->backing; }
std::size_t MlxTqExpertCache::resident_bytes() const noexcept {
    return impl_->allocated.load() - impl_->metadata + impl_->physical_metadata;
}
std::size_t MlxTqExpertCache::set_limit(std::size_t bytes) { return impl_->set_limit(bytes); }
std::size_t MlxTqExpertCache::trim(std::size_t bytes) { return impl_->trim(bytes); }
void MlxTqExpertCache::validate_layer(std::size_t layer, int experts, int input, int intermediate) const {
    if (layer >= impl_->layers.size())
        throw std::invalid_argument("invalid TQ cache layer");
    const auto& weights = *impl_->layers[layer].weights;
    if (weights.gate.experts() != experts || weights.gate.input_size() != input ||
        weights.gate.output_size() != intermediate)
        throw std::invalid_argument("TQ cache layer geometry differs");
}
void MlxTqExpertCache::prepare_layer(std::size_t layer, int top_k, float limit, bool gelu) const {
    std::lock_guard lock(impl_->execution);
    if (layer >= impl_->layers.size())
        throw std::invalid_argument("invalid TQ cache layer");
    impl_->layers[layer].weights->prepare(top_k, limit, gelu);
}
void MlxTqExpertCache::preload() {
    std::lock_guard lock(impl_->execution);
    for (int p = 0; p < 3; ++p)
        if (impl_->pools[p].capacity < impl_->bank_capacity[p])
            throw std::invalid_argument("TQ preload requires the complete cache budget");
    impl_->preload_complete();
}
void MlxTqExpertCache::drain() {
    std::lock_guard lock(impl_->execution);
    impl_->finish_prefill();
    impl_->finish_pending();
}
void MlxTqExpertCache::clear() {
    std::lock_guard lock(impl_->execution);
    impl_->finish_prefill();
    impl_->finish_pending();
    impl_->lookahead.reset();
    for (auto& layer : impl_->layers)
        layer.heat = {};
    while (!impl_->entries.empty())
        impl_->erase(*impl_->entries.oldest());
}

void MlxTqExpertCache::prefill_lookahead(std::size_t layer, std::optional<std::size_t> next) {
    std::lock_guard lock(impl_->execution);
    if (layer >= impl_->layers.size() || (next && (*next <= layer || *next >= impl_->layers.size())))
        throw std::invalid_argument("invalid TQ prefill lookahead layers");
    impl_->lookahead = next && impl_->layers[*next].cached < impl_->layers[*next].experts
                           ? std::optional(std::pair{layer, *next})
                           : std::nullopt;
}

} // namespace tyloi::metal
